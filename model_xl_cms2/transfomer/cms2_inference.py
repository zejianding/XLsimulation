"""Predict cMS2 v4 five-offset fragment and intact peaks for one batch of sites."""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch

from spectrum_transformer.config import (
    CMS2_INTACT_CHANNELS, CMS2_INTACT_OFFSET_TOKENS, CMS2_LINKER_IDS, CMS2_SCHEMA_VERSION,
    DEFAULT_MIN_VALID_MZ, MAX_CLEAVAGE_LEN, MAX_PEPTIDE_LEN,
)
from spectrum_transformer.data.dataset import normalize_features
from spectrum_transformer.data.xl_dataset import (
    CLEAVAGE_SCALAR_FEATURE_NAMES, XLInputCollator, _encode_chain,
)
from spectrum_transformer.models.xl_transformer import XLSpectrumTransformer
from spectrum_transformer.training.xl_engine import predict_xl_batch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset"))
import build_xl_spectrum_dataset as grid_builder
from build_peptide_stub_labels import theoretical_grid


_backbone = lru_cache(maxsize=256)(grid_builder.build_theoretical_mz)
_intact = lru_cache(maxsize=256)(theoretical_grid)

_CMS2_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
_CMS2_MOD_RESIDUES = {
    ("Carbamidomethyl", 5_702_146_400): "C",
    ("Oxidation", 1_599_491_500): "M",
}


@lru_cache(maxsize=32_768)
def _cms2_model_sequence(sequence, modifications, max_length):
    if not 2 <= len(sequence) <= max_length or set(sequence) - _CMS2_AMINO_ACIDS:
        return None
    tokens = list(sequence)
    modified = set()
    for position, name, ticks in modifications:
        if (not 1 <= position <= len(sequence) or position in modified
                or sequence[position - 1] != _CMS2_MOD_RESIDUES.get((name, ticks))):
            return None
        tokens[position - 1] += f"[{ticks / 100_000_000:+.6f}]"
        modified.add(position)
    if any(residue == "C" and position not in modified for position, residue in enumerate(sequence, 1)):
        return None
    return "".join(tokens)


@lru_cache(maxsize=8192)
def _chain(sequence, length, site):
    ids = np.zeros((MAX_CLEAVAGE_LEN, 2), dtype=np.int64)
    scalars = np.zeros((MAX_CLEAVAGE_LEN, len(CLEAVAGE_SCALAR_FEATURE_NAMES)), dtype=np.float32)
    _encode_chain(sequence, length, site, ids, scalars)
    return ids, scalars


def _peaks(grid, valid, prediction, cutoff=None):
    """One packet, in original flat cell order. Invalid predictions reject a whole row."""
    valid = valid.flatten(1)
    strength = prediction.flatten(1).float()
    supported = valid.any(1) & (~valid | strength.isfinite()).all(1)
    keep = valid & supported[:, None] & (strength > 0)
    if cutoff is not None:
        # Same strict threshold as peak_features. The largest positive peak
        # survives whenever any peak survives, so reapplying it is idempotent.
        floor, relative = cutoff
        maxima = strength.masked_fill(~keep, 0.).amax(1, keepdim=True)
        threshold = (maxima.double() * relative).clamp_min_(floor)
        keep &= strength > threshold
    counts = keep.sum(1).masked_fill(~supported, -1)
    cells = torch.nonzero(keep.flatten(), as_tuple=True)[0]
    mz = grid.flatten().index_select(0, cells)
    intensity = strength.flatten().index_select(0, cells)
    packet = torch.cat([t.view(torch.uint8) for t in (counts, mz, intensity)]).cpu().numpy()
    header = len(counts) * 8
    split = header + mz.numel() * 8
    counts = packet[:header].view(np.int64)
    mass = packet[header:split].view(np.float64)
    values = packet[split:].view(np.float32)
    ends = np.cumsum(counts.clip(min=0))
    return [None if n < 0 else (mass[end-n:end], values[end-n:end])
            for end, n in zip(ends, counts)]


class CMS2PeakPredictor:
    """Keep a separate prediction-only model. CUDA defaults to FP16, CPU to FP32."""

    def __init__(self, checkpoint, device, *, precision=None, cutoff=(0.01, 0.05)):
        self.device = torch.device(device)
        if precision is None:
            precision = "fp16" if self.device.type == "cuda" else "fp32"
        if precision not in ("fp16", "fp32") or (precision == "fp16" and self.device.type != "cuda"):
            raise ValueError("Choose fp32 or use fp16 on CUDA")
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["data_schema_version"] != CMS2_SCHEMA_VERSION:
            raise ValueError("CMS2 peak prediction requires a v4 checkpoint")
        self._model = XLSpectrumTransformer.from_cms2_checkpoint(data).to(self.device).eval()
        intact_tokens = tuple(CMS2_INTACT_OFFSET_TOKENS.values())
        if tuple(self._model.intact_token_ids) != intact_tokens:
            raise ValueError("CMS2 peak prediction requires the five intact offsets")
        self._model.search_prediction_only = True
        if precision == "fp16":
            self._model.half()
        self.cutoff = cutoff
        self._collate = XLInputCollator(data["data_metadata"], data["data_schema_version"])
        offsets = np.asarray([grid_builder.CHARGE_TOKENS[z] for z in (1, 2, 3)])[:, intact_tokens]
        self.offsets = torch.as_tensor(grid_builder.CMS2_OFFSETS, device=self.device)
        self.intact_offsets = torch.as_tensor(offsets, device=self.device)
        self.tokens = torch.tensor(intact_tokens, device=self.device)
        self.channels = torch.tensor(CMS2_INTACT_CHANNELS, device=self.device)[:, None]
        self.mean = torch.as_tensor(self._collate._mz_mean, device=self.device)
        self.std = torch.as_tensor(self._collate._mz_std, device=self.device)

    @staticmethod
    def _arm(row, side, site):
        sequence = row[f"sequence_{side}"]
        if not 1 <= site <= len(sequence) or sequence[site - 1] != "K":
            return None
        modifications = tuple(sorted((m["position_1based"], m["name"], m["delta_ticks"])
                                     for m in row[f"modifications_{side}"]))
        annotated = _cms2_model_sequence(sequence, modifications, MAX_PEPTIDE_LEN)
        return None if annotated is None else (sequence, modifications, site, annotated)

    def project(self, bases, states, lengths, mono, mono_valid):
        """Length-sort and pack real cleavages, then restore the exact model layout."""
        # Regrouping Transformer inputs changes the attention width and can change
        # Cks. Only the elementwise projection may permute or omit padded rows.
        order = np.argsort(lengths.max(axis=1), kind="stable")
        cuts = np.arange(MAX_CLEAVAGE_LEN)
        rows, arms, sites = np.nonzero(cuts < lengths[order, :, None] - 1)
        rows = order[rows]
        index = (rows, arms, sites)
        base = torch.as_tensor(np.stack(bases)[index], device=self.device)
        state = torch.as_tensor(np.stack(states)[index], device=self.device)
        # Preserve float64 through offset addition, normalization and peak matching.
        expanded = base[:, None, :] + self.offsets
        valid = (state[:, None, :] >= 0) & expanded.isfinite() & (expanded >= DEFAULT_MIN_VALID_MZ)
        expanded.masked_fill_(~valid, 0.)
        grid = base.new_zeros((len(lengths), 2, MAX_CLEAVAGE_LEN + 1, *self.offsets.shape))
        dest = (rows * 2 + arms) * (MAX_CLEAVAGE_LEN + 1) + sites
        grid.flatten(0, 2).index_copy_(0, torch.as_tensor(dest, device=self.device), expanded)
        intact = mono[..., None] + self.intact_offsets
        allowed = mono_valid[..., None] & (intact >= DEFAULT_MIN_VALID_MZ)
        grid[:, :, -1, self.tokens, self.channels] = intact.masked_fill(~allowed, 0.).flatten(2, 3)
        valid = grid >= DEFAULT_MIN_VALID_MZ
        inputs = ((grid - self.mean) / self.std).masked_fill_(~valid, 0.).float()
        return grid, valid, inputs

    @torch.inference_mode()
    def peaks(self, hypotheses, spectrum, linker):
        """Return (m/z, intensity) arrays per site pair, or None for invalid rows.

        Input rows are (record, site_a, site_b) with one-based lysine sites.
        Set cutoff=None at construction to return all positive valid peaks.
        """
        if linker not in grid_builder.STUB_MASSES:
            raise ValueError(f"Unsupported CMS2 crosslinker {linker!r}")
        charge = spectrum["precursor_charge"]
        center, rt = spectrum["isolation_center_mz"], spectrum["retention_time_seconds"]
        if charge <= 0 or not np.isfinite(center) or center <= 0 or not np.isfinite(rt) or rt < 0:
            raise ValueError("Invalid precursor charge, isolation center or retention time for CMS2 inference")
        results = [None] * len(hypotheses)
        positions, bases, states, masses, masks, lengths, chains = [], [], [], [], [], [], []
        for i, (record, a, b) in enumerate(hypotheses):
            left, right = self._arm(record, "a", a), self._arm(record, "b", b)
            if left is None or right is None:
                continue
            (_, _, sa, seq_a), (_, _, sb, seq_b) = sorted((left, right))
            key = grid_builder.GroupKey(seq_a, sa, seq_b, sb, linker, charge)
            base, state, length = _backbone(key)
            mono, mask = _intact(key)
            positions.append(i)
            bases.append(base)
            states.append(state)
            masses.append(mono)
            masks.append(mask)
            lengths.append(length)
            chains.extend((_chain(seq_a, int(length[0]), sa), _chain(seq_b, int(length[1]), sb)))
        if not positions:
            return results

        def stack(items):
            return torch.as_tensor(np.stack(items), device=self.device)

        n = len(positions)
        lengths = np.stack(lengths).astype(np.int64)
        grid, valid, inputs = self.project(bases, states, lengths, stack(masses), stack(masks))
        ids, scalars = zip(*chains)
        aux = normalize_features(np.array([[charge, center, rt]], dtype=np.float64),
                                 self._collate._aux_mean, self._collate._aux_std)
        batch = dict(
            input=inputs, valid_mask=valid,
            aux_features=torch.as_tensor(aux, device=self.device).expand(n, -1).contiguous(),
            precursor_charge=torch.full((n,), charge, device=self.device, dtype=torch.long),
            linker_id=torch.full((n,), CMS2_LINKER_IDS[linker], device=self.device, dtype=torch.long),
            lengths=torch.as_tensor(lengths, device=self.device),
            cleavage_aa_ids=stack(ids).unflatten(0, (n, 2)),
            cleavage_scalar_features=stack(scalars).unflatten(0, (n, 2)),
        )
        # Cast only normalized model inputs. Leave the FP64 mass grid, boolean
        # masks and integer indices intact. _peaks promotes intensities to FP32.
        if self._model.input_proj.weight.dtype == torch.float16:
            batch = {key: value.half() if value.is_floating_point() else value
                     for key, value in batch.items()}
        prediction = predict_xl_batch(self._model, batch)["prediction"]
        for i, peaks in zip(positions, _peaks(grid, valid, prediction, self.cutoff), strict=True):
            results[i] = peaks
        return results
