"""Predict nMS2 peaks using the same projection as candidate rescoring."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset"))
from spectrum_transformer.data.dataset import normalize_features
from spectrum_transformer.training.xl_engine import predict_xl_batch
from xl_rescore_inference import XLRescoreInference


class NMS2PeakPredictor(XLRescoreInference):
    def __init__(self, checkpoint, device):
        super().__init__(checkpoint, device)
        self.empty_peaks = self.prepare_spectrum([], [])

    @torch.inference_mode()
    def peaks(self, aa, ox, lengths, sites, spectrum):
        """Return positive (m/z, intensity) arrays per pair, or None for invalid rows."""
        if not len(aa):
            return []
        aa = torch.as_tensor(aa, dtype=torch.uint8, device=self.device)
        ox = torch.as_tensor(ox, dtype=torch.bool, device=self.device)
        lengths = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        sites = torch.as_tensor(sites, dtype=torch.long, device=self.device)
        charge = spectrum["precursor_charge"]
        # The target returned by the projector is unused in model inference.
        grid, valid, _ = self.projection.project(aa, ox, lengths, sites, charge, self.empty_peaks)
        auxiliary = dict(precursor_charge=charge, precursor_mz=spectrum["precursor_mz"],
                         rt_seconds=spectrum["retention_time_seconds"])
        aux = np.array([[auxiliary[name] for name in self._aux_order]], dtype=np.float64)
        aux = normalize_features(aux, self._aux_mean, self._aux_std)
        aa_ids, scalars = self._encode_cleavages(aa, ox, lengths, sites)
        batch = {
            "input": ((grid - self._mz_mean) / self._mz_std).masked_fill(~valid, 0).float(),
            "valid_mask": valid,
            "aux_features": torch.as_tensor(aux, device=self.device).expand(len(aa), -1),
            "precursor_charge": torch.full((len(aa),), charge, dtype=torch.long, device=self.device),
            "lengths": lengths,
            "cleavage_aa_ids": aa_ids,
            "cleavage_scalar_features": scalars,
        }
        prediction = predict_xl_batch(self.model, batch)["prediction"].flatten(1)
        valid = valid.flatten(1)
        supported = valid.any(1) & ((~valid) | prediction.isfinite()).all(1)
        rows, cells = torch.nonzero(valid & supported[:, None] & (prediction > 0), as_tuple=True)
        counts = torch.bincount(rows, minlength=len(aa))
        columns = (counts, supported, grid.flatten(1)[rows, cells], prediction[rows, cells].float())
        types = (np.int64, np.bool_, np.float64 if grid.dtype == torch.float64 else np.float32,
                 np.float32)
        if grid.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"Unexpected NMS2 m/z grid dtype {grid.dtype}")
        packet = torch.cat([v.contiguous().view(torch.uint8).reshape(-1) for v in columns]).cpu().numpy()
        ends = np.cumsum([v.numel() * v.element_size() for v in columns])
        counts, supported, mz, intensity = [
            packet[start:end].view(dtype) for start, end, dtype in zip(np.r_[0, ends[:-1]], ends, types)]
        offsets = np.cumsum(counts)
        return [(mz[start:end], intensity[start:end]) if valid else None
                for valid, start, end in zip(supported, np.r_[0, offsets[:-1]], offsets)]
