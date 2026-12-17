"""Check the CUDA rescoring grid against the training data builder."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset"))
import build_xl_spectrum_dataset as builder
from xl_rescore_projection import XLProjection


@unittest.skipUnless(torch.cuda.is_available(), "CUDA projection requires a GPU")
class XLProjectionTests(unittest.TestCase):
    def test_grid_matches_training_with_and_without_fourth_charge(self):
        # Asymmetric link sites, variable lengths, fixed C-CAM, and oxidized M.
        sequences = ("ACKMGW", "FWAKY")
        width = 8
        aa = torch.zeros((1, 2, width), dtype=torch.uint8, device="cuda")
        for chain, seq in enumerate(sequences):
            aa[0, chain, :len(seq)] = torch.tensor(list(seq.encode()), device="cuda")
        ox = aa == ord("M")
        lengths = torch.tensor([[len(seq) for seq in sequences]], device="cuda")
        sites = torch.tensor([[3, 4]], device="cuda")

        for channels in (6, 8):
            projection = XLProjection("cuda", num_channels=channels)
            for charge in (2, 3, 4, 5):
                with self.subTest(channels=channels, charge=charge):
                    key = builder.GroupKey("AC[+57.021464]KM[+15.994915]GW", 3, sequences[1], 4, "BS3", charge)
                    base, ref_lengths = builder.build_theoretical_mz(key, num_channels=channels)
                    grid, candidate = builder.expand_grid(base, ref_lengths, charge)
                    valid = candidate & (grid >= builder.MIN_VALID_MZ)
                    main = builder.MAIN_TOKEN_ID
                    # Peaks on the reference backbone also exercise the projection's
                    # sequence-constrained target and B/Y neighbor traversal.
                    mz = np.unique(grid[:, :, main, :][valid[:, :, main, :]])
                    intensity = np.linspace(100, 50000, len(mz))
                    target = builder.match_average_peaks(list(zip(mz, intensity)), grid, candidate)
                    supported = builder.full_support(base, ref_lengths, grid, target > 0)
                    target, _ = builder.normalize_target_intensity(np.where(valid & supported, target, 0))

                    peaks = projection.prepare_spectrum(mz, intensity)
                    outputs = projection.project(aa, ox, lengths, sites, charge, peaks)
                    actual_grid, actual_valid, actual_target = (item[0].cpu().numpy() for item in outputs)
                    np.testing.assert_allclose(actual_grid, np.where(candidate, grid, 0)[:, :width-1],
                                               rtol=0, atol=1e-10)
                    np.testing.assert_array_equal(actual_valid, valid[:, :width-1])
                    np.testing.assert_allclose(actual_target, target[:, :width-1], rtol=1e-6, atol=1e-7)
                    if channels == 8:
                        for single, fourth in ((0, 6), (3, 7)):  # B1+/B4+, Y1+/Y4+
                            mask = actual_valid[:, :, main, fourth]
                            self.assertEqual(bool(mask.any()), charge >= 4)
                            if charge >= 4:
                                proton = 1.007276466812
                                singly_charged = actual_grid[:, :, main, single][mask]
                                np.testing.assert_allclose(actual_grid[:, :, main, fourth][mask],
                                                           (singly_charged - proton) / 4 + proton,
                                                           rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
