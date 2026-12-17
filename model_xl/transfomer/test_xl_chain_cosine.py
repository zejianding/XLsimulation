"""CPU checks for the XL joint and per-chain cosine objectives."""

import unittest

import torch

from spectrum_transformer.config import MAIN_TOKEN_IDS, NUM_TOKENS
from spectrum_transformer.training.losses import masked_cosine_loss
from spectrum_transformer.training.xl_engine import _chain_diagnostics
from spectrum_transformer.training.xl_losses import xl_compound_loss, xl_cosine_terms


class XLChainCosineTests(unittest.TestCase):
    def setUp(self):
        # A is perfect. B has the right amplitude on the wrong fragment.
        self.pred = torch.zeros(1, 2, 1, NUM_TOKENS, 8)
        self.target = torch.zeros_like(self.pred)
        self.mask = torch.ones_like(self.pred, dtype=torch.bool)
        main = MAIN_TOKEN_IDS[0]
        self.pred[0, 0, 0, main, 0] = self.target[0, 0, 0, main, 0] = 1.0
        self.pred[0, 1, 0, main, 1] = self.target[0, 1, 0, main, 0] = 0.1

    def test_blend_and_chain_order(self):
        args = (self.pred, self.target, self.mask)
        for weight in (0.0, 0.5, 1.0):
            with self.subTest(weight=weight):
                joint, chain, blended = xl_cosine_terms(*args, weight)
                torch.testing.assert_close(joint, masked_cosine_loss(*args))
                self.assertAlmostEqual(joint.item(), 1 / 101, places=6)
                self.assertAlmostEqual(chain.item(), 0.5)
                self.assertAlmostEqual(blended.item(), (1 - weight) / 101 + weight / 2, places=6)
                swapped = xl_cosine_terms(*(x.flip(1) for x in args), weight)
                torch.testing.assert_close((joint, chain, blended), swapped)

    def test_empty_chains_are_handled_per_pair(self):
        pred, target, mask = (x.expand(3, -1, -1, -1, -1).clone()
                              for x in (self.pred, self.target, self.mask))
        # Pair 2 has signal only in A after masking. Pair 3 has no target signal.
        mask[1, 1, 0, MAIN_TOKEN_IDS[0], 0] = False
        target[2].zero_()
        pred.requires_grad_()
        joint, chain, blended = xl_cosine_terms(pred, target, mask, 0.5)
        torch.testing.assert_close(joint, masked_cosine_loss(pred, target, mask))
        self.assertAlmostEqual(chain.item(), (0.5 + 0.0 + 1.0) / 3)
        blended.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_mask_and_gradients(self):
        self.mask[..., -1] = False
        self.target[..., -1] = 1.0
        self.pred[..., -1] = 10.0
        self.pred.requires_grad_()
        _, _, loss = xl_cosine_terms(self.pred, self.target, self.mask, 0.5)
        self.assertAlmostEqual(loss.item(), 0.5 / 101 + 0.25, places=6)
        loss.backward()
        grad = self.pred.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(torch.count_nonzero(grad[~self.mask]).item(), 0)
        self.assertLess(grad[0, 1, 0, MAIN_TOKEN_IDS[0], 0].item(), 0)

    def test_diagnostics_use_target_energy_and_joint_peak_threshold(self):
        pred = self.pred.clone()
        main = MAIN_TOKEN_IDS[0]
        pred[0, 1, 0, main, 0] = 0.04  # Under 5% of the stronger chain's maximum.
        for side in (0, 1):
            inputs = (pred, self.target, self.mask)
            if side:
                inputs = tuple(t.flip(1) for t in inputs)
            joint, chain, _ = xl_cosine_terms(*inputs, 0.5)
            per_chain = torch.nn.functional.cosine_similarity(
                inputs[0].flatten(2), inputs[1].flatten(2), dim=2
            )
            result = _chain_diagnostics(*inputs, (1 - joint).view(1), per_chain)
            self.assertAlmostEqual(result["mean_chain_cosine"].item(), (1 - chain).item(), places=6)
            self.assertAlmostEqual(result["lower_energy_chain_cosine"].item(), per_chain.min().item())
            self.assertEqual(result["lower_energy_chain_grid_precision_5pct"].item(), 0.0)
            self.assertEqual(result["lower_energy_chain_grid_recall_5pct"].item(), 0.0)

    def test_invalid_weights(self):
        for weight in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                xl_cosine_terms(self.pred, self.target, self.mask, weight)

    def test_compound_loss_changes_only_the_cosine_contribution(self):
        args = (self.pred, self.target, self.mask)
        logits = torch.zeros_like(self.pred)
        kwargs = dict(charges=torch.tensor([4]), lengths=torch.tensor([[2, 2]]),
                      main_anchor_prob=logits.sigmoid(), main_anchor_logits=logits,
                      peak_presence=True, peak_ranking_weight=0.1)
        baseline, _ = xl_compound_loss(*args, **kwargs)
        for weight in (0.0, 0.5, 1.0):
            with self.subTest(weight=weight):
                loss, terms = xl_compound_loss(*args, **kwargs, chain_cosine_weight=weight)
                blended = (1 - weight) / 101 + weight / 2
                self.assertAlmostEqual(terms["joint_cosine_loss"], 1 / 101, places=6)
                self.assertAlmostEqual(terms["chain_cosine_loss"], 0.5)
                self.assertAlmostEqual(terms["balanced_cosine_loss"], blended, places=6)
                self.assertEqual(terms["v20_backbone_cosine_loss"], terms["joint_cosine_loss"])
                expected_delta = 0.20 * (blended - 1 / 101)
                self.assertAlmostEqual((loss - baseline).item(), expected_delta, places=6)


if __name__ == "__main__":
    unittest.main()
