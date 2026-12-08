import unittest

import torch

from baselines.m2heat.ablation import M2HeatAblation
from models.msi_sar_representation import (
    MSISARRepresentationCandidate,
    REPRESENTATION_VARIANTS,
    _ConditionalSARResidual,
    _supervised_contrast,
)


class RepresentationCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_candidates_start_at_p_and_train_on_both_channel_combinations(self):
        for msi, sar, patch, classes in ((10, 4, 11, 9), (6, 1, 9, 5)):
            for variant in REPRESENTATION_VARIANTS:
                with self.subTest(variant=variant, msi=msi, sar=sar):
                    inputs = torch.rand(4, 1, msi + sar, patch, patch, requires_grad=True)
                    targets = torch.tensor([0, 0, 1, 1])
                    torch.manual_seed(23)
                    baseline = M2HeatAblation("private", classes, patch, msi, sar).eval()
                    rng = torch.get_rng_state()
                    torch.manual_seed(23)
                    model = MSISARRepresentationCandidate(variant, msi, sar, patch, classes)
                    torch.testing.assert_close(torch.get_rng_state(), rng)
                    with torch.no_grad():
                        logits = model.eval()(inputs)
                        self.assertEqual(logits.shape, (4, classes))
                        torch.testing.assert_close(logits.log_softmax(1), baseline(inputs))
                    loss = model.train().batch_objective(inputs, targets)
                    self.assertTrue(loss.isfinite())
                    loss.backward()
                    for grad in (inputs.grad[:, :, :msi], inputs.grad[:, :, msi:]):
                        self.assertTrue(grad.isfinite().all())
                        self.assertGreater(grad.abs().sum().item(), 0)
                    for parameter in model.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(parameter.grad.isfinite().all())

    def test_prediction_loss_stops_gradient_at_the_sar_target(self):
        branch = _ConditionalSARResidual(8)
        msi = torch.randn(2, 8, 3, 3, requires_grad=True)
        sar = torch.randn_like(msi, requires_grad=True)
        _, components = branch(msi, sar)
        branch.regularize(components).backward()
        self.assertTrue(msi.grad.abs().sum() > 0)
        self.assertIsNone(sar.grad)

    def test_contrast_skips_anchors_without_a_same_class_partner(self):
        for size in (1, 4):
            left = torch.randn(size, 8, requires_grad=True)
            right = torch.randn(size, 8, requires_grad=True)
            loss = _supervised_contrast(left, right, torch.arange(size))
            self.assertEqual(loss.item(), 0.0)
            loss.backward()
            self.assertEqual(left.grad.abs().sum().item(), 0.0)
            self.assertEqual(right.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
