import unittest

import torch

from baselines.m2heat.ablation import M2HeatAblation
from baselines.m2heat.model import M2Heat
from baselines.protocol import prepare_training_config
from baselines.training import build_optimizer_scheduler, train_epoch
from models.msi_sar_residual import MSISARResidualCandidate, RESIDUAL_VARIANTS, residual_recipe


class ResidualVariantsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_p_and_sar_gates_start_at_the_original_private_fusion(self):
        torch.manual_seed(19)
        baseline = M2HeatAblation("private", 5, 9, 6, 1).eval()
        next_draw = torch.rand(4)
        patch = torch.rand(3, 1, 7, 9, 9)
        for variant in ("sar_patch", "sar_gain", "private_focal", "private_hard_pair"):
            with self.subTest(variant=variant), torch.no_grad():
                torch.manual_seed(19)
                model = MSISARResidualCandidate(variant, 6, 1, 9, 5).eval()
                torch.testing.assert_close(torch.rand(4), next_draw, rtol=0, atol=0)
                torch.testing.assert_close(model(patch).log_softmax(1), baseline(patch))

    def test_objectives_and_gradients_for_both_input_combinations(self):
        for variant in RESIDUAL_VARIANTS:
            for msi, sar, patch, classes in ((10, 4, 11, 8), (6, 1, 9, 5)):
                with self.subTest(variant=variant, msi=msi, sar=sar):
                    torch.manual_seed(17)
                    model = MSISARResidualCandidate(variant, msi, sar, patch, classes)
                    inputs = torch.rand(2, 1, msi + sar, patch, patch, requires_grad=True)
                    targets = torch.tensor([0, classes - 1])
                    loss = model.batch_objective(inputs, targets)
                    self.assertTrue(loss.isfinite())
                    loss.backward()
                    for grad in (inputs.grad[:, :, :msi], inputs.grad[:, :, msi:]):
                        self.assertTrue(grad.isfinite().all())
                        self.assertGreater(grad.abs().sum().item(), 0)
                    for parameter in model.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(parameter.grad.isfinite().all())
                    with torch.no_grad():
                        logits = model.eval()(inputs)
                    self.assertEqual(logits.shape, (2, classes))
                    self.assertTrue(logits.isfinite().all())

    def test_batch_loss_runs_in_the_shared_trainer(self):
        config = prepare_training_config({"epochs": 1, **residual_recipe("shared_gain")})
        model = MSISARResidualCandidate("shared_gain", 6, 1, 11, 5)
        optimizer, _ = build_optimizer_scheduler(model, config)
        patch = torch.rand(2, 1, 7, 11, 11)
        targets = torch.tensor([0, 1])
        count = model.net.model.cls.features[1].num_batches_tracked
        train_epoch(model, [(patch, targets)], optimizer, torch.device("cpu"), config,
                    batch_loss=model.batch_objective)
        self.assertEqual(count.item(), 1)
        self.assertTrue((model.gate[-1].weight != 0).any())

    def test_shared_global_intra_contrast_matches_shared_global_init_and_backprops(self):
        for msi, sar, patch, classes in ((10, 4, 11, 8), (6, 1, 9, 5)):
            with self.subTest(msi=msi, sar=sar):
                inputs = torch.rand(4, 1, msi + sar, patch, patch, requires_grad=True)
                targets = torch.tensor([0, 0, 1, 1])
                torch.manual_seed(29)
                ref = MSISARResidualCandidate("shared_global", msi, sar, patch, classes).eval()
                rng = torch.get_rng_state()
                torch.manual_seed(29)
                model = MSISARResidualCandidate("shared_global_intra_contrast", msi, sar, patch, classes).eval()
                torch.testing.assert_close(torch.get_rng_state(), rng)
                with torch.no_grad():
                    torch.testing.assert_close(model(inputs), ref(inputs))
                loss = model.train().batch_objective(inputs, targets)
                self.assertTrue(loss.isfinite())
                loss.backward()
                self.assertIsNotNone(model.contrast_projection.weight.grad)
                self.assertGreater(model.contrast_projection.weight.grad.abs().sum().item(), 0)
                self.assertIsNotNone(model.gate_bias.grad)
                self.assertTrue(model.gate_bias.grad.isfinite())

    def test_full_loss_variants_match_m2heat_full_init_and_backprop(self):
        for variant in ("full_intra_contrast", "full_anchor_intra_contrast"):
            for msi, sar, patch, classes in ((10, 4, 11, 8), (6, 1, 9, 5)):
                with self.subTest(variant=variant, msi=msi, sar=sar):
                    inputs = torch.rand(4, 1, msi + sar, patch, patch, requires_grad=True)
                    targets = torch.tensor([0, 0, 1, 1])
                    torch.manual_seed(31)
                    ref = M2Heat(classes, patch, msi, sar).eval()
                    rng = torch.get_rng_state()
                    torch.manual_seed(31)
                    model = MSISARResidualCandidate(variant, msi, sar, patch, classes).eval()
                    torch.testing.assert_close(torch.get_rng_state(), rng)
                    with torch.no_grad():
                        torch.testing.assert_close(model(inputs).log_softmax(1), ref(inputs))
                    loss = model.train().batch_objective(inputs, targets)
                    self.assertTrue(loss.isfinite())
                    loss.backward()
                    self.assertGreater(model.contrast_projection.weight.grad.abs().sum().item(), 0)
                    self.assertGreater(model.net.model.cff.post.weight.grad.abs().sum().item(), 0)
                    self.assertTrue(model.net.model.cof1.grad.isfinite().all())
                    self.assertTrue(model.net.model.cof2.grad.isfinite().all())


if __name__ == "__main__":
    unittest.main()
