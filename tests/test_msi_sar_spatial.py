import tempfile
import unittest
from pathlib import Path

import torch

from baselines.io import save_yaml
from models.msi_sar_spatial import LargeSmallFusion, LatentExchangeLayer, MSISARSpatialCandidate, SPATIAL_VARIANTS
from scripts.train_eval_msi_sar_candidates import _reference_path


class SpatialCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_packed_sensor_shapes_and_joint_gradients(self):
        for variant in SPATIAL_VARIANTS:
            for msi, sar, patch, classes in ((10, 4, 11, 8), (6, 1, 9, 5)):
                with self.subTest(variant=variant, msi=msi, sar=sar, patch=patch):
                    torch.manual_seed(202201)
                    model = MSISARSpatialCandidate(variant, msi, sar, patch, classes)
                    inputs = torch.rand(2, 1, msi + sar, patch, patch, requires_grad=True)
                    logits = model(inputs)
                    self.assertEqual(logits.shape, (2, classes))
                    self.assertTrue(logits.isfinite().all())
                    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
                    for modality in (inputs.grad[:, :, :msi], inputs.grad[:, :, msi:]):
                        self.assertTrue(modality.isfinite().all())
                        self.assertGreater(modality.abs().sum().item(), 0)
                    for parameter in model.parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(parameter.grad.isfinite().all())

    def test_neighborhood_weights_ignore_padding_and_share_control_parameters(self):
        torch.manual_seed(9)
        spatial = LargeSmallFusion(7, spatial=True).eval()
        pooled = LargeSmallFusion(7, spatial=False).eval()
        with torch.no_grad():
            spatial.context[-1].weight.normal_(std=0.2)
            pooled.load_state_dict(spatial.state_dict())
            features = (torch.rand(2, 64, 7, 7), torch.rand(2, 64, 7, 7))
            local_weights = spatial.weights(*features)
            fixed_weights = pooled.weights(*features)
            torch.testing.assert_close(local_weights.sum(dim=2), torch.ones_like(local_weights[:, :, 0]))
            torch.testing.assert_close(fixed_weights.sum(dim=2), torch.ones_like(fixed_weights[:, :, 0]))
            self.assertFalse(local_weights.masked_select(~spatial.valid).any())
            self.assertFalse(fixed_weights.masked_select(~pooled.valid).any())
            self.assertFalse(torch.allclose(local_weights[..., 24], local_weights[..., 25]))
            torch.testing.assert_close(fixed_weights[..., 24], fixed_weights[..., 25])

    def test_only_shared_latents_transmit_between_streams_before_the_head(self):
        torch.manual_seed(10)
        shared = LatentExchangeLayer(exchange=True)
        late = LatentExchangeLayer(exchange=False)
        late.load_state_dict(shared.state_dict())
        msi, sar = torch.rand(2, 25, 64), torch.rand(2, 25, 64, requires_grad=True)
        slots = torch.rand(2, 4, 64)
        shared_output, _, _, _ = shared(msi, sar, slots, slots)
        late_output, _, _, _ = late(msi, sar, slots, slots)
        cross_gradient, = torch.autograd.grad(shared_output.square().mean(), sar, allow_unused=True)
        late_gradient, = torch.autograd.grad(late_output.square().mean(), sar, allow_unused=True)
        self.assertGreater(cross_gradient.abs().sum().item(), 0)
        self.assertIsNone(late_gradient)

    def test_reference_split_uses_the_archived_seed_order(self):
        with tempfile.TemporaryDirectory() as root:
            reference = Path(root)
            unified = reference / "grss07_custom" / "m2heat" / "grss07" / "run_001"
            save_yaml({"seeds": [202203, 202201, 202202]}, unified / "config.yaml")
            self.assertEqual(_reference_path(reference, "grss07", 202201), unified / "splits" / "run_1.npz")
            with self.assertRaises(ValueError):
                _reference_path(reference, "grss07", 202205)
            (reference / "yrd").mkdir()
            self.assertEqual(_reference_path(reference, "yrd", 202201),
                             reference / "yrd" / "seed_202201" / "split.npz")


if __name__ == "__main__":
    unittest.main()
