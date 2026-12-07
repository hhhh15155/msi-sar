import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from baselines.m2heat.ablation import M2HeatAblation
from baselines.protocol import prepare_training_config
from models.msi_sar_candidates import MSISARCandidate, VARIANTS
from scripts.train_eval_msi_sar_candidates import _run_variant


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_two_input_combinations_and_gradients(self):
        for variant in VARIANTS:
            for msi, sar, patch, classes in ((10, 4, 11, 8), (6, 1, 9, 5)):
                with self.subTest(variant=variant, msi=msi, sar=sar, patch=patch):
                    torch.manual_seed(202201)
                    model = MSISARCandidate(variant, msi, sar, patch, classes)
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

    def test_heat_gate_starts_at_the_ordinary_private_fusion(self):
        torch.manual_seed(19)
        baseline = M2HeatAblation("private", 5, 11, 6, 1).eval()
        torch.manual_seed(19)
        candidate = MSISARCandidate("heat_gate", 6, 1, 11, 5).eval()
        with torch.no_grad():
            patch = torch.rand(3, 1, 7, 11, 11)
            torch.testing.assert_close(candidate(patch), baseline(patch))

    def test_controls_have_identical_parameterization_and_initial_weights(self):
        for proposed, control in (("multiorder_cross", "multiorder_self"), ("wavelet_joint", "polyphase_joint")):
            torch.manual_seed(12)
            first = MSISARCandidate(proposed, 10, 4, 11, 9).eval()
            torch.manual_seed(12)
            second = MSISARCandidate(control, 10, 4, 11, 9).eval()
            torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)
            with torch.no_grad():
                patch = torch.rand(2, 1, 14, 11, 11)
                self.assertFalse(torch.allclose(first(patch), second(patch), atol=1e-7, rtol=1e-6))

    def test_run_saves_final_test_metrics_and_labeled_maps_separately(self):
        rng = np.random.default_rng(4)
        image = rng.random((13, 15, 7), dtype=np.float32)
        labels = np.full(image.shape[:2], -1, dtype=np.int64)
        coordinates = rng.choice(labels.size, size=36, replace=False)
        labels.flat[coordinates] = np.repeat(np.arange(3), 12)
        config = prepare_training_config({
            "model": "msi_sar_candidate", "variant": "wavelet_joint", "dataset": "synthetic",
            "spectral_channels": 6, "sar_channels": 1, "patch_size": 9,
            "epochs": 1, "batch_size": 8, "test_batch_size": 24, "seeds": [202201, 202202],
            "split": {"method": "fixed_train_counts", "train_counts": [4, 4, 4]},
            "eval": {"batch_size": 24, "run_index": "best", "save_labeled_maps": True},
            "palette": {"background": [0, 0, 0], "colors": [[255, 0, 0], [0, 255, 0], [0, 0, 255]]},
        })
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            directory = Path(root) / "wavelet_joint"
            data_config = {"normalization": "per_channel_minmax"}
            _run_variant(config, data_config, image, labels, ["a", "b", "c"], directory, Path(root),
                         torch.device("cpu"))
            results = json.loads((directory / "metrics.json").read_text())["runs"]
            self.assertEqual(len(results), 2)
            for result in results:
                self.assertEqual(np.sum(result["confusion_matrix"]), 24)
                self.assertTrue(Path(result["checkpoint"]).is_file())
            plots = json.loads((directory / "labeled_map_info.json").read_text())
            self.assertEqual(plots["seed"], max(results, key=lambda result: result["oa"])["seed"])
            drawn = imageio.imread(directory / "labeled_prediction.tif")
            np.testing.assert_array_equal(drawn > 0, labels >= 0)
            _run_variant(config, data_config, image, labels, ["a", "b", "c"], directory, Path(root),
                         torch.device("cpu"))
            self.assertEqual(len(list(directory.glob("seed_*/attempt_*"))), 2)


if __name__ == "__main__":
    unittest.main()
