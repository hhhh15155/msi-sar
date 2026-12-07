import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from baselines.protocol import prepare_training_config
from models.paired_interaction import VARIANTS, BilinearScore, PairedEncoder, PairedInteraction
from scripts.train_eval_paired_interaction import (
    INTERACTION, _labeled_maps, _load_final, _run_seed, _stratified_folds,
)


class PairedInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(5)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_centered_bilinear_has_zero_marginal_mean(self):
        head = BilinearScore(7, 4, 3)
        torch.nn.init.normal_(head.classifier.weight)
        msi, sar = torch.randn(6, 9, 7), torch.randn(6, 9, 7)
        msi_ref, sar_ref = msi.mean(dim=0, keepdim=True), sar.mean(dim=0, keepdim=True)
        centered = head(msi - msi_ref, sar - sar_ref)
        explicit = head(msi, sar) - head(msi, sar_ref) - head(msi_ref, sar) + head(msi_ref, sar_ref)
        torch.testing.assert_close(centered, explicit, atol=1e-6, rtol=1e-5)
        msi_only = head(msi[:1] - msi_ref, sar - sar_ref).mean(dim=0)
        sar_only = head(msi - msi_ref, sar[:1] - sar_ref).mean(dim=0)
        torch.testing.assert_close(msi_only, torch.zeros(3), atol=1e-6, rtol=0)
        torch.testing.assert_close(sar_only, torch.zeros(3), atol=1e-6, rtol=0)

    def test_both_sensor_shapes_and_unimodal_independence(self):
        for msi, sar, size in ((10, 4, 11), (6, 1, 9)):
            model = PairedInteraction(PairedEncoder(msi, sar, 5, size, 8), rank=4).eval()
            first = torch.rand(2, 1, msi + sar, size, size)
            second = first.clone()
            second[:, :, msi:] = torch.rand_like(second[:, :, msi:])
            with torch.no_grad():
                logits = model.forward_variants(first)
                changed = model.forward_variants(second)
                torch.testing.assert_close(model(first), logits[:, VARIANTS.index("crossfit")])
            self.assertEqual(logits.shape, (2, len(VARIANTS), 5))
            self.assertTrue(torch.isfinite(logits).all())
            torch.testing.assert_close(logits[:, 0], changed[:, 0])
            torch.testing.assert_close(logits[:, 2], logits[:, 0] + logits[:, 1])
            for variant in range(3, len(VARIANTS)):
                torch.testing.assert_close(logits[:, 2], logits[:, variant])
        with self.assertRaises(ValueError):
            PairedEncoder(6, 1, 3, 8, 8)

    def test_each_fold_holds_out_its_own_training_centers(self):
        labels = np.repeat(np.arange(3), [21, 11, 6])
        folds = _stratified_folds(labels, seed=12, n_folds=2)
        np.testing.assert_array_equal(folds, _stratified_folds(labels, seed=12, n_folds=2))
        for label in range(3):
            held = folds[labels == label]
            self.assertLessEqual(abs(int((held == 0).sum()) - int((held == 1).sum())), 1)

    def test_end_to_end_train_test_and_labeled_maps(self):
        rng = np.random.default_rng(12)
        shape = (23, 25)
        image = rng.random((*shape, 7), dtype=np.float32)
        gt = np.full(shape, -1, dtype=np.int64)
        locations = rng.choice(gt.size, size=90, replace=False).reshape(3, 30)
        train, test = gt.copy(), gt.copy()
        for label, pixels in enumerate(locations):
            gt.flat[pixels] = label
            train.flat[pixels[:10]] = label
            test.flat[pixels[10:]] = label
        config = prepare_training_config({
            "model": "paired_interaction", "spectral_channels": 6, "sar_channels": 1,
            "patch_size": 9, "batch_size": 16, "test_batch_size": 32, "epochs": 2,
            "interaction": {**INTERACTION, "width": 8, "rank": 4, "swap_per_class": 4},
            "eval": {"run_index": "best", "batch_size": 32},
            "palette": {"background": [0, 0, 0], "colors": [[255, 0, 0], [0, 255, 0], [0, 0, 255]]},
        })
        with tempfile.TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temporary)
            classes = ["a", "b", "c"]
            result = _run_seed(config, image, train, test, classes, 202201, path, torch.device("cpu"))
            self.assertEqual(result["support"]["test_count"], 60)
            self.assertGreater(result["swap"]["n_pairs"], 0)
            self.assertEqual(tuple(result["variants"]), VARIANTS)
            for variant in VARIANTS:
                self.assertEqual(np.sum(result["variants"][variant]["confusion_matrix"]), 60)
            with np.load(path / "training_evidence.npz") as evidence:
                coords = tuple(evidence["coords"].T)
                np.testing.assert_array_equal(train[coords], evidence["labels"])
                np.testing.assert_array_equal(test[coords], -1)
                self.assertEqual(evidence["crossfit_logits"].shape, (30, 2, 3))
                self.assertTrue(np.isfinite(evidence["crossfit_logits"]).all())
                self.assertFalse(np.allclose(evidence["crossfit_logits"], evidence["fitted_logits"]))
            with np.load(path / "swap_pairs.npz") as pairs:
                np.testing.assert_array_equal(test[tuple(pairs["anchors"].T)], pairs["labels"])
                np.testing.assert_array_equal(test[tuple(pairs["donors"].T)], pairs["labels"])
                self.assertTrue((np.max(abs(pairs["anchors"] - pairs["donors"]), axis=1) >= 9).all())
            model = _load_final(config, len(classes), path / "model_final.pth", torch.device("cpu"))
            self.assertGreater(float(model.joint["crossfit"].classifier.weight.abs().sum()), 0)
            _labeled_maps([(path, result)], path, image, gt, config, torch.device("cpu"), classes)
            drawn = imageio.imread(path / "crossfit" / "labeled_map.tif")
            np.testing.assert_array_equal(drawn > 0, gt >= 0)


if __name__ == "__main__":
    unittest.main()
