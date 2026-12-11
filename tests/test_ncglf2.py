"""Synthetic checks for NCGLF2 MSI-SAR adaptation; never loads real datasets."""
from __future__ import annotations

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


class NCGLF2ConfigTests(unittest.TestCase):
    def test_main_configs_follow_mghofnet_v1_protocol(self) -> None:
        from baselines.protocol import TRAINING_DEFAULTS

        expected = {
            "ncglf2_yrd_fs50.yaml": (10, 4, "yrd"),
            "ncglf2_yrd2509new_fs50.yaml": (10, 4, "yrd2509new"),
            "ncglf2_grss07_custom.yaml": (6, 1, "grss07"),
        }
        for filename, (ms, sar, dataset) in expected.items():
            config = yaml.safe_load((ROOT / "configs" / filename).read_text(encoding="utf-8"))
            self.assertEqual(config["model"], "ncglf2")
            self.assertEqual(config["dataset"], dataset)
            self.assertEqual(config["spectral_channels"], ms)
            self.assertEqual(config["sar_channels"], sar)
            self.assertEqual(config["patch_size"], 11)
            self.assertEqual(config["epochs"], 200)
            self.assertEqual(config["seeds"], [202201, 202202, 202203, 202204, 202205])
            self.assertFalse(config["infer"]["save_full_map"])
            for key, value in TRAINING_DEFAULTS.items():
                self.assertEqual(config[key], value, (filename, key))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable")
class NCGLF2ModelTests(unittest.TestCase):
    def test_forward_backward_optimizer_coverage_and_checkpoint_roundtrip(self) -> None:
        import torch
        from baselines.ncglf2.model import NCGLF2

        torch.set_num_threads(1)
        for ms, sar, classes in ((6, 1, 5), (10, 4, 8), (10, 4, 9)):
            for patch in (7, 11, 13):
                with self.subTest(channels=(ms, sar), classes=classes, patch=patch):
                    torch.manual_seed(7)
                    model = NCGLF2(
                        num_classes=classes,
                        patch_size=patch,
                        spectral_channels=ms,
                        sar_channels=sar,
                    )
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
                    registered = {id(p) for group in optimizer.param_groups for p in group["params"]}
                    x = torch.randn(3, 1, ms + sar, patch, patch)
                    out = model(x)
                    self.assertEqual(tuple(out.shape), (3, classes))
                    self.assertTrue(torch.isfinite(out).all())
                    loss = torch.nn.functional.cross_entropy(out, torch.arange(3) % classes)
                    loss.backward()
                    trainable = [p for p in model.parameters() if p.requires_grad]
                    self.assertEqual(registered, {id(p) for p in trainable})
                    for name, param in model.named_parameters():
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                    buf = io.BytesIO()
                    torch.save(model.state_dict(), buf)
                    buf.seek(0)
                    restored = NCGLF2(
                        num_classes=classes,
                        patch_size=patch,
                        spectral_channels=ms,
                        sar_channels=sar,
                    )
                    restored.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
                    model.eval()
                    restored.eval()
                    with torch.no_grad():
                        y_batch = model(x)
                        torch.testing.assert_close(restored(x), y_batch)
                        # Eval determinism, single-sample and reverse-order independence
                        torch.testing.assert_close(restored(x[1:2]), y_batch[1:2], rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(
                            restored(torch.flip(x, dims=[0])),
                            torch.flip(y_batch, dims=[0]),
                            rtol=1e-5,
                            atol=1e-5,
                        )

        with self.assertRaises(ValueError):
            NCGLF2(num_classes=5, patch_size=10, spectral_channels=6, sar_channels=1)
        with self.assertRaises(ValueError):
            NCGLF2(num_classes=5, patch_size=1, spectral_channels=6, sar_channels=1)

    def test_matches_upstream_vendor_forward_with_identical_weights(self) -> None:
        import torch
        from baselines._hsi_adapters.ncglf2_patch import NCGLF2Patch, _vendor

        torch.set_num_threads(1)
        torch.manual_seed(123)
        adapted = NCGLF2Patch(spectral_channels=6, sar_channels=1, num_classes=5, patch_size=11).eval()
        upstream = _vendor.NCGLF(num_classes=5, patch_size=11, encoder_dim=64, depth=2, c1=6, c2=1).eval()
        # Upstream GCN.forward omits training=self.training in F.dropout; disable it during eval equivalence check.
        upstream.BaseFuseLayer.encoder.part_structure.gcn.dropout = 0.0
        upstream.BaseFuseLayer1.encoder.part_structure.gcn.dropout = 0.0
        # Copy matching parameters/buffers from adapted -> upstream
        missing, unexpected = upstream.load_state_dict(adapted.state_dict(), strict=False)
        self.assertEqual(unexpected, [])
        # Only the dead upstream submodules should remain missing
        for key in missing:
            self.assertTrue(
                any(
                    dead in key
                    for dead in ("attention_norm", "part_layer", "feature_extract_1", "feature_extract_2")
                ),
                f"Unexpected missing key: {key}",
            )

        x_msi = torch.randn(2, 6, 11, 11)
        x_sar = torch.randn(2, 1, 11, 11)
        x_cat = torch.cat((x_msi, x_sar), dim=1)
        # Monkeypatch Tensor.cuda on CPU ONLY inside this test so untouched upstream model can run on CPU
        orig_cuda = torch.Tensor.cuda
        torch.Tensor.cuda = lambda self, *args, **kwargs: self
        try:
            with torch.no_grad():
                y_up, loss_up = upstream(x_cat)
                y_ad, loss_ad = adapted.forward_with_aux(x_msi, x_sar)
        finally:
            torch.Tensor.cuda = orig_cuda

        torch.testing.assert_close(y_ad, y_up, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(loss_ad, loss_up, rtol=1e-5, atol=1e-5)

    def test_synthetic_mat_end_to_end_train_eval_and_labeled_map(self) -> None:
        from scipy.io import savemat
        import torch
        from baselines.ncglf2.eval import evaluate_run, save_labeled_maps
        from baselines.ncglf2.train import run_training

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rng = np.random.default_rng(0)
            image = rng.random((16, 16, 7), dtype=np.float32)
            labels = np.zeros((16, 16), dtype=np.int32)
            labels[2:6, 2:6] = 1
            labels[8:12, 2:6] = 2
            labels[2:6, 8:12] = 3
            savemat(tmp / "data.mat", {"data": image})
            savemat(tmp / "label.mat", {"label": labels})

            ds_cfg = {
                "name": "synth_grss",
                "path": str(tmp),
                "data_file": "data.mat",
                "label_file": "label.mat",
                "data_key": "data",
                "label_key": "label",
                "num_channels": 7,
                "num_classes": 3,
                "undefined_label": 0,
                "normalization": "per_channel_minmax",
                "class_names": ["c0", "c1", "c2"],
            }
            ds_path = tmp / "dataset.yaml"
            ds_path.write_text(yaml.safe_dump(ds_cfg, sort_keys=False), encoding="utf-8")

            run_cfg = {
                "model": "ncglf2",
                "dataset": "synth_grss",
                "dataset_config": str(ds_path),
                "output_root": str(tmp / "runs"),
                "device": "cpu",
                "patch_size": 7,
                "spectral_channels": 6,
                "sar_channels": 1,
                "split": {"method": "fixed_train_counts", "train_counts": [3, 3, 3]},
                "batch_size": 4,
                "test_batch_size": 16,
                "epochs": 1,
                "num_runs": 2,
                "seeds": [202201, 202202],
                "eval": {"enabled": True, "run_index": "best", "batch_size": 16, "save_labeled_maps": True},
                "infer": {"batch_size": 16, "save_full_map": False},
                "training_protocol": "mghofnet-v1",
                "optimizer": "adamw",
                "learning_rate": 0.001,
                "weight_decay": 0.01,
                "scheduler": "cosine",
                "eta_min": 1e-6,
                "pad_mode": "constant",
                "data_aug": True,
                "augmentation": "mghofnet",
                "gradient_clip": None,
                "cudnn_deterministic": True,
                "cudnn_benchmark": False,
            }
            cfg_path = tmp / "ncglf2_synth.yaml"
            cfg_path.write_text(yaml.safe_dump(run_cfg, sort_keys=False), encoding="utf-8")

            run_dir = run_training(cfg_path)
            metrics_before = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(len(metrics_before["runs"]), 2)
            self.assertTrue((run_dir / "training_protocol.json").is_file())
            self.assertTrue((run_dir / "run_identity.json").is_file())

            re_eval = evaluate_run(run_dir)
            for r0, r1 in zip(metrics_before["runs"], re_eval["runs"]):
                self.assertEqual(r0["confusion_matrix"], r1["confusion_matrix"])

            map_info = save_labeled_maps(run_dir)
            self.assertEqual(map_info["mode"], "labeled")
            self.assertEqual(map_info["labeled_count"], int((labels > 0).sum()))
            self.assertTrue((run_dir / "labeled_prediction.tif").is_file())
            self.assertTrue((run_dir / "labeled_prediction.png").is_file())
            self.assertEqual(json.loads((run_dir / "metrics.json").read_text(encoding="utf-8")), metrics_before)


if __name__ == "__main__":
    unittest.main()
