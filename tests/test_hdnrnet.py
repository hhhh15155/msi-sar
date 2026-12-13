"""Synthetic checks for the main HDNRNet model, ablation switches, and configs."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


class HDNRNetConfigTests(unittest.TestCase):
    def test_main_configs_follow_mghofnet_v1_protocol(self) -> None:
        from baselines.protocol import TRAINING_DEFAULTS

        expected = {
            "hdnrnet_yrd_fs50.yaml": (10, 4, "yrd"),
            "hdnrnet_yrd2509new_fs50.yaml": (10, 4, "yrd2509new"),
            "hdnrnet_grss07_custom.yaml": (6, 1, "grss07"),
        }
        for filename, (ms, sar, dataset) in expected.items():
            config = yaml.safe_load((ROOT / "configs" / filename).read_text(encoding="utf-8"))
            self.assertEqual(config["model"], "hdnrnet")
            self.assertEqual(config["fusion_mode"], "spatial")
            self.assertEqual(config["dataset"], dataset)
            self.assertEqual(config["spectral_channels"], ms)
            self.assertEqual(config["sar_channels"], sar)
            self.assertEqual(config["patch_size"], 11)
            self.assertFalse(config["infer"]["save_full_map"])
            for key, value in TRAINING_DEFAULTS.items():
                self.assertEqual(config[key], value, (filename, key))


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch unavailable")
class HDNRNetModelTests(unittest.TestCase):
    def test_forward_backward_all_parameters_active(self) -> None:
        import torch
        from torch.nn import functional as F
        from models.hdnrnet import FUSION_MODES, HDNRNet

        torch.set_num_threads(1)
        torch.manual_seed(202201)
        for ms, sar, classes in ((10, 4, 8), (10, 4, 9), (6, 1, 5)):
            for mode in FUSION_MODES:
                model = HDNRNet(num_classes=classes, patch_size=11, spectral_channels=ms, sar_channels=sar, fusion_mode=mode)
                x = torch.randn(3, 1, ms + sar, 11, 11)
                targets = torch.arange(3) % classes
                out = model(x)
                self.assertEqual(out.shape, (3, classes))
                self.assertTrue(torch.isfinite(out).all())
                loss = F.cross_entropy(out, targets)
                loss.backward()
                for name, param in model.named_parameters():
                    self.assertIsNotNone(param.grad, (mode, name))
                    self.assertTrue(torch.isfinite(param.grad).all(), (mode, name))

    def test_cmnr_initial_equilibrium_boundary_mask_and_modes(self) -> None:
        import math
        import torch
        from models.hdnrnet import CMNRFusion, HDNRNet

        torch.manual_seed(0)
        fusion = CMNRFusion(dim=64, patch_size=11, groups=8, spatial=True).eval()
        msi = torch.randn(2, 64, 11, 11)
        sar = torch.randn(2, 64, 11, 11)
        weights = fusion.weights(msi, sar)
        self.assertEqual(weights.shape, (2, 8, 18, 121))
        # Simplex sums to 1 everywhere
        torch.testing.assert_close(weights.sum(dim=2), torch.ones(2, 8, 121))
        # Top-left corner (pos 0): out-of-bounds indices (0,1,2,3,6 and +9) must be exact 0
        for idx in (0, 1, 2, 3, 6, 9, 10, 11, 12, 15):
            self.assertEqual(float(weights[0, 0, idx, 0]), 0.0)
        # Interior center pixel (pos 60): Step-0 equilibrium is 50/50 and center = exp(3.5)/(2*exp(3.5)+16)
        expected_center = math.exp(3.5) / (2 * math.exp(3.5) + 16.0)
        self.assertAlmostEqual(float(weights[0, 0, 4, 60]), expected_center, places=5)
        self.assertAlmostEqual(float(weights[0, 0, 13, 60]), expected_center, places=5)
        self.assertAlmostEqual(float(weights[0, 0, :9, 60].sum()), 0.5, places=5)

        # Odd patch sizes >= 5 work; invalid patch sizes raise ValueError
        for patch in (5, 9, 13):
            m = HDNRNet(num_classes=5, patch_size=patch, spectral_channels=6, sar_channels=1).eval()
            self.assertEqual(m(torch.randn(2, 1, 7, patch, patch)).shape, (2, 5))
        with self.assertRaises(ValueError):
            HDNRNet(num_classes=5, patch_size=10, spectral_channels=6, sar_channels=1)
        with self.assertRaises(ValueError):
            HDNRNet(num_classes=5, patch_size=3, spectral_channels=6, sar_channels=1)

    def test_checkpoint_reload_and_sample_independence(self) -> None:
        import io
        import torch
        from models.hdnrnet import HDNRNet

        torch.manual_seed(42)
        model = HDNRNet(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4).eval()
        x = torch.randn(2, 1, 14, 11, 11)
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        buf.seek(0)
        restored = HDNRNet(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4).eval()
        restored.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
        with torch.inference_mode():
            y_batch = model(x)
            torch.testing.assert_close(restored(x), y_batch)
            torch.testing.assert_close(restored(x[1:]), y_batch[1:], rtol=1e-5, atol=1e-5)

    def test_ablation_and_sensitivity_switches(self) -> None:
        import torch
        from torch.nn import functional as F
        from models.hdnrnet import HDNRNet, MODALITIES, PointwiseGateFusion
        from models.hdnrnet_runner import _apply_overrides

        torch.set_num_threads(1)
        torch.manual_seed(202201)

        # Modality ablations (msi_only / sar_only) + macro ablations (depth=0 / use_stem=False)
        for kwargs in (
            {"modality": "msi_only"},
            {"modality": "sar_only"},
            {"depth": 0, "fusion_mode": "spatial"},
            {"use_stem": False, "depth": 2, "fusion_mode": "spatial"},
            {"fusion_mode": "concat"},
            {"fusion_mode": "pointwise"},
            {"center_prior": 0.0},
            {"use_boundary_mask": False},
            {"context_kernel": 3},
            {"context_kernel": 5},
            {"context_kernel": 9},
        ):
            model = HDNRNet(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4, **kwargs)
            x = torch.randn(3, 1, 14, 11, 11)
            out = model(x)
            self.assertEqual(out.shape, (3, 8))
            self.assertTrue(torch.isfinite(out).all())
            F.cross_entropy(out, torch.tensor([0, 1, 2])).backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, (kwargs, name))
                self.assertTrue(torch.isfinite(param.grad).all(), (kwargs, name))

        # Parameter sensitivity grid: patch_size, (depth, dim), groups
        for patch in (5, 7, 9, 11, 13, 15):
            m = HDNRNet(num_classes=5, patch_size=patch, spectral_channels=6, sar_channels=1).eval()
            self.assertEqual(m(torch.randn(2, 1, 7, patch, patch)).shape, (2, 5))
        for depth in (1, 2, 3):
            for dim in (32, 64, 128):
                m = HDNRNet(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4, dim=dim, depth=depth).eval()
                self.assertEqual(m(torch.randn(2, 1, 14, 11, 11)).shape, (2, 8))
        for groups in (1, 2, 4, 8, 16):
            m = HDNRNet(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4, groups=groups).eval()
            self.assertEqual(m(torch.randn(2, 1, 14, 11, 11)).shape, (2, 8))

        # Boundary mask ablation changes corner weights as expected
        masked = HDNRNet(num_classes=8, patch_size=11, use_boundary_mask=True).eval()
        unmasked = HDNRNet(num_classes=8, patch_size=11, use_boundary_mask=False).eval()
        msi, sar = torch.randn(1, 64, 11, 11), torch.randn(1, 64, 11, 11)
        self.assertEqual(float(masked.fusion.weights(msi, sar)[0, 0, 0, 0]), 0.0)
        self.assertGreater(float(unmasked.fusion.weights(msi, sar)[0, 0, 0, 0]), 0.0)

        # PointwiseGateFusion starts at exact 50/50 equilibrium
        pw = PointwiseGateFusion(dim=64, groups=8, context_kernel=7).eval()
        torch.testing.assert_close(pw(msi, sar), 0.5 * (msi + sar))

        # Split override replaces stale train_counts completely
        merged = _apply_overrides(
            {"split": {"method": "fixed_train_counts", "train_counts": [50] * 8}},
            {"split": {"method": "fixed_train_counts", "train_count_per_class": 10}},
        )
        self.assertNotIn("train_counts", merged["split"])
        self.assertEqual(merged["split"]["train_count_per_class"], 10)
        self.assertEqual(MODALITIES, ("both", "msi_only", "sar_only"))

    def test_study_task_manifest_integrity(self) -> None:
        from scripts.run_hdnrnet_study import make_study_tasks

        tasks = make_study_tasks(ROOT / "runs" / "hdnrnet_study")
        counts: dict[str, int] = {}
        keys = set()
        for task in tasks:
            counts[task["stage"]] = counts.get(task["stage"], 0) + 1
            self.assertNotIn(task["key"], keys)
            keys.add(task["key"])
        self.assertEqual(counts, {"ablation": 27, "fewshot": 24, "sensitivity_core": 39, "sensitivity_cmnr": 24})
        self.assertEqual(len(tasks), 114)
        main_tasks = make_study_tasks(ROOT / "runs_fewshot" / "main_queue", stages=("main",))
        self.assertEqual(len(main_tasks), 24)
        self.assertTrue(all(t["require_maps"] for t in main_tasks))

    def test_legacy_ls_spatial_state_dict_conversion(self) -> None:
        import torch
        from models.hdnrnet import HDNRNet

        model = HDNRNet(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4).eval()
        native = model.state_dict()
        # Synthesize a legacy LargeSmallHeat state_dict with doubled 128-ch stem conv2/norm2
        legacy = {}
        for k, v in native.items():
            if k.startswith("msi_stem."):
                tail = k[len("msi_stem."):]
                val = torch.cat([v, torch.randn_like(v)], dim=0) if tail.startswith(("conv2.", "norm2.")) and v.ndim >= 1 else v
                legacy[f"net.private.stem_hsi.{tail}"] = val
            elif k.startswith("sar_stem."):
                tail = k[len("sar_stem."):]
                val = torch.cat([v, torch.randn_like(v)], dim=0) if tail.startswith(("conv2.", "norm2.")) and v.ndim >= 1 else v
                legacy[f"net.private.stem_aux.{tail}"] = val
            elif k == "msi_encoder.freq_embed":
                legacy["net.private.fves_hsi"] = v
            elif k == "sar_encoder.freq_embed":
                legacy["net.private.fves_aux"] = v
            elif k.startswith("msi_encoder."):
                legacy[f"net.private.hclayer_hsi.{k[len('msi_encoder.'):]}"] = v
            elif k.startswith("sar_encoder."):
                legacy[f"net.private.hclayer_aux.{k[len('sar_encoder.'):]}"] = v
            elif k.startswith("classifier."):
                legacy[f"net.private.cls.{k[len('classifier.'):]}"] = v
            elif k.startswith("fusion."):
                legacy[f"net.{k}"] = v
        converted = HDNRNet.convert_ls_spatial_state_dict(legacy)
        reloaded = HDNRNet(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4).eval()
        reloaded.load_state_dict(converted, strict=True)
        x = torch.randn(2, 1, 14, 11, 11)
        with torch.inference_mode():
            torch.testing.assert_close(reloaded(x), model(x), rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
