"""Check both modality layouts and profile one training and evaluation step."""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from baselines.io import load_yaml
from baselines.optical_sar import OPTICAL_SAR_VARIANTS
from baselines.optical_sar.afdinet import scan_recurrence
from baselines.optical_sar.model import OpticalSARBaseline
from baselines.training import build_optimizer_scheduler, set_seed


CONFIG_PATHS = {"yrd2509new": "optical_sar_yrd2509new_fs50.yaml", "grss07": "optical_sar_grss07_custom.yaml"}


def check_scan(device):
    decay = torch.rand(1, 4, 11, 2, 3, device=device)
    drives = torch.randn_like(decay)
    state = torch.zeros_like(decay[:, :, 0])
    reference = []
    for index in range(decay.shape[2]):
        state = decay[:, :, index] * state + drives[:, :, index]
        reference.append(state)
    torch.testing.assert_close(scan_recurrence(decay, drives), torch.stack(reference, dim=2))


def check_model(variant, dataset, classes, device):
    config = load_yaml(ROOT / "configs" / CONFIG_PATHS[dataset])
    msi, sar, patch = (config[key] for key in ("spectral_channels", "sar_channels", "patch_size"))
    model = OpticalSARBaseline(variant, msi, sar, patch, classes).to(device)
    optimizer, scheduler = build_optimizer_scheduler(model, config)
    registered = {id(parameter) for parameter in model.parameters()}
    assert registered == {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    data = torch.rand(2, 1, msi + sar, patch, patch, device=device)
    data[:, :, :, 0] = 0  # Cases next to the edge use zero padding.
    result = model(data)
    assert result.shape == (2, classes) and torch.isfinite(result).all(), (variant, result.shape)
    loss = F.cross_entropy(result, torch.arange(2, device=device))
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), (variant, dataset, name)
    assert {id(parameter) for parameter in model.parameters()} == registered, variant
    optimizer.step()
    scheduler.step()

    checkpoint = io.BytesIO()
    torch.save(model.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = OpticalSARBaseline(variant, msi, sar, patch, classes).to(device).eval()
    restored.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    # Different batch shapes can select different cuDNN TF32 convolution kernels.
    # Check sample independence in strict FP32 without changing the deployment profile.
    with torch.inference_mode(), torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled, benchmark=torch.backends.cudnn.benchmark,
        deterministic=torch.backends.cudnn.deterministic, allow_tf32=False,
    ):
        reference = model(data)
        torch.testing.assert_close(restored(data), reference)
        torch.testing.assert_close(restored(data[1:]), reference[1:], rtol=3e-4, atol=2e-5)
        small = OpticalSARBaseline(variant, msi, sar, 9, classes).to(device).eval()
        assert small(data[:, :, :, 1:-1, 1:-1]).shape == (2, classes)
    print(f"smoke=pass variant={variant} dataset={dataset} channels={msi}+{sar} classes={classes} "
          f"parameters={sum(parameter.numel() for parameter in model.parameters())}", flush=True)


def profile(variant, device):
    config = load_yaml(ROOT / "configs" / CONFIG_PATHS["yrd2509new"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = OpticalSARBaseline(variant, 10, 4, 11, 9).to(device)
    optimizer, _ = build_optimizer_scheduler(model, config)
    train = torch.rand(config["batch_size"], 1, 14, 11, 11, device=device)
    targets = torch.randint(9, (len(train),), device=device)
    start = time.monotonic()
    loss = F.cross_entropy(model(train), targets)
    assert torch.isfinite(loss), variant
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    train_seconds = time.monotonic() - start
    test = torch.rand(config["test_batch_size"], 1, 14, 11, 11, device=device)
    model.eval()
    start = time.monotonic()
    with torch.inference_mode():
        outputs = model(test)
    torch.cuda.synchronize(device)
    assert outputs.shape == (config["test_batch_size"], 9) and torch.isfinite(outputs).all(), variant
    peak_mib = torch.cuda.max_memory_reserved(device) / 1024 ** 2
    print(f"profile=pass variant={variant} peak_reserved_mib={peak_mib:.0f} "
          f"train_step_seconds={train_seconds:.3f} test_batch_seconds={time.monotonic() - start:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--variant", choices=OPTICAL_SAR_VARIANTS, nargs="+", default=OPTICAL_SAR_VARIANTS)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.profile and device.type != "cuda":
        parser.error("--profile requires a CUDA device")
    torch.set_num_threads(2)
    set_seed(202201)
    check_scan(device)
    for variant in args.variant:
        check_model(variant, "yrd2509new", 9, device)
        check_model(variant, "grss07", 5, device)
        if args.profile:
            profile(variant, device)


if __name__ == "__main__":
    main()
