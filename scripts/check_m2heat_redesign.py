"""Synthetic forward, backward, state-dict and CUDA-memory checks for the redesign suite."""
import argparse
import io
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.m2heat.ablation import M2HeatAblation
from baselines.m2heat.redesign import M2HeatRedesign
from baselines.m2heat.redesign_data import PairedPatches
from baselines.m2heat.redesign_fusion import _haar, _inverse_haar
from baselines.m2heat.redesign_specs import FROZEN_VARIANTS, PAIRED_VARIANTS, VARIANT_GROUP
from baselines.training import set_seed


def check_one(variant, msi, sar, classes, device, batch, patch_size):
    args = dict(num_classes=classes, patch_size=patch_size, spectral_channels=msi, sar_channels=sar)
    set_seed(202201)
    model = M2HeatRedesign(variant, **args).to(device)
    x = torch.rand(batch, 1, msi + sar, patch_size, patch_size, device=device)
    y = torch.arange(batch, device=device) % classes
    if variant not in FROZEN_VARIANTS:
        model.train()
        if variant in PAIRED_VARIANTS:
            a = patch_size // 2
            inputs = x[:, None].repeat(1, 2, 1, 1, 1, 1)
            coords = torch.tensor(((a, a), (a - 2, a)), device=device).expand(batch, 2, 2)
            output = model(inputs, coords)
            assert output.shape == (batch, 2, classes)
            loss = F.cross_entropy(output.flatten(0, 1), y.repeat_interleave(2))
        elif variant == 'intervention_confidence':
            output, conflict = model.confidence_logits(x, y)
            assert conflict.shape == output.shape
            loss = F.cross_entropy(output, y) - .1 * conflict.log_softmax(1).mean()
        else:
            output = model(x)
            assert output.shape == (batch, classes)
            loss = F.cross_entropy(output, y)
        assert torch.isfinite(output).all() and torch.isfinite(loss)
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all(), (variant, name)
    model.eval()
    with torch.no_grad():
        output = model(x)
        assert output.shape == (batch, classes) and torch.isfinite(output).all()
        torch.testing.assert_close(output, model(x), rtol=0, atol=0)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        again = M2HeatRedesign(variant, **args).to(device).eval()
        again.load_state_dict(torch.load(buffer, map_location=device, weights_only=True))
        torch.testing.assert_close(output, again(x), rtol=0, atol=0)


def verify_exact_p(device):
    args = dict(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4)
    x = torch.rand(2, 1, 14, 11, 11, device=device)
    with torch.no_grad():
        set_seed(202201)
        base = M2HeatAblation('private', **args).to(device).eval()(x)
        for variant in ('anchor_center', 'interaction_same', 'mafi_both', 'sensor_metadata'):
            set_seed(202201)
            output = M2HeatRedesign(variant, **args).to(device).eval()(x)
            torch.testing.assert_close(base, output, rtol=0, atol=0)
        torch.testing.assert_close(x, _inverse_haar(_haar(x.squeeze(1)), 11, 11).unsqueeze(1))


def verify_crop_coordinates():
    image = np.arange(15 * 17 * 14, dtype=np.float32).reshape(15, 17, 14)
    gt = np.zeros(image.shape[:2], dtype=np.int64)
    set_seed(202201)
    data = PairedPatches(image, gt, 11, 'anchor_mean', 202201)
    for i in range(len(data)):
        row, col = data.indices[i] - data.pad_size
        patches, coordinates, _ = data[i]
        for view, (r, c) in zip(patches, coordinates):
            np.testing.assert_array_equal(view[0, :, r, c].numpy(), image[row, col])


def profile(device):
    if device.type != 'cuda':
        raise ValueError('--profile requires CUDA')
    torch.cuda.init()
    names = ('anchor_graph', 'shared_fcm_ffm', 'masked_views', 'haar_full',
             'pad_both', 'frequency_soft', 'fdconv_msi', 'intervention_confidence')
    for name in names:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = M2HeatRedesign(name, **dict(num_classes=9, patch_size=11, spectral_channels=10, sar_channels=4))
        model.to(device).train()
        data = torch.rand(128, 1, 14, 11, 11, device=device)
        if name == 'anchor_graph':
            coords = torch.tensor(((5, 5), (3, 5)), device=device).expand(128, 2, 2)
            scores = model(data[:, None].repeat(1, 2, 1, 1, 1, 1), coords)
        elif name == 'intervention_confidence':
            ordinary, mismatch = model.confidence_logits(data, torch.arange(128, device=device) % 9)
            scores = torch.cat((ordinary, mismatch))
        else:
            scores = model(data)
        scores.mean().backward()
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.step()
        del scores, data
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            result = model(torch.rand(1024, 1, 14, 11, 11, device=device))
            assert result.shape == (1024, 9) and torch.isfinite(result).all()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_reserved(device) / 2**20
        print(f'{name} peak_reserved_mib={peak:.0f}', flush=True)
        del model, result, optimizer
        if name == 'intervention_confidence':
            del ordinary, mismatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if args.profile:
        profile(device)
        return
    verify_crop_coordinates()
    verify_exact_p(device)
    for msi, sar, classes in ((10, 4, 9), (6, 1, 5)):
        for variant in VARIANT_GROUP:
            check_one(variant, msi, sar, classes, device, batch=2, patch_size=11)
        print(f'{msi}+{sar}: {len(VARIANT_GROUP)} variants checked', flush=True)
    check_one('anchor_max', 6, 1, 5, device, batch=2, patch_size=9)


if __name__ == '__main__':
    main()
