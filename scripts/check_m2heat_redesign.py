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
from baselines.m2heat.coupled import center_weights, exchange_pair
from baselines.m2heat.redesign import build_redesign
from baselines.m2heat.redesign_data import PairedPatches
from baselines.m2heat.redesign_fusion import _haar, _inverse_haar
from baselines.m2heat.redesign_specs import COUPLED_SETTINGS, FROZEN_VARIANTS, PAIRED_VARIANTS, VARIANT_GROUP
from baselines.training import set_seed


def check_one(variant, msi, sar, classes, device, batch, patch_size):
    args = dict(num_classes=classes, patch_size=patch_size, spectral_channels=msi, sar_channels=sar)
    set_seed(202201)
    model = build_redesign(variant, **args).to(device)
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
        again = build_redesign(variant, **args).to(device).eval()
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
            output = build_redesign(variant, **args).to(device).eval()(x)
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


def verify_coupled(device):
    args = dict(num_classes=8, patch_size=11, spectral_channels=10, sar_channels=4)
    x = torch.rand(2, 1, 14, 11, 11, device=device)
    with torch.no_grad():
        set_seed(202201)
        base = M2HeatAblation('private', **args).to(device).eval()
        set_seed(202201)
        model = build_redesign('coupled_full', **args).to(device).eval()
        for name, weight in base.state_dict().items():
            torch.testing.assert_close(weight, model.state_dict()[name], rtol=0, atol=0)
        model.exchange_bias.fill_(-1000)
        model.readout_logit.fill_(-1000)
        torch.testing.assert_close(model(x), base(x), rtol=0, atol=0)

        msi = torch.rand(2, 1, 7, 7, device=device)
        sar = torch.rand_like(msi)
        rate = .5 * torch.rand_like(msi)
        msi_exchanged, sar_exchanged = exchange_pair(msi, sar, rate)
        torch.testing.assert_close(msi_exchanged + sar_exchanged, msi + sar)
        torch.testing.assert_close(msi_exchanged - sar_exchanged, (1 - 2 * rate) * (msi - sar))

        # A cut between columns 3 and 4 must keep center mass on the left.
        horizontal = torch.ones_like(msi[..., 1:])
        horizontal[..., 3] = 0
        edges = horizontal, torch.ones_like(msi[..., 1:, :])
        weights = center_weights(edges, edges, rate)
        torch.testing.assert_close(weights.sum(dim=(-2, -1)), torch.ones(2, 1, device=device))
        assert (weights >= 0).all() and (weights[..., 4:] == 0).all()


def profile(device, suite):
    if device.type != 'cuda':
        raise ValueError('--profile requires CUDA')
    torch.cuda.init()
    names = tuple(COUPLED_SETTINGS) if suite == 'coupled' else (
        'anchor_graph', 'shared_fcm_ffm', 'masked_views', 'haar_full',
        'pad_both', 'frequency_soft', 'fdconv_msi', 'intervention_confidence')
    for name in names:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = build_redesign(name, num_classes=9, patch_size=11, spectral_channels=10, sar_channels=4)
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
    parser.add_argument('--suite', choices=('redesign', 'coupled'), default='redesign')
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if args.profile:
        profile(device, args.suite)
        return
    if args.suite == 'coupled':
        verify_coupled(device)
        for msi, sar, classes in ((10, 4, 9), (6, 1, 5)):
            for variant in COUPLED_SETTINGS:
                check_one(variant, msi, sar, classes, device, batch=2, patch_size=11)
            print(f'{msi}+{sar}: {len(COUPLED_SETTINGS)} variants checked', flush=True)
        check_one('coupled_full', 6, 1, 5, device, batch=2, patch_size=9)
        return
    verify_crop_coordinates()
    verify_exact_p(device)
    for msi, sar, classes in ((10, 4, 9), (6, 1, 5)):
        for variant in (name for name in VARIANT_GROUP if name not in COUPLED_SETTINGS):
            check_one(variant, msi, sar, classes, device, batch=2, patch_size=11)
        print(f'{msi}+{sar}: {len(VARIANT_GROUP) - len(COUPLED_SETTINGS)} variants checked', flush=True)
    check_one('anchor_max', 6, 1, 5, device, batch=2, patch_size=9)


if __name__ == '__main__':
    main()
