"""Read-only audit: no torch import, datasets, training or server commands."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.protocol import TRAINING_DEFAULTS


def audit() -> tuple[list[str], int, int]:
    problems = []
    models = sorted(p.parent.name for p in (ROOT / 'baselines').glob('*/train.py'))
    shared_entrypoints = {'optical_sar': ROOT / 'scripts/train_eval_msi_sar_candidates.py'}
    count = 0
    for path in (ROOT / 'configs').glob('*.yaml'):
        config = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
        if config.get('model') not in models and config.get('model') not in shared_entrypoints:
            continue
        count += 1
        for key, expected in TRAINING_DEFAULTS.items():
            if config.get(key) != expected or key not in config:
                problems.append(f'{path.name}: {key} must be {expected!r}')
        if config.get('infer', {}).get('save_full_map') is not False:
            problems.append(f'{path.name}: full inference must default to false')
    entrypoints = {model: ROOT / 'baselines' / model / 'train.py' for model in models}
    for model, path in {**entrypoints, **shared_entrypoints}.items():
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
        for required in ('prepare_training_config', 'build_optimizer_scheduler', 'train_epoch', 'scheduler.step', 'record_protocol', 'set_seed'):
            if required not in calls:
                problems.append(f'{model}/train.py: missing {required}')
        if any(c.startswith('torch.optim.') or c.endswith('clip_grad_norm_') for c in calls):
            problems.append(f'{model}/train.py: independent optimizer/scheduler/clipping remains')
        paths = ((path, 'baselines.data'), (path, 'baselines.prediction')) if model in shared_entrypoints else (
            (path.with_name('dataset.py'), 'baselines.data'), (path.with_name('eval.py'), 'baselines.prediction'))
        for source, module in paths:
            tree = ast.parse(source.read_text(encoding='utf-8-sig'))
            if not any(isinstance(n, ast.ImportFrom) and n.module == module for n in tree.body):
                problems.append(f'{model}/{source.name}: must reuse {module}')
    return problems, len(models) + len(shared_entrypoints), count


def main() -> None:
    problems, models, configs = audit()
    if problems:
        print('\n'.join(problems))
        raise SystemExit(1)
    print(f'PASS: {models} models, {configs} configs use mghofnet-v1; no experiments started.')


if __name__ == '__main__':
    main()
