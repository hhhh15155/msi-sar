"""Export all seed metrics and complete-five-seed summaries without re-evaluation."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def summarize(batch_dir):
    from baselines.m2heat.ablation_experiment import completed_metrics, validate_config
    from baselines.m2heat.metrics import aggregate_metrics
    from baselines.io import load_yaml
    from scripts.run_m2heat_ablations import make_tasks
    batch_dir = Path(batch_dir)
    status_path = batch_dir / 'queue_status.json'
    suite = json.loads(status_path.read_text(encoding='utf-8')).get('suite', 'legacy') if status_path.exists() else 'legacy'
    tasks = make_tasks(suite)
    rows, seeds, missing = [], [], []
    for task in tasks:
        target = batch_dir / task['variant'] / task['dataset']
        try:
            config = validate_config(load_yaml(target / 'config.yaml'))
            results = completed_metrics(target, config)
        except (OSError, ValueError, KeyError) as exc:
            missing.append(f"{task['key']}: {exc}")
            continue
        aggregate = aggregate_metrics(results)
        row = dict(variant=task['variant'], dataset=task['dataset'], n=5, **aggregate)
        if 'parameters' in results[0]:
            row['parameters'] = results[0]['parameters']
        for index, name in enumerate(results[0]['class_names']):
            row[f'class_{index}_{name}'] = sum(r['class_acc'][index] for r in results) / 5
        rows.append(row)
        for result in results:
            seed_row = dict(variant=task['variant'], dataset=task['dataset'],
                            seed=result['seed'], oa=result['oa'], aa=result['aa'], kappa=result['kappa'])
            seed_row['class_acc_json'] = json.dumps(dict(zip(result['class_names'], result['class_acc'])))
            seeds.append(seed_row)
    batch_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (('summary.csv', rows), ('seed_metrics.csv', seeds)):
        fields = list(dict.fromkeys(key for row in records for key in row))
        with (batch_dir / name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(records)
    lines = ['# M2Heat 消融结果', '', 'OA/AA/Kappa 单位均为百分数；标准差 ddof=0；只汇总完整五个 seeds。', '',
             '| 变体 | 数据集 | OA 均值±标准差 | AA 均值±标准差 | Kappa 均值±标准差 |',
             '| --- | --- | --- | --- | --- |']
    for row in rows:
        values = [f"{row[key + '_mean']:.2f} ± {row[key + '_std']:.2f}" for key in ('oa', 'aa', 'kappa')]
        lines.append(f"| {row['variant']} | {row['dataset']} | " + ' | '.join(values) + ' |')
    if missing:
        lines += ['', '未完成／无效项：', '', *['- ' + item for item in missing]]
    (batch_dir / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'complete settings={len(rows)}/{len(tasks)}; output={batch_dir / "summary.md"}')
    return rows


def compare_private(batch_dir: Path, reference_dir: Path) -> Path:
    """Compare the difference-fusion trial against the saved P runs on matching splits."""
    import numpy as np

    from baselines.io import load_yaml, save_json
    from baselines.m2heat.ablation_experiment import completed_metrics
    from baselines.m2heat.metrics import aggregate_metrics
    from scripts.run_m2heat_ablations import make_tasks

    rows = {}
    for task in make_tasks('private_difference'):
        dataset = task['dataset']
        reference = reference_dir / dataset
        candidate = batch_dir / task['variant'] / dataset
        ref_config = load_yaml(reference / 'config.yaml')
        new_config = load_yaml(candidate / 'config.yaml')
        expected = dict(ref_config, ablation=task['variant'], output_root=new_config['output_root'])
        if ref_config['ablation'] != 'private' or new_config != expected:
            raise ValueError(f'{dataset}: expected matching P and difference-fusion configurations')
        if load_yaml(reference / 'dataset_config.yaml') != load_yaml(candidate / 'dataset_config.yaml'):
            raise ValueError(f'{dataset}: dataset configuration mismatch')
        private_runs = completed_metrics(reference, ref_config)
        candidate_runs = completed_metrics(candidate, new_config)
        class_names = private_runs[0]['class_names']
        deltas = []
        for old, new in zip(private_runs, candidate_runs):
            seed = old['seed']
            if old['class_names'] != class_names or new['class_names'] != class_names:
                raise ValueError(f'{dataset} seed {seed}: class ordering mismatch')
            with np.load(reference / f'seed_{seed}' / 'split.npz') as ref_split, np.load(
                candidate / f'seed_{seed}' / 'split.npz'
            ) as new_split:
                for key in ('train_gt', 'test_gt'):
                    np.testing.assert_array_equal(ref_split[key], new_split[key], err_msg=f'{dataset} {seed} {key}')
            deltas.append(dict(seed=seed, **{key: new[key] - old[key] for key in ('oa', 'aa', 'kappa')}))

        row = dict(class_names=class_names, paired_delta_pp=aggregate_metrics(deltas), seed_deltas_pp=deltas)
        for label, runs in (('private', private_runs), (task['variant'], candidate_runs)):
            counts = np.asarray([r['confusion_matrix'] for r in runs], dtype=float)
            totals = counts.sum(axis=2, keepdims=True)
            percentages = np.divide(100 * counts, totals, out=np.zeros_like(counts), where=totals != 0)
            row[label] = dict(aggregate=aggregate_metrics(runs), parameters=runs[0]['parameters'],
                              class_acc_mean=np.mean([r['class_acc'] for r in runs], axis=0).tolist(),
                              confusion_percent_mean=percentages.mean(axis=0).tolist())
        rows[dataset] = row
    output = batch_dir / 'paired_private.json'
    save_json(rows, output)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-dir', required=True, type=Path)
    parser.add_argument('--private-reference', type=Path, help='Write paired results against this saved P directory')
    args = parser.parse_args()
    if args.private_reference is None:
        summarize(args.batch_dir)
    else:
        print(compare_private(args.batch_dir, args.private_reference))
