"""Train or evaluate one independently configured M2Heat redesign."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from baselines.m2heat.redesign_specs import VARIANT_GROUP

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--batch-dir', required=True, type=Path)
    parser.add_argument('--variant', required=True, choices=VARIANT_GROUP)
    parser.add_argument('--private-reference', required=True, type=Path)
    parser.add_argument('--seed', choices=range(202201, 202206), type=int)
    args = parser.parse_args()
    from baselines.m2heat.redesign_experiment import train_redesign

    print(train_redesign(args.config, args.batch_dir.resolve(), args.variant,
                         args.private_reference.resolve(), args.seed), flush=True)


if __name__ == '__main__':
    main()
