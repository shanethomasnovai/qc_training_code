"""Save baseline/non-baseline training selections using '.0' in the full image ID.

Labels remain in datasets/; these CSVs select all training images in each
category. Existing patient assignments and validation/test sets are unchanged.
"""
import argparse
import json
from pathlib import Path
from data.labels import load_workbook
from auto_qc.CNN.utils import ROOT, read_config
from data.tools import local_paths


def select_training(records):
    """Return baseline and non-baseline image-ID selections from training rows.

    Use the literal '.0' marker in the full image ID. Keep every training image
    in its category and require both categories to be nonempty; do not sample
    patients or alter validation/test assignments.
    """
    training = records.loc[records.split.eq('train'), ['image_id', 'patient_id']].copy()
    training = training.sort_values('image_id')
    training['baseline'] = training.image_id.str.contains('.0', regex=False)
    baseline = training.loc[training.baseline, ['image_id', 'patient_id']].reset_index(drop=True)
    non_baseline = training.loc[~training.baseline, ['image_id', 'patient_id']].reset_index(drop=True)
    if baseline.empty or non_baseline.empty:
        raise ValueError('Both training categories must contain images')
    return baseline, non_baseline


def main():
    """Write optional baseline training selections into a new output directory.

    Read the configured labels and saved split. Export both image lists and a
    selection summary; do not change labels, split membership or training config.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'data/samples/config.yaml')
    parser.add_argument('--labels', type=Path, help='Optional override of the configured label workbook')
    parser.add_argument('--output-dir', type=Path, help='New directory; existing outputs are never overwritten')
    args = parser.parse_args()
    settings = read_config(args.config)
    root, paths = local_paths(settings['local_root'], args.config)
    labels = args.labels.resolve() if args.labels else Path(paths['datasets']) / settings['data']['dataset']
    records, metadata = load_workbook(labels, check_files=True, local_root=root)
    baseline, non_baseline = select_training(records)
    output = args.output_dir or labels.parent / 'baseline_split'
    output.mkdir(parents=True, exist_ok=False)
    baseline.to_csv(output / 'baseline_manifest.csv', index=False)
    non_baseline.to_csv(output / 'non_baseline_manifest.csv', index=False)
    summary = {
        'baseline_rule': "Literal '.0' occurs anywhere in image_id; image paths are not searched",
        'projects': 'All projects in the saved training split; no project-specific overrides',
        'selection': 'All training images in each category; no sampling',
        'baseline_images': len(baseline), 'non_baseline_images': len(non_baseline),
        'baseline_patients': int(baseline.patient_id.nunique()),
        'non_baseline_patients': int(non_baseline.patient_id.nunique()),
        'validation_image_ids': records.loc[records.split.eq('validation'), 'image_id'].tolist(),
        'test_policy': 'Never sampled or evaluated',
        'labels': {'path': str(labels)},
        'patient_split': metadata['sources']['split'],
    }
    (output / 'selection.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Baseline: {len(baseline)} images, {baseline.patient_id.nunique()} patients')
    print(f'Non-baseline: {len(non_baseline)} images, {non_baseline.patient_id.nunique()} patients')
    print(f'Validation unchanged: {len(summary["validation_image_ids"])} images')
    print(f'Saved: {output.resolve()}')


if __name__ == '__main__':
    main()
