"""Evaluate saved models at image level using patches or resized whole images."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

from .dataset import extract_inputs
from data.labels import load_workbook
from .losses import grade_probabilities, ordering_diagnostics
from .metrics import calculate_combined_metrics, calculate_validation_metrics, validate_threshold
from .utils import load_checkpoint, write_json


def prediction_summary(records, grader_columns):
    """Return a compact image-level prediction table for export.

    Keep selected grader ratings and the probabilities needed for threshold
    analysis. Detailed metric calculations still use the complete records;
    raw per-patch ordinal outputs are exported only outside compact mode.
    """
    columns = ['image_id', 'patient_id', *grader_columns,
               'consensus_reference_grade', 'reference_tied', 'predicted_grade',
               *[f'probability_grade_{k}' for k in range(1, 6)],
               'binary_reference', 'binary_reference_tied',
               'binary_grade_argmax_prediction', 'p_unacceptable',
               'binary_summed_probability_prediction']
    columns += [name for name in ('binary_head_p_unacceptable', 'binary_head_prediction')
                if name in records]
    return records.loc[:, columns].copy()


def confusion_figure(matrix, path):
    """Save a five-grade confusion image with reference grades on the rows."""
    from PIL import Image, ImageDraw
    n = len(matrix)
    image = Image.new('RGB', (100+n*70, 100+n*70), 'white')
    draw = ImageDraw.Draw(image)
    values = np.asarray(matrix)
    maximum = max(1, int(values.max()))
    for r in range(n):
        draw.text((20, 75+r*70), str(r+1), fill='black')
        draw.text((75+r*70, 30), str(r+1), fill='black')
        for c in range(n):
            shade = 255-int(170*values[r, c]/maximum)
            draw.rectangle((60+c*70, 60+r*70, 129+c*70, 129+r*70), fill=(shade, shade, 255), outline='white')
            draw.text((85+c*70, 85+r*70), str(values[r, c]), fill='black')
    draw.text((20, 10), 'Rows: reference; columns: predicted', fill='black')
    image.save(path)


def evaluate(model, frame, config, output_dir, split='validation', device='cpu', compact=False, binary_threshold=0.5):
    """Score eligible images in one split and save their predictions and metrics.

    The caller supplies a loaded model, validated frame, config and existing
    output directory. Average crop probabilities per image before scoring;
    whole-image mode uses one input. binary_threshold is fixed by the caller,
    never selected here. Return metrics and full image records. Refuse to
    replace an existing prediction CSV; compact mode omits diagnostic exports.
    Test access is controlled by the caller and frame eligibility flags.
    """
    binary_threshold = validate_threshold(binary_threshold)
    output_dir = Path(output_dir)
    filename = output_dir / f'{split}_predictions.csv'
    if filename.exists():
        raise FileExistsError(filename)
    records = frame.loc[frame.split.eq(split) & frame.eligible & frame.evaluation_eligible].copy().reset_index(drop=True)
    if records.empty:
        raise ValueError(f'No eligible {split} images')
    head, batch_size = config['model']['head'], config['training']['batch_size']
    input_mode = config.get('preprocessing', {}).get('input_mode', 'patches')
    model.eval()
    images, patches, binary_values, raw_values = [], [], [], []
    with torch.inference_mode():
        for row in records.itertuples():
            crops = extract_inputs(row.image_path, input_mode)
            probabilities, thresholds, binary = [], [], []
            for start in range(0, len(crops), batch_size):
                outputs = model(crops[start:start+batch_size].to(device))
                logits, binary_logits = outputs if isinstance(outputs, tuple) else (outputs, None)
                probabilities.append(grade_probabilities(logits, head).cpu())
                if head != 'five_logits':
                    thresholds.append(logits.sigmoid().cpu())
                if binary_logits is not None:
                    binary.append(binary_logits.sigmoid().cpu())
            p = torch.cat(probabilities)
            images.append(p.mean(0).numpy())
            if binary:
                binary_values.append(float(torch.cat(binary).mean()))
            raw = torch.cat(thresholds) if thresholds else None
            if raw is not None:
                raw_values.append(raw)
            for patch_index in range(len(crops)):
                detail = {'image_id': row.image_id, 'patch_index': patch_index, 'split': split}
                detail.update({f'probability_grade_{k}': float(p[patch_index, k-1]) for k in range(1, 6)})
                if raw is not None:
                    detail.update({f'raw_above_grade_{k}': float(raw[patch_index, k-1]) for k in range(1, 5)})
                if binary:
                    detail['binary_head_p_unacceptable'] = float(torch.cat(binary)[patch_index])
                patches.append(detail)
    p = np.stack(images)
    metrics, details = calculate_combined_metrics(records, p, config['dataset']['graders'], binary_threshold,
                                                 np.asarray(binary_values) if binary_values else None)
    for name in details:
        records[name] = details[name].to_numpy()
    records[[f'probability_grade_{k}' for k in range(1, 6)]] = p
    if binary_values:
        records['binary_head_p_unacceptable'] = binary_values
    metrics.update({'split': split, 'evaluation_unit': 'whole_image', 'input_mode': input_mode,
                    'inputs_per_image': 1 if input_mode == 'whole_image' else 9,
                    'patch_aggregation': ('none; one resized whole image' if input_mode == 'whole_image'
                                          else 'mean of reconstructed patch grade probabilities'),
                    'primary_multiclass_metric': 'consensus_reference_quadratic_weighted_kappa',
                    'primary_binary_rule': 'dedicated_binary_head' if binary_values else 'summed_probability',
                    'monitoring_population_size': len(config['cohort']['monitor_image_ids'])})
    consensus, per_grade, cm = calculate_validation_metrics(records.consensus_reference_grade.to_numpy(), records.predicted_grade.to_numpy())
    metrics['consensus'] = consensus
    metrics['per_grader'] = {}
    for grader in config['dataset']['graders']:
        available = records[grader].notna()
        if available.any():
            metrics['per_grader'][grader] = calculate_validation_metrics(records.loc[available, grader].to_numpy(), records.loc[available, 'predicted_grade'].to_numpy())[0]
    if raw_values:
        raw = torch.cat(raw_values)
        metrics['ordinal_ordering'] = ordering_diagnostics(raw)
        records['paper_threshold_count_grade'] = [1+int((r.mean(0) > .5).sum()) for r in raw_values]
        metrics['paper_threshold_count'] = {'rule': 'reference only: 1+count(mean raw patch sigmoid > .5); image averaging is our adaptation',
            'metrics': calculate_validation_metrics(records.consensus_reference_grade.to_numpy(), records.paper_threshold_count_grade.to_numpy())[0]}
        changed_images = sum(bool((r[:, 1:] > r[:, :-1]).any()) for r in raw_values)
        metrics['ordinal_ordering'].update({'projection_changed_image_count': changed_images, 'projection_changed_image_fraction': changed_images/len(records)})
    metrics['secondary_subsets'] = {}
    for label, ids in config['evaluation']['subsets'].items():
        selected = records.image_id.isin(ids)
        if selected.any():
            metrics['secondary_subsets'][label] = calculate_combined_metrics(records.loc[selected], p[selected], config['dataset']['graders'], binary_threshold,
                np.asarray(binary_values)[selected] if binary_values else None)[0]
    clear = ~records.binary_reference_tied.to_numpy()
    metrics['clear_majority'] = calculate_combined_metrics(records.loc[clear], p[clear], config['dataset']['graders'], binary_threshold,
                np.asarray(binary_values)[clear] if binary_values else None)[0] if clear.any() else {'image_count': 0}
    prediction_summary(records, config['dataset']['graders']).to_csv(filename, index=False)
    if not compact:
        pd.DataFrame(patches).to_csv(output_dir / f'{split}_patch_predictions.csv', index=False)
        per_grade.to_csv(output_dir / f'{split}_per_grade_metrics.csv', index=False)
        cm.to_csv(output_dir / f'{split}_confusion_matrix.csv', index_label='reference_grade')
        confusion_figure(cm, output_dir / f'{split}_confusion_matrix.png')
    for method in (() if compact else ('binary', 'binary_grade_argmax', 'binary_dedicated_head')):
        if method in metrics:
            m = metrics[method]
            pd.DataFrame([[m['TN'], m['FP']], [m['FN'], m['TP']]], index=['acceptable', 'unacceptable'],
                columns=['predicted_acceptable', 'predicted_unacceptable']).to_csv(output_dir / f'{split}_{method}_confusion_matrix.csv')
    write_json(output_dir / f'{split}_metrics.json', metrics)
    return metrics, records


def main():
    """Evaluate a saved run through the CLI without fitting or tuning it.

    Require a new output directory and explicit --enable-test for test data.
    Read the run's saved dataset, check patient separation, record the request
    and apply the caller's fixed threshold. --local-root relocates image files
    while preserving the saved labels and patient assignments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--local-root', type=Path,
                        help='Current data folder; relocate saved image paths to its images/ directory')
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--enable-test', action='store_true')
    parser.add_argument('--binary-threshold', type=float, default=0.5,
                        help='Fixed probability threshold for predicting unacceptable (default: 0.5)')
    parser.add_argument('--compact', action='store_true', help='Save only image predictions, summary metrics and the evaluation request')
    args = parser.parse_args()
    validate_threshold(args.binary_threshold)
    if args.split == 'test' and not args.enable_test:
        parser.error('Test evaluation requires explicit --enable-test')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    model, config, checkpoint = load_checkpoint(args.run_dir)
    if 'dataset_snapshot' in checkpoint:
        with tempfile.TemporaryDirectory(prefix='autoqc-eval-') as directory:
            snapshot = Path(directory) / 'dataset.xlsx'
            snapshot.write_bytes(checkpoint['dataset_snapshot'])
            frame, _ = load_workbook(snapshot, check_files=True, local_root=args.local_root)
    else:
        frame, _ = load_workbook(args.run_dir / 'dataset.xlsx', check_files=True, local_root=args.local_root)
    if args.split == 'test':
        test_patients = set(frame.loc[frame.split.eq('test'), 'patient_id'])
        development_patients = set(frame.loc[frame.split.isin(['train', 'validation']), 'patient_id'])
        if test_patients & development_patients:
            raise ValueError('Test patients overlap training or validation patients')
        frame.loc[frame.split.eq('test'), 'evaluation_eligible'] = frame.loc[frame.split.eq('test'), 'eligible']
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / 'evaluation_request.json', {'source_run': str(args.run_dir), 'split': args.split,
                                                           'explicit_test_permission': args.enable_test,
                                                           'binary_threshold': args.binary_threshold,
                                                           'local_root_override': str(args.local_root.resolve()) if args.local_root else None})
    evaluate(model, frame, config, args.output_dir, args.split,
             compact=args.compact, binary_threshold=args.binary_threshold)


if __name__ == '__main__':
    main()
