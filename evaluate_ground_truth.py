"""Pixel-ground-truth diagnosis of the frozen predictions; not object depth evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from aggregate_regions import aggregate


def decode_gt(path):
    with Image.open(path) as image:
        raw = np.asarray(image)
        if image.format != 'PNG' or raw.ndim != 2 or raw.dtype.itemsize < 2:
            raise ValueError('Require single-channel 16-bit KITTI disparity PNG, not a visualization')
        if not np.issubdtype(raw.dtype, np.integer) or raw.min() < 0 or raw.max() > 65535:
            raise ValueError('Invalid KITTI encoded disparity range/type')
        return raw.astype(np.float64) / 256.0


def metrics(prediction, gt, support):
    if prediction.shape != gt.shape or support.shape != gt.shape:
        raise ValueError('Prediction, GT, and mask dimensions must match')
    valid = support & np.isfinite(gt) & (gt > 0)
    total = int(valid.sum())
    if not total:
        return {'valid_gt_pixels': 0, 'invalid_predictions': 0, 'abs_error_sum_finite': 0.0,
                'epe_px': None, 'bad3_count': 0, 'd1_count': 0, 'bad3_percent': None, 'd1_percent': None}
    p, g = prediction[valid], gt[valid]
    usable = np.isfinite(p) & (p > 0)
    error = np.abs(p - g)
    # Invalid/nonpositive predictions count as failures, never removed from denominator.
    bad3 = (~usable) | (error > 3)
    d1 = (~usable) | ((error > 3) & (error / g > 0.05))
    error_sum = float(error[usable].sum())
    return {'valid_gt_pixels': total, 'invalid_predictions': int((~usable).sum()),
            'abs_error_sum_finite': error_sum,
            'epe_px': error_sum / total if usable.all() else None,
            'bad3_count': int(bad3.sum()), 'd1_count': int(d1.sum()),
            'bad3_percent': float(bad3.mean() * 100), 'd1_percent': float(d1.mean() * 100)}


def pooled(rows):
    total = sum(r['valid_gt_pixels'] for r in rows)
    invalid = sum(r['invalid_predictions'] for r in rows)
    return {'valid_gt_pixels': total, 'invalid_predictions': invalid,
            'epe_pooled_px': sum(r['abs_error_sum_finite'] for r in rows) / total if total and not invalid else None,
            'bad3_pooled_percent': 100 * sum(r['bad3_count'] for r in rows) / total if total else None,
            'd1_pooled_percent': 100 * sum(r['d1_count'] for r in rows) / total if total else None}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--rois', type=Path, default=Path('rois.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be empty; preserve frozen results')
    sample_file = args.samples / 'manifest.json'
    prediction_file = args.predictions / 'manifest.json'
    samples = json.loads(sample_file.read_text(encoding='utf-8'))
    manifest = json.loads(prediction_file.read_text(encoding='utf-8'))
    if manifest['status'] != 'complete' or manifest['valid_iters'] != 32:
        raise ValueError('Require complete frozen 32-iteration predictions')
    ids = [r['id'] for r in samples['samples']]
    predictions = {r['id']: r for r in manifest['outputs']}
    if len(ids) != len(set(ids)) or set(ids) != set(predictions) or len(ids) != manifest['sample_count']:
        raise ValueError('Sample and prediction IDs/counts must match exactly')
    annotations = json.loads(args.rois.read_text(encoding='utf-8'))['regions']
    if not {r['frame'] for r in annotations} <= set(ids):
        raise ValueError('ROI frame absent from manifest')
    if len({r['id'] for r in annotations}) != len(annotations):
        raise ValueError('Duplicate ROI IDs')
    all_rows, region_rows, provenance = [], [], []
    for sample in samples['samples']:
        frame = sample['id']
        gt_path = args.samples / sample['ground_truth']
        pred_path = args.predictions / f'{frame}.npy'
        if sha(gt_path) != sample['sha256']['disp_occ_0.png']:
            raise ValueError(f'{frame}: GT checksum mismatch')
        if sha(pred_path) != predictions[frame]['npy_sha256']:
            raise ValueError(f'{frame}: prediction checksum mismatch')
        gt, pred = decode_gt(gt_path), np.load(pred_path, allow_pickle=False)
        if gt.shape != (sample['height'], sample['width']) or pred.shape != gt.shape:
            raise ValueError(f'{frame}: original dimensions mismatch')
        full = np.ones(gt.shape, dtype=bool)
        for name, support in [('all_valid_gt', full), ('legacy_gt_lt192', gt < 192)]:
            all_rows.append({'frame': frame, 'support': name, **metrics(pred, gt, support)})
        for roi in [r for r in annotations if r['frame'] == frame]:
            _, masks, crop = aggregate(pred, roi['xywh'])
            x, y, w, h = roi['xywh']
            reference = gt[y:y+h, x:x+w]
            original_valid = int((reference > 0).sum())
            supports = {'original_full_box': np.ones(crop.shape, dtype=bool),
                        **masks, 'common_ABC': masks['A'] & masks['B'] & masks['C'],
                        'C_rejected_from_B': masks['B'] & ~masks['C']}
            for name, support in supports.items():
                row = metrics(crop, reference, support)
                region_rows.append({'frame': frame, 'region_id': roi['id'], 'support': name,
                                    'selected_pixels': int(support.sum()),
                                    'gt_coverage_of_original_box_percent': 100 * row['valid_gt_pixels'] / original_valid if original_valid else None,
                                    **row})
        provenance.append({'frame': frame, 'gt_sha256': sha(gt_path), 'prediction_sha256': sha(pred_path)})
    summary = {'status': 'complete', 'new_model_inference': False, 'frames': len(ids),
               'rois': len(annotations), 'gt_decode': 'uint16 / 256; zero GT invalid',
               'bad3': 'absolute disparity error > 3 px',
               'd1': 'absolute error > 3 px AND relative error > 0.05; local dense-prediction diagnostic',
               'invalid_prediction_policy': 'count nonfinite/nonpositive predictions as Bad-3/D1 failures; EPE null if any; no silent deletion',
               'full_image': {s: pooled([r for r in all_rows if r['support'] == s]) for s in ['all_valid_gt', 'legacy_gt_lt192']},
               'sample_manifest_sha256': sha(sample_file), 'prediction_manifest_sha256': sha(prediction_file),
               'roi_sha256': sha(args.rois), 'evaluator_sha256': sha(Path(__file__)),
               'limitations': ['Local training-subset evaluation, not leaderboard reproduction.',
                               'No object foreground mask, calibration, or target depth error.',
                               'Different retained supports require coverage reporting; shared pixel errors are identical by construction.'],
               'inputs': provenance}
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'per_frame.csv', all_rows)
    write_csv(args.output / 'per_region.csv', region_rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'inputs'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
