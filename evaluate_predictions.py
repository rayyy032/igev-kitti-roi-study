"""Optional sanity metrics using upstream KITTI mask and absolute Bad-3 only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/script_metrics.json'))
    args = parser.parse_args()
    samples = json.loads((args.samples / 'manifest.json').read_text(encoding='utf-8'))
    predictions = json.loads((args.predictions / 'manifest.json').read_text(encoding='utf-8'))
    if predictions['status'] != 'complete' or predictions['sample_count'] != samples['count']:
        raise ValueError('Completed predictions and sample manifest must match')
    prediction_by_id = {r['id']: r for r in predictions['outputs']}
    rows = []
    for sample in samples['samples']:
        gt_file = args.samples / sample['ground_truth']
        if hashlib.sha256(gt_file.read_bytes()).hexdigest() != sample['sha256']['disp_occ_0.png']:
            raise ValueError('GT checksum mismatch')
        pred_file = args.predictions / f'{sample["id"]}.npy'
        if hashlib.sha256(pred_file.read_bytes()).hexdigest() != prediction_by_id[sample['id']]['npy_sha256']:
            raise ValueError('Prediction checksum mismatch')
        gt = np.asarray(Image.open(gt_file)).astype(np.float32) / 256
        pred = np.load(pred_file, allow_pickle=False)
        if pred.shape != gt.shape or not np.isfinite(pred).all():
            raise ValueError('Invalid prediction')
        mask = (gt > 0) & (gt < 192)
        error = np.abs(pred[mask]-gt[mask])
        if not error.size:
            raise ValueError('No evaluable GT pixels')
        rows.append({'frame': sample['id'], 'valid_gt_pixels': int(mask.sum()),
                     'epe_px': float(error.mean()), 'bad3_count': int((error > 3).sum()),
                     'bad3_percent': float((error > 3).mean()*100)})
    result = {'label': '脚本口径 Bad-3', 'absolute_threshold_px': 3, 'relative_threshold': None,
              'mask': '0 < ground-truth disparity < 192; do not remove predicted nonpositive values',
              'epe_image_mean_px': float(np.mean([r['epe_px'] for r in rows])),
              'bad3_pooled_pixels_percent': 100*sum(r['bad3_count'] for r in rows)/sum(r['valid_gt_pixels'] for r in rows),
              'frames': len(rows), 'per_frame': rows,
              'note': 'Subset sanity check only. Not official D1-all, not a paper-number comparison or object-depth error.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'per_frame'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
