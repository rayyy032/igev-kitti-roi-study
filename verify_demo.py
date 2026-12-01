"""Recompute the committed demo evidence, without weights, raw data, or GPU."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from PIL import Image

from aggregate_regions import aggregate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    stages = []
    for name, count in [('stage_a', 5), ('stage_b_predictions', 20)]:
        folder = root / 'artifacts' / name
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        samples = json.loads((folder / 'sample_manifest.json').read_text(encoding='utf-8'))
        assert manifest['status'] == 'complete', f'{name}: inference incomplete'
        assert manifest['sample_count'] == len(manifest['outputs']) == samples['count'] == count
        expected = {s['id']: s for s in samples['samples']}
        assert len(expected) == count
        assert {o['id'] for o in manifest['outputs']} == set(expected)
        assert {p.stem for p in folder.glob('*.npy')} == set(expected)
        assert {p.stem for p in folder.glob('*.png')} == set(expected)
        for row in manifest['outputs']:
            sample = expected[row['id']]
            for ext in ['npy', 'png']:
                path = folder / f"{row['id']}.{ext}"
                assert digest(path) == row[f'{ext}_sha256'], f'{path}: checksum mismatch'
            array = np.load(folder / f"{row['id']}.npy", allow_pickle=False)
            assert array.shape == (sample['height'], sample['width'])
            assert np.isfinite(array).all()
            with Image.open(folder / f"{row['id']}.png") as image:
                assert image.size == (sample['width'], sample['height'])
        stages.append({'stage': name, 'pairs': count, 'device_recorded': manifest['device'],
                       'manifest_sha256': digest(folder / 'manifest.json'),
                       'output_hashes_shapes_finite': 'passed'})

    annotations = json.loads((root / 'rois.json').read_text(encoding='utf-8'))['regions']
    with (root / 'artifacts/aggregation/regions.csv').open(encoding='utf-8-sig', newline='') as handle:
        expected = {(r['region_id'], r['rule']): r for r in csv.DictReader(handle)}
    assert len(expected) == len(annotations) * 3 == 60
    values = []
    for roi in annotations:
        array = np.load(root / 'artifacts/stage_b_predictions' / f"{roi['frame']}.npy", allow_pickle=False)
        rows, _, _ = aggregate(array, roi['xywh'])
        medians = []
        for row in rows:
            old = expected[(roi['id'], row['rule'])]
            assert row['kept_valid_count'] == int(old['kept_valid_count'])
            for key in ['median_disparity_px', 'p05_px', 'p95_px', 'iqr_px',
                        'retention_original_area_percent', 'retention_original_valid_percent']:
                assert np.isclose(row[key], float(old[key]), rtol=1e-7, atol=1e-6), (roi['id'], key)
            medians.append(row['median_disparity_px'])
        values.append(max(medians) - min(medians))
    summary = json.loads((root / 'artifacts/aggregation/summary.json').read_text(encoding='utf-8'))
    assert np.isclose(np.median(values), summary['median_of_ABC_range_px'])
    assert np.isclose(max(values), summary['max_ABC_range_px'])
    return {'status': 'passed', 'operation': 'revalidate stored predictions and recompute ROI statistics',
            'python': platform.python_version(), 'numpy': np.__version__, 'stages': stages,
            'regions': len(annotations), 'recomputed_rule_rows': len(expected),
            'ABC_range_median_px': float(np.median(values)), 'ABC_range_max_px': float(max(values)),
            'new_model_inference': False, 'new_ground_truth_evaluation': False,
            'metric_labels': 'ABC distribution differences are not target distance accuracy',
            'verifier_sha256': digest(Path(__file__)),
            'local_raw_samples_available': (root / 'data/samples20/manifest.json').exists(),
            'next_data_dependent_step': 'evaluate_ground_truth.py on the experiment computer'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, default=Path('artifacts/demo_recheck/summary.json'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; use a new path to preserve previous receipts')
    result = verify(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
