"""Compare three fixed disparity aggregation rules. No depth conversion."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def center_box(box):
    x, y, w, h = box
    cw, ch = max(1, int(np.floor(.8*w))), max(1, int(np.floor(.8*h)))
    return x + (w-cw)//2, y + (h-ch)//2, cw, ch


def aggregate(disparity, box):
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > disparity.shape[1] or y+h > disparity.shape[0]:
        raise ValueError(f'ROI outside original image: {box}, {disparity.shape}')
    crop = disparity[y:y+h, x:x+w]
    positive = np.isfinite(crop) & (crop > 0)
    cx, cy, cw, ch = center_box(box)
    center = np.zeros(crop.shape, dtype=bool)
    center[cy-y:cy-y+ch, cx-x:cx-x+cw] = True
    a, b = positive, positive & center
    b_values = crop[b]
    mad = float(np.median(np.abs(b_values-np.median(b_values)))) if b_values.size else None
    c = b.copy()
    fallback = 'empty_B' if not b_values.size else 'MAD_zero_return_B' if mad == 0 else ''
    if b_values.size and mad != 0:
        c = b & (np.abs(crop - np.median(b_values)) <= 2.5*mad)
    masks = {'A': a, 'B': b, 'C': c}
    rows = []
    for rule, mask in masks.items():
        values = crop[mask]
        quantiles = np.percentile(values, [5, 25, 50, 75, 95]) if values.size else [None]*5
        rows.append({'rule': rule, 'original_area_px': w*h, 'original_valid_count': int(a.sum()),
                     'center_area_px': cw*ch, 'center_valid_count': int(b.sum()),
                     'kept_valid_count': int(mask.sum()), 'retention_original_area_percent': float(mask.mean()*100),
                     'retention_original_valid_percent': float(mask.sum()/a.sum()*100) if a.any() else None,
                     'median_disparity_px': float(quantiles[2]) if values.size else None,
                     'p05_px': float(quantiles[0]) if values.size else None,
                     'p95_px': float(quantiles[4]) if values.size else None,
                     'iqr_px': float(quantiles[3]-quantiles[1]) if values.size else None,
                     'empty_region': not bool(values.size), 'B_raw_MAD_px': mad,
                     'C_removed_from_B_count': int(b.sum()-c.sum()) if rule == 'C' else 0,
                     'fallback': fallback if rule == 'C' else ''})
    return rows, masks, crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--rois', type=Path, default=Path('rois.json'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/aggregation'))
    args = parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', str(args.output.resolve() / '.mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    inference = json.loads((args.predictions / 'manifest.json').read_text(encoding='utf-8'))
    if inference['status'] != 'complete' or inference['valid_iters'] != 32:
        raise ValueError('Require completed, validated 32-iteration IGEV predictions')
    annotations = json.loads(args.rois.read_text(encoding='utf-8'))
    output_ids = {o['id'] for o in inference['outputs']}
    outputs_by_id = {o['id']: o for o in inference['outputs']}
    if not {roi['frame'] for roi in annotations['regions']} <= output_ids:
        raise ValueError('ROIs refer to samples not present in prediction manifest')
    args.output.mkdir(parents=True, exist_ok=True)
    rows, regions, cache = [], [], {}
    for roi in annotations['regions']:
        path = args.predictions / f'{roi["frame"]}.npy'
        if hashlib.sha256(path.read_bytes()).hexdigest() != outputs_by_id[roi['frame']]['npy_sha256']:
            raise ValueError('Prediction checksum changed since inference validation')
        disparity = np.load(path, allow_pickle=False)
        if not np.isfinite(disparity).all():
            raise ValueError('Nonfinite prediction')
        results, masks, crop = aggregate(disparity, roi['xywh'])
        for row in results:
            rows.append({'region_id': roi['id'], 'frame': roi['frame'], **row})
        medians = [r['median_disparity_px'] for r in results]
        finite_medians = [m for m in medians if m is not None]
        regions.append({'region_id': roi['id'], 'frame': roi['frame'],
                        'A_median_px': medians[0], 'B_median_px': medians[1], 'C_median_px': medians[2],
                        'median_range_px': max(finite_medians)-min(finite_medians) if finite_medians else None,
                        'C_minus_B_px': medians[2]-medians[1] if None not in medians[1:] else None,
                        'C_removed_from_B_count': results[2]['C_removed_from_B_count'],
                        'C_retained_B_percent': 100*results[2]['kept_valid_count']/results[1]['kept_valid_count'] if results[1]['kept_valid_count'] else None,
                        'note': roi['note']})
        cache[roi['id']] = (roi, results, masks, crop)
    for name, data in [('regions.csv', rows), ('comparison.csv', regions)]:
        with (args.output / name).open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    # All regions remain in the tables. Cases are selected by transparent disagreement/removal heuristics.
    candidates = sorted(regions, key=lambda r: r['median_range_px'] if r['median_range_px'] is not None else -1, reverse=True)[:3]
    candidates += sorted(regions, key=lambda r: r['C_retained_B_percent'] if r['C_retained_B_percent'] is not None else 101)[:2]
    selected = []
    for item in candidates + regions:
        if item['region_id'] not in [r['region_id'] for r in selected]:
            selected.append(item)
        if len(selected) == 5:
            break
    for item in selected:
        roi, results, masks, crop = cache[item['region_id']]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)
        positive = crop[masks['A']]
        vmin, vmax = np.percentile(positive, [1, 99]) if positive.size else (0, 1)
        plotted = axes[0].imshow(crop, cmap='turbo', vmin=vmin, vmax=max(vmax, vmin+1e-6))
        x, y, w, h = roi['xywh']
        cx, cy, cw, ch = center_box(roi['xywh'])
        from matplotlib.patches import Rectangle
        axes[0].add_patch(Rectangle((cx-x-.5, cy-y-.5), cw, ch, fill=False, edgecolor='white', linewidth=2))
        axes[0].set_title(f'Manual ROI {roi["id"]}; white = center 80%')
        axes[0].set_xlabel(f'Original box: {roi["xywh"]}')
        fig.colorbar(plotted, ax=axes[0], label='Disparity (px)', shrink=.75)
        classification = np.zeros(crop.shape, dtype=np.uint8)
        classification[masks['A']] = 1
        classification[masks['B']] = 2
        classification[masks['C']] = 3
        from matplotlib.colors import ListedColormap
        axes[1].imshow(classification, cmap=ListedColormap(['#111111','#aeb8c4','#ee7c31','#138c80']), vmin=0, vmax=3)
        axes[1].set_title('Gray: A-only | Orange: C rejected\nGreen: C retained')
        axes[1].set_xlabel('Black: nonfinite or nonpositive disparity')
        bins = np.histogram_bin_edges(positive, bins=45) if positive.size else np.linspace(0, 1, 46)
        for rule, color in [('A','#506680'), ('B','#d18422'), ('C','#138c80')]:
            values = crop[masks[rule]]
            if values.size:
                axes[2].hist(values, bins=bins, histtype='step', density=True, label=rule, color=color)
                median = np.median(values)
                axes[2].axvline(median, color=color, linestyle='--', linewidth=1)
        axes[2].set_xlabel('Disparity (px)')
        axes[2].set_ylabel('Density (separately normalized)')
        axes[2].legend()
        axes[2].set_title('A / B / C distributions and medians')
        for ax in axes:
            ax.title.set_fontsize(10)
            ax.xaxis.label.set_fontsize(9)
            ax.yaxis.label.set_fontsize(9)
        fig.savefig(args.output / f'case_{roi["id"]}.png', dpi=170)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), constrained_layout=True)
    for rule, color in [('A','#506680'), ('B','#d18422'), ('C','#138c80')]:
        axes[0].plot(range(len(regions)), [r[f'{rule}_median_px'] for r in regions], marker='o', markersize=3, label=rule, color=color)
    axes[0].set_ylabel('Median disparity (px)')
    axes[0].legend(ncol=3)
    axes[0].set_title('Same fixed IGEV outputs; manual ROI aggregation only')
    axes[0].set_xticks(range(len(regions)), [])
    axes[1].bar(range(len(regions)), [r['C_retained_B_percent'] or 0 for r in regions], color='#138c80')
    axes[1].set_ylabel('C retention relative to B (%)')
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(range(len(regions)), [r['frame'][:6] for r in regions], rotation=45)
    axes[1].set_xlabel('Training sample (one manual vehicle region per image)')
    fig.savefig(args.output / 'overview.png', dpi=170)
    plt.close(fig)
    valid_ranges = [r['median_range_px'] for r in regions if r['median_range_px'] is not None]
    summary = {'baseline': inference['baseline'], 'checkpoint_sha256': inference['checkpoint_sha256'],
               'valid_iters': 32, 'manual_regions': len(regions), 'prediction_frames': inference['sample_count'],
               'empty_regions_by_rule': {rule: sum(row['empty_region'] for row in rows if row['rule'] == rule) for rule in 'ABC'},
               'median_of_ABC_range_px': float(np.median(valid_ranges)) if valid_ranges else None,
               'max_ABC_range_px': max(valid_ranges) if valid_ranges else None,
               'regions_C_median_changed_from_B': sum(r['C_minus_B_px'] is not None and abs(r['C_minus_B_px']) > 1e-6 for r in regions),
               'case_selection': 'top 3 median disagreement + top 2 C removal rate; deduplicated then filled in annotation order',
               'case_region_ids': [r['region_id'] for r in selected],
               'rules': {'A': 'median of all finite positive disparities in full manual ROI',
                         'B': 'median in centered floor(0.8W) x floor(0.8H) ROI, min 1 pixel per axis',
                         'C': 'B values within <=2.5 raw MAD from B median, recompute median; MAD=0 returns B'},
               'MAD_scaling': 'raw median absolute deviation; no 1.4826 normal-consistency scaling',
               'retention_denominator': 'original full ROI pixel count, including invalid pixels; valid-only retention also reported',
               'depth_conversion': False, 'object_ground_truth': False,
               'statement': '固定模型与权重，仅在人工目标区域内比较三种聚合规则对异常视差的鲁棒性',
               'limitation': 'Distribution changes and reduced spread do not prove improved depth accuracy or correct target selection.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
