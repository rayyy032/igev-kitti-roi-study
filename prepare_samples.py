"""Prepare exact-size KITTI stereo pairs for the unmodified upstream demo."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='KITTI 2015 training directory')
    parser.add_argument('--output', type=Path, default=Path('data/samples5'))
    parser.add_argument('--limit', type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.limit <= 20:
        parser.error('limit must be in [1,20] for this process-validation study')
    files = sorted((args.source / 'image_2').glob('*_10.png'))[:args.limit]
    if len(files) != args.limit:
        parser.error('Not enough KITTI training pairs')
    expected = {p.stem for p in files}
    if args.output.exists() and any(p.name not in expected for p in args.output.iterdir() if p.is_dir()):
        parser.error('Output contains other samples; choose a separate output directory')
    records = []
    for left in files:
        sources = {'im0.png': left, 'im1.png': args.source / 'image_3' / left.name,
                   'disp_occ_0.png': args.source / 'disp_occ_0' / left.name}
        sizes = [Image.open(sources[k]).size for k in sources]
        if len(set(sizes)) != 1:
            raise ValueError(f'Mismatched dimensions for {left.stem}')
        sample = args.output / left.stem
        sample.mkdir(parents=True, exist_ok=True)
        checksums = {}
        for name, source in sources.items():
            target = sample / name
            shutil.copyfile(source, target)
            checksums[name] = sha256(target)
            if checksums[name] != sha256(source):
                raise ValueError(f'Copy checksum mismatch: {name}')
        records.append({'id': left.stem, 'width': sizes[0][0], 'height': sizes[0][1],
                        'left': f'{left.stem}/im0.png', 'right': f'{left.stem}/im1.png',
                        'ground_truth': f'{left.stem}/disp_occ_0.png', 'sha256': checksums})
    manifest = {'dataset': 'KITTI Stereo 2015', 'split': 'training', 'selection': 'first N sorted *_10.png',
                'count': len(records), 'resized': False, 'samples': records}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Prepared {len(records)} original-size pairs in {args.output}')


if __name__ == '__main__':
    main()
