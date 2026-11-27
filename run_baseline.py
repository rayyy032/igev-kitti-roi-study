"""Run the pinned upstream demo with logged IO/device-only compatibility adapters."""
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import runpy
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import timm
from PIL import Image

PIN = '4a3d937aab788b3ff3ed49b7b5c81340ab46a5eb'
CHECKPOINT_SHA256 = 'ce482e600c5c08f647b2728553bec73e212ed965be43f7ec41ac6cfd2b11916d'


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/stage_a'))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--valid_iters', type=int, choices=[32], default=32)
    parser.add_argument('--save_numpy', action='store_true', required=True)
    args = parser.parse_args()
    repo, samples, checkpoint, output = (p.resolve() for p in [args.repo, args.samples, args.checkpoint, args.output])
    if args.threads < 1:
        parser.error('threads must be positive')
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    untracked = subprocess.check_output(['git', '-C', str(repo), 'ls-files', '--others', '--exclude-standard'], text=True).splitlines()
    if any('__pycache__/' not in name or not name.endswith('.pyc') for name in untracked):
        raise ValueError('Unexpected untracked files in upstream checkout')
    if commit != PIN or dirty:
        raise ValueError('Upstream must be clean and at the pinned commit')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; explicitly choose --device cpu, never silently switch')
    manifest = json.loads((samples / 'manifest.json').read_text(encoding='utf-8'))
    if checksum(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('Checkpoint must be the pinned official SceneFlow weight')
    expected = {s['id'] for s in manifest['samples']}
    actual = {p.parent.name for p in samples.glob('*/im0.png')}
    right_ids = {p.parent.name for p in samples.glob('*/im1.png')}
    if expected != actual or expected != right_ids:
        raise ValueError('Sample manifest and stereo pairs disagree')
    for sample in manifest['samples']:
        for name, digest in sample['sha256'].items():
            if checksum(samples / sample['id'] / name) != digest:
                raise ValueError(f'Changed sample file: {sample["id"]}/{name}')
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob('*.npy')) or any(output.glob('*.png')):
        raise ValueError('Output already contains predictions; use a new directory')
    torch.set_num_threads(args.threads)
    os.environ.setdefault('MPLCONFIGDIR', str(output / '.mplconfig'))
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    record = {'status': 'running', 'baseline': 'IGEV-Stereo CVPR 2023', 'upstream_commit': commit,
              'upstream_clean': True, 'generated_bytecode_files_ignored': len(untracked), 'checkpoint_name': checkpoint.name,
              'checkpoint_sha256': checksum(checkpoint), 'training': False, 'valid_iters': 32,
              'device': args.device, 'python': platform.python_version(), 'torch': torch.__version__,
              'torch_cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
              'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              'cpu_identifier': os.environ.get('PROCESSOR_IDENTIFIER', platform.processor()),
              'threads': args.threads, 'precision': 'float32, mixed_precision=False',
              'started_china': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
              'sample_count': manifest['count'], 'resized': False,
              'adapters': ['DEVICE set explicitly without modifying upstream files',
                           'checkpoint torch.load uses map_location for selected device',
                           'Windows glob paths normalized to POSIX separators for upstream sample naming',
                           'skip ImageNet initialization; strict complete SceneFlow state_dict loaded instead'],
              'upstream_demo_flags': ['--save_numpy', '--valid_iters', '32'],
              'statement': '完成基线推理流程搭建，未与论文数值做对比',
              'package_versions': {name: importlib.metadata.version(name) for name in
                                   ['torch', 'torchvision', 'timm', 'numpy', 'scipy', 'matplotlib', 'Pillow', 'tqdm']}}
    (output / 'sample_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    original_load, original_create_model = torch.load, timm.create_model
    load_verified = []

    def load(*positional, **keywords):
        keywords['map_location'] = args.device
        state = original_load(*positional, **keywords)
        load_verified.append(True)
        return state

    def create_model(*positional, **keywords):
        if positional[0] != 'mobilenetv2_100':
            raise ValueError('Unexpected backbone')
        keywords['pretrained'] = False
        return original_create_model(*positional, **keywords)

    previous_cwd = Path.cwd()
    sys.path.insert(0, str(repo / 'IGEV-Stereo'))
    sys.path.insert(0, str(repo / 'IGEV-Stereo/core'))
    start = time.perf_counter()
    try:
        os.chdir(repo / 'IGEV-Stereo')
        namespace = runpy.run_path(str(repo / 'IGEV-Stereo/demo_imgs.py'), run_name='upstream_demo')
        namespace['demo'].__globals__['DEVICE'] = args.device
        demo_args = argparse.Namespace(restore_ckpt=str(checkpoint), save_numpy=True,
                                       left_imgs=(samples / '*/im0.png').as_posix(),
                                       right_imgs=(samples / '*/im1.png').as_posix(),
                                       output_directory=str(output), mixed_precision=False,
                                       precision_dtype='float32', valid_iters=32,
                                       hidden_dims=[128]*3, corr_levels=2, corr_radius=4,
                                       n_downsample=2, n_gru_layers=3, max_disp=192)
        upstream_glob = namespace['glob'].glob
        def normalized_glob(*positional, **keywords):
            return [p.replace('\\', '/') for p in upstream_glob(*positional, **keywords)]
        with (output / 'inference.log').open('w', encoding='utf-8') as log:
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                print(json.dumps(record, indent=2, ensure_ascii=False))
                with patch.object(torch, 'load', load), patch.object(timm, 'create_model', create_model), patch.object(namespace['glob'], 'glob', normalized_glob):
                    namespace['demo'](demo_args)
        if len(load_verified) != 1:
            raise ValueError('Expected exactly one complete SceneFlow checkpoint load')
        observed_npy = {p.stem for p in output.glob('*.npy')}
        observed_png = {p.stem for p in output.glob('*.png')}
        if observed_npy != expected or observed_png != expected:
            raise ValueError('Output names/counts differ from sample manifest')
        checks = []
        for sample in manifest['samples']:
            npy, png = output / f'{sample["id"]}.npy', output / f'{sample["id"]}.png'
            prediction = np.load(npy, allow_pickle=False)
            shape = (sample['height'], sample['width'])
            if prediction.shape != shape or not np.isfinite(prediction).all():
                raise ValueError(f'Invalid output for {sample["id"]}')
            if Image.open(png).size != (shape[1], shape[0]):
                raise ValueError('PNG dimensions differ from original input')
            checks.append({'id': sample['id'], 'shape': list(prediction.shape), 'dtype': str(prediction.dtype),
                           'finite': True, 'min_px': float(prediction.min()), 'max_px': float(prediction.max()),
                           'npy_sha256': checksum(npy), 'png_sha256': checksum(png)})
        record.update(status='complete', outputs=checks, strict_checkpoint_load=True)
    except Exception as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        record['wall_seconds_including_model_setup_and_io'] = time.perf_counter() - start
        (output / 'manifest.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
        os.chdir(previous_cwd)


if __name__ == '__main__':
    main()
