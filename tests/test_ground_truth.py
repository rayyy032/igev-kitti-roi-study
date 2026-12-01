import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_ground_truth import decode_gt, metrics, pooled


class GroundTruthTests(unittest.TestCase):
    def test_d1_requires_both_thresholds_and_boundary_is_strict(self):
        gt = np.array([[100., 10., 100., 100.]])
        pred = np.array([[104., 14., 105., 103.]])
        result = metrics(pred, gt, np.ones(gt.shape, dtype=bool))
        self.assertEqual(result['bad3_count'], 3)
        self.assertEqual(result['d1_count'], 1)
        self.assertEqual(result['epe_px'], 4)

    def test_invalid_predictions_count_as_failures(self):
        gt = np.array([[1., 20., 20., 0.]])
        pred = np.array([[0., np.nan, np.inf, 999.]])
        result = metrics(pred, gt, np.ones(gt.shape, dtype=bool))
        self.assertEqual(result['valid_gt_pixels'], 3)
        self.assertEqual(result['invalid_predictions'], 3)
        self.assertEqual(result['d1_percent'], 100)
        self.assertIsNone(result['epe_px'])

    def test_empty_gt_is_not_a_zero_error_result(self):
        result = metrics(np.ones((2, 2)), np.zeros((2, 2)), np.ones((2, 2), dtype=bool))
        self.assertIsNone(result['epe_px'])
        self.assertIsNone(result['d1_percent'])
        self.assertIsNone(pooled([result])['epe_pooled_px'])

    def test_pooling_is_pixel_weighted(self):
        a = metrics(np.array([[11.]]), np.array([[10.]]), np.ones((1, 1), dtype=bool))
        b = metrics(np.full((1, 3), 13.), np.full((1, 3), 10.), np.ones((1, 3), dtype=bool))
        self.assertEqual(pooled([a, b])['epe_pooled_px'], 2.5)

    def test_png_decode_and_visualization_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gt.png'
            Image.fromarray(np.array([[0, 256, 512]], dtype=np.uint16)).save(path)
            np.testing.assert_array_equal(decode_gt(path), [[0., 1., 2.]])
            Image.fromarray(np.zeros((2, 2), dtype=np.uint8)).save(path)
            with self.assertRaises(ValueError):
                decode_gt(path)

    def test_cli_writes_provenance_and_refuses_changed_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples, pred = root / 'samples', root / 'pred'
            samples.mkdir(); pred.mkdir()
            (samples / 'sample').mkdir()
            gt_path = samples / 'sample/disp_occ_0.png'
            Image.fromarray(np.full((10, 10), 2560, dtype=np.uint16)).save(gt_path)
            pred_path = pred / 'sample.npy'
            np.save(pred_path, np.full((10, 10), 11., dtype=np.float32))
            sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            (samples / 'manifest.json').write_text(json.dumps({'samples': [{'id': 'sample', 'height': 10, 'width': 10,
                'ground_truth': 'sample/disp_occ_0.png', 'sha256': {'disp_occ_0.png': sha(gt_path)}}]}))
            (pred / 'manifest.json').write_text(json.dumps({'status': 'complete', 'valid_iters': 32, 'sample_count': 1,
                'outputs': [{'id': 'sample', 'npy_sha256': sha(pred_path)}]}))
            rois = root / 'rois.json'
            rois.write_text(json.dumps({'regions': [{'id': 'car', 'frame': 'sample', 'xywh': [0, 0, 10, 10]}]}))
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'evaluate_ground_truth.py'),
                       '--samples', str(samples), '--predictions', str(pred), '--rois', str(rois), '--output', str(root / 'out')]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((root / 'out/summary.json').read_text())
            self.assertEqual(summary['full_image']['all_valid_gt']['epe_pooled_px'], 1.)
            self.assertEqual(summary['frames'], 1)
            self.assertFalse(summary['new_model_inference'])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            Image.fromarray(np.full((10, 10), 5120, dtype=np.uint16)).save(gt_path)
            command[-1] = str(root / 'changed')
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('checksum mismatch', result.stderr)


if __name__ == '__main__':
    unittest.main()
