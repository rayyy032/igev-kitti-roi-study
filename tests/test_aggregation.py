import unittest

import numpy as np

from aggregate_regions import aggregate, center_box


class AggregationTests(unittest.TestCase):
    def test_center_removes_background_border(self):
        disparity = np.full((10, 10), 100., dtype=np.float32)
        disparity[1:9, 1:9] = 10
        rows, masks, _ = aggregate(disparity, [0, 0, 10, 10])
        self.assertEqual(center_box([0, 0, 10, 10]), (1, 1, 8, 8))
        self.assertEqual(rows[1]['kept_valid_count'], 64)
        self.assertEqual(rows[1]['retention_original_area_percent'], 64)
        self.assertEqual(rows[2]['fallback'], 'MAD_zero_return_B')
        np.testing.assert_array_equal(masks['B'], masks['C'])

    def test_raw_mad_rejects_extreme_value(self):
        disparity = np.full((10, 10), 11., dtype=np.float32)
        disparity[1:9, 1:9] = np.tile([10., 10.5, 11., 11.5, 12., 12.5, 13., 100.], (8, 1))
        rows, masks, crop = aggregate(disparity, [0, 0, 10, 10])
        self.assertEqual(rows[2]['C_removed_from_B_count'], 8)
        self.assertFalse((crop[masks['C']] == 100).any())
        self.assertTrue(np.all(~masks['C'] | masks['B']))
        self.assertEqual(rows[2]['kept_valid_count'], 56)

    def test_empty_nonfinite_and_nonpositive(self):
        rows, masks, _ = aggregate(np.array([[np.nan, np.inf], [-1., 0.]]), [0, 0, 2, 2])
        self.assertTrue(all(row['empty_region'] for row in rows))
        self.assertTrue(all(row['median_disparity_px'] is None for row in rows))
        self.assertEqual(rows[2]['fallback'], 'empty_B')

    def test_out_of_bounds_is_error(self):
        with self.assertRaises(ValueError):
            aggregate(np.ones((5, 5)), [4, 4, 2, 2])


if __name__ == '__main__':
    unittest.main()
