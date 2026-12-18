import unittest
import numpy as np

from milestone2.metrics import (
    classification_metrics,
    semantic_metrics,
    binary_mask_iou
)


class TestMetrics(unittest.TestCase):

    def test_perfect_classification(self):

        result = classification_metrics(
            [[5, 0], [0, 5]]
        )

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)


    def test_imperfect_classification(self):

        result = classification_metrics(
            [[8, 2], [2, 8]]
        )

        self.assertAlmostEqual(result["accuracy"], 0.8)
        self.assertAlmostEqual(result["macro_f1"], 0.8)


    def test_perfect_segmentation(self):

        result = semantic_metrics(
            np.diag([10, 20, 30])
        )

        self.assertEqual(result["mean_iou"], 1.0)
        self.assertEqual(result["pixel_accuracy"], 1.0)


    def test_imperfect_segmentation(self):

        result = semantic_metrics(
            [[8, 2], [2, 8]]
        )

        self.assertAlmostEqual(
            result["mean_iou"], 8 / 12
        )

        self.assertAlmostEqual(
            result["pixel_accuracy"], 0.8
        )


    def test_binary_mask_iou(self):

        prediction = np.array([[1, 1], [0, 0]])
        target = np.array([[1, 0], [1, 0]])

        self.assertAlmostEqual(
            binary_mask_iou(prediction, target),
            1 / 3
        )


    def test_invalid_confusion_matrix(self):

        with self.assertRaises(ValueError):

            semantic_metrics([[1, -1], [0, 2]])


    def test_empty_union(self):

        mask = np.zeros((2, 2), dtype=np.uint8)

        self.assertTrue(
            np.isnan(binary_mask_iou(mask, mask))
        )


if __name__ == "__main__":
    unittest.main()
