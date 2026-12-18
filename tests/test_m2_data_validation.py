import unittest
import numpy as np

from milestone2.data_validation import (
    validate_splits,
    validate_trimap,
    semantic_target,
    instance_target
)


class TestDataValidation(unittest.TestCase):

    def test_disjoint_splits(self):

        result = validate_splits(
            ["a", "b"], ["c"], ["d"]
        )

        self.assertEqual(result["train"], 2)


    def test_split_overlap(self):

        with self.assertRaises(ValueError):

            validate_splits(["a"], ["a"], ["b"])


    def test_duplicate_names(self):

        with self.assertRaises(ValueError):

            validate_splits(["a", "a"], ["b"], ["c"])


    def test_valid_trimap(self):

        self.assertTrue(
            validate_trimap([[1, 2], [3, 1]])
        )


    def test_background_only_trimap(self):

        self.assertFalse(
            validate_trimap([[2, 2], [2, 2]])
        )


    def test_invalid_trimap(self):

        with self.assertRaises(ValueError):

            validate_trimap([[1, 4]])


    def test_semantic_mapping(self):

        np.testing.assert_array_equal(
            semantic_target([[1, 2, 3]]),
            [[0, 1, 2]]
        )


    def test_instance_border_exclusion(self):

        np.testing.assert_array_equal(
            instance_target([[1, 2, 3]]),
            [[1, 0, 0]]
        )


if __name__ == "__main__":
    unittest.main()
