import unittest

from pathlib import Path

from milestone2.reproduce_table import reproduce_table


class TestReproduction(unittest.TestCase):

    def test_original_semantic_results(self):

        root = Path(__file__).resolve().parents[1]

        table = reproduce_table(root)

        self.assertEqual(len(table), 2)

        selected = table[table["Selected"]].iloc[0]

        self.assertEqual(
            selected["Run"],
            "semantic_experiment_01"
        )

        self.assertEqual(
            int(selected["Best Epoch"]),
            11
        )

        self.assertAlmostEqual(
            float(selected["TEST Mean IoU (%)"]),
            80.790175,
            places=5
        )


if __name__ == "__main__":
    unittest.main()
