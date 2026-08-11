import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from features import FEATURE_COLUMNS, LABEL_COLUMN
from generate_data import generate


class TestGenerateData(unittest.TestCase):

    def test_generate_has_expected_shape_and_columns(self):
        df = generate(n_rows=200, seed=1)
        self.assertEqual(len(df), 200)
        self.assertEqual(list(df.columns), FEATURE_COLUMNS + [LABEL_COLUMN])

    def test_generate_has_both_classes(self):
        df = generate(n_rows=200, seed=1)
        self.assertSetEqual(set(df[LABEL_COLUMN].unique()), {0, 1})

    def test_generate_has_no_missing_values(self):
        df = generate(n_rows=200, seed=1)
        self.assertFalse(df.isnull().values.any())

    def test_generate_is_deterministic_given_seed(self):
        df1 = generate(n_rows=50, seed=7)
        df2 = generate(n_rows=50, seed=7)
        pd.testing.assert_frame_equal(df1, df2)


if __name__ == "__main__":
    unittest.main()
