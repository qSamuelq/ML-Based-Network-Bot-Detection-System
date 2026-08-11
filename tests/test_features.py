import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from features import FEATURE_COLUMNS, LABEL_COLUMN, select_features


class TestFeatures(unittest.TestCase):

    def test_select_features_returns_expected_columns_in_order(self):
        df = pd.DataFrame({col: [0.0] for col in FEATURE_COLUMNS + [LABEL_COLUMN, "extra_column"]})
        selected = select_features(df)
        self.assertEqual(list(selected.columns), FEATURE_COLUMNS)

    def test_select_features_raises_on_missing_column(self):
        df = pd.DataFrame({col: [0.0] for col in FEATURE_COLUMNS[:-1]})
        with self.assertRaises(ValueError):
            select_features(df)


if __name__ == "__main__":
    unittest.main()
