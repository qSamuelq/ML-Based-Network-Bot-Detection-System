import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import contextlib
import io
import tempfile

import pandas as pd

from features import FEATURE_COLUMNS

sys.path.insert(0, str(Path(__file__).parent.parent))

import detect


class TestDetectCLI(unittest.TestCase):

    def test_missing_input_file_exits_cleanly(self):
        with patch.object(sys, "argv", ["detect.py", "--input", "does_not_exist.csv"]):
            with self.assertRaises(SystemExit) as ctx:
                detect.main()
        self.assertIn("not found", str(ctx.exception))


    def test_empty_file_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty.csv"
            empty_path.touch()
            with patch.object(sys, "argv", ["detect.py", "--input", str(empty_path)]):
                with self.assertRaises(SystemExit) as ctx:
                    detect.main()
            self.assertIn("empty", str(ctx.exception).lower())

    def test_zero_row_csv_scores_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            headers_only_path = Path(tmpdir) / "headers_only.csv"
            pd.DataFrame(columns=FEATURE_COLUMNS).to_csv(headers_only_path, index=False)

            buf = io.StringIO()
            with patch.object(sys, "argv", ["detect.py", "--input", str(headers_only_path)]):
                with contextlib.redirect_stdout(buf):
                    detect.main()
            self.assertIn("Scored 0 sessions", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
