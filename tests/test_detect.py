import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import detect


class TestDetectCLI(unittest.TestCase):

    def test_missing_input_file_exits_cleanly(self):
        with patch.object(sys, "argv", ["detect.py", "--input", "does_not_exist.csv"]):
            with self.assertRaises(SystemExit) as ctx:
                detect.main()
        self.assertIn("not found", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
