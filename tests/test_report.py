import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from temporal_diff.report import main, render_markdown_report


class ReportTests(unittest.TestCase):
    def test_main_writes_markdown_report(self) -> None:
        diff = {"summary": {"nodes_before": 2, "nodes_after": 3}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "diff.json"
            output_path = root / "report.md"
            input_path.write_text(json.dumps(diff), encoding="utf-8")

            with patch(
                "sys.argv",
                [
                    "temporal-diff-report",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
            ):
                main()

            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                render_markdown_report(diff),
            )


if __name__ == "__main__":
    unittest.main()
