import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from temporal_diff.pipeline import main


class PipelineTests(unittest.TestCase):
    def test_pipeline_script_runs_directly(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        script = project_root / "src" / "temporal_diff" / "pipeline.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=project_root,
            capture_output=True,
            check=True,
            text=True,
        )
        self.assertIn("before_pkl", result.stdout)

    def test_pipeline_exports_compares_and_writes_report(self) -> None:
        graph_before = {
            "nodes": [
                {
                    "id": "node-1",
                    "layer": "object",
                    "attrs": {"object_id": 1, "canonical_label": "chair", "stamp": 1},
                }
            ],
            "edges": [],
        }
        graph_after = {
            "nodes": [
                {
                    "id": "node-1",
                    "layer": "object",
                    "attrs": {"object_id": 1, "canonical_label": "chair", "stamp": 2},
                },
                {
                    "id": "node-2",
                    "layer": "object",
                    "attrs": {"object_id": 2, "canonical_label": "table", "stamp": 2},
                },
            ],
            "edges": [],
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before_pkl = root / "t1.pkl"
            after_pkl = root / "t2.pkl"
            output_dir = root / "results"
            before_pkl.touch()
            after_pkl.touch()

            def export_fixture(pkl_path: Path, json_path: Path, drop_heavy: bool) -> None:
                graph = graph_before if pkl_path == before_pkl else graph_after
                json_path.write_text(json.dumps(graph), encoding="utf-8")

            with patch(
                "temporal_diff.pipeline.export_graph_to_json",
                side_effect=export_fixture,
            ), patch(
                "sys.argv",
                [
                    "temporal-diff-run",
                    str(before_pkl),
                    str(after_pkl),
                    "--output-dir",
                    str(output_dir),
                ],
            ):
                main()

            expected_files = {
                "before_t1.json",
                "after_t2.json",
                "diff_report.json",
                "temporal_diff_report.md",
            }
            self.assertEqual({path.name for path in output_dir.iterdir()}, expected_files)
            diff = json.loads((output_dir / "diff_report.json").read_text(encoding="utf-8"))
            self.assertEqual(diff["summary"]["nodes_before"], 1)
            self.assertEqual(diff["summary"]["nodes_after"], 2)
            self.assertIn("Temporal Graph Diff Report", (output_dir / "temporal_diff_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
