#!/usr/bin/env python3
"""Run the pickle export, temporal diff, and Markdown report workflow."""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

if __package__:
    from .diff import compare_json_graphs, load_json_graph, print_report
    from .export import export_graph_to_json
    from .report import render_markdown_report
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from temporal_diff.diff import compare_json_graphs, load_json_graph, print_report
    from temporal_diff.export import export_graph_to_json
    from temporal_diff.report import render_markdown_report


def run_pipeline(
    before_pkl: Path,
    after_pkl: Path,
    output_dir: Path,
    repo_path: Optional[Path] = None,
    keep_heavy_payloads: bool = False,
    displacement_threshold: float = 0.05,
    float_tolerance: float = 1e-6,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    before_json = output_dir / f"before_{before_pkl.stem}.json"
    after_json = output_dir / f"after_{after_pkl.stem}.json"
    diff_json = output_dir / "diff_report.json"
    report_md = output_dir / "temporal_diff_report.md"

    if repo_path is not None:
        sys.path.insert(0, str(repo_path.resolve()))

    export_graph_to_json(
        before_pkl, before_json, drop_heavy=not keep_heavy_payloads
    )
    export_graph_to_json(after_pkl, after_json, drop_heavy=not keep_heavy_payloads)

    graph_before = load_json_graph(before_json)
    graph_after = load_json_graph(after_json)
    diff = compare_json_graphs(
        graph_before,
        graph_after,
        displacement_threshold=displacement_threshold,
        float_tolerance=float_tolerance,
    )

    diff_json.write_text(json.dumps(diff, indent=2), encoding="utf-8")
    print_report(diff)

    report_md.write_text(render_markdown_report(diff), encoding="utf-8")
    print(f"\nWrote Markdown report to {report_md}")

    return {
        "before_json": before_json,
        "after_json": after_json,
        "diff_json": diff_json,
        "report_md": report_md,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export two pickle graphs, compare them, and write a Markdown report."
        )
    )
    parser.add_argument("before_pkl", type=Path, help="Earlier graph pickle (t1)")
    parser.add_argument("after_pkl", type=Path, help="Later graph pickle (t2)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for JSON snapshots and reports (default: current directory)",
    )
    parser.add_argument(
        "--repo-path",
        type=Path,
        default=None,
        help="Optional ego_map repository root needed to load pickle classes.",
    )
    parser.add_argument(
        "--keep-heavy-payloads",
        action="store_true",
        help="Include large arrays and image payloads in exported JSON.",
    )
    parser.add_argument(
        "--displacement-threshold",
        type=float,
        default=0.05,
        help="Minimum movement in meters to report (default: 0.05).",
    )
    parser.add_argument(
        "--float-tolerance",
        type=float,
        default=1e-6,
        help="Tolerance for numeric attribute differences (default: 1e-6).",
    )
    args = parser.parse_args()

    for input_path in (args.before_pkl, args.after_pkl):
        if not input_path.is_file():
            parser.error(f"input pickle does not exist: {input_path}")
    if args.repo_path is not None and not args.repo_path.is_dir():
        parser.error(f"ego_map repository path is not a directory: {args.repo_path}")

    run_pipeline(
        args.before_pkl,
        args.after_pkl,
        args.output_dir,
        repo_path=args.repo_path,
        keep_heavy_payloads=args.keep_heavy_payloads,
        displacement_threshold=args.displacement_threshold,
        float_tolerance=args.float_tolerance,
    )


if __name__ == "__main__":
    main()
