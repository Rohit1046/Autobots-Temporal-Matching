#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any, Dict


def format_number(val: Any) -> str:
    """ Format a number for display in the Markdown report."""
    # round floats to 3 decimal places, remove trailing zeros and decimal point 
    if isinstance(val, float):
        return f"{val:.3f}".rstrip("0").rstrip(".")
    return str(val)


def render_markdown_report(diff: Dict[str, Any]) -> str:
    """Output a human-readable Markdown report from the JSON data produced by temporal_diff."""
    
    lines = ["# Temporal Graph Diff Report\n"]

    # 1. Overview & Time Span
    summary = diff.get("summary", {})
    t_before = summary.get("time_bounds_before", {})
    t_after = summary.get("time_bounds_after", {})

    lines.append("## 1. High-Level Summary\n")
    lines.append("| Metric | Before ($t_1$) | After ($t_2$) | Net Change |")
    lines.append("| :--- | :---: | :---: | :---: |")

    n_b, n_a = summary.get("nodes_before", 0), summary.get("nodes_after", 0)
    e_b, e_a = summary.get("edges_before", 0), summary.get("edges_after", 0)
    lines.append(f"| **Total Nodes** | {n_b} | {n_a} | {n_a - n_b:+d} |")
    lines.append(f"| **Total Edges** | {e_b} | {e_a} | {e_a - e_b:+d} |")

    if t_before and t_after:
        lines.append(
            f"| **Timestamp Range** | {format_number(t_before.get('min_stamp'))} – "
            f"{format_number(t_before.get('max_stamp'))} | "
            f"{format_number(t_after.get('min_stamp'))} – "
            f"{format_number(t_after.get('max_stamp'))} | "
            f"Δ {format_number(t_after.get('max_stamp', 0) - t_before.get('max_stamp', 0))}s |"
        )
        lines.append(
            f"| **Sequence Duration** | {format_number(t_before.get('duration'))}s | "
            f"{format_number(t_after.get('duration'))}s | "
            f"{t_after.get('duration', 0) - t_before.get('duration', 0):+.2f}s |"
        )
    lines.append("")

    # 2. Node Changes by Layer
    lines.append("## 2. Node Changes by Layer\n")
    layers = diff.get("layers", {})
    for layer_name, data in sorted(layers.items()):
        added = data.get("added", [])
        removed = data.get("removed", [])
        modified = data.get("modified", {})

        lines.append(
            f"### `{layer_name}` ({data.get('count_before', 0)} → {data.get('count_after', 0)} "
            f"| +{len(added)} added, -{len(removed)} removed, ~{len(modified)} modified)\n"
        )

        if not added and not removed and not modified:
            lines.append("*No changes detected in this layer.*\n")
            continue

        if added:
            lines.append("**Added:**")
            for item in added:
                lines.append(f"- `+` `{item}`")
            lines.append("")

        if removed:
            lines.append("**Removed:**")
            for item in removed:
                lines.append(f"- `-` `{item}`")
            lines.append("")

        if modified:
            lines.append("**Modified:**")
            for node_key, changes in modified.items():
                lines.append(f"- `~` **`{node_key}`**")
                for field, delta_info in changes.items():
                    if field == "support_segment_ids":
                        seg_add = delta_info.get("added", [])
                        seg_rem = delta_info.get("removed", [])
                        lines.append(
                            f"  - **{field}:** added `{seg_add}`, removed `{seg_rem}`"
                        )
                    elif field == "displacement":
                        dist = format_number(delta_info.get("distance", 0))
                        lines.append(
                            f"  - **Moved:** `{delta_info.get('before')}` → "
                            f"`{delta_info.get('after')}` (**{dist} m**)"
                        )
                    elif isinstance(delta_info, dict) and "before" in delta_info:
                        b_val = format_number(delta_info["before"])
                        a_val = format_number(delta_info["after"])
                        d_str = (
                            f" (`{delta_info['delta']:+}`)"
                            if delta_info.get("delta") is not None
                            else ""
                        )
                        lines.append(f"  - **{field}:** `{b_val}` → `{a_val}`{d_str}")
                    else:
                        lines.append(f"  - **{field}:** `{delta_info}`")
            lines.append("")

    # 3. Edge Relation Changes
    lines.append("## 3. Edge Topology Changes\n")
    edges = diff.get("edges_by_relation", {})
    for rel, data in sorted(edges.items()):
        added = data.get("added", [])
        removed = data.get("removed", [])
        lines.append(
            f"### Relation: `{rel}` ({data.get('count_before', 0)} → {data.get('count_after', 0)} "
            f"| +{len(added)} added, -{len(removed)} removed)\n"
        )
        if not added and not removed:
            lines.append("*No topological changes.*\n")
            continue
        for edge in added:
            lines.append(f"- `+` `{edge}`")
        for edge in removed:
            lines.append(f"- `-` `{edge}`")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    #Set up command-line interface 
    
    parser = argparse.ArgumentParser(
        description="Convert temporal_diff.json into a human-readable Markdown report."
    )
    parser.add_argument("diff_json", type=Path, help="Path to temporal_diff.json")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("temporal_diff_report.md"),
        help="Output Markdown file path (default: temporal_diff_report.md)",
    )
    args = parser.parse_args()

    with args.diff_json.open("r", encoding="utf-8") as f:
        diff_data = json.load(f)

    report = render_markdown_report(diff_data)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote readable report to {args.output}")


if __name__ == "__main__":
    main()