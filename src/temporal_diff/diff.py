#!/usr/bin/env python3
"""
Standalone temporal diff script for two ego_map JSON graph files
produced by pkl_to_json.py. Uses only the Python standard library.
"""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TRACKED_FIELDS = (
    "first_seen_stamp",
    "last_seen_stamp",
    "observation_count",
    "canonical_label",
    "stamp",
)
# Keys handled by dedicated logic; excluded from the generic attribute comparison.
SPECIAL_KEYS = set(TRACKED_FIELDS) | {"support_segment_ids", "attr"}
EDGE_SPECIAL_KEYS = {"relation", "attr"}

MAX_OTHER_CHANGES = 50
_MISSING = "<missing>"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def load_json_graph(json_path: Path) -> Dict[str, Any]:
    """Load a serialized graph from a JSON file.

    Args:
        json_path: Path to the JSON graph file.

    Returns:
        The parsed JSON data as a dictionary.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def flat_attrs(attrs: Any) -> Dict[str, Any]:
    """Return a flattened copy of the attribute dictionary.

    Nested values are copied first, then top-level values overwrite any
    duplicates. If ``attrs`` is not a dictionary, an empty dictionary is
    returned. A non-dictionary, non-None ``attr`` value is kept under ``attr``.

    Args:
        attrs: Attribute value to flatten.

    Returns:
        A new dictionary containing the flattened attributes.
    """
    
    #not an attribute dictionary, return empty dict
    if not isinstance(attrs, dict):
        return {}
    
    # If attr dict contains a nested dict, copy its contents, then overwrite with higher level keys
    nested = attrs.get("attr")
    flat: Dict[str, Any] = dict(nested) if isinstance(nested, dict) else {}
    flat.update({k: v for k, v in attrs.items() if k != "attr"})
    if nested is not None and not isinstance(nested, dict):
        flat["attr"] = nested
    return flat


def first_present(attrs: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    """Return the first value associated with a key whose value is not None.

    Keys are checked in the order provided.

    Args:
        attrs: Dictionary of attribute names and values.
        keys: Attribute names to check, in priority order.

    Returns:
        The first non-None value found, or ``None`` if no key has a value.
    """
    for key in keys:
        val = attrs.get(key)
        if val is not None:
            return val
    return None


def natural_key(text: str) -> List[Any]:
    """Return a sort key that compares numeric text naturally.

    The text is split into alternating numeric and nonnumeric segments.
    Numeric segments are converted to integers, so values such as ``n2`` sort
    before ``n10`` instead of being compared as strings.

    Args:
        text: Text to convert into a natural sort key.

    Returns:
        A list of integers and strings suitable for sorting.
    """
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def _is_number(v: Any) -> bool:
    """Return whether ``v`` is an integer or float.

    Args:
        v: Value to test.

    Returns:
        ``True`` for numeric integers and floats; ``False`` for booleans and
        other types.
    """
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def brief(v: Any) -> Any:
    """Replace a large value with a short summary.

    The value is serialized to JSON to estimate its rendered size. If the
    serialized representation is no longer than 300 characters, the original
    value is returned. Otherwise, a summary containing the value's type and
    length is returned; objects without a length use ``None``.

    Args:
        v: Value to abbreviate for report output.

    Returns:
        The original value when small, or a dictionary summarizing a large value.
    """
    try:
        s = json.dumps(v, default=str)
    except (TypeError, ValueError):
        s = str(v)
    if len(s) <= 300:
        return v
    return {
        "_summary": type(v).__name__,
        "length": len(v) if hasattr(v, "__len__") else None,
    }


def extract_timestamp(attrs: Dict[str, Any]) -> Optional[float]:
    """Extract the first usable timestamp from a node's attributes.

    Attribute names are checked in priority order: ``stamp``, ``timestamp``,
    ``last_seen_stamp``, and ``first_seen_stamp``. A numeric value is converted
    to ``float`` and returned. If no usable numeric timestamp exists,
    ``None`` is returned.

    Args:
        attrs: Node attributes, possibly containing a nested ``attr`` dictionary.

    Returns:
        The first numeric timestamp as a float, or ``None`` if no timestamp is found.
    """
    flat = flat_attrs(attrs)
    # Prefer the explicit ``stamp`` field, then fall back to other timestamp
    # fields in order; nonnumeric values are ignored.
    for key in ("stamp", "timestamp", "last_seen_stamp", "first_seen_stamp"):
        val = flat.get(key)
        if _is_number(val):
            return float(val)
    return None


def extract_position(attrs: Dict[str, Any]) -> Optional[Tuple[float, float, float]]:
    """Extract a 3D position from flattened node attributes.

    The function first reads the translation column of ``T_world_body`` when
    it is represented as a sufficiently large nested 4x4 matrix. It then
    checks ``position``, ``centroid``, ``center``, ``xyz``, and ``translation``
    for either a three-or-more-element coordinate list or an ``x``, ``y``,
    ``z`` dictionary. Numeric values are converted to floats.

    Args:
        attrs: Node attributes, possibly containing a nested ``attr`` dictionary.

    Returns:
        A ``(x, y, z)`` tuple if a valid position is found, otherwise ``None``.
    """
    flat = flat_attrs(attrs)

    T = flat.get("T_world_body")
    # For a 4×4 world-from-body transform, the translation is stored in the last column.
    if isinstance(T, list) and len(T) >= 3:
        try:
            return (float(T[0][3]), float(T[1][3]), float(T[2][3]))
        except (IndexError, TypeError, ValueError):
            pass

    for key in ("position", "centroid", "center", "xyz", "translation"):
        val = flat.get(key)
        if isinstance(val, list) and len(val) >= 3:
            try:
                return (float(val[0]), float(val[1]), float(val[2]))
            except (TypeError, ValueError):
                pass
        elif isinstance(val, dict) and all(k in val for k in ("x", "y", "z")):
            try:
                return (float(val["x"]), float(val["y"]), float(val["z"]))
            except (TypeError, ValueError):
                pass
    return None


def euclidean_distance(
    p1: Tuple[float, float, float], p2: Tuple[float, float, float]
) -> float:
    """Calculate Euclidean distance between two 3D points.

    Args:
        p1: The first point as ``(x, y, z)``.
        p2: The second point as ``(x, y, z)``.

    Returns:
        The straight-line distance between the points.
    """
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


# --------------------------------------------------------------------------- #
# Node keying
# --------------------------------------------------------------------------- #

def canonical_node_key(layer: str, node_id: str, attrs: Dict[str, Any]) -> str:
    """Build a stable identity key for a graph node.

    The key uses layer-specific attributes, preferring object IDs, canonical
    labels, node names, and sensor/source IDs where available. If no identity
    attribute is available, the serialized node ID is used as a fallback.

    Args:
        layer: Graph layer containing the node.
        node_id: Serialized node ID, used as the fallback identity.
        attrs: Node attributes, possibly containing nested attributes.

    Returns:
        A canonical string key for matching the node across graphs.
    """
    flat = flat_attrs(attrs)
    node_name = flat.get("node_name")

    if layer == "object":
        obj_id = flat.get("object_id")  # 0 is a valid id
        if obj_id is not None:
            return f"object::id={obj_id}"
        label = flat.get("canonical_label")
        if label and node_name:
            return f"object::label={label}::name={node_name}"
        if node_name:
            return f"object::name={node_name}"

    if layer == "semantic_category":
        label = flat.get("canonical_label") or node_name
        if label:
            return f"semantic_category::{label}"

    if layer in ("pose", "laser", "image", "depth", "photosphere"):
        source = first_present(flat, ("source_id", "sensor_id"))
        if node_name and source is not None:
            return f"{layer}::{source}::{node_name}"
        if node_name:
            return f"{layer}::{node_name}"

    if node_name:
        return f"{layer}::{node_name}"

    return f"{layer}::raw={node_id}"


def index_graph_nodes(
    graph: Dict[str, Any],
) -> Tuple[Dict[str, Dict[str, Tuple[str, Dict[str, Any]]]], Dict[str, str]]:
    """Index graph nodes by layer and canonical key.

    Nodes are sorted naturally by ID before indexing so duplicate canonical
    keys receive deterministic numeric suffixes. The returned ID mapping lets
    edge endpoints be converted from serialized IDs to canonical node keys.

    Args:
        graph: Parsed graph dictionary containing ``nodes``.

    Returns:
        A tuple containing a layer-to-key-to-node mapping and a node-ID-to-key
        mapping.
    """
    by_layer: Dict[str, Dict[str, Tuple[str, Dict[str, Any]]]] = defaultdict(dict)
    id_to_canonical: Dict[str, str] = {}

    # Sorted by node id so "#N" duplicate suffixes are assigned deterministically
    # regardless of the order nodes were serialized in.
    nodes = sorted(graph.get("nodes", []), key=lambda n: natural_key(str(n["id"])))

    for node in nodes:
        node_id = node["id"]
        layer = node["layer"]
        attrs = node.get("attrs", {})
        key = canonical_node_key(layer, node_id, attrs)

        if key in by_layer[layer]:
            suffix = 1
            while f"{key}#{suffix}" in by_layer[layer]:
                suffix += 1
            key = f"{key}#{suffix}"

        by_layer[layer][key] = (node_id, attrs)
        id_to_canonical[node_id] = key

    return by_layer, id_to_canonical


def get_time_bounds(graph: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Find the minimum, maximum, and duration of node timestamps.

    Args:
        graph: Parsed graph dictionary containing ``nodes``.

    Returns:
        A dictionary with ``min_stamp``, ``max_stamp``, and ``duration``.
        Each value is ``None`` when no usable timestamps are found.
    """
    stamps = []
    for node in graph.get("nodes", []):
        ts = extract_timestamp(node.get("attrs", {}))
        if ts is not None:
            stamps.append(ts)
    if not stamps:
        return {"min_stamp": None, "max_stamp": None, "duration": None}
    return {
        "min_stamp": min(stamps),
        "max_stamp": max(stamps),
        "duration": max(stamps) - min(stamps),
    }


# --------------------------------------------------------------------------- #
# Attribute diffing
# --------------------------------------------------------------------------- #

def collect_changes(
    a: Any, b: Any, path: str, out: Dict[str, Any], tol: float
) -> None:
    """Recursively record differences between two JSON values.

    Dictionaries are compared by key, lists by index, and numeric values with
    relative and absolute tolerance. Results are written into ``out`` using
    dotted or indexed attribute paths.

    Args:
        a: Value from the earlier graph.
        b: Value from the later graph.
        path: Attribute path for the current value.
        out: Output dictionary receiving recorded changes.
        tol: Relative and absolute tolerance for numeric comparisons.
    """
    if len(out) >= MAX_OTHER_CHANGES:
        return

    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            sub = f"{path}.{k}" if path else str(k)
            if k not in a:
                out[sub] = {"before": _MISSING, "after": brief(b[k])}
            elif k not in b:
                out[sub] = {"before": brief(a[k]), "after": _MISSING}
            else:
                collect_changes(a[k], b[k], sub, out, tol)
            if len(out) >= MAX_OTHER_CHANGES:
                return
        return

    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            collect_changes(x, y, f"{path}[{i}]", out, tol)
            if len(out) >= MAX_OTHER_CHANGES:
                return
        return

    if _is_number(a) and _is_number(b):
        # Use the same tolerance for relative and absolute comparisons, and
        # include the signed delta when values differ.
        if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            out[path] = {"before": a, "after": b, "delta": b - a}
        return

    if a != b:
        out[path] = {"before": brief(a), "after": brief(b)}


def diff_other_attributes(
    flat_a: Dict[str, Any], flat_b: Dict[str, Any], exclude: set, tol: float
) -> Dict[str, Any]:
    """Compare flattened attributes while excluding dedicated fields.

    Args:
        flat_a: Flattened attributes from the earlier graph.
        flat_b: Flattened attributes from the later graph.
        exclude: Attribute names that should not receive generic comparison.
        tol: Numeric comparison tolerance.

    Returns:
        A dictionary of generic attribute differences.
    """
    a = {k: v for k, v in flat_a.items() if k not in exclude}
    b = {k: v for k, v in flat_b.items() if k not in exclude}
    out: Dict[str, Any] = {}
    collect_changes(a, b, "", out, tol)
    return out


def diff_node_attributes(
    attrs_a: Dict[str, Any],
    attrs_b: Dict[str, Any],
    displacement_threshold: float,
    float_tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """Compare tracked and generic attributes for one matched node.

    The comparison includes tracked fields, support-segment membership,
    spatial displacement, and remaining flattened attributes.

    Args:
        attrs_a: Earlier node attributes.
        attrs_b: Later node attributes.
        displacement_threshold: Minimum 3D distance that constitutes movement.
        float_tolerance: Numeric tolerance for generic attribute differences.

    Returns:
        A dictionary of node changes, or an empty dictionary if unchanged.
    """
    changes: Dict[str, Any] = {}

    # Compare the flattened view so fields under attrs["attr"] are not missed.
    flat_a = flat_attrs(attrs_a)
    flat_b = flat_attrs(attrs_b)

    for field in TRACKED_FIELDS:
        va = flat_a.get(field)
        vb = flat_b.get(field)
        if va != vb and (va is not None or vb is not None):
            delta = (
                vb - va
                if _is_number(va) and _is_number(vb)
                else None
            )
            changes[field] = {"before": va, "after": vb, "delta": delta}

    seg_a = flat_a.get("support_segment_ids")
    seg_b = flat_b.get("support_segment_ids")
    if seg_a is not None or seg_b is not None:
        # Compare these IDs as sets so ordering changes do not count as graph changes.
        set_a = set(map(str, seg_a)) if isinstance(seg_a, list) else set()
        set_b = set(map(str, seg_b)) if isinstance(seg_b, list) else set()
        if set_a != set_b:
            changes["support_segment_ids"] = {
                "added": sorted(set_b - set_a),
                "removed": sorted(set_a - set_b),
            }

    pos_a = extract_position(attrs_a)
    pos_b = extract_position(attrs_b)
    # A displacement is reported only when both snapshots expose a position
    # and the distance meets the configured threshold.
    if pos_a is not None and pos_b is not None:
        dist = euclidean_distance(pos_a, pos_b)
        if dist >= displacement_threshold:
            changes["spatial_displacement"] = {
                "before": list(pos_a),
                "after": list(pos_b),
                "distance": round(dist, 6),
            }

    # Generic comparison of every remaining key (spatial_area membership, etc.)
    other = diff_other_attributes(flat_a, flat_b, SPECIAL_KEYS, float_tolerance)
    if other:
        changes["other_changes"] = other
        if len(other) >= MAX_OTHER_CHANGES:
            changes["other_changes_truncated"] = True

    return changes


# --------------------------------------------------------------------------- #
# Edges
# --------------------------------------------------------------------------- #

def extract_canonical_edges(
    graph: Dict[str, Any], id_to_canonical: Dict[str, str]
) -> Dict[str, Dict[Tuple[str, str], Dict[str, Any]]]:
    """Group graph edges by relation and canonical endpoint keys.

    Args:
        graph: Parsed graph dictionary containing ``edges``.
        id_to_canonical: Mapping from serialized node IDs to canonical keys.

    Returns:
        A relation-to-endpoint-to-attribute mapping.
    """
    edges_by_relation: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = defaultdict(dict)
    for edge in graph.get("edges", []):
        attrs = flat_attrs(edge.get("attrs", {}))
        rel = attrs.get("relation", "unknown")
        src_key = id_to_canonical.get(edge["source"], str(edge["source"]))
        dst_key = id_to_canonical.get(edge["target"], str(edge["target"]))
        edges_by_relation[rel][(src_key, dst_key)] = attrs
    return edges_by_relation


# --------------------------------------------------------------------------- #
# Graph comparison
# --------------------------------------------------------------------------- #

def compare_json_graphs(
    graph_a: Dict[str, Any],
    graph_b: Dict[str, Any],
    displacement_threshold: float = 0.05,
    float_tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """Compare two serialized ego_map graphs over time.

    Nodes are matched by canonical keys within each layer; edges are matched
    by relation and canonical endpoint pair.

    Args:
        graph_a: Earlier graph snapshot.
        graph_b: Later graph snapshot.
        displacement_threshold: Minimum 3D distance for reporting node movement.
        float_tolerance: Numeric tolerance for generic attribute differences.

    Returns:
        A dictionary containing summary counts, layer differences, and
        edge differences grouped by relation.
    """
    bounds_a = get_time_bounds(graph_a)
    bounds_b = get_time_bounds(graph_b)

    nodes_a, id_map_a = index_graph_nodes(graph_a)
    nodes_b, id_map_b = index_graph_nodes(graph_b)

    all_layers = sorted(set(nodes_a.keys()) | set(nodes_b.keys()))
    layer_diffs: Dict[str, Any] = {}

    for layer in all_layers:
        map_a = nodes_a.get(layer, {})
        map_b = nodes_b.get(layer, {})

        # Matching by canonical key keeps node identity comparable even when
        # serialized node IDs differ.
        keys_a = set(map_a.keys())
        keys_b = set(map_b.keys())

        added = sorted(keys_b - keys_a)
        removed = sorted(keys_a - keys_b)
        matched = sorted(keys_a & keys_b)

        modified: Dict[str, Any] = {}
        for key in matched:
            _, attrs_a = map_a[key]
            _, attrs_b = map_b[key]
            deltas = diff_node_attributes(
                attrs_a, attrs_b, displacement_threshold, float_tolerance
            )
            if deltas:
                modified[key] = deltas

        layer_diffs[layer] = {
            "count_before": len(keys_a),
            "count_after": len(keys_b),
            "net_change": len(keys_b) - len(keys_a),
            "matched_count": len(matched),
            "added_count": len(added),
            "removed_count": len(removed),
            "modified_count": len(modified),
            "added": added,
            "removed": removed,
            "modified": modified,
        }

    edges_a = extract_canonical_edges(graph_a, id_map_a)
    edges_b = extract_canonical_edges(graph_b, id_map_b)
    all_relations = sorted(set(edges_a.keys()) | set(edges_b.keys()))

    edge_diffs: Dict[str, Any] = {}
    for rel in all_relations:
        map_a = edges_a.get(rel, {})
        map_b = edges_b.get(rel, {})
        set_a = set(map_a)
        set_b = set(map_b)
        added_edges = sorted(set_b - set_a)
        removed_edges = sorted(set_a - set_b)

        modified_edges: Dict[str, Any] = {}
        for pair in sorted(set_a & set_b):
            changes = diff_other_attributes(
                map_a[pair], map_b[pair], EDGE_SPECIAL_KEYS, float_tolerance
            )
            if changes:
                modified_edges[f"{pair[0]} -> {pair[1]}"] = changes

        edge_diffs[rel] = {
            "count_before": len(set_a),
            "count_after": len(set_b),
            "net_change": len(set_b) - len(set_a),
            "added_count": len(added_edges),
            "removed_count": len(removed_edges),
            "modified_count": len(modified_edges),
            "added": [f"{u} -> {v}" for u, v in added_edges],
            "removed": [f"{u} -> {v}" for u, v in removed_edges],
            "modified": modified_edges,
        }

    return {
        "summary": {
            "nodes_before": len(graph_a.get("nodes", [])),
            "nodes_after": len(graph_b.get("nodes", [])),
            "edges_before": len(graph_a.get("edges", [])),
            "edges_after": len(graph_b.get("edges", [])),
            "time_bounds_before": bounds_a,
            "time_bounds_after": bounds_b,
        },
        "layers": layer_diffs,
        "edges_by_relation": edge_diffs,
    }


# --------------------------------------------------------------------------- #
# Reporting / CLI
# --------------------------------------------------------------------------- #

def print_report(diff: Dict[str, Any], max_items: int = 10) -> None:
    """Print a readable summary of a graph temporal diff.

    Args:
        diff: Result from :func:`compare_json_graphs`.
        max_items: Maximum added, removed, or modified items shown per section.
    """
    s = diff["summary"]
    print("=== Graph Temporal Diff Summary ===")
    print(f"Nodes: {s['nodes_before']} -> {s['nodes_after']} ({s['nodes_after'] - s['nodes_before']:+d})")
    print(f"Edges: {s['edges_before']} -> {s['edges_after']} ({s['edges_after'] - s['edges_before']:+d})")
    print(f"Time A: {s['time_bounds_before']}")
    print(f"Time B: {s['time_bounds_after']}\n")

    print("=== Node Differences by Layer ===")
    for layer, data in diff["layers"].items():
        print(
            f"[{layer}] {data['count_before']} -> {data['count_after']} "
            f"(+{data['added_count']} added, -{data['removed_count']} removed, "
            f"~{data['modified_count']} modified)"
        )
        smaller = min(data["count_before"], data["count_after"])
        if smaller > 0 and data["matched_count"] < 0.1 * smaller:
            print(
                f"  WARNING: only {data['matched_count']} nodes matched between graphs; "
                "node keys may be unstable (check node_name / object_id)."
            )
        for key in data["added"][:max_items]:
            print(f"  + {key}")
        for key in data["removed"][:max_items]:
            print(f"  - {key}")
        for key, changes in list(data["modified"].items())[:max_items]:
            print(f"  ~ {key}: {changes}")

    print("\n=== Edge Differences by Relation ===")
    for rel, data in diff["edges_by_relation"].items():
        print(
            f"[{rel}] {data['count_before']} -> {data['count_after']} "
            f"(+{data['added_count']} added, -{data['removed_count']} removed, "
            f"~{data['modified_count']} modified)"
        )
        for key, changes in list(data["modified"].items())[:max_items]:
            print(f"  ~ {key}: {changes}")


def main() -> None:
    """Run the command-line temporal graph comparison workflow."""
    parser = argparse.ArgumentParser(
        description="Compare two serialized ego_map JSON graph files for temporal differences."
    )
    parser.add_argument("graph_a", type=Path, help="Path to earlier .json graph (t1)")
    parser.add_argument("graph_b", type=Path, help="Path to later .json graph (t2)")
    parser.add_argument(
        "--displacement-threshold",
        type=float,
        default=0.05,
        help="Minimum Euclidean displacement (meters) to flag a node as moved (default: 0.05).",
    )
    parser.add_argument(
        "--float-tolerance",
        type=float,
        default=1e-6,
        help="Tolerance for numeric differences in the generic attribute comparison (default: 1e-6).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the full machine-readable JSON diff.",
    )
    args = parser.parse_args()

    graph_a = load_json_graph(args.graph_a)
    graph_b = load_json_graph(args.graph_b)

    diff = compare_json_graphs(
        graph_a,
        graph_b,
        displacement_threshold=args.displacement_threshold,
        float_tolerance=args.float_tolerance,
    )
    print_report(diff)

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(diff, f, indent=2)
        print(f"\nFull JSON diff written to {args.output_json}")


if __name__ == "__main__":
    main()