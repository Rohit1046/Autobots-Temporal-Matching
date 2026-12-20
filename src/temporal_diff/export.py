#!/usr/bin/env python3
"""
File serializes an ego_map LayeredDiGraph .pkl file into plain JSON.
Requires access to the ego_map codebase to read the LayeredDiGraph structure.
"""

import argparse
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Set

HEAVY_KEYS = {"image", "depth", "rgb", "pointcloud", "points", "ranges"}
MAX_INLINE_ARRAY_SIZE = 64


def _array_size(obj: Any) -> int:
    """Return the number of elements in a provided NumPy array or PyTorch tensor, or 0 for failure."""
    
    #try using size
    size = getattr(obj, "size", None)
    if isinstance(size, int):
        return size
    
    #try using numel, for torch tensors
    if hasattr(obj, "numel"):
        numel = getattr(obj, "numel", None)
        try:
            if callable(numel):
                return obj.numel()
        except Exception:
            pass
    
    #try multiplying dimensions of object
    if hasattr(obj, "shape"):
        shape = getattr(obj, "shape", None)
        try:
            if shape is not None:
                n = 1
                for i in obj.shape:
                    n *= int(i)
                return n
        except Exception:
            return 0
        
    return 0


def _array_to_list(obj: Any) -> Any:
    "Convert any array or tensor to a list"
    
    if hasattr(obj, "detach") and callable(getattr(obj, "detach")):
        obj = obj.detach()
    
    if hasattr(obj, "cpu") and callable(getattr(obj, "cpu")):
        obj = obj.cpu()
    
    return obj.tolist()


def _object_state(obj: Any) -> Optional[Dict[str, Any]]:
    """Collect state of the object and return it. Return none if not possible."""
    found = hasattr(obj, "__dict__")
    state: Dict[str, Any] = dict(vars(obj)) if found else {}

    for klass in type(obj).__mro__:
        slots = getattr(klass, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)

        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            attr_name = name
            if name.startswith("__") and not name.endswith("__"):
                attr_name = f"_{klass.__name__.lstrip('_')}{name}"
            found = True
            if hasattr(obj, attr_name):
                state[name] = getattr(obj, attr_name)

    return state if found else None


def make_json_safe(obj: Any, drop_heavy: bool = True, key_name: str = "", _stack: Optional[Set[int]] = None, 
                   ) -> Any:
    """Recursively convert objects intojson-serializable values.
    Non-finite floats (NaN, +/-Infinity) become None so the output is strict JSON.
    """
    
    # Deal with floats and any primitive types
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj

    # Handle raw bytes
    if isinstance(obj, (bytes, bytearray)):
        return {"_omitted_bytes": True, "length": len(obj)}

    # Handle NumPy arrays / torch tensors 
    if hasattr(obj, "tolist") and hasattr(obj, "shape"):
        shape = tuple(obj.shape)
        size = _array_size(obj)
        # Keep small arrays; omit large images/scans
        if drop_heavy and (key_name in HEAVY_KEYS or size > MAX_INLINE_ARRAY_SIZE):
            return {
                "_omitted_array": True,
                "shape": list(shape),
                "dtype": str(getattr(obj, "dtype", "unknown")),
            }
        return make_json_safe(_array_to_list(obj), drop_heavy=drop_heavy, _stack=_stack)

    # Handle NumPy scalars
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return make_json_safe(obj.item(), drop_heavy=drop_heavy, _stack=_stack)
        except Exception:
            return str(obj)

    # Everything below contains self references
    if _stack is None:
        _stack = set()
        
    # ensure object is not already in stack to avoid infinite recursion
    oid = id(obj)
    if oid in _stack:
        return {"_omitted_cycle": True, "type": type(obj).__name__}
    
    # add object to stack to track recursion
    _stack.add(oid)
    try:
        #Handle dictionaries
        if isinstance(obj, dict):
            return {
                str(k): make_json_safe(
                    v, drop_heavy=drop_heavy, key_name=str(k), _stack=_stack
                )
                for k, v in obj.items()
            }

        # Handle lists and tuples
        if isinstance(obj, (list, tuple)):
            if drop_heavy and key_name in HEAVY_KEYS and len(obj) > MAX_INLINE_ARRAY_SIZE:
                return {"_omitted_list": True, "length": len(obj)}
            # key_name is passed down so heavy-key handling also applies to nested items
            return [
                make_json_safe(v, drop_heavy=drop_heavy, key_name=key_name, _stack=_stack)
                for v in obj
            ]
            
        #Handle frozen sets
        if isinstance(obj, (set, frozenset)):
            return sorted(
                [make_json_safe(v, drop_heavy=drop_heavy, _stack=_stack) for v in obj],
                key=str,
            )

        # Fallback for custom packet objects (__dict__ and/or __slots__)
        state = _object_state(obj)
        if state is not None:
            return make_json_safe(state, drop_heavy=drop_heavy, _stack=_stack)

        return str(obj)
    finally:
        # remove object from stack so other recursive calls can continue
        _stack.discard(oid)


def export_graph_to_json(pkl_path: Path, json_path: Path, drop_heavy: bool = True) -> None:
    """Load a pickled ego_map graph and write its nodes, edges, and metadata into a JSON file.

    Args:
        pkl_path: Path to the pickled graph file.
        json_path: Destination path for the JSON output.
        drop_heavy: Whether to omit large arrays and heavy-key payloads.
    """
    
    #Load the pickled graph from the path
    with open(pkl_path, "rb") as f:
        graph = pickle.load(f)

    #Collect each node and their attributes, while converting them into JSON safe objects
    nodes_out = []
    for node_id, attrs in graph.nodes(data=True):
        nodes_out.append(
            {
                "id": str(node_id),
                "layer": str(graph.get_layer(node_id)),
                "attrs": make_json_safe(attrs, drop_heavy=drop_heavy),
            }
        )

    #Collect edges in the same manner as the nodes
    edges_out = []
    for src, dst, attrs in graph.edges(data=True):
        edges_out.append(
            {
                "source": str(src),
                "target": str(dst),
                "attrs": make_json_safe(attrs, drop_heavy=drop_heavy),
            }
        )

    #Create a dictionary containing the nodes, edges, and relevant metadata
    payload = {
        "metadata": {
            "source_file": pkl_path.name,
            "num_nodes": graph.number_of_nodes(),
            "num_edges": graph.number_of_edges(),
            "layers": sorted(str(layer) for layer in graph.layer_to_nodes),
        },
        "nodes": nodes_out,
        "edges": edges_out,
    }

    #Write the dictionary to the specified path as a JSON file
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


def main() -> None:
    #sets up command line interface for the script
    parser = argparse.ArgumentParser(
        description="Export an ego_map LayeredDiGraph .pkl file to plain JSON."
    )
    parser.add_argument("input_pkl", type=Path, help="Path to input .pkl file")
    parser.add_argument("output_json", type=Path, help="Path to output .json file")
    parser.add_argument(
        "--repo-path",
        type=Path,
        default=None,
        help="Optional path to ego_map repository root for unpickling.",
    )
    parser.add_argument(
        "--keep-heavy-payloads",
        action="store_true",
        help="Include large arrays/images instead of summarizing them.",
    )
    args = parser.parse_args()

    if args.repo_path is not None:
        sys.path.insert(0, str(args.repo_path.resolve()))

    export_graph_to_json(
        args.input_pkl,
        args.output_json,
        drop_heavy=not args.keep_heavy_payloads,
    )
    print(f"Exported {args.input_pkl} -> {args.output_json}")


if __name__ == "__main__":
    main()