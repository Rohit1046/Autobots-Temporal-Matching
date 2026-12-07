# Autobots Temporal Matching

Command-line tools for exporting serialized `ego_map` graphs and comparing two
graph snapshots over time. The comparison reports changes to nodes, edges,
attributes, and spatial positions.

## Requirements

- Python 3.8 or newer
- No third-party runtime dependencies
- To export pickle files, the Python classes used to create those files must be
  importable. Use `--repo-path` to add the `ego_map` repository to the import
  path when needed.

## Install

From the repository root, install the project and its command-line tools:

```bash
python -m pip install -e .
```

## Usage

### 1. Export a pickle graph to JSON

```bash
temporal-diff-export examples/sample_graph_t1.pkl sample_graph_t1.json \
  --repo-path /path/to/ego_map
```

`--repo-path` is optional if the pickle's classes are already importable. By
default, large arrays and payloads under keys such as `image`, `depth`, and
`pointcloud` are summarized rather than copied into JSON. Add
`--keep-heavy-payloads` to retain them.

> **Warning:** Only export pickle files from sources you trust. Loading a pickle
> can execute code.

### 2. Compare two JSON snapshots

```bash
temporal-diff sample_graph_t1.json sample_graph_t2.json \
  --output-json diff_report.json
```

The command prints a readable summary and optionally writes the full diff as
JSON with `--output-json`. Node matching uses canonical node identifiers
within each layer; edges are compared by relation and endpoints. The default
displacement threshold is `0.05` meters, and the default tolerance for generic
numeric attribute comparisons is `1e-6`. Override them with
`--displacement-threshold` and `--float-tolerance`.

### 3. Format the diff as Markdown

```bash
temporal-diff-report diff_report.json --output temporal_diff_report.md
```

If `--output` is omitted, the report is written to
`temporal_diff_report.md` in the current directory.

## Sample data

- `sample_graph_t1.json` and `sample_graph_t2.json` are JSON snapshots that can
  be compared directly.
- `examples/` contains sample pickle files for testing the export workflow.

For example, compare the included JSON snapshots:

```bash
temporal-diff sample_graph_t1.json sample_graph_t2.json \
  --output-json diff_report.json
temporal-diff-report diff_report.json
```