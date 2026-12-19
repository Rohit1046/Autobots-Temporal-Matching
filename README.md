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

### Run the whole workflow from two pickle files

```bash
temporal-diff-run examples/sample_graph_t1.pkl examples/sample_graph_t2.pkl \
  --repo-path /path/to/ego_map \
  --output-dir results
```

This exports both pickle files, compares the resulting JSON graphs, and creates
a Markdown report. The output directory contains `before_sample_graph_t1.json`,
`after_sample_graph_t2.json`, `diff_report.json`, and
`temporal_diff_report.md`. Omit `--repo-path` if the pickle classes are already
importable. Only run this workflow on pickle files from sources you trust;
loading a pickle can execute code.

If you prefer to run the script directly from the source tree without
installing the command:

```bash
python3 src/temporal_diff/pipeline.py \
  examples/sample_graph_t1.pkl examples/sample_graph_t2.pkl \
  --repo-path /path/to/ego_map \
  --output-dir results
```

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
python3 src/temporal_diff/report.py diff_report.json
```

This writes the Markdown report to `temporal_diff_report.md`. Change the
destination with `--output`, for example:

```bash
python3 src/temporal_diff/report.py diff_report.json --output summary.md
```

After installing the project, you can also run the command as
`temporal-diff-report diff_report.json`.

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