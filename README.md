# Autobots Temporal Matching

Command-line tools for exporting serialized `ego_map` graphs and comparing two
graph snapshots over time. The comparison reports changes to nodes, edges,
attributes, and spatial positions.

## Requirements

- Python 3.8 or newer
- To export pickle files, the Python classes used to create those files must be
  importable. Use `--repo-path` to add the `ego_map` repository to the import
  path.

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
This will export both pickle files, compare the resulting JSON graphs, and create a Markdown report. 

You can also run the script directly without tinstalling the command: 
```bash
python3 src/temporal_diff/pipeline.py \
  examples/sample_graph_t1.pkl examples/sample_graph_t2.pkl \
  --repo-path /path/to/ego_map \
  --output-dir results
```

## Sample data

- `sample_graph_t1.json` and `sample_graph_t2.json` are JSON snapshots that can
  be compared directly.
- `examples/` contains sample pickle files for testing the export workflow.
