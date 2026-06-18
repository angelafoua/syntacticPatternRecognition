# Syntactic Pattern Recognition

A schema-free, distributed entity resolution pipeline built on PySpark. It identifies duplicate or similar records across massive datasets using purely syntactic (character-level) pattern analysis — no domain knowledge or column semantics required.

## Key Features

- **Schema-free**: Works on any tabular data (CSV, TSV, Parquet, text) without assumptions about column meaning
- **Billion-scale**: Designed for datasets with billions of records via distributed Spark processing
- **Multi-key blocking**: Five independent blocking keys reduce the global O(n^2) comparison problem to manageable local blocks
- **Dual clustering**: Choose between DBSCAN (distance-based) or ARCS (graph-based) clustering per block
- **Adaptive merge**: Automatically selects local union-find or distributed small-star/large-star connected components based on data size
- **Pair-based metrics**: Precision, recall, and F1 evaluation against ground truth

## Pipeline Stages

```
Input -> Flatten -> Normalize -> Feature Extraction -> Blocking -> Block Filtering
  -> Clustering (DBSCAN or ARCS) -> Connected Components -> Aggregation -> Quality Filtering
  -> Metrics (optional)
```

1. **Input Reading** — Read CSV/TSV/Parquet/text with stable record IDs
2. **Flattening** — Explode wide rows into (record_id, col_index, value) cells
3. **Normalization** — Lowercase, collapse whitespace, strip non-printable characters
4. **Feature Extraction** — 10 numeric features (length, digit/alpha/symbol ratios, entropy, etc.) and 2 pattern signatures per cell
5. **Multi-Key Blocking** — Generate 5 blocking keys (prefix, pattern hash, compact pattern, length bucket, token count)
6. **Block Filtering** — Drop blocks that are too small or too large
7. **Clustering** — DBSCAN with chunked distance matrices, or ARCS with weighted graph refinement
8. **Connected Components** — Local union-find (< 5M edges) or distributed small-star/large-star
9. **Aggregation & Filtering** — Compute cluster cohesion, filter by size and quality
10. **Metrics** — Pair-based precision/recall/F1 against a truth file

## Quick Start

### Prerequisites

- Python 3.6+
- PySpark 3.x
- NumPy
- Pandas

### Running Locally

```bash
# DBSCAN clustering (default)
python run_pipeline.py \
    --input S1G.txt \
    --output ./output \
    --format csv \
    --eps 0.3

# ARCS clustering with metrics
python run_pipeline.py \
    --input S1G.txt \
    --output ./output \
    --clustering-method arcs \
    --arcs-tau 0.2 \
    --truth-file truthABCgoodDQ.txt
```

### Running on AWS EMR Serverless

See [scripts/emr_serverless/README.md](scripts/emr_serverless/README.md) for deployment instructions.

## Project Structure

```
syntacticPatternRecognition/
├── pipeline/                   # Core Python package
│   ├── config.py               # PipelineConfig dataclass (50+ parameters)
│   ├── pipeline.py             # End-to-end orchestrator
│   ├── flatten.py              # Input parsing & cell explosion
│   ├── normalize.py            # Lexical normalization
│   ├── features.py             # Syntactic feature extraction (Pandas UDF)
│   ├── blocking.py             # Multi-key blocking & block filtering
│   ├── clustering.py           # DBSCAN per-block clustering
│   ├── clustering_arcs.py      # ARCS graph-based clustering
│   ├── merge.py                # Distributed connected components
│   ├── quality.py              # Cluster aggregation & filtering
│   └── metrics.py              # Pair-based ER metrics
├── tests/                      # Unit tests
│   ├── test_clustering.py      # DBSCAN & edge construction tests
│   └── test_features.py        # Feature extraction tests
├── scripts/
│   └── emr_serverless/         # AWS EMR Serverless deployment
├── docs/                       # Documentation
│   ├── design.md               # Architecture & design decisions
│   ├── metrics.md              # Metrics & evaluation guide
│   └── configuration.md        # Full configuration reference
├── run_pipeline.py             # CLI entry point
├── S1G.txt, S8P.txt, ...       # Sample datasets
└── truthABCgoodDQ.txt, ...     # Ground truth files
```

## Configuration

The pipeline is controlled via `PipelineConfig` with 50+ parameters. Key groups:

| Group | Key Parameters | Defaults |
|-------|---------------|----------|
| Normalization | `lowercase`, `min_value_length`, `max_value_length` | `True`, `2`, `512` |
| Blocking | `prefix_len`, `min_block_size`, `max_block_size` | `3`, `2`, `50000` |
| DBSCAN | `dbscan_eps`, `dbscan_min_samples`, `cluster_sample_cap` | `0.35`, `2`, `5000` |
| ARCS | `arcs_tau`, `arcs_weighting`, `arcs_top_k` | `0.2`, `idf`, `3` |
| Merge | `merge_strategy`, `merge_local_edge_limit` | `auto`, `5000000` |
| Quality | `min_cluster_size`, `min_cluster_cohesion` | `2`, `0.0` |

See [docs/configuration.md](docs/configuration.md) for the full reference.

## Testing

```bash
pytest tests/
```

## Documentation

- [Design & Architecture](docs/design.md)
- [Metrics & Evaluation](docs/metrics.md)
- [Configuration Reference](docs/configuration.md)

## License

All rights reserved.
