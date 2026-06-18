# Configuration Reference

Complete reference for all pipeline configuration parameters. Parameters are set via CLI arguments to `run_pipeline.py` or programmatically via the `PipelineConfig` dataclass.

## Input / Output

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `input_path` | `--input` | (required) | Path to input data (local or S3) |
| `output_path` | `--output` | (required) | Path to write results |
| `input_format` | `--format` | `csv` | Input format: `csv`, `tsv`, `text`, `parquet` |
| `input_has_header` | `--header` | `False` | Whether input file has a header row |
| `output_format` | `--output-format` | `parquet` | Output format: `parquet` or `json` |
| `skip_leading_columns` | `--skip-leading-columns` | `0` | Number of leading columns to skip (e.g., existing ID columns) |
| `text_split_regex` | `--text-split-regex` | `\t` | Regex to split text-format input into columns |

## Normalization

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `lowercase` | `--lowercase` / `--no-lowercase` | `True` | Convert values to lowercase |
| `collapse_whitespace` | `--collapse-whitespace` | `True` | Replace runs of whitespace with a single space |
| `strip_non_printable` | `--strip-non-printable` | `True` | Remove non-printable characters |
| `min_value_length` | `--min-value-length` | `2` | Discard values shorter than this |
| `max_value_length` | `--max-value-length` | `512` | Truncate values longer than this |

## Blocking

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `prefix_len` | `--prefix-len` | `3` | Number of leading characters for prefix blocking key |
| `pattern_hash_buckets` | `--pattern-hash-buckets` | `10000` | Modulus for pattern CRC32 hash |
| `length_bucket_edges` | `--length-bucket-edges` | `(1,2,3,4,5,8,12,16,24,32,48,64,96,128,256)` | Bucket boundaries for length-based blocking |
| `emit_prefix_key` | `--emit-prefix-key` | `True` | Enable prefix blocking key |
| `emit_pattern_key` | `--emit-pattern-key` | `True` | Enable pattern hash blocking key |
| `emit_compact_pattern_key` | `--emit-compact-pattern-key` | `True` | Enable compact pattern blocking key |
| `emit_length_key` | `--emit-length-key` | `True` | Enable length bucket blocking key |
| `emit_token_key` | `--emit-token-key` | `True` | Enable token count blocking key |
| `min_block_size` | `--min-block-size` | `2` | Minimum block size (smaller blocks dropped) |
| `max_block_size` | `--max-block-size` | `50000` | Maximum block size (larger blocks dropped) |

## Clustering (General)

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `clustering_method` | `--clustering-method` | `dbscan` | Clustering algorithm: `dbscan` or `arcs` |

## DBSCAN Clustering

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `dbscan_eps` | `--eps` | `0.35` | Maximum distance between two samples to be considered neighbors |
| `dbscan_min_samples` | `--min-samples` | `2` | Minimum points to form a core point |
| `cluster_sample_cap` | `--cluster-sample-cap` | `5000` | Subsample blocks larger than this; assign remaining via 1-NN |

## ARCS Clustering

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `arcs_weighting` | `--arcs-weighting` | `idf` | Edge weight scheme: `uniform` or `idf` |
| `arcs_tau` | `--arcs-tau` | `0.2` | Edge weight threshold for keeping an edge |
| `arcs_top_k` | `--arcs-top-k` | `3` | Keep each record's top-k smallest blocks |
| `arcs_min_intra_freq` | `--arcs-min-intra-freq` | `2` | Minimum co-occurrence frequency for refined sub-blocks |
| `arcs_max_recursion_depth` | `--arcs-max-recursion-depth` | `0` | Recursive refinement depth (0 = no refinement) |
| `arcs_do_merge` | `--arcs-do-merge` | `True` | Enable block deduplication during refinement |
| `arcs_do_purge` | `--arcs-do-purge` | `True` | Enable subset-block purging during refinement |
| `arcs_max_block_pair_cost` | `--arcs-max-block-pair-cost` | `100000` | Maximum pair cost per block (compute guardrail) |

## Connected Components (Merge)

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `merge_strategy` | `--merge-strategy` | `auto` | Strategy: `auto`, `local`, or `starstar` |
| `merge_local_edge_limit` | `--merge-local-edge-limit` | `5000000` | Edge count threshold for auto strategy to switch from local to distributed |
| `cc_max_iterations` | `--cc-max-iterations` | `12` | Maximum iterations for distributed connected components |
| `checkpoint_dir` | `--checkpoint-dir` | `None` | Directory for CC lineage truncation checkpoints (S3 or local) |

## Quality Filtering

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `min_cluster_size` | `--min-cluster-size` | `2` | Minimum cluster size (smaller clusters dropped) |
| `max_cluster_size` | `--max-cluster-size` | `1000000` | Maximum cluster size (larger clusters dropped) |
| `min_cluster_cohesion` | `--min-cluster-cohesion` | `0.0` | Minimum cohesion score (0.0 = disabled) |

## Metrics

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `metrics_enabled` | `--metrics` / `--no-metrics` | `True` (when truth file provided) | Enable metrics computation |
| `truth_file` | `--truth-file` | `None` | Path to ground truth file |
| `ref_id_column` | `--ref-id-column` | `0` | Column index in truth file containing the reference ID |

## Spark Tuning

| Parameter | CLI Flag | Default | Description |
|-----------|----------|---------|-------------|
| `shuffle_partitions` | `--shuffle-partitions` | `200` | Number of Spark shuffle partitions |

## Usage Examples

### Minimal run

```bash
python run_pipeline.py --input data.csv --output ./results
```

### High-precision configuration

Tighter clustering for fewer false positives:

```bash
python run_pipeline.py \
    --input data.csv \
    --output ./results \
    --eps 0.2 \
    --min-samples 3 \
    --min-cluster-cohesion 0.5 \
    --max-block-size 10000
```

### High-recall configuration

Looser clustering to catch more true duplicates:

```bash
python run_pipeline.py \
    --input data.csv \
    --output ./results \
    --eps 0.5 \
    --min-samples 2 \
    --max-block-size 100000
```

### ARCS with refinement

```bash
python run_pipeline.py \
    --input data.csv \
    --output ./results \
    --clustering-method arcs \
    --arcs-weighting idf \
    --arcs-tau 0.15 \
    --arcs-max-recursion-depth 2
```

### Large-scale run on EMR

```bash
python run_pipeline.py \
    --input s3://bucket/data.parquet \
    --output s3://bucket/results \
    --format parquet \
    --merge-strategy starstar \
    --checkpoint-dir s3://bucket/checkpoints \
    --shuffle-partitions 2000 \
    --truth-file s3://bucket/truth.csv
```
