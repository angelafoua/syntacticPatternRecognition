# Metrics & Evaluation

This document describes how the pipeline evaluates clustering quality, the metrics computed, and how to interpret the results.

## Overview

When a ground truth file is provided via `--truth-file`, the pipeline computes pair-based entity resolution metrics after clustering. Results are written to `<output>/_metrics/` as both `metrics.json` (machine-readable) and `metrics.log` (human-readable).

## Enabling Metrics

```bash
python run_pipeline.py \
    --input data.csv \
    --output ./output \
    --truth-file truth.txt \
    --ref-id-column 0
```

- `--truth-file`: Path to the ground truth file (CSV with at least two columns: reference ID and truth cluster ID)
- `--ref-id-column`: Column index in the truth file containing the reference ID (default: 0)

## Truth File Format

The truth file is a CSV/TSV with pairs mapping record reference IDs to their true cluster IDs:

```
refID,truthID
rec-001,cluster-A
rec-002,cluster-A
rec-003,cluster-B
rec-004,cluster-B
rec-005,cluster-B
```

Records sharing the same `truthID` are considered true duplicates.

## Pair-Based Metrics

The pipeline evaluates at the **pair level**, not the cluster level. This is the standard approach in entity resolution literature and enables comparison across systems.

### Definitions

Given predicted clusters P and truth clusters T:

- **True Positive (TP)**: A pair of records that are linked in both P and T
- **False Positive (FP)**: A pair linked in P but not in T
- **False Negative (FN)**: A pair linked in T but not in P

### Computation

For each intersection of a predicted cluster p_i and a truth cluster t_j:

```
intersection_size = |p_i ∩ t_j|
TP contribution  = intersection_size * (intersection_size - 1) / 2
```

Total pairs in predicted clusters:
```
predicted_pairs = sum over all p_i: |p_i| * (|p_i| - 1) / 2
```

Total pairs in truth clusters:
```
truth_pairs = sum over all t_j: |t_j| * (|t_j| - 1) / 2
```

### Formulas

```
Precision = TP / predicted_pairs
Recall    = TP / truth_pairs
F1        = 2 * Precision * Recall / (Precision + Recall)
```

### Interpretation

| Metric | High Value Means | Low Value Means |
|--------|-----------------|-----------------|
| **Precision** | Few false links — clusters are pure | Many unrelated records lumped together |
| **Recall** | Few missed links — true duplicates are found | Many true duplicates in separate clusters |
| **F1** | Good balance of precision and recall | Poor overall quality |

Typical tuning tradeoffs:
- **Lower `eps` / higher `tau`**: Tighter clusters, higher precision, lower recall
- **Higher `eps` / lower `tau`**: Looser clusters, higher recall, lower precision
- **More blocking keys**: Higher recall (more candidate pairs), potentially lower precision
- **Smaller `max_block_size`**: Higher precision (fewer spurious comparisons), potentially lower recall

## Cluster Cohesion

Independent of ground truth, each cluster gets a **cohesion score** measuring internal homogeneity:

```
cohesion = 1 - clamp(
    stddev(length / 64) + stddev(digit_ratio) + stddev(alpha_ratio),
    0, 1
)
```

- **Cohesion near 1.0**: Members have similar syntactic profiles (lengths, digit ratios, alpha ratios)
- **Cohesion near 0.0**: Members are syntactically diverse (likely a bad cluster)

Use `--min-cluster-cohesion` to filter low-quality clusters (default: 0.0, disabled).

## Output Files

### metrics.json

```json
{
  "precision": 0.923,
  "recall": 0.871,
  "f1": 0.896,
  "true_positives": 4521,
  "false_positives": 379,
  "false_negatives": 671,
  "predicted_pairs": 4900,
  "truth_pairs": 5192,
  "predicted_clusters": 312,
  "truth_clusters": 298,
  "timing": {
    "flatten_sec": 2.1,
    "normalize_sec": 0.8,
    "features_sec": 3.4,
    "blocking_sec": 1.2,
    "clustering_sec": 15.7,
    "merge_sec": 4.3,
    "quality_sec": 0.5,
    "metrics_sec": 1.8,
    "total_sec": 29.8
  }
}
```

### metrics.log

Human-readable summary with the same information formatted for quick review.

## Size Distribution Analysis

The metrics module also computes size distributions for both predicted and truth clusters, enabling comparison:

- Are predicted clusters systematically larger or smaller than truth clusters?
- Is there a long tail of singleton clusters (missed merges)?
- Are there outlier mega-clusters (over-merging)?

## Performance Benchmarking

### Timing

Every pipeline stage is individually timed. The `timing` section in `metrics.json` shows seconds elapsed per stage, useful for identifying bottlenecks.

### Typical Bottlenecks

| Stage | When It's Slow | Mitigation |
|-------|---------------|------------|
| Clustering | Large blocks, high `cluster_sample_cap` | Lower `max_block_size`, lower `cluster_sample_cap` |
| Merge (CC) | Many edges, slow convergence | Reduce `eps` or increase `tau` to produce fewer edges |
| ARCS refinement | Deep recursion, large blocks | Set `arcs_max_recursion_depth=0`, increase `arcs_tau` |
| Metrics | Large truth file | Ensure truth file IDs match input reference IDs |

### Scaling Characteristics

| Dataset Size | Expected Behavior |
|-------------|-------------------|
| < 100K records | Runs locally in minutes; local union-find merge |
| 100K - 10M records | Local Spark cluster; may switch to distributed CC |
| 10M - 1B records | EMR Serverless; distributed CC with checkpointing |
| > 1B records | EMR Serverless with tuned partitions and checkpoint to S3 |

## Sample Datasets and Ground Truth

The repository includes sample datasets for testing:

| File | Description | Size |
|------|-------------|------|
| `S1G.txt` | Person records (name, address, SSN) | 4 KB |
| `S48Music.csv` | Music metadata | 2.1 MB |
| `S49Music.csv` | Music metadata (larger) | 23 MB |
| `sampleS21_3.5mil.txt` | Large-scale test sample | 3.5M records |
| `truthABCgoodDQ.txt` | Ground truth (high quality) | 13 MB |
| `truthABCpoorDQ.txt` | Ground truth (poor quality, more noise) | 3.9 MB |

The "good" and "poor" quality truth files test pipeline robustness under different data quality conditions.
