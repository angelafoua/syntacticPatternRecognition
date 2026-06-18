# Design & Architecture

This document describes the architecture, algorithms, and key design decisions behind the Syntactic Pattern Recognition entity resolution pipeline.

## Overview

The system is a distributed entity resolution pipeline that identifies duplicate records across large datasets. It operates entirely on syntactic (character-level) patterns — no semantic understanding, no column type inference, no external knowledge bases.

The core insight: records describing the same entity tend to share syntactic patterns (similar lengths, digit ratios, character distributions) even when the content differs due to typos, abbreviations, or formatting variations.

## Architecture

### Data Flow

```
                    ┌──────────┐
                    │  Input   │  CSV / TSV / Parquet / Text
                    └────┬─────┘
                         │
                    ┌────▼─────┐
                    │ Flatten  │  Wide rows → (record_id, col_index, value) cells
                    └────┬─────┘
                         │
                    ┌────▼──────┐
                    │ Normalize │  Lowercase, strip, collapse whitespace
                    └────┬──────┘
                         │
                    ┌────▼──────────┐
                    │   Features    │  10 numeric + 2 pattern signatures per cell
                    └────┬──────────┘
                         │
                    ┌────▼──────────┐
                    │   Blocking    │  5 independent keys → co-locate similar cells
                    └────┬──────────┘
                         │
                    ┌────▼──────────┐
                    │  Clustering   │  DBSCAN or ARCS per block
                    └────┬──────────┘
                         │
                    ┌────▼──────────┐
                    │    Merge      │  Connected components across blocks
                    └────┬──────────┘
                         │
                    ┌────▼──────────┐
                    │   Quality     │  Cohesion filtering
                    └────┬──────────┘
                         │
                    ┌────▼──────────┐
                    │   Metrics     │  Precision / Recall / F1 (optional)
                    └────┬──────────┘
                         │
                    ┌────▼──────┐
                    │  Output   │  Parquet or JSON clusters
                    └───────────┘
```

### Spark Execution Model

Each stage maps to Spark transformations:

| Stage | Spark Pattern | Shuffles |
|-------|--------------|----------|
| Flatten | `flatMap` | 1 |
| Normalize | `withColumn` (map-only) | 0 |
| Features | `applyInPandas` (Pandas UDF) | 0 |
| Blocking | `explode` + `groupBy` | 1 |
| Block filter | `groupBy` + broadcast join | 1 |
| Clustering | `applyInPandas` per block | 0 |
| Merge (CC) | Iterative `join` + `groupBy` | O(log n) |
| Quality | `filter` | 0 |
| Metrics | `join` | 1-2 |

Strategic `persist()` + `count()` calls between stages force materialization and prevent Spark from replaying the entire DAG.

## Core Algorithms

### Feature Extraction

Each cell value produces 12 features computed via a vectorized Pandas UDF:

**Numeric features (10):**

| Feature | Description | Scale Factor |
|---------|-------------|-------------|
| `length` | Character count of normalized value | 64.0 (after log1p) |
| `digit_ratio` | Fraction of digit characters | 1.0 |
| `alpha_ratio` | Fraction of alphabetic characters | 1.0 |
| `symbol_ratio` | Fraction of non-alnum, non-space characters | 1.0 |
| `space_ratio` | Fraction of whitespace characters | 1.0 |
| `token_count` | Number of tokens (split on `[\s\-_/.,;:|]+`) | 8.0 |
| `unique_chars` | Number of distinct characters | 32.0 |
| `upper_ratio` | Fraction of uppercase among letters | 1.0 |
| `vowel_ratio` | Fraction of vowels among letters | 1.0 |
| `entropy` | Shannon entropy of character distribution | 6.0 |

**Pattern signatures (2):**
- `pattern`: Replace digits with `9`, letters with `A`, keep spaces and punctuation verbatim. Example: `"John-123"` becomes `"AAAA-999"`.
- `pattern_compact`: Collapse adjacent identical pattern characters. Example: `"AAAA-999"` becomes `"A-9"`.

Feature scales are fixed (not learned from data), which eliminates a statistics pass over the dataset.

### Multi-Key Blocking

Five independent blocking keys ensure that similar records land in at least one common block:

| Key | Computation | Captures |
|-----|------------|----------|
| `PFX_*` | First 3 characters of normalized value | Common prefixes |
| `PAT_*` | `CRC32(pattern) % 10,000` | Structural similarity |
| `CPT_*` | `CRC32(pattern_compact) % 10,000` | Compressed structure |
| `LEN_*` | Bucketed length (15 bucket edges) | Length similarity |
| `TOK_*` | `min(token_count, 32)` | Token count similarity |

Each cell emits up to 5 rows (one per key). Two cells sharing any single key are placed in the same block, providing redundancy against any one key being too coarse or too fine.

Blocks outside the size range `[min_block_size, max_block_size]` are filtered. Oversized blocks would cause O(n^2) comparisons within the block; singleton cells in oversized blocks are still output as singletons.

### DBSCAN Clustering

Custom implementation without sklearn dependency, optimized for memory:

1. **Feature scaling**: Apply fixed scales from the table above
2. **Chunked distance computation**: Process 256 rows at a time to avoid O(n^2 * d) memory
   - Cache squared norms once
   - Compute Euclidean distances per chunk
   - Build boolean adjacency matrix (distance < eps)
3. **Core point identification**: Points with >= `min_samples` neighbors
4. **BFS cluster expansion**: Starting from core points, expand clusters through reachable core points
5. **Star edges**: Each cluster emits edges from every member to the anchor (minimum record_id)

For blocks exceeding `cluster_sample_cap` (default 5,000), a random subsample is clustered first. Remaining points are assigned to their nearest cluster via 1-nearest-neighbor lookup.

### ARCS Graph Clustering

An alternative clustering method based on weighted graph construction:

1. **Block refinement** (optional, recursive):
   - `refine_blocks`: Discover sub-blocks via co-occurring keys within member sets
   - `merge_blocks`: Deduplicate blocks with identical member sets
   - `purge_subset_blocks`: Remove blocks that are strict subsets of other blocks

2. **Top-k filtering**: Each record keeps only its k=3 smallest blocks (most specific)

3. **Edge weight accumulation**: For each pair of records sharing a block:
   - **Uniform weighting**: `1 / |block_size|`
   - **IDF weighting**: `log(N / |block_size|) / |block_size|` — rarer blocks contribute more
   - Sum weights across all shared blocks

4. **Thresholding**: Keep edges where accumulated weight >= `tau` (default 0.2)

### Connected Components (Merge)

Three strategies, auto-selected based on edge count:

**Local Union-Find** (< 5M edges):
- Collect all edges to the driver
- Pure Python union-find with path compression and union by rank
- Fast O(n * alpha(n)) but limited by driver memory

**Small-Star / Large-Star** (>= 5M edges):
- Distributed algorithm from Kiveris et al., SIGMOD 2014
- Converges in O(log n) iterations
- Each iteration:
  1. **Large-star**: For each node u, attach neighbors > u to min(neighbors union {u})
  2. **Small-star**: For each node u, attach neighbors <= u to min(neighbors <= u)
  3. **Symmetrize**: Ensure undirected edges
- **Lineage truncation**: Every iteration, checkpoint the edge DataFrame (to S3 or local disk) to prevent Spark's logical plan from growing unboundedly
- **Fixed-point detection**: Stop when edge count stabilizes between iterations

## Design Decisions

### Why Schema-Free?

Entity resolution systems typically require schema mapping (declaring which columns are names, addresses, etc.). This pipeline deliberately avoids schema assumptions:

- Works on any tabular data without configuration
- No training data or learned models required
- Syntactic patterns are surprisingly discriminative: a 9-digit field with specific digit/alpha ratios is likely an SSN regardless of column name

The tradeoff is lower precision on datasets where semantic understanding would help (e.g., distinguishing "John Smith" at two different addresses).

### Why Fixed Feature Scales?

Learned scales (e.g., from StandardScaler) require a statistics pass over the data. Fixed scales:

- Eliminate a full-data scan
- Are deterministic across runs
- Work well in practice because the features have known natural ranges (ratios are 0-1, entropy is 0-6, etc.)

### Why Five Blocking Keys?

A single blocking key risks either:
- **Too coarse**: Huge blocks with O(n^2) comparisons
- **Too fine**: True matches in different blocks (missed pairs)

Five independent keys provide redundancy. A true match only needs to share one key to be compared. The probability of two similar records sharing zero keys across five independent schemes is very low.

### Why Chunked DBSCAN?

Standard DBSCAN computes a full n x n distance matrix. For a block of 5,000 cells with 10 features:
- Full matrix: 5000^2 * 8 bytes = 200 MB per block
- Chunked (256 rows): 256 * 5000 * 8 bytes = ~10 MB per chunk

The chunked approach processes 256 rows at a time, building the adjacency matrix incrementally. Peak memory drops from O(n^2) to O(chunk_size * n).

### Why Two Clustering Methods?

- **DBSCAN**: Simpler, well-understood, good for datasets where distance in feature space correlates with entity similarity
- **ARCS**: Better for datasets where block co-occurrence is more informative than feature distance. The recursive refinement and IDF weighting can discover finer-grained structure

### Why Adaptive Connected Components?

- **Local union-find**: 10-100x faster for small graphs (< 5M edges) because it avoids Spark shuffle overhead
- **Small-star/large-star**: Required for large graphs where collecting edges to the driver would cause OOM

The auto strategy checks edge count after clustering and selects accordingly.

### Lineage Truncation

Spark's lazy evaluation builds a logical plan that grows with each iteration of connected components. Without truncation, the driver eventually runs out of memory just tracking the plan (even though the data fits). Checkpointing every iteration resets the plan to a single scan node.

## Complexity Analysis

| Stage | Time Complexity | Space Complexity |
|-------|----------------|-----------------|
| Flatten | O(n * c) | O(n * c) |
| Normalize | O(n) | O(n) |
| Features | O(n) | O(n) |
| Blocking | O(n * k), k=5 | O(n * k) |
| DBSCAN (per block) | O(b^2 * d), b=block_size, d=10 | O(chunk * b) |
| ARCS (per block) | O(b^2) | O(b^2) |
| CC (local) | O(e * alpha(n)) | O(e) on driver |
| CC (distributed) | O(e * log(n)) | O(e) distributed |

Where n = total cells, c = columns per record, b = block size, e = total edges, d = feature dimensions.

The blocking stage is the key to scalability: it converts the global O(n^2) problem into sum-of-O(b^2) local problems, where b << n.
