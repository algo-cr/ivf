# ivf

Thread-safe, pure-Crystal vector indexes backed by [`algo-cr/vector-distance`](https://github.com/algo-cr/vector-distance): exact Flat, 8-bit Scalar Quantization (SQ8), Inverted File Flat (IVF-Flat), and Inverted File Product Quantization (IVF-PQ).

## Features

- **`Ivf::FlatIndex`** — Exact brute-force nearest-neighbor baseline (100% recall ground truth) across all `Ivf::Metric` (`VectorDistance::Metric`) metrics: `Cosine`, `L2`, `DotProduct` (`InnerProduct`), `L1` (`Manhattan`), `Hamming`, and `Chebyshev`.
- **`Ivf::ScalarQuantizedIndex` (`Ivf::Sq8Index`)** — 8-bit per-dimension affine scalar quantization (4× vector memory compression vs `Float32`) delegating to `VectorDistance::ScalarQuantizer`, with algebraic SIMD query evaluation and lazy auto-training.
- **`Ivf::IvfFlatIndex`** — Inverted File index with k-means++ Voronoi cell partitioning, L2 Voronoi assignment for accurate `DotProduct` MIPS, configurable `nlist` / `nprobe` (plus per-query `nprobe` overrides), predicate filtering, and lazy auto-training.
- **`Ivf::IvfPqIndex`** — Inverted File with residual Product Quantization (`r = x - centroid(x)`) delegating codebook training, encoding, and Asymmetric Distance Computation (ADC) lookup tables to `VectorDistance::ProductQuantizer`.
- **Thread-Safe** — All indexes guard concurrent access with `Sync::RWLock` and lock-free scratch pooling for safe multi-fiber parallelism under `-Dexecution_context`.

## Index Comparison

| Index | Storage per Vector | Recall | Training | Best For |
| --- | --- | --- | --- | --- |
| `Ivf::FlatIndex` | `4 * dim` bytes (`Float32`) | 100% exact | None | Ground-truth recall evaluation, small datasets |
| `Ivf::Sq8Index` (`ScalarQuantizedIndex`) | `dim` bytes (`Int8`, 4× smaller) | High (~95–99%) | Explicit or lazy on 1st search | Memory-constrained exact-scan workloads |
| `Ivf::IvfFlatIndex` | `4 * dim` bytes (`Float32`) | Tunable via `nprobe` (100% at `nprobe >= nlist`) | Explicit or lazy at `size >= nlist` | Fast sub-linear ANN with exact distances |
| `Ivf::IvfPqIndex` | `m` bytes (`UInt8`, `4 * dim / m`× smaller) | Tunable via `nprobe`, `m`, `ksub` | Explicit or lazy at `size >= nlist` | Large-scale, low-memory ANN search |

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  ivf:
    github: algo-cr/ivf
    version: ~> 1.0.0
```

Then run `shards install`.

## Usage

All indexes share a consistent `add` / `delete` / `search` API and return `Array({Int64, Float64})` sorted ascending by `{distance, id}` (for `Ivf::Metric::DotProduct`, distances are negated inner products so smaller values are closer).

```crystal
require "ivf"

# Generate 128 sample 32-dimensional vectors and a query vector
rng = Random.new(42)
vectors = Array.new(128) { Array.new(32) { rng.next_float.to_f32 } }
query = vectors[0]

# Exact brute-force baseline
flat = Ivf::FlatIndex.new(metric: Ivf::Metric::Cosine)
vectors.each_with_index { |v, i| flat.add(i.to_i64, v) }
flat_hits = flat.search(query, 5)
puts "Flat top-1: #{flat_hits.first}"

# 8-bit Scalar Quantized index (4x memory compression)
sq8 = Ivf::Sq8Index.new(metric: Ivf::Metric::Cosine)
sq8.train(vectors)
vectors.each_with_index { |v, i| sq8.add(i.to_i64, v) }
sq8_hits = sq8.search(query, 10)
puts "SQ8 top-1: #{sq8_hits.first} (#{sq8.memory_bytes} bytes)"

# Inverted File Flat index with per-query nprobe override and predicate filtering
ivf = Ivf::IvfFlatIndex.new(metric: Ivf::Metric::Cosine, nlist: 16, nprobe: 4)
ivf.train(vectors)
vectors.each_with_index { |v, i| ivf.add(i.to_i64, v) }
ivf_hits = ivf.search(query, 10, nprobe: 8) { |id| id.even? }
puts "IVF-Flat filtered top-1: #{ivf_hits.first}"

# Inverted File with Residual Product Quantization (IVF-PQ + ADC)
# Note: vector dimension (32) must be evenly divisible by m (16).
ivf_pq = Ivf::IvfPqIndex.new(metric: Ivf::Metric::Cosine, nlist: 16, nprobe: 4, m: 16, ksub: 64)
ivf_pq.train(vectors)
vectors.each_with_index { |v, i| ivf_pq.add(i.to_i64, v) }
pq_hits = ivf_pq.search(query, 10)
puts "IVF-PQ top-1: #{pq_hits.first} (#{ivf_pq.memory_bytes} bytes)"
```

## Development & Benchmarks

```sh
crystal tool format --check src spec bench
crystal spec --verbose
crystal spec -Dexecution_context --verbose
crystal build --release -Dexecution_context bench/benchmark.cr -o /tmp/ivf_bench
/tmp/ivf_bench
/tmp/ivf_bench --json
```

## License

MIT — see [LICENSE](LICENSE).
