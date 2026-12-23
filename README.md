# ivf

Thread-safe, pure-Crystal vector indexes backed by [`algo-cr/vector-distance`](https://github.com/algo-cr/vector-distance): exact Flat, 8-bit Scalar Quantization (SQ8), Inverted File Flat (IVF-Flat), and Inverted File Product Quantization (IVF-PQ).

## Features

- **`Ivf::FlatIndex`** — Exact brute-force nearest-neighbor baseline (100% recall ground truth) across all `Ivf::Metric` (`VectorDistance::Metric`) metrics: `Cosine`, `L2`, `DotProduct` (`InnerProduct`), `L1` (`Manhattan`), `Hamming`, and `Chebyshev`.
- **`Ivf::ScalarQuantizedIndex` (`Ivf::Sq8Index`)** — 8-bit per-dimension affine scalar quantization (4× compression vs `Float32`) delegating to `VectorDistance::ScalarQuantizer` with asymmetric full-precision query evaluation and lazy auto-training.
- **`Ivf::IvfFlatIndex`** — Inverted File index with k-means++ Voronoi cell partitioning, L2 Voronoi assignment for accurate `DotProduct` MIPS, configurable `nlist` / `nprobe`, predicate filtering, and lazy auto-training.
- **`Ivf::IvfPqIndex`** — Inverted File with residual Product Quantization (`r = x - centroid(x)`) delegating codebook training, encoding, and Asymmetric Distance Computation (ADC) lookup tables to `VectorDistance::ProductQuantizer`.
- **Thread-Safe** — All indexes guard concurrent access with `Sync::RWLock` for safe multi-fiber parallelism under `-Dexecution_context`.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  ivf:
    github: algo-cr/ivf
    branch: main
```

## Usage

```crystal
require "ivf"

# Exact brute-force baseline
flat = Ivf::FlatIndex.new(metric: Ivf::Metric::Cosine)
flat.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32])
flat.search([0.9_f32, 0.1_f32, 0.0_f32, 0.0_f32], 5)

# 8-bit Scalar Quantized index (4x memory compression)
sq8 = Ivf::Sq8Index.new(metric: Ivf::Metric::Cosine)
sq8.train(vectors)
vectors.each_with_index { |v, i| sq8.add(i.to_i64, v) }
sq8.search(query, 10)

# Inverted File Flat index
ivf = Ivf::IvfFlatIndex.new(metric: Ivf::Metric::Cosine, nlist: 16, nprobe: 4)
ivf.train(vectors)
vectors.each_with_index { |v, i| ivf.add(i.to_i64, v) }
ivf.search(query, 10) { |id| id.even? }

# Inverted File with Residual Product Quantization (IVF-PQ + ADC)
ivf_pq = Ivf::IvfPqIndex.new(metric: Ivf::Metric::Cosine, nlist: 16, nprobe: 4, m: 16, ksub: 64)
ivf_pq.train(vectors)
vectors.each_with_index { |v, i| ivf_pq.add(i.to_i64, v) }
ivf_pq.search(query, 10)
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
