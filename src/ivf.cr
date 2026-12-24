require "vector-distance"

# Thread-safe, pure-Crystal vector indexes backed by `VectorDistance`.
#
# Provides four complementary nearest-neighbor index structures sharing a
# consistent `add` / `delete` / `search` API across all `Ivf::Metric`
# distance metrics (`Cosine`, `L2`, `DotProduct`, `L1`, `Hamming`, `Chebyshev`):
#
# - `FlatIndex` — Exact brute-force nearest-neighbor search (100% recall ground truth).
# - `ScalarQuantizedIndex` (aliased as `Sq8Index`) — 8-bit per-dimension affine
#   scalar quantization (4x vector memory compression vs `Float32`).
# - `IvfFlatIndex` — Inverted File index partitioning vectors into `nlist`
#   k-means++ Voronoi cells and probing `nprobe` cells per query.
# - `IvfPqIndex` — Inverted File with residual Product Quantization (`m`-byte
#   PQ codes per vector) and Asymmetric Distance Computation (ADC).
#
# All indexes guard concurrent reads and writes with `Sync::RWLock` for safe
# multi-fiber parallelism (including `-Dexecution_context`). Search methods
# return `Array({Int64, Float64})` sorted ascending by `{distance, id}` (smaller
# distance is closer; `Metric::DotProduct` returns the negated inner product).
#
# ```
# require "ivf"
#
# rng = Random.new(42)
# vectors = Array.new(64) { Array.new(16) { rng.next_float.to_f32 } }
# query = vectors[0]
#
# index = Ivf::IvfFlatIndex.new(metric: Ivf::Metric::Cosine, nlist: 8, nprobe: 4)
# index.train(vectors)
# vectors.each_with_index { |vec, i| index.add(i.to_i64, vec) }
#
# hits = index.search(query, 5)
# hits.first[0] # => 0_i64
# ```
module Ivf
  # Current version of the `ivf` shard.
  VERSION = "1.0.0"

  # Base exception class re-exported from `VectorDistance` for quantizer and
  # distance-computation errors.
  alias Error = VectorDistance::Error

  # Distance / similarity metric enum re-exported from `VectorDistance`
  # (`Cosine`, `L2`, `DotProduct` / `InnerProduct`, `L1` / `Manhattan`,
  # `Hamming`, and `Chebyshev`).
  alias Metric = VectorDistance::Metric
end

require "./ivf/indexes"
