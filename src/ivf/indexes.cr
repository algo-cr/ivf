require "math"
require "random"
require "sync"

module Ivf
  # Shared reusable top-k max-heap keeping the `k` smallest `{id, distance}` pairs.
  private class TopKCollector
    @buf : Pointer({Int64, Float64})
    @size : Int32
    @cap : Int32
    @k : Int32
    @worst : Float64

    def initialize(initial_cap : Int32 = 32)
      @cap = Math.max(16, initial_cap)
      @buf = Pointer({Int64, Float64}).malloc(@cap)
      @size = 0
      @k = 0
      @worst = Float64::INFINITY
    end

    @[AlwaysInline]
    def reset(k : Int32) : Nil
      @k = k
      @size = 0
      @worst = Float64::INFINITY
      if k > @cap
        @cap = Math.max(@cap << 1, k)
        @buf = @buf.realloc(@cap)
      end
    end

    @[AlwaysInline]
    def worst_dist : Float64
      @worst
    end

    @[AlwaysInline]
    def full? : Bool
      @size >= @k
    end

    @[AlwaysInline]
    def consider(id : Int64, dist : Float64) : Nil
      if @size < @k
        idx = @size
        @buf[idx] = {id, dist}
        @size = idx + 1
        sift_up(idx)
        @worst = @buf[0][1] if @size == @k
      elsif dist < @worst || (dist == @worst && id < @buf[0][0])
        @buf[0] = {id, dist}
        sift_down(0)
        @worst = @buf[0][1]
      end
    end

    # Extracts results into a fresh `Array({Int64, Float64})` sorted ascending by `{dist, id}`.
    def finish : Array({Int64, Float64})
      n = @size
      return [] of {Int64, Float64} if n == 0
      # In-place heapsort of the max-heap into ascending `{dist, id}` order.
      ptr = @buf
      i = n - 1
      while i > 0
        top = ptr[0]
        last = ptr[i]
        ptr[i] = top
        sift_down_item(ptr, last, 0, i)
        i -= 1
      end
      Array({Int64, Float64}).new(n) { |idx| ptr[idx] }
    end

    @[AlwaysInline]
    private def worse?(a : {Int64, Float64}, b : {Int64, Float64}) : Bool
      a[1] > b[1] || (a[1] == b[1] && a[0] > b[0])
    end

    @[AlwaysInline]
    private def sift_up(idx : Int32) : Nil
      ptr = @buf
      item = ptr[idx]
      while idx > 0
        parent = (idx - 1) >> 1
        p_item = ptr[parent]
        break unless worse?(item, p_item)
        ptr[idx] = p_item
        idx = parent
      end
      ptr[idx] = item
    end

    @[AlwaysInline]
    private def sift_down(idx : Int32) : Nil
      sift_down_item(@buf, @buf[idx], idx, @size)
    end

    @[AlwaysInline]
    private def sift_down_item(ptr : Pointer({Int64, Float64}), item : {Int64, Float64}, idx : Int32, n : Int32) : Nil
      half = n >> 1
      while idx < half
        left = (idx << 1) + 1
        right = left + 1
        worst = left
        worst_item = ptr[left]
        if right < n
          r_item = ptr[right]
          if worse?(r_item, worst_item)
            worst = right
            worst_item = r_item
          end
        end
        break unless worse?(worst_item, item)
        ptr[idx] = worst_item
        idx = worst
      end
      ptr[idx] = item
    end
  end

  # Shared low-level SIMD vector utilities for all IVF indexes.
  private module SimdHelpers
    # Normalizes `src` into `dst`, returning `true` if `src` has zero norm.
    @[AlwaysInline]
    def self.copy_normalized_checked(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Bool
      norm_sq = VectorDistance.norm_sq_f32_ptr(src, n).to_f64
      if norm_sq <= 0.0
        dst.clear(n)
        return true
      end
      inv = (1.0 / Math.sqrt(norm_sq)).to_f32
      i = 0
      {% if flag?(:aarch64) %}
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          inv_bits = inv.unsafe_as(UInt32)
          asm(
            "dup v4.4s, ${0:w}\n" \
            "mov x9, $1\n" \
            "mov x10, $2\n" \
            "mov x11, $3\n" \
            "1:\n" \
            "ldp q0, q1, [x9], #32\n" \
            "ldp q2, q3, [x9], #32\n" \
            "subs x11, x11, #1\n" \
            "fmul v0.4s, v0.4s, v4.4s\n" \
            "fmul v1.4s, v1.4s, v4.4s\n" \
            "fmul v2.4s, v2.4s, v4.4s\n" \
            "fmul v3.4s, v3.4s, v4.4s\n" \
            "stp q0, q1, [x10], #32\n" \
            "stp q2, q3, [x10], #32\n" \
            "b.ne 1b\n"
                  :
: "r"(inv_bits), "r"(src), "r"(dst), "r"(iters)
                  : "x9", "x10", "x11", "v0", "v1", "v2", "v3", "v4", "cc", "memory"
          )
          i = limit16
        end
      {% end %}
      while i < n
        dst[i] = src[i] * inv
        i += 1
      end
      false
    end

    @[AlwaysInline]
    def self.copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
      copy_normalized_checked(src, dst, n)
    end

    # Computes `dst[i] = a[i] + b[i]` for `n` Float32s using 16-wide NEON loads/stores.
    @[AlwaysInline]
    def self.add_f32_ptrs(a : Pointer(Float32), b : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
      i = 0
      {% if flag?(:aarch64) %}
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "mov x9, $0\n" \
            "mov x10, $1\n" \
            "mov x11, $2\n" \
            "mov x12, $3\n" \
            "1:\n" \
            "ldp q0, q1, [x9], #32\n" \
            "ldp q2, q3, [x10], #32\n" \
            "ldp q4, q5, [x9], #32\n" \
            "ldp q6, q7, [x10], #32\n" \
            "subs x12, x12, #1\n" \
            "fadd v0.4s, v0.4s, v2.4s\n" \
            "fadd v1.4s, v1.4s, v3.4s\n" \
            "fadd v4.4s, v4.4s, v6.4s\n" \
            "fadd v5.4s, v5.4s, v7.4s\n" \
            "stp q0, q1, [x11], #32\n" \
            "stp q4, q5, [x11], #32\n" \
            "b.ne 1b\n"
                  :
: "r"(a), "r"(b), "r"(dst), "r"(iters)
                  : "x9", "x10", "x11", "x12",
                    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory"
          )
          i = limit16
        end
      {% end %}
      while i < n
        dst[i] = a[i] + b[i]
        i += 1
      end
    end

    # Scales `buf[i] *= scale` in place using 16-wide NEON.
    @[AlwaysInline]
    def self.scale_f32_in_place(buf : Pointer(Float32), scale : Float32, n : Int32) : Nil
      i = 0
      {% if flag?(:aarch64) %}
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          s_bits = scale.unsafe_as(UInt32)
          asm(
            "dup v4.4s, ${0:w}\n" \
            "mov x9, $1\n" \
            "mov x10, $2\n" \
            "1:\n" \
            "ldp q0, q1, [x9]\n" \
            "ldp q2, q3, [x9, #32]\n" \
            "subs x10, x10, #1\n" \
            "fmul v0.4s, v0.4s, v4.4s\n" \
            "fmul v1.4s, v1.4s, v4.4s\n" \
            "fmul v2.4s, v2.4s, v4.4s\n" \
            "fmul v3.4s, v3.4s, v4.4s\n" \
            "stp q0, q1, [x9], #32\n" \
            "stp q2, q3, [x9], #32\n" \
            "b.ne 1b\n"
                  :
: "r"(s_bits), "r"(buf), "r"(iters)
                  : "x9", "x10", "v0", "v1", "v2", "v3", "v4", "cc", "memory"
          )
          i = limit16
        end
      {% end %}
      while i < n
        buf[i] = buf[i] * scale
        i += 1
      end
    end

    # Computes `dst[i] = a[i] - b[i]` for `n` Float32s.
    @[AlwaysInline]
    def self.sub_f32_ptrs(a : Pointer(Float32), b : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
      i = 0
      {% if flag?(:aarch64) %}
        limit16 = n & ~15
        if limit16 > 0
          iters = (limit16 >> 4).to_u64
          asm(
            "mov x9, $0\n" \
            "mov x10, $1\n" \
            "mov x11, $2\n" \
            "mov x12, $3\n" \
            "1:\n" \
            "ldp q0, q1, [x9], #32\n" \
            "ldp q2, q3, [x10], #32\n" \
            "ldp q4, q5, [x9], #32\n" \
            "ldp q6, q7, [x10], #32\n" \
            "subs x12, x12, #1\n" \
            "fsub v0.4s, v0.4s, v2.4s\n" \
            "fsub v1.4s, v1.4s, v3.4s\n" \
            "fsub v4.4s, v4.4s, v6.4s\n" \
            "fsub v5.4s, v5.4s, v7.4s\n" \
            "stp q0, q1, [x11], #32\n" \
            "stp q4, q5, [x11], #32\n" \
            "b.ne 1b\n"
                  :
: "r"(a), "r"(b), "r"(dst), "r"(iters)
                  : "x9", "x10", "x11", "x12",
                    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory"
          )
          i = limit16
        end
      {% end %}
      while i < n
        dst[i] = a[i] - b[i]
        i += 1
      end
    end

    # Batched 4-way nearest centroid lookup (returns centroid index minimizing L2 squared).
    @[AlwaysInline]
    def self.nearest_centroid_l2(vptr : Pointer(Float32), cptr : Pointer(Float32), k : Int32, dim : Int32) : Int32
      best_c = 0
      best_d = Float32::INFINITY
      c = 0
      limit4 = k & ~3
      while c < limit4
        d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(
          vptr,
          cptr + c.to_i64 * dim,
          cptr + (c + 1).to_i64 * dim,
          cptr + (c + 2).to_i64 * dim,
          cptr + (c + 3).to_i64 * dim,
          dim,
        )
        if d0 < best_d
          best_d = d0
          best_c = c
        end
        if d1 < best_d
          best_d = d1
          best_c = c + 1
        end
        if d2 < best_d
          best_d = d2
          best_c = c + 2
        end
        if d3 < best_d
          best_d = d3
          best_c = c + 3
        end
        c += 4
      end
      while c < k
        d = VectorDistance.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * dim, dim)
        if d < best_d
          best_d = d
          best_c = c
        end
        c += 1
      end
      best_c
    end

    # Partial selection: moves the `top_n` smallest `{cid, dist}` pairs to `buf[0...top_n]`
    # sorted ascending by `dist` (O(n * top_n) with zero allocations).
    @[AlwaysInline]
    def self.select_top_centroids(buf : Pointer({Int32, Float32}), n : Int32, top_n : Int32) : Nil
      i = 0
      while i < top_n
        best = i
        best_d = buf[i][1]
        j = i + 1
        while j < n
          dj = buf[j][1]
          if dj < best_d
            best_d = dj
            best = j
          end
          j += 1
        end
        if best != i
          tmp = buf[i]
          buf[i] = buf[best]
          buf[best] = tmp
        end
        i += 1
      end
    end
  end

  # Exact brute-force nearest-neighbor vector index (100% recall ground-truth
  # baseline for recall evaluation and small-to-medium datasets).
  #
  # Stores `Float32` vectors in a contiguous buffer (L2-normalized on insert
  # when using `Metric::Cosine`) and uses 4-way batched SIMD scans for `Cosine`,
  # `L2`, and `DotProduct`, alongside exact kernels for `L1`, `Hamming`, and
  # `Chebyshev`. All operations are thread-safe via `Sync::RWLock`.
  #
  # ```
  # require "ivf"
  #
  # flat = Ivf::FlatIndex.new(metric: Ivf::Metric::Cosine)
  # flat.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32])
  # flat.add(2_i64, [0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32])
  #
  # hits = flat.search([0.9_f32, 0.1_f32, 0.0_f32, 0.0_f32], 1)
  # hits.first[0] # => 1_i64
  # ```
  class FlatIndex
    private class FlatScratch
      getter query_buf : Pointer(Float32)
      getter query_dim : Int32
      getter collector : TopKCollector

      def initialize
        @query_buf = Pointer(Float32).null
        @query_dim = 0
        @collector = TopKCollector.new(32)
      end

      @[AlwaysInline]
      def ensure_dim(dim : Int32) : Nil
        if dim > @query_dim
          @query_buf = @query_buf.null? ? Pointer(Float32).malloc(dim) : @query_buf.realloc(dim)
          @query_dim = dim
        end
      end
    end

    # Distance / similarity metric used by this index.
    getter metric : Metric

    # Dimensionality of indexed vectors, or `nil` until the first vector is added.
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @pool_mutex = Sync::Mutex.new
    @scratch_slots : Array(FlatScratch)
    @scratch_free_mask : Atomic(UInt64)

    @dim : Int32 = 0
    @ids : Array(Int64)
    @id_to_slot : Hash(Int64, Int32)
    @vec_cap : Int32 = 0
    @vec_buf : Pointer(Float32) = Pointer(Float32).null

    # Creates an empty exact brute-force index using *metric*.
    def initialize(@metric : Metric = Metric::Cosine)
      @ids = [] of Int64
      @id_to_slot = {} of Int64 => Int32
      @dimension = nil
      @scratch_slots = [FlatScratch.new]
      @scratch_free_mask = Atomic(UInt64).new(1_u64)
    end

    # Returns the number of vectors currently stored in the index.
    def size : Int32
      @lock.read { @ids.size }
    end

    # Returns `true` if the index contains no vectors.
    def empty? : Bool
      size == 0
    end

    # Returns `true` if a vector with the given *id* is present in the index.
    def contains?(id : Int64) : Bool
      @lock.read { @id_to_slot.has_key?(id) }
    end

    # Inserts or overwrites (upserts) the vector associated with *id*.
    #
    # The first inserted vector establishes `#dimension` for the index. When
    # `#metric` is `Metric::Cosine`, the stored copy is L2-normalized.
    #
    # Raises `ArgumentError` if *vector* is empty, contains non-finite values
    # (`NaN` or `Infinity`), or does not match the index's `#dimension`.
    def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
      src_ptr = vector.to_unsafe
      src_len = vector.size
      raise ArgumentError.new("Cannot insert an empty vector into FlatIndex") if src_len == 0
      VectorDistance.validate_finite!(src_ptr, src_len)

      @lock.write do
        if @dim == 0
          @dim = src_len
          @dimension = src_len
        elsif src_len != @dim
          raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{src_len}")
        end

        slot = if existing = @id_to_slot[id]?
                 existing
               else
                 s = @ids.size
                 ensure_capacity(s + 1)
                 @ids << id
                 @id_to_slot[id] = s
                 s
               end

        dst = @vec_buf + slot.to_i64 * @dim
        if @metric.cosine?
          SimdHelpers.copy_normalized(src_ptr, dst, @dim)
        else
          dst.copy_from(src_ptr, @dim)
        end
      end
    end

    # Removes the vector with the given *id* in O(1) swap-remove time.
    #
    # Returns `true` if the vector existed and was removed, or `false` otherwise.
    def delete(id : Int64) : Bool
      @lock.write do
        slot = @id_to_slot.delete(id)
        return false unless slot
        last = @ids.size - 1
        if slot != last
          moved_id = @ids[last]
          @ids[slot] = moved_id
          @id_to_slot[moved_id] = slot
          (@vec_buf + slot.to_i64 * @dim).copy_from(@vec_buf + last.to_i64 * @dim, @dim)
        end
        @ids.pop
        true
      end
    end

    # Searches for up to *k* exact nearest neighbors to *query*.
    #
    # Returns an array of `{id, distance}` tuples sorted ascending by
    # `{distance, id}` (for `Metric::DotProduct`, distances are negated inner
    # products so smaller values indicate higher similarity). Returns an empty
    # array when `k <= 0` or the index is empty.
    #
    # Raises `ArgumentError` if *query* contains non-finite values or does not
    # match the index's `#dimension`.
    def search(query : Array(Float32) | Slice(Float32), k : Int32) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      @lock.read do
        n = @ids.size
        return [] of {Int64, Float64} if n == 0
        dim = @dim
        unless query.size == dim
          raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
        end

        scratch, slot_idx = acquire_scratch
        begin
          qptr = if @metric.cosine?
                   scratch.ensure_dim(dim)
                   SimdHelpers.copy_normalized(query.to_unsafe, scratch.query_buf, dim)
                   scratch.query_buf
                 else
                   query.to_unsafe
                 end

          collector = scratch.collector
          collector.reset(Math.min(k, n))
          ids_ptr = @ids.to_unsafe
          vbuf = @vec_buf

          case @metric
          when Metric::Cosine
            scan_cosine_unfiltered(qptr, vbuf, ids_ptr, n, dim, collector)
          when Metric::L2
            scan_l2_unfiltered(qptr, vbuf, ids_ptr, n, dim, collector)
          when Metric::DotProduct
            scan_dot_unfiltered(qptr, vbuf, ids_ptr, n, dim, collector)
          else
            i = 0
            while i < n
              collector.consider(ids_ptr[i], metric_distance_ptrs(qptr, vbuf + i.to_i64 * dim, dim))
              i += 1
            end
          end

          collector.finish
        ensure
          release_scratch(slot_idx)
        end
      end
    end

    # Searches for up to *k* exact nearest neighbors to *query* whose IDs
    # satisfy *filter*.
    #
    # The block is evaluated for each indexed ID before computing its distance.
    # Returns `{id, distance}` tuples sorted ascending by `{distance, id}`, or
    # an empty array when `k <= 0` or the index is empty.
    #
    # Raises `ArgumentError` if *query* contains non-finite values or does not
    # match the index's `#dimension`.
    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      &filter : Int64 -> Bool
    ) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      @lock.read do
        n = @ids.size
        return [] of {Int64, Float64} if n == 0
        dim = @dim
        unless query.size == dim
          raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
        end

        scratch, slot_idx = acquire_scratch
        begin
          qptr = if @metric.cosine?
                   scratch.ensure_dim(dim)
                   SimdHelpers.copy_normalized(query.to_unsafe, scratch.query_buf, dim)
                   scratch.query_buf
                 else
                   query.to_unsafe
                 end

          collector = scratch.collector
          collector.reset(Math.min(k, n))
          ids_ptr = @ids.to_unsafe
          vbuf = @vec_buf

          i = 0
          while i < n
            id = ids_ptr[i]
            if yield id
              d = metric_distance_ptrs(qptr, vbuf + i.to_i64 * dim, dim)
              collector.consider(id, d)
            end
            i += 1
          end

          collector.finish
        ensure
          release_scratch(slot_idx)
        end
      end
    end

    @[AlwaysInline]
    private def scan_cosine_unfiltered(
      qptr : Pointer(Float32),
      vbuf : Pointer(Float32),
      ids_ptr : Pointer(Int64),
      n : Int32,
      dim : Int32,
      collector : TopKCollector,
    ) : Nil
      min_dot = -Float32::INFINITY
      i = 0
      limit4 = n & ~3
      stride = dim.to_i64
      vp = vbuf
      while i < limit4
        s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(qptr, vp, vp + stride, vp + (stride << 1), vp + stride * 3, dim)
        if s0 >= min_dot
          collector.consider(ids_ptr[i], (1.0 - s0.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s1 >= min_dot
          collector.consider(ids_ptr[i + 1], (1.0 - s1.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s2 >= min_dot
          collector.consider(ids_ptr[i + 2], (1.0 - s2.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s3 >= min_dot
          collector.consider(ids_ptr[i + 3], (1.0 - s3.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        vp += stride << 2
        i += 4
      end
      while i < n
        s = VectorDistance.dot_product_f32_ptr(qptr, vp, dim)
        if s >= min_dot
          collector.consider(ids_ptr[i], (1.0 - s.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        vp += stride
        i += 1
      end
    end

    @[AlwaysInline]
    private def scan_l2_unfiltered(
      qptr : Pointer(Float32),
      vbuf : Pointer(Float32),
      ids_ptr : Pointer(Int64),
      n : Int32,
      dim : Int32,
      collector : TopKCollector,
    ) : Nil
      max_sq = Float32::INFINITY
      i = 0
      limit4 = n & ~3
      stride = dim.to_i64
      vp = vbuf
      while i < limit4
        d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(qptr, vp, vp + stride, vp + (stride << 1), vp + stride * 3, dim)
        if d0 <= max_sq
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, d0.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        if d1 <= max_sq
          collector.consider(ids_ptr[i + 1], Math.sqrt(Math.max(0.0, d1.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        if d2 <= max_sq
          collector.consider(ids_ptr[i + 2], Math.sqrt(Math.max(0.0, d2.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        if d3 <= max_sq
          collector.consider(ids_ptr[i + 3], Math.sqrt(Math.max(0.0, d3.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        vp += stride << 2
        i += 4
      end
      while i < n
        d = VectorDistance.l2_squared_f32_ptr(qptr, vp, dim)
        if d <= max_sq
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, d.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        vp += stride
        i += 1
      end
    end

    @[AlwaysInline]
    private def scan_dot_unfiltered(
      qptr : Pointer(Float32),
      vbuf : Pointer(Float32),
      ids_ptr : Pointer(Int64),
      n : Int32,
      dim : Int32,
      collector : TopKCollector,
    ) : Nil
      min_dot = -Float32::INFINITY
      i = 0
      limit4 = n & ~3
      stride = dim.to_i64
      vp = vbuf
      while i < limit4
        s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(qptr, vp, vp + stride, vp + (stride << 1), vp + stride * 3, dim)
        if s0 >= min_dot
          collector.consider(ids_ptr[i], -s0.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s1 >= min_dot
          collector.consider(ids_ptr[i + 1], -s1.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s2 >= min_dot
          collector.consider(ids_ptr[i + 2], -s2.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s3 >= min_dot
          collector.consider(ids_ptr[i + 3], -s3.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        vp += stride << 2
        i += 4
      end
      while i < n
        s = VectorDistance.dot_product_f32_ptr(qptr, vp, dim)
        if s >= min_dot
          collector.consider(ids_ptr[i], -s.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        vp += stride
        i += 1
      end
    end

    @[AlwaysInline]
    private def acquire_scratch : {FlatScratch, Int32}
      loop do
        mask = @scratch_free_mask.get(:acquire)
        break if mask == 0_u64
        bit = mask & (0_u64 &- mask)
        idx = bit.trailing_zeros_count.to_i32
        _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
        return {@scratch_slots.to_unsafe[idx], idx} if ok
      end
      acquire_scratch_slow
    end

    @[NoInline]
    private def acquire_scratch_slow : {FlatScratch, Int32}
      @pool_mutex.synchronize do
        mask = @scratch_free_mask.get(:acquire)
        if mask != 0_u64
          bit = mask & (0_u64 &- mask)
          idx = bit.trailing_zeros_count.to_i32
          _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
          return {@scratch_slots.to_unsafe[idx], idx} if ok
        end
        s = FlatScratch.new
        if @scratch_slots.size < 64
          idx = @scratch_slots.size
          @scratch_slots << s
          return {s, idx}
        end
        {s, -1}
      end
    end

    @[AlwaysInline]
    private def release_scratch(slot_idx : Int32) : Nil
      @scratch_free_mask.or(1_u64 << slot_idx, :release) if slot_idx >= 0
    end

    private def ensure_capacity(needed : Int32) : Nil
      return if needed <= @vec_cap
      new_cap = @vec_cap == 0 ? Math.max(256, needed) : Math.max(@vec_cap * 2, needed)
      @vec_buf = @vec_buf.null? ? Pointer(Float32).malloc(new_cap.to_i64 * @dim) : @vec_buf.realloc(new_cap.to_i64 * @dim)
      @vec_cap = new_cap
    end

    @[AlwaysInline]
    private def metric_distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float64
      case @metric
      when Metric::Cosine
        (1.0 - VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64).clamp(0.0, 2.0)
      when Metric::L2
        Math.sqrt(Math.max(0.0, VectorDistance.l2_squared_f32_ptr(a, b, dim).to_f64))
      when Metric::DotProduct
        -VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64
      when Metric::L1
        VectorDistance.l1_distance_f32_ptr(a, b, dim).to_f64
      when Metric::Hamming
        VectorDistance.hamming_distance_f32_ptr(a, b, dim).to_f64
      else
        VectorDistance.chebyshev_distance_f32_ptr(a, b, dim).to_f64
      end
    end
  end

  # 8-bit Scalar Quantized (`SQ8` / `Int8`) vector index achieving 4x memory
  # compression over `Float32` storage with per-dimension affine quantization
  # delegated to `VectorDistance::ScalarQuantizer` and algebraic SIMD query
  # evaluation (`query_base + scale * dot_i16_i8`).
  #
  # Also accessible under the concise alias `Sq8Index`. Vectors may be inserted
  # after an explicit `#train` call, or staged beforehand and lazily auto-trained
  # on the first `#search`. All operations are thread-safe via `Sync::RWLock`.
  #
  # ```
  # require "ivf"
  #
  # rng = Random.new(42)
  # vectors = Array.new(64) { Array.new(16) { rng.next_float.to_f32 } }
  #
  # sq8 = Ivf::Sq8Index.new(metric: Ivf::Metric::Cosine)
  # sq8.train(vectors)
  # vectors.each_with_index { |vec, i| sq8.add(i.to_i64, vec) }
  #
  # hits = sq8.search(vectors[0], 5)
  # hits.first[0]    # => 0_i64
  # sq8.memory_bytes # => 1024_i64
  # ```
  class ScalarQuantizedIndex
    private class Sq8Scratch
      getter query_buf : Pointer(Float32)
      getter q_weights : Pointer(Float32)
      getter q_i16 : Pointer(Int16)
      getter dim : Int32
      getter collector : TopKCollector

      def initialize
        @query_buf = Pointer(Float32).null
        @q_weights = Pointer(Float32).null
        @q_i16 = Pointer(Int16).null
        @dim = 0
        @collector = TopKCollector.new(32)
      end

      @[AlwaysInline]
      def ensure_dim(dim : Int32) : Nil
        if dim > @dim
          @query_buf = @query_buf.null? ? Pointer(Float32).malloc(dim) : @query_buf.realloc(dim)
          @q_weights = @q_weights.null? ? Pointer(Float32).malloc(dim) : @q_weights.realloc(dim)
          @q_i16 = @q_i16.null? ? Pointer(Int16).malloc(dim) : @q_i16.realloc(dim)
          @dim = dim
        end
      end
    end

    # Distance / similarity metric used by this index.
    getter metric : Metric

    # Dimensionality of indexed vectors, or `nil` until `#train` or `#add` establishes it.
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @pool_mutex = Sync::Mutex.new
    @scratch_slots : Array(Sq8Scratch)
    @scratch_free_mask : Atomic(UInt64)

    @dim : Int32 = 0
    @sq : VectorDistance::ScalarQuantizer

    @ids : Array(Int64)
    @id_to_slot : Hash(Int64, Int32)
    @q_cap : Int32 = 0
    @q_buf : Pointer(Int8) = Pointer(Int8).null
    # Per-vector precomputed `sum_d (code[d] * scales[d])^2` for fast L2 algebraic decomposition
    @code_norm_sq : Pointer(Float32) = Pointer(Float32).null
    # Writer-only scratch buffer for normalizing incoming vectors without heap allocation
    @add_buf : Pointer(Float32) = Pointer(Float32).null
    @add_buf_dim : Int32 = 0

    # Staging vectors before `train` is explicitly called (cleared once trained)
    @staging_vecs : Array(Array(Float32))

    # Creates an untrained 8-bit scalar quantized index using *metric*.
    def initialize(@metric : Metric = Metric::Cosine)
      @sq = VectorDistance::ScalarQuantizer.new
      @ids = [] of Int64
      @id_to_slot = {} of Int64 => Int32
      @staging_vecs = [] of Array(Float32)
      @dimension = nil
      @scratch_slots = [Sq8Scratch.new]
      @scratch_free_mask = Atomic(UInt64).new(1_u64)
    end

    # Returns the number of vectors currently stored (or staged) in the index.
    def size : Int32
      @lock.read { @ids.size }
    end

    # Returns `true` if the index contains no vectors.
    def empty? : Bool
      size == 0
    end

    # Returns `true` once quantization parameters have been calibrated via
    # `#train` or lazy auto-training on `#search`.
    def trained? : Bool
      @lock.read { @sq.trained? }
    end

    # Returns `true` if a vector with the given *id* is present in the index.
    def contains?(id : Int64) : Bool
      @lock.read { @id_to_slot.has_key?(id) }
    end

    # Returns the quantized vector payload footprint in bytes
    # (`size * dimension` bytes vs `size * dimension * 4` for raw `Float32`).
    def memory_bytes : Int64
      @lock.read { @ids.size.to_i64 * @dim.to_i64 }
    end

    # Calibrates per-dimension `[min, max]` quantization parameters from *vectors*
    # via `VectorDistance::ScalarQuantizer` and quantizes any previously staged
    # vectors.
    #
    # Raises `ArgumentError` if *vectors* is empty, contains 0-dimensional
    # vectors, contains non-finite values, or has mismatched dimensions.
    def train(vectors : Array(Array(Float32))) : Nil
      raise ArgumentError.new("Cannot train ScalarQuantizedIndex on empty vector set") if vectors.empty?
      first_dim = vectors[0].size
      raise ArgumentError.new("Cannot train ScalarQuantizedIndex on 0-dim vectors") if first_dim == 0
      vectors.each do |v|
        raise ArgumentError.new("Vector dimension mismatch: expected #{first_dim}, got #{v.size}") unless v.size == first_dim
        VectorDistance.validate_finite!(v)
      end

      @lock.write do
        if @dim != 0 && first_dim != @dim
          raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{first_dim}")
        end
        train_unlocked(vectors)
      end
    end

    # Inserts or overwrites (upserts) the vector associated with *id*.
    #
    # If the index is already `#trained?`, *vector* is immediately quantized
    # into 8-bit `Int8` codes; otherwise it is staged in full precision until
    # `#train` is called or the first `#search` triggers lazy auto-training.
    #
    # Raises `ArgumentError` if *vector* is empty, contains non-finite values,
    # or does not match the index's `#dimension`.
    def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
      src_ptr = vector.to_unsafe
      src_len = vector.size
      raise ArgumentError.new("Cannot insert an empty vector into ScalarQuantizedIndex") if src_len == 0
      VectorDistance.validate_finite!(src_ptr, src_len)

      @lock.write do
        if @dim == 0
          @dim = src_len
          @dimension = src_len
        elsif src_len != @dim
          raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{src_len}")
        end

        if @sq.trained?
          enc_src = if @metric.cosine?
                      ensure_add_buf(@dim)
                      SimdHelpers.copy_normalized(src_ptr, @add_buf, @dim)
                      @add_buf
                    else
                      src_ptr
                    end
          slot = if existing = @id_to_slot[id]?
                   existing
                 else
                   s = @ids.size
                   ensure_q_capacity(s + 1)
                   @ids << id
                   @id_to_slot[id] = s
                   s
                 end
          code_dst = @q_buf + slot.to_i64 * @dim
          @sq.encode_into(enc_src, code_dst)
          @code_norm_sq[slot] = compute_code_norm_sq(code_dst, @dim) if @metric.l2?
        else
          normed = Array(Float32).new(@dim, 0.0_f32)
          if @metric.cosine?
            SimdHelpers.copy_normalized(src_ptr, normed.to_unsafe, @dim)
          else
            normed.to_unsafe.copy_from(src_ptr, @dim)
          end
          if existing = @id_to_slot[id]?
            @staging_vecs[existing] = normed
          else
            s = @ids.size
            @ids << id
            @id_to_slot[id] = s
            @staging_vecs << normed
          end
        end
      end
    end

    # Removes the vector with the given *id* in O(1) swap-remove time.
    #
    # Returns `true` if the vector existed and was removed, or `false` otherwise.
    def delete(id : Int64) : Bool
      @lock.write do
        slot = @id_to_slot.delete(id)
        return false unless slot
        last = @ids.size - 1
        if slot != last
          moved_id = @ids[last]
          @ids[slot] = moved_id
          @id_to_slot[moved_id] = slot
          if @sq.trained?
            (@q_buf + slot.to_i64 * @dim).copy_from(@q_buf + last.to_i64 * @dim, @dim)
            @code_norm_sq[slot] = @code_norm_sq[last]
          else
            @staging_vecs[slot] = @staging_vecs[last]
          end
        end
        @ids.pop
        @staging_vecs.pop unless @sq.trained?
        true
      end
    end

    # Searches for up to *k* approximate nearest neighbors to *query* using
    # asymmetric quantized distance evaluation.
    #
    # If the index has not been trained yet and contains staged vectors, this
    # method automatically calibrates the quantizer from the staged vectors
    # before running the search. Returns `{id, distance}` tuples sorted
    # ascending by `{distance, id}`, or an empty array when `k <= 0` or the
    # index is empty.
    #
    # Raises `ArgumentError` if *query* contains non-finite values or does not
    # match the index's `#dimension`.
    def search(query : Array(Float32) | Slice(Float32), k : Int32) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      loop do
        needs_train = false
        result = @lock.read do
          n = @ids.size
          return [] of {Int64, Float64} if n == 0
          dim = @dim
          unless query.size == dim
            raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
          end

          unless @sq.trained?
            needs_train = true
            next nil
          end

          scratch, slot_idx = acquire_scratch
          begin
            scratch.ensure_dim(dim)
            qptr = if @metric.cosine?
                     SimdHelpers.copy_normalized(query.to_unsafe, scratch.query_buf, dim)
                     scratch.query_buf
                   else
                     query.to_unsafe
                   end

            collector = scratch.collector
            collector.reset(Math.min(k, n))
            qbuf = @q_buf
            ids_ptr = @ids.to_unsafe

            case @metric
            when Metric::Cosine
              scan_sq8_cosine_unfiltered(qptr, qbuf, ids_ptr, n, dim, scratch, collector)
            when Metric::DotProduct
              scan_sq8_dot_unfiltered(qptr, qbuf, ids_ptr, n, dim, scratch, collector)
            when Metric::L2
              scan_sq8_l2_unfiltered(qptr, qbuf, ids_ptr, n, dim, scratch, collector)
            else
              offsets_ptr = @sq.offsets.to_unsafe
              scales_ptr = @sq.scales.to_unsafe
              i = 0
              while i < n
                d = asymmetric_other_distance(qptr, qbuf + i.to_i64 * dim, offsets_ptr, scales_ptr, dim)
                collector.consider(ids_ptr[i], d)
                i += 1
              end
            end

            collector.finish
          ensure
            release_scratch(slot_idx)
          end
        end
        return result if result

        if needs_train
          @lock.write do
            if !@sq.trained? && !@staging_vecs.empty?
              train_unlocked(@staging_vecs, already_normalized: true)
            end
          end
        end
      end
    end

    # Searches for up to *k* approximate nearest neighbors to *query* whose IDs
    # satisfy *filter*.
    #
    # Lazily auto-trains from staged vectors if the index is not yet trained.
    # The block is evaluated for each candidate ID before distance computation.
    # Returns `{id, distance}` tuples sorted ascending by `{distance, id}`, or
    # an empty array when `k <= 0` or the index is empty.
    #
    # Raises `ArgumentError` if *query* contains non-finite values or does not
    # match the index's `#dimension`.
    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      &filter : Int64 -> Bool
    ) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      loop do
        needs_train = false
        result = @lock.read do
          n = @ids.size
          return [] of {Int64, Float64} if n == 0
          dim = @dim
          unless query.size == dim
            raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
          end

          unless @sq.trained?
            needs_train = true
            next nil
          end

          scratch, slot_idx = acquire_scratch
          begin
            scratch.ensure_dim(dim)
            qptr = if @metric.cosine?
                     SimdHelpers.copy_normalized(query.to_unsafe, scratch.query_buf, dim)
                     scratch.query_buf
                   else
                     query.to_unsafe
                   end

            collector = scratch.collector
            collector.reset(Math.min(k, n))
            qbuf = @q_buf
            ids_ptr = @ids.to_unsafe
            offsets_ptr = @sq.offsets.to_unsafe
            scales_ptr = @sq.scales.to_unsafe

            if @metric.cosine? || @metric.dot_product?
              query_base = 0.0
              qw = scratch.q_weights
              d = 0
              while d < dim
                qv = qptr[d]
                query_base += qv.to_f64 * offsets_ptr[d].to_f64
                qw[d] = qv * scales_ptr[d]
                d += 1
              end
              i = 0
              while i < n
                id = ids_ptr[i]
                if yield id
                  dot = query_base + VectorDistance::ScalarQuantizer.dot_f32_i8_ptr(qw, qbuf + i.to_i64 * dim, dim).to_f64
                  dist = @metric.cosine? ? (1.0 - dot).clamp(0.0, 2.0) : -dot
                  collector.consider(id, dist)
                end
                i += 1
              end
            elsif @metric.l2?
              i = 0
              while i < n
                id = ids_ptr[i]
                if yield id
                  dist = Math.sqrt(Math.max(0.0, @sq.asymmetric_l2_squared_ptr(qptr, qbuf + i.to_i64 * dim)))
                  collector.consider(id, dist)
                end
                i += 1
              end
            else
              i = 0
              while i < n
                id = ids_ptr[i]
                if yield id
                  dist = asymmetric_other_distance(qptr, qbuf + i.to_i64 * dim, offsets_ptr, scales_ptr, dim)
                  collector.consider(id, dist)
                end
                i += 1
              end
            end

            collector.finish
          ensure
            release_scratch(slot_idx)
          end
        end
        return result if result

        if needs_train
          @lock.write do
            if !@sq.trained? && !@staging_vecs.empty?
              train_unlocked(@staging_vecs, already_normalized: true)
            end
          end
        end
      end
    end

    # Prepares `query_base`, quantized `Int16` query weights `qi16`, and `w_scale` for
    # algebraic SQ8 dot product: `dot(q, decode(c)) ≈ query_base + w_scale * dot_i16_i8(qi16, c)`.
    # Uses 14-bit dynamic range (clamped safely to avoid Int32 overflow at any dimension),
    # preserving full asymmetric SQ8 recall with zero outlier sensitivity.
    @[AlwaysInline]
    private def prepare_dot_query_i16(
      qptr : Pointer(Float32),
      dim : Int32,
      scratch : Sq8Scratch,
    ) : {Float64, Float64}
      offsets_ptr = @sq.offsets.to_unsafe
      scales_ptr = @sq.scales.to_unsafe
      qw = scratch.q_weights
      qi16 = scratch.q_i16

      query_base = 0.0
      max_abs = 0.0_f32
      d = 0
      while d < dim
        qv = qptr[d]
        query_base += qv.to_f64 * offsets_ptr[d].to_f64
        w = qv * scales_ptr[d]
        qw[d] = w
        aw = w.abs
        max_abs = aw if aw > max_abs
        d += 1
      end

      if max_abs <= 0.0_f32
        qi16.clear(dim)
        return {query_base, 0.0}
      end

      # Guarantee |sum(qi16[d] * c[d])| <= dim * qmax * 128 < Int32::MAX (2^31 - 1)
      qmax = dim <= 1024 ? 16383 : Math.max(127, (16_777_215 // Math.max(1, dim)))
      qmax_f = qmax.to_f64
      w_scale = max_abs.to_f64 / qmax_f
      inv = (qmax_f / max_abs.to_f64).to_f32
      d = 0
      while d < dim
        qi16[d] = (qw[d] * inv).round.to_i32.clamp(-qmax, qmax).to_i16
        d += 1
      end
      {query_base, w_scale}
    end

    @[AlwaysInline]
    private def scan_sq8_cosine_unfiltered(
      qptr : Pointer(Float32),
      qbuf : Pointer(Int8),
      ids_ptr : Pointer(Int64),
      n : Int32,
      dim : Int32,
      scratch : Sq8Scratch,
      collector : TopKCollector,
    ) : Nil
      query_base, w_scale = prepare_dot_query_i16(qptr, dim, scratch)
      if w_scale == 0.0
        dist = (1.0 - query_base).clamp(0.0, 2.0)
        i = 0
        while i < n
          collector.consider(ids_ptr[i], dist)
          i += 1
        end
        return
      end

      qi16 = scratch.q_i16
      inv_w_scale = 1.0 / w_scale
      min_idot = Int32::MIN
      i = 0
      limit4 = n & ~3
      stride = dim.to_i64
      cp = qbuf
      while i < limit4
        r0, r1, r2, r3 = VectorDistance::ScalarQuantizer.dot_i16_i8_ptr_x4(
          qi16, cp, cp + stride, cp + (stride << 1), cp + stride * 3, dim
        )
        if r0 >= min_idot
          d0 = (1.0 - (query_base + r0.to_f64 * w_scale)).clamp(0.0, 2.0)
          collector.consider(ids_ptr[i], d0)
          if collector.full?
            min_idot = (((1.0 - collector.worst_dist) - query_base) * inv_w_scale).floor.to_i32
          end
        end
        if r1 >= min_idot
          d1 = (1.0 - (query_base + r1.to_f64 * w_scale)).clamp(0.0, 2.0)
          collector.consider(ids_ptr[i + 1], d1)
          if collector.full?
            min_idot = (((1.0 - collector.worst_dist) - query_base) * inv_w_scale).floor.to_i32
          end
        end
        if r2 >= min_idot
          d2 = (1.0 - (query_base + r2.to_f64 * w_scale)).clamp(0.0, 2.0)
          collector.consider(ids_ptr[i + 2], d2)
          if collector.full?
            min_idot = (((1.0 - collector.worst_dist) - query_base) * inv_w_scale).floor.to_i32
          end
        end
        if r3 >= min_idot
          d3 = (1.0 - (query_base + r3.to_f64 * w_scale)).clamp(0.0, 2.0)
          collector.consider(ids_ptr[i + 3], d3)
          if collector.full?
            min_idot = (((1.0 - collector.worst_dist) - query_base) * inv_w_scale).floor.to_i32
          end
        end
        cp += stride << 2
        i += 4
      end
      while i < n
        r = VectorDistance::ScalarQuantizer.dot_i16_i8_ptr(qi16, cp, dim)
        if r >= min_idot
          d = (1.0 - (query_base + r.to_f64 * w_scale)).clamp(0.0, 2.0)
          collector.consider(ids_ptr[i], d)
          if collector.full?
            min_idot = (((1.0 - collector.worst_dist) - query_base) * inv_w_scale).floor.to_i32
          end
        end
        cp += stride
        i += 1
      end
    end

    @[AlwaysInline]
    private def scan_sq8_dot_unfiltered(
      qptr : Pointer(Float32),
      qbuf : Pointer(Int8),
      ids_ptr : Pointer(Int64),
      n : Int32,
      dim : Int32,
      scratch : Sq8Scratch,
      collector : TopKCollector,
    ) : Nil
      query_base, w_scale = prepare_dot_query_i16(qptr, dim, scratch)
      if w_scale == 0.0
        dist = -query_base
        i = 0
        while i < n
          collector.consider(ids_ptr[i], dist)
          i += 1
        end
        return
      end

      qi16 = scratch.q_i16
      inv_w_scale = 1.0 / w_scale
      min_idot = Int32::MIN
      i = 0
      limit4 = n & ~3
      stride = dim.to_i64
      cp = qbuf
      while i < limit4
        r0, r1, r2, r3 = VectorDistance::ScalarQuantizer.dot_i16_i8_ptr_x4(
          qi16, cp, cp + stride, cp + (stride << 1), cp + stride * 3, dim
        )
        if r0 >= min_idot
          collector.consider(ids_ptr[i], -(query_base + r0.to_f64 * w_scale))
          if collector.full?
            min_idot = ((-collector.worst_dist - query_base) * inv_w_scale).floor.to_i32
          end
        end
        if r1 >= min_idot
          collector.consider(ids_ptr[i + 1], -(query_base + r1.to_f64 * w_scale))
          if collector.full?
            min_idot = ((-collector.worst_dist - query_base) * inv_w_scale).floor.to_i32
          end
        end
        if r2 >= min_idot
          collector.consider(ids_ptr[i + 2], -(query_base + r2.to_f64 * w_scale))
          if collector.full?
            min_idot = ((-collector.worst_dist - query_base) * inv_w_scale).floor.to_i32
          end
        end
        if r3 >= min_idot
          collector.consider(ids_ptr[i + 3], -(query_base + r3.to_f64 * w_scale))
          if collector.full?
            min_idot = ((-collector.worst_dist - query_base) * inv_w_scale).floor.to_i32
          end
        end
        cp += stride << 2
        i += 4
      end
      while i < n
        r = VectorDistance::ScalarQuantizer.dot_i16_i8_ptr(qi16, cp, dim)
        if r >= min_idot
          collector.consider(ids_ptr[i], -(query_base + r.to_f64 * w_scale))
          if collector.full?
            min_idot = ((-collector.worst_dist - query_base) * inv_w_scale).floor.to_i32
          end
        end
        cp += stride
        i += 1
      end
    end

    # Algebraic L2 squared decomposition:
    # `||q - (offset + c * scale)||^2 = ||q - offset||^2 + ||c * scale||^2 - 2 * sum((q - offset) * scale * c)`
    @[AlwaysInline]
    private def scan_sq8_l2_unfiltered(
      qptr : Pointer(Float32),
      qbuf : Pointer(Int8),
      ids_ptr : Pointer(Int64),
      n : Int32,
      dim : Int32,
      scratch : Sq8Scratch,
      collector : TopKCollector,
    ) : Nil
      offsets_ptr = @sq.offsets.to_unsafe
      scales_ptr = @sq.scales.to_unsafe
      qw = scratch.q_weights
      qi16 = scratch.q_i16

      q_off_sq = 0.0
      max_abs = 0.0_f32
      d = 0
      while d < dim
        diff = qptr[d] - offsets_ptr[d]
        q_off_sq += diff.to_f64 * diff.to_f64
        w = diff * scales_ptr[d]
        qw[d] = w
        aw = w.abs
        max_abs = aw if aw > max_abs
        d += 1
      end

      cnorm = @code_norm_sq
      if max_abs <= 0.0_f32
        i = 0
        while i < n
          d2 = q_off_sq + cnorm[i].to_f64
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, d2)))
          i += 1
        end
        return
      end

      qmax = dim <= 1024 ? 16383 : Math.max(127, (16_777_215 // Math.max(1, dim)))
      qmax_f = qmax.to_f64
      two_w_scale = 2.0 * (max_abs.to_f64 / qmax_f)
      inv = (qmax_f / max_abs.to_f64).to_f32
      d = 0
      while d < dim
        qi16[d] = (qw[d] * inv).round.to_i32.clamp(-qmax, qmax).to_i16
        d += 1
      end

      max_d2 = Float64::INFINITY
      i = 0
      limit4 = n & ~3
      stride = dim.to_i64
      cp = qbuf
      while i < limit4
        r0, r1, r2, r3 = VectorDistance::ScalarQuantizer.dot_i16_i8_ptr_x4(
          qi16, cp, cp + stride, cp + (stride << 1), cp + stride * 3, dim
        )
        d2_0 = q_off_sq + cnorm[i].to_f64 - r0.to_f64 * two_w_scale
        if d2_0 <= max_d2
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, d2_0)))
          if collector.full?
            w = collector.worst_dist
            max_d2 = w * w + 1e-9
          end
        end
        d2_1 = q_off_sq + cnorm[i + 1].to_f64 - r1.to_f64 * two_w_scale
        if d2_1 <= max_d2
          collector.consider(ids_ptr[i + 1], Math.sqrt(Math.max(0.0, d2_1)))
          if collector.full?
            w = collector.worst_dist
            max_d2 = w * w + 1e-9
          end
        end
        d2_2 = q_off_sq + cnorm[i + 2].to_f64 - r2.to_f64 * two_w_scale
        if d2_2 <= max_d2
          collector.consider(ids_ptr[i + 2], Math.sqrt(Math.max(0.0, d2_2)))
          if collector.full?
            w = collector.worst_dist
            max_d2 = w * w + 1e-9
          end
        end
        d2_3 = q_off_sq + cnorm[i + 3].to_f64 - r3.to_f64 * two_w_scale
        if d2_3 <= max_d2
          collector.consider(ids_ptr[i + 3], Math.sqrt(Math.max(0.0, d2_3)))
          if collector.full?
            w = collector.worst_dist
            max_d2 = w * w + 1e-9
          end
        end
        cp += stride << 2
        i += 4
      end
      while i < n
        r = VectorDistance::ScalarQuantizer.dot_i16_i8_ptr(qi16, cp, dim)
        d2 = q_off_sq + cnorm[i].to_f64 - r.to_f64 * two_w_scale
        if d2 <= max_d2
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, d2)))
          if collector.full?
            w = collector.worst_dist
            max_d2 = w * w + 1e-9
          end
        end
        cp += stride
        i += 1
      end
    end

    @[AlwaysInline]
    private def compute_code_norm_sq(code : Pointer(Int8), dim : Int32) : Float32
      scales = @sq.scales.to_unsafe
      sum = 0.0_f32
      d = 0
      while d < dim
        cs = code[d].to_f32 * scales[d]
        sum += cs * cs
        d += 1
      end
      sum
    end

    private def train_unlocked(vectors : Array(Array(Float32)), already_normalized : Bool = false) : Nil
      dim = vectors[0].size
      @dim = dim
      @dimension = dim

      train_vecs = if @metric.cosine? && !already_normalized
                     vectors.map do |vec|
                       buf = Array(Float32).new(dim, 0.0_f32)
                       SimdHelpers.copy_normalized(vec.to_unsafe, buf.to_unsafe, dim)
                       buf
                     end
                   else
                     vectors
                   end

      @sq.train(train_vecs)

      unless @staging_vecs.empty?
        ensure_q_capacity(@staging_vecs.size)
        @staging_vecs.each_with_index do |sv, slot|
          code_dst = @q_buf + slot.to_i64 * dim
          @sq.encode_into(sv.to_unsafe, code_dst)
          @code_norm_sq[slot] = compute_code_norm_sq(code_dst, dim) if @metric.l2?
        end
        @staging_vecs.clear
      end
    end

    private def ensure_add_buf(dim : Int32) : Nil
      if dim > @add_buf_dim
        @add_buf = @add_buf.null? ? Pointer(Float32).malloc(dim) : @add_buf.realloc(dim)
        @add_buf_dim = dim
      end
    end

    private def ensure_q_capacity(needed : Int32) : Nil
      return if needed <= @q_cap
      new_cap = @q_cap == 0 ? Math.max(256, needed) : Math.max(@q_cap * 2, needed)
      @q_buf = @q_buf.null? ? Pointer(Int8).malloc(new_cap.to_i64 * @dim) : @q_buf.realloc(new_cap.to_i64 * @dim)
      @code_norm_sq = @code_norm_sq.null? ? Pointer(Float32).malloc(new_cap, 0.0_f32) : @code_norm_sq.realloc(new_cap)
      @q_cap = new_cap
    end

    @[AlwaysInline]
    private def acquire_scratch : {Sq8Scratch, Int32}
      loop do
        mask = @scratch_free_mask.get(:acquire)
        break if mask == 0_u64
        bit = mask & (0_u64 &- mask)
        idx = bit.trailing_zeros_count.to_i32
        _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
        return {@scratch_slots.to_unsafe[idx], idx} if ok
      end
      acquire_scratch_slow
    end

    @[NoInline]
    private def acquire_scratch_slow : {Sq8Scratch, Int32}
      @pool_mutex.synchronize do
        mask = @scratch_free_mask.get(:acquire)
        if mask != 0_u64
          bit = mask & (0_u64 &- mask)
          idx = bit.trailing_zeros_count.to_i32
          _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
          return {@scratch_slots.to_unsafe[idx], idx} if ok
        end
        s = Sq8Scratch.new
        if @scratch_slots.size < 64
          idx = @scratch_slots.size
          @scratch_slots << s
          return {s, idx}
        end
        {s, -1}
      end
    end

    @[AlwaysInline]
    private def release_scratch(slot_idx : Int32) : Nil
      @scratch_free_mask.or(1_u64 << slot_idx, :release) if slot_idx >= 0
    end

    @[AlwaysInline]
    private def asymmetric_other_distance(
      q : Pointer(Float32),
      code : Pointer(Int8),
      offsets : Pointer(Float32),
      scales : Pointer(Float32),
      dim : Int32,
    ) : Float64
      case @metric
      when Metric::L1
        sum = 0.0
        d = 0
        while d < dim
          v = offsets[d] + code[d].to_f32 * scales[d]
          sum += (q[d].to_f64 - v.to_f64).abs
          d += 1
        end
        sum
      when Metric::Hamming
        cnt = 0
        d = 0
        while d < dim
          v = offsets[d] + code[d].to_f32 * scales[d]
          cnt += 1 if (q[d] - v).abs > 1e-3_f32
          d += 1
        end
        cnt.to_f64
      else # Chebyshev
        best = 0.0
        d = 0
        while d < dim
          v = offsets[d] + code[d].to_f32 * scales[d]
          diff = (q[d].to_f64 - v.to_f64).abs
          best = diff if diff > best
          d += 1
        end
        best
      end
    end
  end

  # Concise alias for `ScalarQuantizedIndex`.
  alias Sq8Index = ScalarQuantizedIndex

  # Inverted File Flat (`IVF-Flat`) vector index partitioning vectors into `nlist`
  # k-means++ Voronoi cells (using L2 Voronoi assignment for accurate `DotProduct`
  # MIPS) with contiguous per-cluster vector storage and batched 4-way SIMD scan.
  #
  # At query time, only the `nprobe` closest centroids are scanned (achieving
  # 100% exact recall when `nprobe >= nlist`). Vectors inserted before an
  # explicit `#train` call are staged and automatically clustered on the first
  # `#search` once `#size >= #nlist` (while `#size < #nlist`, searches fall back
  # to an exact scan over the staging list). All operations are thread-safe via
  # `Sync::RWLock`.
  #
  # ```
  # require "ivf"
  #
  # rng = Random.new(42)
  # vectors = Array.new(64) { Array.new(16) { rng.next_float.to_f32 } }
  #
  # ivf = Ivf::IvfFlatIndex.new(metric: Ivf::Metric::Cosine, nlist: 8, nprobe: 4)
  # ivf.train(vectors)
  # vectors.each_with_index { |vec, i| ivf.add(i.to_i64, vec) }
  #
  # hits = ivf.search(vectors[0], 5)
  # hits.first[0] # => 0_i64
  #
  # # Override nprobe per query and filter candidate IDs
  # even_hits = ivf.search(vectors[0], 5, nprobe: 8) { |id| id.even? }
  # even_hits.all? { |id, _| id.even? } # => true
  # ```
  class IvfFlatIndex
    # Contiguous per-cluster posting list (zero tombstones, sequential cache-line scan).
    private class FlatClusterList
      getter count : Int32 = 0
      getter ids : Pointer(Int64) = Pointer(Int64).null
      getter vecs : Pointer(Float32) = Pointer(Float32).null
      @cap : Int32 = 0

      def append(id : Int64, vec : Pointer(Float32), dim : Int32) : Int32
        pos = @count
        if pos >= @cap
          new_cap = @cap == 0 ? 16 : (@cap << 1)
          @ids = @ids.null? ? Pointer(Int64).malloc(new_cap) : @ids.realloc(new_cap)
          @vecs = @vecs.null? ? Pointer(Float32).malloc(new_cap.to_i64 * dim) : @vecs.realloc(new_cap.to_i64 * dim)
          @cap = new_cap
        end
        @ids[pos] = id
        (@vecs + pos.to_i64 * dim).copy_from(vec, dim)
        @count = pos + 1
        pos
      end

      # Swap-removes entry at `pos`, returning the ID that moved into `pos` (or nil if `pos` was last).
      def swap_remove(pos : Int32, dim : Int32) : Int64?
        last = @count - 1
        @count = last
        if pos != last
          moved_id = @ids[last]
          @ids[pos] = moved_id
          (@vecs + pos.to_i64 * dim).copy_from(@vecs + last.to_i64 * dim, dim)
          moved_id
        else
          nil
        end
      end

      def clear : Nil
        @count = 0
      end
    end

    private class IvfFlatScratch
      getter query_buf : Pointer(Float32)
      getter query_dim : Int32
      getter cdists : Pointer({Int32, Float32})
      getter cdists_cap : Int32
      getter collector : TopKCollector

      def initialize
        @query_buf = Pointer(Float32).null
        @query_dim = 0
        @cdists = Pointer({Int32, Float32}).null
        @cdists_cap = 0
        @collector = TopKCollector.new(32)
      end

      @[AlwaysInline]
      def ensure(dim : Int32, nlist : Int32) : Nil
        if dim > @query_dim
          @query_buf = @query_buf.null? ? Pointer(Float32).malloc(dim) : @query_buf.realloc(dim)
          @query_dim = dim
        end
        if nlist > @cdists_cap
          @cdists = @cdists.null? ? Pointer({Int32, Float32}).malloc(nlist) : @cdists.realloc(nlist)
          @cdists_cap = nlist
        end
      end
    end

    # Distance / similarity metric used by this index.
    getter metric : Metric

    # Target number of coarse Voronoi partitions trained by k-means++.
    getter nlist : Int32

    # Default number of nearest Voronoi cells probed during `#search`.
    #
    # Increasing `nprobe` trades query latency for higher recall (reaching 100%
    # exact recall when `nprobe >= nlist`). Can also be overridden per query.
    property nprobe : Int32

    # Maximum number of Lloyd's iterations executed during k-means training.
    getter max_kmeans_iters : Int32

    # Dimensionality of indexed vectors, or `nil` until `#train` or `#add` establishes it.
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @pool_mutex = Sync::Mutex.new
    @scratch_slots : Array(IvfFlatScratch)
    @scratch_free_mask : Atomic(UInt64)

    @dim : Int32 = 0
    @rng : Random::PCG32
    @trained : Bool = false

    # Flattened centroid matrix: `@centroids_count * @dim` Float32s
    @centroids_count : Int32 = 0
    @centroids : Array(Float32)

    # Contiguous per-cluster posting lists + staging list before training
    @lists : Array(FlatClusterList)
    @staging : FlatClusterList
    # Maps `id -> {cid, pos}` where `cid == -1` indicates `@staging`
    @id_to_loc : Hash(Int64, {Int32, Int32})
    @live_count : Int32 = 0
    @add_buf : Pointer(Float32) = Pointer(Float32).null
    @add_buf_dim : Int32 = 0

    # Creates an untrained `IvfFlatIndex`.
    #
    # - *metric*: distance/similarity metric for indexing and search.
    # - *nlist*: target number of k-means++ Voronoi clusters (must be `>= 1`).
    # - *nprobe*: default number of nearest clusters probed per query (must be `>= 1`).
    # - *max_kmeans_iters*: maximum Lloyd's iterations during centroid training.
    # - *seed*: deterministic RNG seed for k-means++ initialization.
    #
    # Raises `ArgumentError` if *nlist* or *nprobe* is less than `1`.
    def initialize(
      @metric : Metric = Metric::Cosine,
      @nlist : Int32 = 16,
      @nprobe : Int32 = 4,
      @max_kmeans_iters : Int32 = 20,
      seed : UInt64 = 42_u64,
    )
      raise ArgumentError.new("IVF nlist must be >= 1, got #{@nlist}") if @nlist < 1
      raise ArgumentError.new("IVF nprobe must be >= 1, got #{@nprobe}") if @nprobe < 1
      @rng = Random::PCG32.new(seed)
      @centroids = [] of Float32
      @lists = [] of FlatClusterList
      @staging = FlatClusterList.new
      @id_to_loc = {} of Int64 => {Int32, Int32}
      @dimension = nil
      @scratch_slots = [IvfFlatScratch.new]
      @scratch_free_mask = Atomic(UInt64).new(1_u64)
    end

    # Returns the number of active vectors stored in the index.
    def size : Int32
      @lock.read { @live_count }
    end

    # Returns `true` if the index contains no vectors.
    def empty? : Bool
      size == 0
    end

    # Returns `true` once coarse Voronoi centroids have been trained.
    def trained? : Bool
      @lock.read { @trained }
    end

    # Returns `true` if a vector with the given *id* is present in the index.
    def contains?(id : Int64) : Bool
      @lock.read { @id_to_loc.has_key?(id) }
    end

    # Trains `min(nlist, vectors.size)` Voronoi centroids via k-means++ seeding
    # and Lloyd's iterations, then re-assigns all previously inserted vectors
    # into the new cluster lists.
    #
    # Raises `ArgumentError` if *vectors* is empty, contains 0-dimensional
    # vectors, contains non-finite values, or has mismatched dimensions.
    def train(vectors : Array(Array(Float32))) : Nil
      raise ArgumentError.new("Cannot train IvfFlatIndex on empty vector set") if vectors.empty?
      first_dim = vectors[0].size
      raise ArgumentError.new("Cannot train IvfFlatIndex on 0-dim vectors") if first_dim == 0
      vectors.each do |v|
        raise ArgumentError.new("Vector dimension mismatch: expected #{first_dim}, got #{v.size}") unless v.size == first_dim
        VectorDistance.validate_finite!(v)
      end

      @lock.write do
        if @dim == 0
          @dim = first_dim
          @dimension = first_dim
        elsif first_dim != @dim
          raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{first_dim}")
        end

        n = vectors.size
        train_buf = Array(Float32).new(n * @dim, 0.0_f32)
        tptr = train_buf.to_unsafe
        n.times do |i|
          dst = tptr + i.to_i64 * @dim
          if @metric.cosine?
            SimdHelpers.copy_normalized(vectors[i].to_unsafe, dst, @dim)
          else
            dst.copy_from(vectors[i].to_unsafe, @dim)
          end
        end

        run_kmeans_unlocked(tptr, n)
        reassign_all_live_unlocked
      end
    end

    # Inserts or overwrites (upserts) the vector associated with *id*.
    #
    # If the index is `#trained?`, *vector* is assigned to its nearest L2
    # Voronoi centroid; otherwise it is appended to an internal staging list
    # until `#train` or lazy auto-training runs.
    #
    # Raises `ArgumentError` if *vector* is empty, contains non-finite values,
    # or does not match the index's `#dimension`.
    def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
      src_ptr = vector.to_unsafe
      src_len = vector.size
      raise ArgumentError.new("Cannot insert an empty vector into IvfFlatIndex") if src_len == 0
      VectorDistance.validate_finite!(src_ptr, src_len)

      @lock.write do
        if @dim == 0
          @dim = src_len
          @dimension = src_len
        elsif src_len != @dim
          raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{src_len}")
        end

        delete_unlocked(id) if @id_to_loc.has_key?(id)

        vptr = if @metric.cosine?
                 ensure_add_buf(@dim)
                 SimdHelpers.copy_normalized(src_ptr, @add_buf, @dim)
                 @add_buf
               else
                 src_ptr
               end

        if @trained
          cid = SimdHelpers.nearest_centroid_l2(vptr, @centroids.to_unsafe, @centroids_count, @dim)
          pos = @lists[cid].append(id, vptr, @dim)
          @id_to_loc[id] = {cid, pos}
        else
          pos = @staging.append(id, vptr, @dim)
          @id_to_loc[id] = {-1, pos}
        end
        @live_count += 1
      end
    end

    # Removes the vector with the given *id* via O(1) swap-remove within its
    # cluster (or staging) list.
    #
    # Returns `true` if the vector existed and was removed, or `false` otherwise.
    def delete(id : Int64) : Bool
      @lock.write { delete_unlocked(id) }
    end

    # Probes the closest `nprobe || self.nprobe` Voronoi partitions and returns
    # up to *k* `{id, distance}` pairs sorted ascending by `{distance, id}`.
    #
    # If the index is untrained and `#size >= #nlist`, centroids are lazily
    # trained from the live vectors before searching; while `#size < #nlist`,
    # all staged vectors are scanned exactly. Returns an empty array when
    # `k <= 0` or the index is empty.
    #
    # Raises `ArgumentError` if *query* contains non-finite values or does not
    # match the index's `#dimension`.
    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      nprobe : Int32? = nil,
    ) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      loop do
        needs_train = false
        result = @lock.read do
          return [] of {Int64, Float64} if @live_count == 0
          dim = @dim
          unless query.size == dim
            raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
          end

          if !@trained && @live_count >= @nlist
            needs_train = true
            next nil
          end

          scratch, slot_idx = acquire_scratch
          begin
            scratch.ensure(dim, @centroids_count)
            qptr = if @metric.cosine?
                     SimdHelpers.copy_normalized(query.to_unsafe, scratch.query_buf, dim)
                     scratch.query_buf
                   else
                     query.to_unsafe
                   end

            collector = scratch.collector
            collector.reset(Math.min(k, @live_count))

            if !@trained
              scan_cluster_unfiltered(qptr, @staging, dim, collector)
              next collector.finish
            end

            eff_probe = Math.min(nprobe || @nprobe, @centroids_count)
            cdists = scratch.cdists
            score_centroids(qptr, @centroids.to_unsafe, @centroids_count, dim, cdists)
            SimdHelpers.select_top_centroids(cdists, @centroids_count, eff_probe)

            lists_ptr = @lists.to_unsafe
            case @metric
            when Metric::Cosine
              min_dot = -Float32::INFINITY
              pi = 0
              while pi < eff_probe
                list = lists_ptr[cdists[pi][0]]
                min_dot = scan_cluster_cosine(qptr, list, dim, collector, min_dot)
                pi += 1
              end
            when Metric::L2
              max_sq = Float32::INFINITY
              pi = 0
              while pi < eff_probe
                list = lists_ptr[cdists[pi][0]]
                max_sq = scan_cluster_l2(qptr, list, dim, collector, max_sq)
                pi += 1
              end
            when Metric::DotProduct
              min_dot = -Float32::INFINITY
              pi = 0
              while pi < eff_probe
                list = lists_ptr[cdists[pi][0]]
                min_dot = scan_cluster_dot(qptr, list, dim, collector, min_dot)
                pi += 1
              end
            else
              pi = 0
              while pi < eff_probe
                scan_cluster_unfiltered(qptr, lists_ptr[cdists[pi][0]], dim, collector)
                pi += 1
              end
            end

            collector.finish
          ensure
            release_scratch(slot_idx)
          end
        end
        return result if result

        if needs_train
          @lock.write do
            if !@trained && @live_count >= @nlist
              train_from_live_unlocked
            end
          end
        end
      end
    end

    # Probes the closest `nprobe || self.nprobe` Voronoi partitions and returns
    # up to *k* `{id, distance}` pairs whose IDs satisfy *filter*, sorted
    # ascending by `{distance, id}`.
    #
    # Lazily auto-trains once `#size >= #nlist`, or scans staged vectors exactly
    # before then. The block is evaluated before distance computation for each
    # candidate in the probed cells.
    #
    # Raises `ArgumentError` if *query* contains non-finite values or does not
    # match the index's `#dimension`.
    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      nprobe : Int32? = nil,
      &filter : Int64 -> Bool
    ) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      loop do
        needs_train = false
        result = @lock.read do
          return [] of {Int64, Float64} if @live_count == 0
          dim = @dim
          unless query.size == dim
            raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
          end

          if !@trained && @live_count >= @nlist
            needs_train = true
            next nil
          end

          scratch, slot_idx = acquire_scratch
          begin
            scratch.ensure(dim, @centroids_count)
            qptr = if @metric.cosine?
                     SimdHelpers.copy_normalized(query.to_unsafe, scratch.query_buf, dim)
                     scratch.query_buf
                   else
                     query.to_unsafe
                   end

            collector = scratch.collector
            collector.reset(Math.min(k, @live_count))

            if !@trained
              ids_ptr = @staging.ids
              vbuf = @staging.vecs
              cnt = @staging.count
              i = 0
              while i < cnt
                id = ids_ptr[i]
                if yield id
                  collector.consider(id, metric_distance_ptrs(qptr, vbuf + i.to_i64 * dim, dim))
                end
                i += 1
              end
              next collector.finish
            end

            eff_probe = Math.min(nprobe || @nprobe, @centroids_count)
            cdists = scratch.cdists
            score_centroids(qptr, @centroids.to_unsafe, @centroids_count, dim, cdists)
            SimdHelpers.select_top_centroids(cdists, @centroids_count, eff_probe)

            lists_ptr = @lists.to_unsafe
            pi = 0
            while pi < eff_probe
              list = lists_ptr[cdists[pi][0]]
              ids_ptr = list.ids
              vbuf = list.vecs
              lcnt = list.count
              i = 0
              while i < lcnt
                id = ids_ptr[i]
                if yield id
                  collector.consider(id, metric_distance_ptrs(qptr, vbuf + i.to_i64 * dim, dim))
                end
                i += 1
              end
              pi += 1
            end

            collector.finish
          ensure
            release_scratch(slot_idx)
          end
        end
        return result if result

        if needs_train
          @lock.write do
            if !@trained && @live_count >= @nlist
              train_from_live_unlocked
            end
          end
        end
      end
    end

    private def delete_unlocked(id : Int64) : Bool
      loc = @id_to_loc.delete(id)
      return false unless loc
      cid, pos = loc
      list = cid < 0 ? @staging : @lists[cid]
      if moved_id = list.swap_remove(pos, @dim)
        @id_to_loc[moved_id] = {cid, pos}
      end
      @live_count -= 1
      true
    end

    @[AlwaysInline]
    private def score_centroids(
      qptr : Pointer(Float32),
      cptr : Pointer(Float32),
      k : Int32,
      dim : Int32,
      cdists : Pointer({Int32, Float32}),
    ) : Nil
      c = 0
      limit4 = k & ~3
      stride = dim.to_i64
      case @metric
      when Metric::Cosine
        while c < limit4
          s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
            qptr, cptr + c.to_i64 * stride, cptr + (c + 1).to_i64 * stride,
            cptr + (c + 2).to_i64 * stride, cptr + (c + 3).to_i64 * stride, dim
          )
          cdists[c] = {c, 1.0_f32 - s0}
          cdists[c + 1] = {c + 1, 1.0_f32 - s1}
          cdists[c + 2] = {c + 2, 1.0_f32 - s2}
          cdists[c + 3] = {c + 3, 1.0_f32 - s3}
          c += 4
        end
        while c < k
          cdists[c] = {c, 1.0_f32 - VectorDistance.dot_product_f32_ptr(qptr, cptr + c.to_i64 * stride, dim)}
          c += 1
        end
      when Metric::DotProduct
        while c < limit4
          s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
            qptr, cptr + c.to_i64 * stride, cptr + (c + 1).to_i64 * stride,
            cptr + (c + 2).to_i64 * stride, cptr + (c + 3).to_i64 * stride, dim
          )
          cdists[c] = {c, -s0}
          cdists[c + 1] = {c + 1, -s1}
          cdists[c + 2] = {c + 2, -s2}
          cdists[c + 3] = {c + 3, -s3}
          c += 4
        end
        while c < k
          cdists[c] = {c, -VectorDistance.dot_product_f32_ptr(qptr, cptr + c.to_i64 * stride, dim)}
          c += 1
        end
      else
        while c < limit4
          d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(
            qptr, cptr + c.to_i64 * stride, cptr + (c + 1).to_i64 * stride,
            cptr + (c + 2).to_i64 * stride, cptr + (c + 3).to_i64 * stride, dim
          )
          cdists[c] = {c, d0}
          cdists[c + 1] = {c + 1, d1}
          cdists[c + 2] = {c + 2, d2}
          cdists[c + 3] = {c + 3, d3}
          c += 4
        end
        while c < k
          cdists[c] = {c, VectorDistance.l2_squared_f32_ptr(qptr, cptr + c.to_i64 * stride, dim)}
          c += 1
        end
      end
    end

    @[AlwaysInline]
    private def scan_cluster_cosine(
      qptr : Pointer(Float32),
      list : FlatClusterList,
      dim : Int32,
      collector : TopKCollector,
      min_dot : Float32,
    ) : Float32
      n = list.count
      return min_dot if n == 0
      ids_ptr = list.ids
      vp = list.vecs
      stride = dim.to_i64
      i = 0
      limit4 = n & ~3
      while i < limit4
        s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(qptr, vp, vp + stride, vp + (stride << 1), vp + stride * 3, dim)
        if s0 >= min_dot
          collector.consider(ids_ptr[i], (1.0 - s0.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s1 >= min_dot
          collector.consider(ids_ptr[i + 1], (1.0 - s1.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s2 >= min_dot
          collector.consider(ids_ptr[i + 2], (1.0 - s2.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s3 >= min_dot
          collector.consider(ids_ptr[i + 3], (1.0 - s3.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        vp += stride << 2
        i += 4
      end
      while i < n
        s = VectorDistance.dot_product_f32_ptr(qptr, vp, dim)
        if s >= min_dot
          collector.consider(ids_ptr[i], (1.0 - s.to_f64).clamp(0.0, 2.0))
          min_dot = (1.0 - collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        vp += stride
        i += 1
      end
      min_dot
    end

    @[AlwaysInline]
    private def scan_cluster_l2(
      qptr : Pointer(Float32),
      list : FlatClusterList,
      dim : Int32,
      collector : TopKCollector,
      max_sq : Float32,
    ) : Float32
      n = list.count
      return max_sq if n == 0
      ids_ptr = list.ids
      vp = list.vecs
      stride = dim.to_i64
      i = 0
      limit4 = n & ~3
      while i < limit4
        d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(qptr, vp, vp + stride, vp + (stride << 1), vp + stride * 3, dim)
        if d0 <= max_sq
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, d0.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        if d1 <= max_sq
          collector.consider(ids_ptr[i + 1], Math.sqrt(Math.max(0.0, d1.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        if d2 <= max_sq
          collector.consider(ids_ptr[i + 2], Math.sqrt(Math.max(0.0, d2.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        if d3 <= max_sq
          collector.consider(ids_ptr[i + 3], Math.sqrt(Math.max(0.0, d3.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        vp += stride << 2
        i += 4
      end
      while i < n
        d = VectorDistance.l2_squared_f32_ptr(qptr, vp, dim)
        if d <= max_sq
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, d.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_sq = (w * w).to_f32 + 1e-5_f32
          end
        end
        vp += stride
        i += 1
      end
      max_sq
    end

    @[AlwaysInline]
    private def scan_cluster_dot(
      qptr : Pointer(Float32),
      list : FlatClusterList,
      dim : Int32,
      collector : TopKCollector,
      min_dot : Float32,
    ) : Float32
      n = list.count
      return min_dot if n == 0
      ids_ptr = list.ids
      vp = list.vecs
      stride = dim.to_i64
      i = 0
      limit4 = n & ~3
      while i < limit4
        s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(qptr, vp, vp + stride, vp + (stride << 1), vp + stride * 3, dim)
        if s0 >= min_dot
          collector.consider(ids_ptr[i], -s0.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s1 >= min_dot
          collector.consider(ids_ptr[i + 1], -s1.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s2 >= min_dot
          collector.consider(ids_ptr[i + 2], -s2.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        if s3 >= min_dot
          collector.consider(ids_ptr[i + 3], -s3.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        vp += stride << 2
        i += 4
      end
      while i < n
        s = VectorDistance.dot_product_f32_ptr(qptr, vp, dim)
        if s >= min_dot
          collector.consider(ids_ptr[i], -s.to_f64)
          min_dot = (-collector.worst_dist).to_f32 - 1e-6_f32 if collector.full?
        end
        vp += stride
        i += 1
      end
      min_dot
    end

    private def scan_cluster_unfiltered(
      qptr : Pointer(Float32),
      list : FlatClusterList,
      dim : Int32,
      collector : TopKCollector,
    ) : Nil
      case @metric
      when Metric::Cosine
        scan_cluster_cosine(qptr, list, dim, collector, -Float32::INFINITY)
      when Metric::L2
        scan_cluster_l2(qptr, list, dim, collector, Float32::INFINITY)
      when Metric::DotProduct
        scan_cluster_dot(qptr, list, dim, collector, -Float32::INFINITY)
      else
        n = list.count
        ids_ptr = list.ids
        vbuf = list.vecs
        i = 0
        while i < n
          collector.consider(ids_ptr[i], metric_distance_ptrs(qptr, vbuf + i.to_i64 * dim, dim))
          i += 1
        end
      end
    end

    private def train_from_live_unlocked : Nil
      dim = @dim
      buf = Array(Float32).new(@live_count * dim, 0.0_f32)
      bptr = buf.to_unsafe
      k = 0
      if @staging.count > 0
        bptr.copy_from(@staging.vecs, @staging.count.to_i64 * dim)
        k += @staging.count
      end
      @lists.each do |list|
        next if list.count == 0
        (bptr + k.to_i64 * dim).copy_from(list.vecs, list.count.to_i64 * dim)
        k += list.count
      end
      run_kmeans_unlocked(bptr, k)
      reassign_all_live_unlocked
    end

    private def run_kmeans_unlocked(tptr : Pointer(Float32), n : Int32) : Nil
      dim = @dim
      k = Math.min(@nlist, n)
      @centroids_count = k
      @centroids = Array(Float32).new(k * dim, 0.0_f32)
      cptr = @centroids.to_unsafe

      # k-means++ seeding
      first = (@rng.next_u % n.to_u32).to_i32
      cptr.copy_from(tptr + first.to_i64 * dim, dim)

      min_d2 = Array(Float64).new(n, Float64::INFINITY)
      (1...k).each do |ci|
        prev_c = cptr + (ci - 1).to_i64 * dim
        total_d2 = 0.0
        n.times do |i|
          d2 = VectorDistance.l2_squared_f32_ptr(tptr + i.to_i64 * dim, prev_c, dim).to_f64
          min_d2[i] = d2 if d2 < min_d2[i]
          total_d2 += min_d2[i]
        end

        chosen = if total_d2 <= 0.0
                   ci % n
                 else
                   r = @rng.next_float * total_d2
                   acc = 0.0
                   pick = n - 1
                   n.times do |i|
                     acc += min_d2[i]
                     if acc >= r
                       pick = i
                       break
                     end
                   end
                   pick
                 end
        (cptr + ci.to_i64 * dim).copy_from(tptr + chosen.to_i64 * dim, dim)
      end

      # Lloyd's iterations (4-way batched nearest centroid)
      assign = Array(Int32).new(n, 0)
      sums = Array(Float64).new(k * dim, 0.0)
      counts = Array(Int32).new(k, 0)

      @max_kmeans_iters.times do
        changed = false
        sums.fill(0.0)
        counts.fill(0)

        n.times do |i|
          vptr = tptr + i.to_i64 * dim
          best_c = SimdHelpers.nearest_centroid_l2(vptr, cptr, k, dim)
          if assign[i] != best_c
            assign[i] = best_c
            changed = true
          end
          counts[best_c] += 1
          sbase = best_c * dim
          d_idx = 0
          while d_idx < dim
            sums[sbase + d_idx] += vptr[d_idx].to_f64
            d_idx += 1
          end
        end

        k.times do |c|
          cnt = counts[c]
          next if cnt == 0
          inv = 1.0 / cnt.to_f64
          cbase = cptr + c.to_i64 * dim
          sbase = c * dim
          d_idx = 0
          while d_idx < dim
            cbase[d_idx] = (sums[sbase + d_idx] * inv).to_f32
            d_idx += 1
          end
          if @metric.cosine?
            SimdHelpers.copy_normalized(cbase, cbase, dim)
          end
        end

        break unless changed
      end

      @trained = true
    end

    private def reassign_all_live_unlocked : Nil
      old_lists = @lists
      @lists = Array(FlatClusterList).new(@centroids_count) { FlatClusterList.new }
      @id_to_loc.clear
      cptr = @centroids.to_unsafe
      dim = @dim

      # Reassign any staged vectors
      if @staging.count > 0
        s_ids = @staging.ids
        s_vecs = @staging.vecs
        @staging.count.times do |i|
          id = s_ids[i]
          vptr = s_vecs + i.to_i64 * dim
          cid = SimdHelpers.nearest_centroid_l2(vptr, cptr, @centroids_count, dim)
          pos = @lists[cid].append(id, vptr, dim)
          @id_to_loc[id] = {cid, pos}
        end
        @staging.clear
      end

      # Reassign vectors from previous cluster lists
      old_lists.each do |list|
        next if list.count == 0
        l_ids = list.ids
        l_vecs = list.vecs
        list.count.times do |i|
          id = l_ids[i]
          vptr = l_vecs + i.to_i64 * dim
          cid = SimdHelpers.nearest_centroid_l2(vptr, cptr, @centroids_count, dim)
          pos = @lists[cid].append(id, vptr, dim)
          @id_to_loc[id] = {cid, pos}
        end
      end
    end

    private def ensure_add_buf(dim : Int32) : Nil
      if dim > @add_buf_dim
        @add_buf = @add_buf.null? ? Pointer(Float32).malloc(dim) : @add_buf.realloc(dim)
        @add_buf_dim = dim
      end
    end

    @[AlwaysInline]
    private def acquire_scratch : {IvfFlatScratch, Int32}
      loop do
        mask = @scratch_free_mask.get(:acquire)
        break if mask == 0_u64
        bit = mask & (0_u64 &- mask)
        idx = bit.trailing_zeros_count.to_i32
        _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
        return {@scratch_slots.to_unsafe[idx], idx} if ok
      end
      acquire_scratch_slow
    end

    @[NoInline]
    private def acquire_scratch_slow : {IvfFlatScratch, Int32}
      @pool_mutex.synchronize do
        mask = @scratch_free_mask.get(:acquire)
        if mask != 0_u64
          bit = mask & (0_u64 &- mask)
          idx = bit.trailing_zeros_count.to_i32
          _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
          return {@scratch_slots.to_unsafe[idx], idx} if ok
        end
        s = IvfFlatScratch.new
        if @scratch_slots.size < 64
          idx = @scratch_slots.size
          @scratch_slots << s
          return {s, idx}
        end
        {s, -1}
      end
    end

    @[AlwaysInline]
    private def release_scratch(slot_idx : Int32) : Nil
      @scratch_free_mask.or(1_u64 << slot_idx, :release) if slot_idx >= 0
    end

    @[AlwaysInline]
    private def metric_distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float64
      case @metric
      when Metric::Cosine
        (1.0 - VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64).clamp(0.0, 2.0)
      when Metric::L2
        Math.sqrt(Math.max(0.0, VectorDistance.l2_squared_f32_ptr(a, b, dim).to_f64))
      when Metric::DotProduct
        -VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64
      when Metric::L1
        VectorDistance.l1_distance_f32_ptr(a, b, dim).to_f64
      when Metric::Hamming
        VectorDistance.hamming_distance_f32_ptr(a, b, dim).to_f64
      else
        VectorDistance.chebyshev_distance_f32_ptr(a, b, dim).to_f64
      end
    end
  end

  # Inverted File with Residual Product Quantization (`IVF-PQ`) vector index.
  #
  # Partitions vectors into `nlist` coarse k-means++ Voronoi cells and encodes
  # each vector's residual `r = x - centroid(x)` into an `m`-byte
  # `VectorDistance::ProductQuantizer` code stored contiguously per cluster
  # (`4 * dim / m`x memory compression vs raw `Float32`). At query time, probes
  # the `nprobe` closest centroids using precomputed residual L2 lookup tables
  # and 4-way batched Asymmetric Distance Computation (ADC).
  #
  # Vector dimensionality must be evenly divisible by `#m`. Vectors inserted
  # before `#train` are staged in full precision and automatically trained on
  # the first `#search` once `#size >= #nlist`. All operations are thread-safe
  # via `Sync::RWLock`.
  #
  # ```
  # require "ivf"
  #
  # rng = Random.new(42)
  # vectors = Array.new(64) { Array.new(32) { rng.next_float.to_f32 } }
  #
  # ivf_pq = Ivf::IvfPqIndex.new(
  #   metric: Ivf::Metric::Cosine,
  #   nlist: 8,
  #   nprobe: 4,
  #   m: 8,
  #   ksub: 32,
  # )
  # ivf_pq.train(vectors)
  # vectors.each_with_index { |vec, i| ivf_pq.add(i.to_i64, vec) }
  #
  # hits = ivf_pq.search(vectors[0], 5)
  # hits.first[0]       # => 0_i64
  # ivf_pq.memory_bytes # => 512_i64
  # ```
  class IvfPqIndex
    # Contiguous per-cluster PQ code posting list (zero tombstones).
    private class PqClusterList
      getter count : Int32 = 0
      getter ids : Pointer(Int64) = Pointer(Int64).null
      getter codes : Pointer(UInt8) = Pointer(UInt8).null
      getter zero_norm : Pointer(UInt8) = Pointer(UInt8).null
      @cap : Int32 = 0

      def append(id : Int64, code : Pointer(UInt8), m : Int32, is_zero : Bool) : Int32
        pos = @count
        if pos >= @cap
          new_cap = @cap == 0 ? 16 : (@cap << 1)
          @ids = @ids.null? ? Pointer(Int64).malloc(new_cap) : @ids.realloc(new_cap)
          @codes = @codes.null? ? Pointer(UInt8).malloc(new_cap.to_i64 * m) : @codes.realloc(new_cap.to_i64 * m)
          @zero_norm = @zero_norm.null? ? Pointer(UInt8).malloc(new_cap, 0_u8) : @zero_norm.realloc(new_cap)
          @cap = new_cap
        end
        @ids[pos] = id
        (@codes + pos.to_i64 * m).copy_from(code, m)
        @zero_norm[pos] = is_zero ? 1_u8 : 0_u8
        @count = pos + 1
        pos
      end

      def swap_remove(pos : Int32, m : Int32) : {Int64?, Bool}
        removed_zero = @zero_norm[pos] != 0_u8
        last = @count - 1
        @count = last
        if pos != last
          moved_id = @ids[last]
          @ids[pos] = moved_id
          (@codes + pos.to_i64 * m).copy_from(@codes + last.to_i64 * m, m)
          @zero_norm[pos] = @zero_norm[last]
          {moved_id, removed_zero}
        else
          {nil, removed_zero}
        end
      end

      def clear : Nil
        @count = 0
      end
    end

    private class IvfPqScratch
      getter query_buf : Pointer(Float32)
      getter q_res : Pointer(Float32)
      getter recon : Pointer(Float32)
      getter dim : Int32
      getter cdists : Pointer({Int32, Float32})
      getter cdists_cap : Int32
      getter table : Pointer(Float32)
      getter q_dot_table : Pointer(Float32)
      getter table_cap : Int32
      getter collector : TopKCollector

      def initialize
        @query_buf = Pointer(Float32).null
        @q_res = Pointer(Float32).null
        @recon = Pointer(Float32).null
        @dim = 0
        @cdists = Pointer({Int32, Float32}).null
        @cdists_cap = 0
        @table = Pointer(Float32).null
        @q_dot_table = Pointer(Float32).null
        @table_cap = 0
        @collector = TopKCollector.new(32)
      end

      @[AlwaysInline]
      def ensure(dim : Int32, nlist : Int32, table_len : Int32) : Nil
        if dim > @dim
          @query_buf = @query_buf.null? ? Pointer(Float32).malloc(dim) : @query_buf.realloc(dim)
          @q_res = @q_res.null? ? Pointer(Float32).malloc(dim) : @q_res.realloc(dim)
          @recon = @recon.null? ? Pointer(Float32).malloc(dim) : @recon.realloc(dim)
          @dim = dim
        end
        if nlist > @cdists_cap
          @cdists = @cdists.null? ? Pointer({Int32, Float32}).malloc(nlist) : @cdists.realloc(nlist)
          @cdists_cap = nlist
        end
        if table_len > @table_cap
          @table = @table.null? ? Pointer(Float32).malloc(table_len) : @table.realloc(table_len)
          @q_dot_table = @q_dot_table.null? ? Pointer(Float32).malloc(table_len) : @q_dot_table.realloc(table_len)
          @table_cap = table_len
        end
      end
    end

    # Distance / similarity metric used by this index.
    getter metric : Metric

    # Target number of coarse Voronoi partitions trained by k-means++.
    getter nlist : Int32

    # Default number of nearest Voronoi cells probed during `#search`.
    #
    # Can also be overridden per query via the `nprobe:` argument to `#search`.
    property nprobe : Int32

    # Number of equal-width PQ subspaces (bytes per encoded vector).
    #
    # Indexed vector dimensionality must be evenly divisible by `m`.
    getter m : Int32

    # Number of codewords per PQ subspace (`1..256`).
    getter ksub : Int32

    # Maximum number of k-means iterations for coarse centroid and PQ codebook training.
    getter max_kmeans_iters : Int32

    # Dimensionality of indexed vectors, or `nil` until `#train` or `#add` establishes it.
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @pool_mutex = Sync::Mutex.new
    @scratch_slots : Array(IvfPqScratch)
    @scratch_free_mask : Atomic(UInt64)

    @dim : Int32 = 0
    @rng : Random::PCG32
    @trained : Bool = false
    @pq : VectorDistance::ProductQuantizer

    # Flattened coarse centroid matrix: `@centroids_count * @dim` Float32s
    @centroids_count : Int32 = 0
    @centroids : Array(Float32)

    # Precomputed per-centroid residual L2 terms: `||r_{s,j}||^2 + 2 * (c_{p,s} · r_{s,j})`
    # Shape: `@centroids_count * (@m * @pq.actual_ksub)` Float32s (when small enough to cache).
    @precomp_l2 : Pointer(Float32) = Pointer(Float32).null
    @has_precomp_l2 : Bool = false
    @table_len : Int32 = 0

    # Contiguous per-cluster PQ code lists + staging before training
    @lists : Array(PqClusterList)
    @staging_ids : Array(Int64)
    @staging_vecs : Array(Array(Float32))
    @staging_zero : Array(Bool)
    # Maps `id -> {cid, pos}` where `cid == -1` indicates staging arrays
    @id_to_loc : Hash(Int64, {Int32, Int32})
    @live_count : Int32 = 0
    @zero_norm_count : Int32 = 0

    # Writer-only scratch buffers (zero allocations per `add`)
    @add_norm_buf : Pointer(Float32) = Pointer(Float32).null
    @add_res_buf : Pointer(Float32) = Pointer(Float32).null
    @add_buf_dim : Int32 = 0
    @add_code_buf : Pointer(UInt8) = Pointer(UInt8).null

    # Creates an untrained `IvfPqIndex`.
    #
    # - *metric*: distance/similarity metric for indexing and search.
    # - *nlist*: target number of coarse Voronoi clusters (must be `>= 1`).
    # - *nprobe*: default number of nearest clusters probed per query (must be `>= 1`).
    # - *m*: number of PQ subspaces / bytes per encoded vector (must be `>= 1` and
    #   evenly divide the vector dimensionality).
    # - *ksub*: number of codewords per PQ subspace (must be in `1..256`).
    # - *max_kmeans_iters*: maximum k-means iterations for coarse and PQ training.
    # - *seed*: deterministic RNG seed for k-means++ and PQ codebook initialization.
    #
    # Raises `ArgumentError` if *nlist*, *nprobe*, *m*, or *ksub* are out of range.
    def initialize(
      @metric : Metric = Metric::Cosine,
      @nlist : Int32 = 16,
      @nprobe : Int32 = 4,
      @m : Int32 = 8,
      @ksub : Int32 = 64,
      @max_kmeans_iters : Int32 = 20,
      seed : UInt64 = 42_u64,
    )
      raise ArgumentError.new("IVF-PQ nlist must be >= 1, got #{@nlist}") if @nlist < 1
      raise ArgumentError.new("IVF-PQ nprobe must be >= 1, got #{@nprobe}") if @nprobe < 1
      raise ArgumentError.new("IVF-PQ m must be >= 1, got #{@m}") if @m < 1
      raise ArgumentError.new("IVF-PQ ksub must be in 1..256, got #{@ksub}") if @ksub < 1 || @ksub > 256

      @rng = Random::PCG32.new(seed)
      @pq = VectorDistance::ProductQuantizer.new(m: @m, ksub: @ksub, max_iters: @max_kmeans_iters, seed: seed &+ 1_u64)
      @centroids = [] of Float32
      @lists = [] of PqClusterList
      @staging_ids = [] of Int64
      @staging_vecs = [] of Array(Float32)
      @staging_zero = [] of Bool
      @id_to_loc = {} of Int64 => {Int32, Int32}
      @dimension = nil
      @add_code_buf = Pointer(UInt8).malloc(@m)
      @scratch_slots = [IvfPqScratch.new]
      @scratch_free_mask = Atomic(UInt64).new(1_u64)
    end

    # Returns the number of active vectors stored in the index.
    def size : Int32
      @lock.read { @live_count }
    end

    # Returns `true` if the index contains no vectors.
    def empty? : Bool
      size == 0
    end

    # Returns `true` once coarse centroids and residual PQ codebooks have been trained.
    def trained? : Bool
      @lock.read { @trained }
    end

    # Returns `true` if a vector with the given *id* is present in the index.
    def contains?(id : Int64) : Bool
      @lock.read { @id_to_loc.has_key?(id) }
    end

    # Returns the compact PQ code payload footprint in bytes for active vectors
    # (`size * m` bytes vs `size * dimension * 4` for raw `Float32`).
    def memory_bytes : Int64
      @lock.read { @live_count.to_i64 * @m.to_i64 }
    end

    # Trains `min(nlist, vectors.size)` coarse Voronoi centroids and residual
    # `VectorDistance::ProductQuantizer` codebooks from *vectors*, then encodes
    # and indexes any previously staged vectors.
    #
    # Raises `ArgumentError` if *vectors* is empty, contains 0-dimensional
    # vectors, has a dimensionality not evenly divisible by `#m`, contains
    # non-finite values, or has mismatched dimensions.
    def train(vectors : Array(Array(Float32))) : Nil
      raise ArgumentError.new("Cannot train IvfPqIndex on empty vector set") if vectors.empty?
      first_dim = vectors[0].size
      raise ArgumentError.new("Cannot train IvfPqIndex on 0-dim vectors") if first_dim == 0
      unless first_dim % @m == 0
        raise ArgumentError.new("Vector dimension #{first_dim} must be evenly divisible by IVF-PQ m=#{@m}")
      end
      vectors.each do |v|
        raise ArgumentError.new("Vector dimension mismatch: expected #{first_dim}, got #{v.size}") unless v.size == first_dim
        VectorDistance.validate_finite!(v)
      end

      @lock.write do
        if @dim == 0
          @dim = first_dim
          @dimension = first_dim
        elsif first_dim != @dim
          raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{first_dim}")
        end

        n = vectors.size
        train_buf = Array(Float32).new(n * @dim, 0.0_f32)
        tptr = train_buf.to_unsafe
        n.times do |i|
          dst = tptr + i.to_i64 * @dim
          if @metric.cosine?
            SimdHelpers.copy_normalized(vectors[i].to_unsafe, dst, @dim)
          else
            dst.copy_from(vectors[i].to_unsafe, @dim)
          end
        end

        train_from_buffer_unlocked(tptr, n)
      end
    end

    # Inserts or overwrites (upserts) the vector associated with *id*.
    #
    # If the index is `#trained?`, *vector* is assigned to its nearest L2
    # Voronoi centroid and its residual `r = x - centroid(x)` is encoded into an
    # `#m`-byte PQ code; otherwise it is staged in full precision until `#train`
    # or lazy auto-training runs.
    #
    # Raises `ArgumentError` if *vector* is empty, has dimensionality not evenly
    # divisible by `#m`, contains non-finite values, or does not match `#dimension`.
    def add(id : Int64, vector : Array(Float32) | Slice(Float32)) : Nil
      src_ptr = vector.to_unsafe
      src_len = vector.size
      raise ArgumentError.new("Cannot insert an empty vector into IvfPqIndex") if src_len == 0
      VectorDistance.validate_finite!(src_ptr, src_len)

      @lock.write do
        if @dim == 0
          unless src_len % @m == 0
            raise ArgumentError.new("Vector dimension #{src_len} must be evenly divisible by IVF-PQ m=#{@m}")
          end
          @dim = src_len
          @dimension = src_len
        elsif src_len != @dim
          raise ArgumentError.new("Vector dimension mismatch: expected #{@dim}, got #{src_len}")
        end

        delete_unlocked(id) if @id_to_loc.has_key?(id)

        if @trained
          ensure_add_bufs(@dim)
          is_zero = false
          vptr = if @metric.cosine?
                   is_zero = SimdHelpers.copy_normalized_checked(src_ptr, @add_norm_buf, @dim)
                   @add_norm_buf
                 else
                   src_ptr
                 end
          cid = SimdHelpers.nearest_centroid_l2(vptr, @centroids.to_unsafe, @centroids_count, @dim)
          SimdHelpers.sub_f32_ptrs(vptr, @centroids.to_unsafe + cid.to_i64 * @dim, @add_res_buf, @dim)
          @pq.encode_into(@add_res_buf, @add_code_buf)
          pos = @lists[cid].append(id, @add_code_buf, @m, is_zero)
          @id_to_loc[id] = {cid, pos}
          @zero_norm_count += 1 if is_zero
          @live_count += 1
        else
          normed = Array(Float32).new(@dim, 0.0_f32)
          is_zero = false
          if @metric.cosine?
            is_zero = SimdHelpers.copy_normalized_checked(src_ptr, normed.to_unsafe, @dim)
          else
            normed.to_unsafe.copy_from(src_ptr, @dim)
          end
          pos = @staging_ids.size
          @staging_ids << id
          @staging_vecs << normed
          @staging_zero << is_zero
          @id_to_loc[id] = {-1, pos}
          @zero_norm_count += 1 if is_zero
          @live_count += 1
        end
      end
    end

    # Removes the vector with the given *id* via O(1) swap-remove within its
    # cluster (or staging) list.
    #
    # Returns `true` if the vector existed and was removed, or `false` otherwise.
    def delete(id : Int64) : Bool
      @lock.write { delete_unlocked(id) }
    end

    # Probes the closest `nprobe || self.nprobe` Voronoi partitions using
    # residual Asymmetric Distance Computation (ADC) and returns up to *k*
    # `{id, distance}` pairs sorted ascending by `{distance, id}`.
    #
    # If the index is untrained and `#size >= #nlist`, coarse centroids and PQ
    # codebooks are lazily trained from staged vectors before searching; while
    # `#size < #nlist`, staged vectors are scanned exactly. Returns an empty
    # array when `k <= 0` or the index is empty.
    #
    # Raises `ArgumentError` if *query* contains non-finite values or does not
    # match the index's `#dimension`.
    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      nprobe : Int32? = nil,
    ) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      loop do
        needs_train = false
        result = @lock.read do
          return [] of {Int64, Float64} if @live_count == 0
          dim = @dim
          unless query.size == dim
            raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
          end

          if !@trained && @live_count >= @nlist
            needs_train = true
            next nil
          end

          scratch, slot_idx = acquire_scratch
          begin
            scratch.ensure(dim, @centroids_count, @table_len)
            q_is_zero = false
            qptr = if @metric.cosine?
                     q_is_zero = SimdHelpers.copy_normalized_checked(query.to_unsafe, scratch.query_buf, dim)
                     scratch.query_buf
                   else
                     query.to_unsafe
                   end

            collector = scratch.collector
            collector.reset(Math.min(k, @live_count))

            if !@trained
              @staging_ids.size.times do |i|
                d = exact_metric_distance_ptrs(qptr, @staging_vecs[i].to_unsafe, dim)
                collector.consider(@staging_ids[i], d)
              end
              next collector.finish
            end

            eff_probe = Math.min(nprobe || @nprobe, @centroids_count)
            cptr = @centroids.to_unsafe
            cdists = scratch.cdists
            score_centroids(qptr, cptr, @centroids_count, dim, cdists)
            SimdHelpers.select_top_centroids(cdists, @centroids_count, eff_probe)

            tptr = scratch.table
            q_res_ptr = scratch.q_res
            lists_ptr = @lists.to_unsafe
            m_val = @m

            if @metric.dot_product?
              @pq.build_dot_table_into(qptr, tptr)
              pi = 0
              while pi < eff_probe
                cid = cdists[pi][0]
                q_dot_c = -cdists[pi][1].to_f64
                scan_pq_dot_cluster(lists_ptr[cid], tptr, q_dot_c, m_val, collector)
                pi += 1
              end
            elsif @metric.cosine? || @metric.l2?
              if @has_precomp_l2
                q_dot_ptr = scratch.q_dot_table
                @pq.build_dot_table_into(qptr, q_dot_ptr)
                SimdHelpers.scale_f32_in_place(q_dot_ptr, -2.0_f32, @table_len)
                precomp_base = @precomp_l2
                tlen = @table_len
                has_zeros = q_is_zero || @zero_norm_count > 0

                pi = 0
                while pi < eff_probe
                  cid = cdists[pi][0]
                  coarse_d2 = cdists[pi][1]
                  list = lists_ptr[cid]
                  pi += 1
                  next if list.count == 0
                  SimdHelpers.add_f32_ptrs(precomp_base + cid.to_i64 * tlen, q_dot_ptr, tptr, tlen)
                  if @metric.cosine?
                    if has_zeros
                      scan_pq_cosine_cluster_checked(list, tptr, coarse_d2, q_is_zero, m_val, collector)
                    else
                      scan_pq_cosine_cluster_fast(list, tptr, coarse_d2, m_val, collector)
                    end
                  else
                    scan_pq_l2_cluster_fast(list, tptr, coarse_d2, m_val, collector)
                  end
                end
              else
                has_zeros = q_is_zero || @zero_norm_count > 0
                pi = 0
                while pi < eff_probe
                  cid = cdists[pi][0]
                  list = lists_ptr[cid]
                  pi += 1
                  next if list.count == 0
                  SimdHelpers.sub_f32_ptrs(qptr, cptr + cid.to_i64 * dim, q_res_ptr, dim)
                  @pq.build_l2_table_into(q_res_ptr, tptr)
                  if @metric.cosine?
                    if has_zeros
                      scan_pq_cosine_cluster_checked(list, tptr, 0.0_f32, q_is_zero, m_val, collector)
                    else
                      scan_pq_cosine_cluster_fast(list, tptr, 0.0_f32, m_val, collector)
                    end
                  else
                    scan_pq_l2_cluster_fast(list, tptr, 0.0_f32, m_val, collector)
                  end
                end
              end
            elsif @metric.l1?
              pi = 0
              while pi < eff_probe
                cid = cdists[pi][0]
                list = lists_ptr[cid]
                pi += 1
                next if list.count == 0
                SimdHelpers.sub_f32_ptrs(qptr, cptr + cid.to_i64 * dim, q_res_ptr, dim)
                @pq.build_l1_table_into(q_res_ptr, tptr)
                ids_ptr = list.ids
                cbuf = list.codes
                lcnt = list.count
                i = 0
                while i < lcnt
                  collector.consider(ids_ptr[i], @pq.adc_distance(tptr, cbuf + i.to_i64 * m_val))
                  i += 1
                end
              end
            else
              rptr = scratch.recon
              pi = 0
              while pi < eff_probe
                cid = cdists[pi][0]
                cvec = cptr + cid.to_i64 * dim
                list = lists_ptr[cid]
                ids_ptr = list.ids
                cbuf = list.codes
                lcnt = list.count
                i = 0
                while i < lcnt
                  @pq.decode_into(cbuf + i.to_i64 * m_val, rptr)
                  SimdHelpers.add_f32_ptrs(rptr, cvec, rptr, dim)
                  collector.consider(ids_ptr[i], exact_metric_distance_ptrs(qptr, rptr, dim))
                  i += 1
                end
                pi += 1
              end
            end

            collector.finish
          ensure
            release_scratch(slot_idx)
          end
        end
        return result if result

        if needs_train
          @lock.write do
            if !@trained && @live_count >= @nlist
              train_from_staging_unlocked
            end
          end
        end
      end
    end

    # Probes the closest `nprobe || self.nprobe` Voronoi partitions using
    # residual ADC and returns up to *k* `{id, distance}` pairs whose IDs
    # satisfy *filter*, sorted ascending by `{distance, id}`.
    #
    # Lazily auto-trains once `#size >= #nlist`, or scans staged vectors exactly
    # before then. The block is evaluated before distance computation for each
    # candidate in the probed cells.
    #
    # Raises `ArgumentError` if *query* contains non-finite values or does not
    # match the index's `#dimension`.
    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      nprobe : Int32? = nil,
      &filter : Int64 -> Bool
    ) : Array({Int64, Float64})
      return [] of {Int64, Float64} if k <= 0
      VectorDistance.validate_finite!(query.to_unsafe, query.size)

      loop do
        needs_train = false
        result = @lock.read do
          return [] of {Int64, Float64} if @live_count == 0
          dim = @dim
          unless query.size == dim
            raise ArgumentError.new("Query dimension mismatch: expected #{dim}, got #{query.size}")
          end

          if !@trained && @live_count >= @nlist
            needs_train = true
            next nil
          end

          scratch, slot_idx = acquire_scratch
          begin
            scratch.ensure(dim, @centroids_count, @table_len)
            q_is_zero = false
            qptr = if @metric.cosine?
                     q_is_zero = SimdHelpers.copy_normalized_checked(query.to_unsafe, scratch.query_buf, dim)
                     scratch.query_buf
                   else
                     query.to_unsafe
                   end

            collector = scratch.collector
            collector.reset(Math.min(k, @live_count))

            if !@trained
              @staging_ids.size.times do |i|
                id = @staging_ids[i]
                next unless yield id
                d = exact_metric_distance_ptrs(qptr, @staging_vecs[i].to_unsafe, dim)
                collector.consider(id, d)
              end
              next collector.finish
            end

            eff_probe = Math.min(nprobe || @nprobe, @centroids_count)
            cptr = @centroids.to_unsafe
            cdists = scratch.cdists
            score_centroids(qptr, cptr, @centroids_count, dim, cdists)
            SimdHelpers.select_top_centroids(cdists, @centroids_count, eff_probe)

            tptr = scratch.table
            q_res_ptr = scratch.q_res
            lists_ptr = @lists.to_unsafe
            m_val = @m

            if @metric.dot_product?
              @pq.build_dot_table_into(qptr, tptr)
              pi = 0
              while pi < eff_probe
                cid = cdists[pi][0]
                q_dot_c = -cdists[pi][1].to_f64
                list = lists_ptr[cid]
                ids_ptr = list.ids
                cbuf = list.codes
                lcnt = list.count
                i = 0
                while i < lcnt
                  id = ids_ptr[i]
                  if yield id
                    collector.consider(id, -(q_dot_c + @pq.adc_distance(tptr, cbuf + i.to_i64 * m_val)))
                  end
                  i += 1
                end
                pi += 1
              end
            elsif @metric.cosine? || @metric.l2?
              q_dot_ptr = scratch.q_dot_table
              if @has_precomp_l2
                @pq.build_dot_table_into(qptr, q_dot_ptr)
                SimdHelpers.scale_f32_in_place(q_dot_ptr, -2.0_f32, @table_len)
              end
              pi = 0
              while pi < eff_probe
                cid = cdists[pi][0]
                coarse_d2 = @has_precomp_l2 ? cdists[pi][1].to_f64 : 0.0
                list = lists_ptr[cid]
                pi += 1
                next if list.count == 0
                if @has_precomp_l2
                  SimdHelpers.add_f32_ptrs(@precomp_l2 + cid.to_i64 * @table_len, q_dot_ptr, tptr, @table_len)
                else
                  SimdHelpers.sub_f32_ptrs(qptr, cptr + cid.to_i64 * dim, q_res_ptr, dim)
                  @pq.build_l2_table_into(q_res_ptr, tptr)
                end
                ids_ptr = list.ids
                cbuf = list.codes
                zptr = list.zero_norm
                lcnt = list.count
                i = 0
                while i < lcnt
                  id = ids_ptr[i]
                  if yield id
                    d2 = coarse_d2 + @pq.adc_distance(tptr, cbuf + i.to_i64 * m_val)
                    d = if @metric.cosine?
                          (q_is_zero || zptr[i] != 0_u8) ? 1.0 : (0.5 * d2).clamp(0.0, 2.0)
                        else
                          Math.sqrt(Math.max(0.0, d2))
                        end
                    collector.consider(id, d)
                  end
                  i += 1
                end
              end
            elsif @metric.l1?
              pi = 0
              while pi < eff_probe
                cid = cdists[pi][0]
                list = lists_ptr[cid]
                pi += 1
                next if list.count == 0
                SimdHelpers.sub_f32_ptrs(qptr, cptr + cid.to_i64 * dim, q_res_ptr, dim)
                @pq.build_l1_table_into(q_res_ptr, tptr)
                ids_ptr = list.ids
                cbuf = list.codes
                lcnt = list.count
                i = 0
                while i < lcnt
                  id = ids_ptr[i]
                  if yield id
                    collector.consider(id, @pq.adc_distance(tptr, cbuf + i.to_i64 * m_val))
                  end
                  i += 1
                end
              end
            else
              rptr = scratch.recon
              pi = 0
              while pi < eff_probe
                cid = cdists[pi][0]
                cvec = cptr + cid.to_i64 * dim
                list = lists_ptr[cid]
                ids_ptr = list.ids
                cbuf = list.codes
                lcnt = list.count
                i = 0
                while i < lcnt
                  id = ids_ptr[i]
                  if yield id
                    @pq.decode_into(cbuf + i.to_i64 * m_val, rptr)
                    SimdHelpers.add_f32_ptrs(rptr, cvec, rptr, dim)
                    collector.consider(id, exact_metric_distance_ptrs(qptr, rptr, dim))
                  end
                  i += 1
                end
                pi += 1
              end
            end

            collector.finish
          ensure
            release_scratch(slot_idx)
          end
        end
        return result if result

        if needs_train
          @lock.write do
            if !@trained && @live_count >= @nlist
              train_from_staging_unlocked
            end
          end
        end
      end
    end

    private def delete_unlocked(id : Int64) : Bool
      loc = @id_to_loc.delete(id)
      return false unless loc
      cid, pos = loc
      if cid < 0
        removed_zero = @staging_zero[pos]
        last = @staging_ids.size - 1
        if pos != last
          moved_id = @staging_ids[last]
          @staging_ids[pos] = moved_id
          @staging_vecs[pos] = @staging_vecs[last]
          @staging_zero[pos] = @staging_zero[last]
          @id_to_loc[moved_id] = {-1, pos}
        end
        @staging_ids.pop
        @staging_vecs.pop
        @staging_zero.pop
        @zero_norm_count -= 1 if removed_zero
      else
        moved_id, removed_zero = @lists[cid].swap_remove(pos, @m)
        if mid = moved_id
          @id_to_loc[mid] = {cid, pos}
        end
        @zero_norm_count -= 1 if removed_zero
      end
      @live_count -= 1
      true
    end

    @[AlwaysInline]
    private def scan_pq_cosine_cluster_fast(
      list : PqClusterList,
      tptr : Pointer(Float32),
      coarse_d2 : Float32,
      m_val : Int32,
      collector : TopKCollector,
    ) : Nil
      n = list.count
      ids_ptr = list.ids
      cp = list.codes
      stride = m_val.to_i64
      max_adc = collector.full? ? (2.0 * collector.worst_dist - coarse_d2.to_f64).to_f32 + 1e-5_f32 : Float32::INFINITY

      i = 0
      limit4 = n & ~3
      while i < limit4
        a0, a1, a2, a3 = @pq.adc_distance_f32_x4(tptr, cp, cp + stride, cp + (stride << 1), cp + stride * 3)
        if a0 <= max_adc
          collector.consider(ids_ptr[i], (0.5 * (coarse_d2.to_f64 + a0.to_f64)).clamp(0.0, 2.0))
          max_adc = (2.0 * collector.worst_dist - coarse_d2.to_f64).to_f32 + 1e-5_f32 if collector.full?
        end
        if a1 <= max_adc
          collector.consider(ids_ptr[i + 1], (0.5 * (coarse_d2.to_f64 + a1.to_f64)).clamp(0.0, 2.0))
          max_adc = (2.0 * collector.worst_dist - coarse_d2.to_f64).to_f32 + 1e-5_f32 if collector.full?
        end
        if a2 <= max_adc
          collector.consider(ids_ptr[i + 2], (0.5 * (coarse_d2.to_f64 + a2.to_f64)).clamp(0.0, 2.0))
          max_adc = (2.0 * collector.worst_dist - coarse_d2.to_f64).to_f32 + 1e-5_f32 if collector.full?
        end
        if a3 <= max_adc
          collector.consider(ids_ptr[i + 3], (0.5 * (coarse_d2.to_f64 + a3.to_f64)).clamp(0.0, 2.0))
          max_adc = (2.0 * collector.worst_dist - coarse_d2.to_f64).to_f32 + 1e-5_f32 if collector.full?
        end
        cp += stride << 2
        i += 4
      end
      while i < n
        a = @pq.adc_distance(tptr, cp).to_f32
        if a <= max_adc
          collector.consider(ids_ptr[i], (0.5 * (coarse_d2.to_f64 + a.to_f64)).clamp(0.0, 2.0))
          max_adc = (2.0 * collector.worst_dist - coarse_d2.to_f64).to_f32 + 1e-5_f32 if collector.full?
        end
        cp += stride
        i += 1
      end
    end

    private def scan_pq_cosine_cluster_checked(
      list : PqClusterList,
      tptr : Pointer(Float32),
      coarse_d2 : Float32,
      q_is_zero : Bool,
      m_val : Int32,
      collector : TopKCollector,
    ) : Nil
      n = list.count
      ids_ptr = list.ids
      cbuf = list.codes
      zptr = list.zero_norm
      i = 0
      while i < n
        d = if q_is_zero || zptr[i] != 0_u8
              1.0
            else
              (0.5 * (coarse_d2.to_f64 + @pq.adc_distance(tptr, cbuf + i.to_i64 * m_val))).clamp(0.0, 2.0)
            end
        collector.consider(ids_ptr[i], d)
        i += 1
      end
    end

    @[AlwaysInline]
    private def scan_pq_l2_cluster_fast(
      list : PqClusterList,
      tptr : Pointer(Float32),
      coarse_d2 : Float32,
      m_val : Int32,
      collector : TopKCollector,
    ) : Nil
      n = list.count
      ids_ptr = list.ids
      cp = list.codes
      stride = m_val.to_i64
      max_adc = if collector.full?
                  w = collector.worst_dist
                  (w * w - coarse_d2.to_f64).to_f32 + 1e-5_f32
                else
                  Float32::INFINITY
                end

      i = 0
      limit4 = n & ~3
      while i < limit4
        a0, a1, a2, a3 = @pq.adc_distance_f32_x4(tptr, cp, cp + stride, cp + (stride << 1), cp + stride * 3)
        if a0 <= max_adc
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, coarse_d2.to_f64 + a0.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_adc = (w * w - coarse_d2.to_f64).to_f32 + 1e-5_f32
          end
        end
        if a1 <= max_adc
          collector.consider(ids_ptr[i + 1], Math.sqrt(Math.max(0.0, coarse_d2.to_f64 + a1.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_adc = (w * w - coarse_d2.to_f64).to_f32 + 1e-5_f32
          end
        end
        if a2 <= max_adc
          collector.consider(ids_ptr[i + 2], Math.sqrt(Math.max(0.0, coarse_d2.to_f64 + a2.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_adc = (w * w - coarse_d2.to_f64).to_f32 + 1e-5_f32
          end
        end
        if a3 <= max_adc
          collector.consider(ids_ptr[i + 3], Math.sqrt(Math.max(0.0, coarse_d2.to_f64 + a3.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_adc = (w * w - coarse_d2.to_f64).to_f32 + 1e-5_f32
          end
        end
        cp += stride << 2
        i += 4
      end
      while i < n
        a = @pq.adc_distance(tptr, cp).to_f32
        if a <= max_adc
          collector.consider(ids_ptr[i], Math.sqrt(Math.max(0.0, coarse_d2.to_f64 + a.to_f64)))
          if collector.full?
            w = collector.worst_dist
            max_adc = (w * w - coarse_d2.to_f64).to_f32 + 1e-5_f32
          end
        end
        cp += stride
        i += 1
      end
    end

    @[AlwaysInline]
    private def scan_pq_dot_cluster(
      list : PqClusterList,
      tptr : Pointer(Float32),
      q_dot_c : Float64,
      m_val : Int32,
      collector : TopKCollector,
    ) : Nil
      n = list.count
      return if n == 0
      ids_ptr = list.ids
      cp = list.codes
      stride = m_val.to_i64
      min_adc = collector.full? ? (-collector.worst_dist - q_dot_c).to_f32 - 1e-5_f32 : -Float32::INFINITY

      i = 0
      limit4 = n & ~3
      while i < limit4
        a0, a1, a2, a3 = @pq.adc_distance_f32_x4(tptr, cp, cp + stride, cp + (stride << 1), cp + stride * 3)
        if a0 >= min_adc
          collector.consider(ids_ptr[i], -(q_dot_c + a0.to_f64))
          min_adc = (-collector.worst_dist - q_dot_c).to_f32 - 1e-5_f32 if collector.full?
        end
        if a1 >= min_adc
          collector.consider(ids_ptr[i + 1], -(q_dot_c + a1.to_f64))
          min_adc = (-collector.worst_dist - q_dot_c).to_f32 - 1e-5_f32 if collector.full?
        end
        if a2 >= min_adc
          collector.consider(ids_ptr[i + 2], -(q_dot_c + a2.to_f64))
          min_adc = (-collector.worst_dist - q_dot_c).to_f32 - 1e-5_f32 if collector.full?
        end
        if a3 >= min_adc
          collector.consider(ids_ptr[i + 3], -(q_dot_c + a3.to_f64))
          min_adc = (-collector.worst_dist - q_dot_c).to_f32 - 1e-5_f32 if collector.full?
        end
        cp += stride << 2
        i += 4
      end
      while i < n
        a = @pq.adc_distance(tptr, cp).to_f32
        if a >= min_adc
          collector.consider(ids_ptr[i], -(q_dot_c + a.to_f64))
          min_adc = (-collector.worst_dist - q_dot_c).to_f32 - 1e-5_f32 if collector.full?
        end
        cp += stride
        i += 1
      end
    end

    @[AlwaysInline]
    private def score_centroids(
      qptr : Pointer(Float32),
      cptr : Pointer(Float32),
      k : Int32,
      dim : Int32,
      cdists : Pointer({Int32, Float32}),
    ) : Nil
      c = 0
      limit4 = k & ~3
      stride = dim.to_i64
      if @metric.dot_product?
        while c < limit4
          s0, s1, s2, s3 = VectorDistance.dot_product_f32_ptr_x4(
            qptr, cptr + c.to_i64 * stride, cptr + (c + 1).to_i64 * stride,
            cptr + (c + 2).to_i64 * stride, cptr + (c + 3).to_i64 * stride, dim
          )
          cdists[c] = {c, -s0}
          cdists[c + 1] = {c + 1, -s1}
          cdists[c + 2] = {c + 2, -s2}
          cdists[c + 3] = {c + 3, -s3}
          c += 4
        end
        while c < k
          cdists[c] = {c, -VectorDistance.dot_product_f32_ptr(qptr, cptr + c.to_i64 * stride, dim)}
          c += 1
        end
      else
        while c < limit4
          d0, d1, d2, d3 = VectorDistance.l2_squared_f32_ptr_x4(
            qptr, cptr + c.to_i64 * stride, cptr + (c + 1).to_i64 * stride,
            cptr + (c + 2).to_i64 * stride, cptr + (c + 3).to_i64 * stride, dim
          )
          cdists[c] = {c, d0}
          cdists[c + 1] = {c + 1, d1}
          cdists[c + 2] = {c + 2, d2}
          cdists[c + 3] = {c + 3, d3}
          c += 4
        end
        while c < k
          cdists[c] = {c, VectorDistance.l2_squared_f32_ptr(qptr, cptr + c.to_i64 * stride, dim)}
          c += 1
        end
      end
    end

    private def train_from_staging_unlocked : Nil
      dim = @dim
      n = @staging_vecs.size
      buf = Array(Float32).new(n * dim, 0.0_f32)
      bptr = buf.to_unsafe
      n.times do |i|
        (bptr + i.to_i64 * dim).copy_from(@staging_vecs[i].to_unsafe, dim)
      end
      train_from_buffer_unlocked(bptr, n)
    end

    private def train_from_buffer_unlocked(tptr : Pointer(Float32), n : Int32) : Nil
      dim = @dim
      # 1. Train coarse Voronoi centroids via k-means++ + Lloyd's iterations
      run_coarse_kmeans_unlocked(tptr, n)

      # 2. Compute residuals `r = x - centroid(x)` for all training vectors
      residuals = Array(Float32).new(n * dim, 0.0_f32)
      rptr = residuals.to_unsafe
      cptr = @centroids.to_unsafe
      n.times do |i|
        vptr = tptr + i.to_i64 * dim
        cid = SimdHelpers.nearest_centroid_l2(vptr, cptr, @centroids_count, dim)
        SimdHelpers.sub_f32_ptrs(vptr, cptr + cid.to_i64 * dim, rptr + i.to_i64 * dim, dim)
      end

      # 3. Train residual Product Quantizer codebooks
      @pq.train_contiguous(rptr, n, dim)
      @table_len = @m * @pq.actual_ksub

      # 4. Precompute residual L2 tables `||r_{s,j}||^2 + 2 * (c_{p,s} · r_{s,j})` for fast Cosine/L2 queries
      build_precomp_l2_unlocked if @metric.cosine? || @metric.l2?

      @lists = Array(PqClusterList).new(@centroids_count) { PqClusterList.new }
      @trained = true

      # 5. Encode any staged vectors and free staging storage
      unless @staging_ids.empty?
        ensure_add_bufs(dim)
        @id_to_loc.clear
        @staging_ids.size.times do |i|
          id = @staging_ids[i]
          vptr = @staging_vecs[i].to_unsafe
          is_zero = @staging_zero[i]
          cid = SimdHelpers.nearest_centroid_l2(vptr, cptr, @centroids_count, dim)
          SimdHelpers.sub_f32_ptrs(vptr, cptr + cid.to_i64 * dim, @add_res_buf, dim)
          @pq.encode_into(@add_res_buf, @add_code_buf)
          pos = @lists[cid].append(id, @add_code_buf, @m, is_zero)
          @id_to_loc[id] = {cid, pos}
        end
        @staging_ids.clear
        @staging_vecs.clear
        @staging_zero.clear
      end
    end

    private def build_precomp_l2_unlocked : Nil
      total = @centroids_count.to_i64 * @table_len.to_i64
      if total <= 0 || total > 4_000_000_i64
        @has_precomp_l2 = false
        return
      end

      @precomp_l2 = Pointer(Float32).malloc(total)
      ksub = @pq.actual_ksub
      sd = @pq.sub_dim
      cb_ptr = @pq.codebooks.to_unsafe

      # Compute `r_norm_sq[s * ksub + j] = ||r_{s,j}||^2` once
      r_norm_sq = Array(Float32).new(@table_len, 0.0_f32)
      rn_ptr = r_norm_sq.to_unsafe
      @m.times do |sub|
        cbase = cb_ptr + (sub.to_i64 * ksub * sd)
        tbase = rn_ptr + (sub.to_i64 * ksub)
        ksub.times do |j|
          tbase[j] = VectorDistance.norm_sq_f32_ptr(cbase + j.to_i64 * sd, sd)
        end
      end

      # For each coarse centroid `p`: `precomp[p, u] = r_norm_sq[u] + 2 * (c_p · r_u)`
      cptr = @centroids.to_unsafe
      dim = @dim
      tlen = @table_len
      @centroids_count.times do |p|
        dst = @precomp_l2 + p.to_i64 * tlen
        @pq.build_dot_table_into(cptr + p.to_i64 * dim, dst)
        SimdHelpers.scale_f32_in_place(dst, 2.0_f32, tlen)
        SimdHelpers.add_f32_ptrs(dst, rn_ptr, dst, tlen)
      end
      @has_precomp_l2 = true
    end

    private def run_coarse_kmeans_unlocked(tptr : Pointer(Float32), n : Int32) : Nil
      dim = @dim
      k = Math.min(@nlist, n)
      @centroids_count = k
      @centroids = Array(Float32).new(k * dim, 0.0_f32)
      cptr = @centroids.to_unsafe

      first = (@rng.next_u % n.to_u32).to_i32
      cptr.copy_from(tptr + first.to_i64 * dim, dim)

      min_d2 = Array(Float64).new(n, Float64::INFINITY)
      (1...k).each do |ci|
        prev_c = cptr + (ci - 1).to_i64 * dim
        total_d2 = 0.0
        n.times do |i|
          d2 = VectorDistance.l2_squared_f32_ptr(tptr + i.to_i64 * dim, prev_c, dim).to_f64
          min_d2[i] = d2 if d2 < min_d2[i]
          total_d2 += min_d2[i]
        end

        chosen = if total_d2 <= 0.0
                   ci % n
                 else
                   r = @rng.next_float * total_d2
                   acc = 0.0
                   pick = n - 1
                   n.times do |i|
                     acc += min_d2[i]
                     if acc >= r
                       pick = i
                       break
                     end
                   end
                   pick
                 end
        (cptr + ci.to_i64 * dim).copy_from(tptr + chosen.to_i64 * dim, dim)
      end

      assign = Array(Int32).new(n, 0)
      sums = Array(Float64).new(k * dim, 0.0)
      counts = Array(Int32).new(k, 0)

      @max_kmeans_iters.times do
        changed = false
        sums.fill(0.0)
        counts.fill(0)

        n.times do |i|
          vptr = tptr + i.to_i64 * dim
          best_c = SimdHelpers.nearest_centroid_l2(vptr, cptr, k, dim)
          if assign[i] != best_c
            assign[i] = best_c
            changed = true
          end
          counts[best_c] += 1
          sbase = best_c * dim
          d_idx = 0
          while d_idx < dim
            sums[sbase + d_idx] += vptr[d_idx].to_f64
            d_idx += 1
          end
        end

        k.times do |c|
          cnt = counts[c]
          next if cnt == 0
          inv = 1.0 / cnt.to_f64
          cbase = cptr + c.to_i64 * dim
          sbase = c * dim
          d_idx = 0
          while d_idx < dim
            cbase[d_idx] = (sums[sbase + d_idx] * inv).to_f32
            d_idx += 1
          end
        end

        break unless changed
      end
    end

    private def ensure_add_bufs(dim : Int32) : Nil
      if dim > @add_buf_dim
        @add_norm_buf = @add_norm_buf.null? ? Pointer(Float32).malloc(dim) : @add_norm_buf.realloc(dim)
        @add_res_buf = @add_res_buf.null? ? Pointer(Float32).malloc(dim) : @add_res_buf.realloc(dim)
        @add_buf_dim = dim
      end
    end

    @[AlwaysInline]
    private def acquire_scratch : {IvfPqScratch, Int32}
      loop do
        mask = @scratch_free_mask.get(:acquire)
        break if mask == 0_u64
        bit = mask & (0_u64 &- mask)
        idx = bit.trailing_zeros_count.to_i32
        _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
        return {@scratch_slots.to_unsafe[idx], idx} if ok
      end
      acquire_scratch_slow
    end

    @[NoInline]
    private def acquire_scratch_slow : {IvfPqScratch, Int32}
      @pool_mutex.synchronize do
        mask = @scratch_free_mask.get(:acquire)
        if mask != 0_u64
          bit = mask & (0_u64 &- mask)
          idx = bit.trailing_zeros_count.to_i32
          _, ok = @scratch_free_mask.compare_and_set(mask, mask ^ bit, :acquire_release, :relaxed)
          return {@scratch_slots.to_unsafe[idx], idx} if ok
        end
        s = IvfPqScratch.new
        if @scratch_slots.size < 64
          idx = @scratch_slots.size
          @scratch_slots << s
          return {s, idx}
        end
        {s, -1}
      end
    end

    @[AlwaysInline]
    private def release_scratch(slot_idx : Int32) : Nil
      @scratch_free_mask.or(1_u64 << slot_idx, :release) if slot_idx >= 0
    end

    @[AlwaysInline]
    private def exact_metric_distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float64
      case @metric
      when Metric::Cosine
        (1.0 - VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64).clamp(0.0, 2.0)
      when Metric::L2
        Math.sqrt(Math.max(0.0, VectorDistance.l2_squared_f32_ptr(a, b, dim).to_f64))
      when Metric::DotProduct
        -VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64
      when Metric::L1
        VectorDistance.l1_distance_f32_ptr(a, b, dim).to_f64
      when Metric::Hamming
        VectorDistance.hamming_distance_f32_ptr(a, b, dim).to_f64
      else
        VectorDistance.chebyshev_distance_f32_ptr(a, b, dim).to_f64
      end
    end
  end
end
