require "math"
require "random"
require "sync"

module Ivf
  # Shared top-k max-heap helper keeping the `k` smallest `{id, distance}` pairs.
  private struct TopKCollector
    @data : Array({Int64, Float64})
    @k : Int32
    @worst : Float64

    def initialize(@k : Int32)
      @data = Array({Int64, Float64}).new(@k)
      @worst = Float64::INFINITY
    end

    @[AlwaysInline]
    def worst_dist : Float64
      @worst
    end

    @[AlwaysInline]
    def full? : Bool
      @data.size >= @k
    end

    @[AlwaysInline]
    def consider(id : Int64, dist : Float64) : Nil
      if @data.size < @k
        @data << {id, dist}
        sift_up(@data.size - 1)
        @worst = @data.to_unsafe[0][1] if @data.size == @k
      elsif dist < @worst || (dist == @worst && id < @data.to_unsafe[0][0])
        @data.to_unsafe[0] = {id, dist}
        sift_down(0)
        @worst = @data.to_unsafe[0][1]
      end
    end

    def finish : Array({Int64, Float64})
      @data.sort! do |a, b|
        cmp = (a[1] <=> b[1]) || 0
        cmp != 0 ? cmp : (a[0] <=> b[0])
      end
      @data
    end

    @[AlwaysInline]
    private def worse?(a : {Int64, Float64}, b : {Int64, Float64}) : Bool
      a[1] > b[1] || (a[1] == b[1] && a[0] > b[0])
    end

    @[AlwaysInline]
    private def sift_up(idx : Int32) : Nil
      ptr = @data.to_unsafe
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
      ptr = @data.to_unsafe
      n = @data.size
      item = ptr[idx]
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

  # Exact brute-force nearest-neighbor vector index (100% recall ground-truth
  # baseline for recall evaluation and small-to-medium datasets).
  class FlatIndex
    getter metric : Metric
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @dim : Int32 = 0
    @ids : Array(Int64)
    @id_to_slot : Hash(Int64, Int32)
    @vec_cap : Int32 = 0
    @vec_buf : Pointer(Float32) = Pointer(Float32).null

    def initialize(@metric : Metric = Metric::Cosine)
      @ids = [] of Int64
      @id_to_slot = {} of Int64 => Int32
      @dimension = nil
    end

    def size : Int32
      @lock.read { @ids.size }
    end

    def empty? : Bool
      size == 0
    end

    def contains?(id : Int64) : Bool
      @lock.read { @id_to_slot.has_key?(id) }
    end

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
          copy_normalized(src_ptr, dst, @dim)
        else
          dst.copy_from(src_ptr, @dim)
        end
      end
    end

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

    def search(query : Array(Float32) | Slice(Float32), k : Int32) : Array({Int64, Float64})
      search(query, k) { |_id| true }
    end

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

        q_arr : Array(Float32)? = nil
        qptr = if @metric.cosine?
                 buf = Array(Float32).new(dim, 0.0_f32)
                 copy_normalized(query.to_unsafe, buf.to_unsafe, dim)
                 q_arr = buf
                 buf.to_unsafe
               else
                 query.to_unsafe
               end

        collector = TopKCollector.new(Math.min(k, n))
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

        _ = q_arr
        collector.finish
      end
    end

    private def ensure_capacity(needed : Int32) : Nil
      return if needed <= @vec_cap
      new_cap = @vec_cap == 0 ? Math.max(256, needed) : Math.max(@vec_cap * 2, needed)
      @vec_buf = @vec_buf.null? ? Pointer(Float32).malloc(new_cap.to_i64 * @dim) : @vec_buf.realloc(new_cap.to_i64 * @dim)
      @vec_cap = new_cap
    end

    private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
      copy_normalized_checked(src, dst, n)
    end

    # Normalizes `src` into `dst`, returning `true` if `src` has zero norm.
    private def copy_normalized_checked(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Bool
      norm_sq = VectorDistance.dot_product_f32_ptr(src, src, n).to_f64
      if norm_sq <= 0.0
        dst.clear(n)
        return true
      end
      inv = (1.0 / Math.sqrt(norm_sq)).to_f32
      n.times { |i| dst[i] = src[i] * inv }
      false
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
  # delegated to `VectorDistance::ScalarQuantizer` and asymmetric full-precision
  # query evaluation.
  class ScalarQuantizedIndex
    getter metric : Metric
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @dim : Int32 = 0
    @sq : VectorDistance::ScalarQuantizer

    @ids : Array(Int64)
    @id_to_slot : Hash(Int64, Int32)
    @q_cap : Int32 = 0
    @q_buf : Pointer(Int8) = Pointer(Int8).null

    # Staging vectors before `train` is explicitly called (cleared once trained)
    @staging_vecs : Array(Array(Float32))

    def initialize(@metric : Metric = Metric::Cosine)
      @sq = VectorDistance::ScalarQuantizer.new
      @ids = [] of Int64
      @id_to_slot = {} of Int64 => Int32
      @staging_vecs = [] of Array(Float32)
      @dimension = nil
    end

    def size : Int32
      @lock.read { @ids.size }
    end

    def empty? : Bool
      size == 0
    end

    def trained? : Bool
      @lock.read { @sq.trained? }
    end

    def contains?(id : Int64) : Bool
      @lock.read { @id_to_slot.has_key?(id) }
    end

    # Quantized vector payload footprint in bytes (`size * dim` bytes vs `size * dim * 4` for Float32).
    def memory_bytes : Int64
      @lock.read { @ids.size.to_i64 * @dim.to_i64 }
    end

    # Calibrates per-dimension `[min, max]` quantization parameters from `vectors`
    # via `VectorDistance::ScalarQuantizer` and quantizes any previously staged vectors.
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

        normed = Array(Float32).new(@dim, 0.0_f32)
        if @metric.cosine?
          copy_normalized(src_ptr, normed.to_unsafe, @dim)
        else
          normed.to_unsafe.copy_from(src_ptr, @dim)
        end

        if @sq.trained?
          slot = if existing = @id_to_slot[id]?
                   existing
                 else
                   s = @ids.size
                   ensure_q_capacity(s + 1)
                   @ids << id
                   @id_to_slot[id] = s
                   s
                 end
          @sq.encode_into(normed.to_unsafe, @q_buf + slot.to_i64 * @dim)
        else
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
          else
            @staging_vecs[slot] = @staging_vecs[last]
          end
        end
        @ids.pop
        @staging_vecs.pop unless @sq.trained?
        true
      end
    end

    def search(query : Array(Float32) | Slice(Float32), k : Int32) : Array({Int64, Float64})
      search(query, k) { |_id| true }
    end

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

          q_arr = Array(Float32).new(dim, 0.0_f32)
          if @metric.cosine?
            copy_normalized(query.to_unsafe, q_arr.to_unsafe, dim)
          else
            q_arr.to_unsafe.copy_from(query.to_unsafe, dim)
          end
          qptr = q_arr.to_unsafe
          q_slice = Slice.new(qptr, dim)
          mins_ptr = @sq.mins.to_unsafe
          scales_ptr = @sq.scales.to_unsafe
          qbuf = @q_buf
          ids_ptr = @ids.to_unsafe

          collector = TopKCollector.new(Math.min(k, n))
          i = 0
          while i < n
            id = ids_ptr[i]
            if yield id
              d = asymmetric_distance(q_slice, qptr, qbuf + i.to_i64 * dim, mins_ptr, scales_ptr, dim)
              collector.consider(id, d)
            end
            i += 1
          end

          collector.finish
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

    private def train_unlocked(vectors : Array(Array(Float32)), already_normalized : Bool = false) : Nil
      dim = vectors[0].size
      @dim = dim
      @dimension = dim

      train_vecs = if @metric.cosine? && !already_normalized
                     vectors.map do |vec|
                       buf = Array(Float32).new(dim, 0.0_f32)
                       copy_normalized(vec.to_unsafe, buf.to_unsafe, dim)
                       buf
                     end
                   else
                     vectors
                   end

      @sq.train(train_vecs)

      unless @staging_vecs.empty?
        ensure_q_capacity(@staging_vecs.size)
        @staging_vecs.each_with_index do |sv, slot|
          @sq.encode_into(sv.to_unsafe, @q_buf + slot.to_i64 * dim)
        end
        @staging_vecs.clear
      end
    end

    private def ensure_q_capacity(needed : Int32) : Nil
      return if needed <= @q_cap
      new_cap = @q_cap == 0 ? Math.max(256, needed) : Math.max(@q_cap * 2, needed)
      @q_buf = @q_buf.null? ? Pointer(Int8).malloc(new_cap.to_i64 * @dim) : @q_buf.realloc(new_cap.to_i64 * @dim)
      @q_cap = new_cap
    end

    @[AlwaysInline]
    private def asymmetric_distance(
      q_slice : Slice(Float32),
      q : Pointer(Float32),
      code : Pointer(Int8),
      mins : Pointer(Float32),
      scales : Pointer(Float32),
      dim : Int32,
    ) : Float64
      case @metric
      when Metric::Cosine
        code_slice = Slice.new(code, dim)
        (1.0 - @sq.asymmetric_dot_product(q_slice, code_slice)).clamp(0.0, 2.0)
      when Metric::L2
        code_slice = Slice.new(code, dim)
        Math.sqrt(Math.max(0.0, @sq.asymmetric_l2_squared(q_slice, code_slice)))
      when Metric::DotProduct
        code_slice = Slice.new(code, dim)
        -@sq.asymmetric_dot_product(q_slice, code_slice)
      when Metric::L1
        sum = 0.0
        d = 0
        while d < dim
          v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
          sum += (q[d].to_f64 - v.to_f64).abs
          d += 1
        end
        sum
      when Metric::Hamming
        cnt = 0
        d = 0
        while d < dim
          v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
          cnt += 1 if (q[d] - v).abs > 1e-3_f32
          d += 1
        end
        cnt.to_f64
      else # Chebyshev
        best = 0.0
        d = 0
        while d < dim
          v = mins[d] + (code[d].to_i32 + 128).to_f32 * scales[d]
          diff = (q[d].to_f64 - v.to_f64).abs
          best = diff if diff > best
          d += 1
        end
        best
      end
    end

    private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
      copy_normalized_checked(src, dst, n)
    end

    # Normalizes `src` into `dst`, returning `true` if `src` has zero norm.
    private def copy_normalized_checked(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Bool
      norm_sq = VectorDistance.dot_product_f32_ptr(src, src, n).to_f64
      if norm_sq <= 0.0
        dst.clear(n)
        return true
      end
      inv = (1.0 / Math.sqrt(norm_sq)).to_f32
      n.times { |i| dst[i] = src[i] * inv }
      false
    end
  end

  # Concise alias for `ScalarQuantizedIndex`.
  alias Sq8Index = ScalarQuantizedIndex

  # Inverted File Flat (`IVF-Flat`) vector index partitioning vectors into `nlist`
  # k-means++ Voronoi cells (using L2 Voronoi assignment for accurate DotProduct
  # MIPS) and probing only the `nprobe` closest centroids at query time.
  class IvfFlatIndex
    getter metric : Metric
    getter nlist : Int32
    property nprobe : Int32
    getter max_kmeans_iters : Int32
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @dim : Int32 = 0
    @rng : Random::PCG32
    @trained : Bool = false

    # Flattened centroid matrix: `@centroids_count * @dim` Float32s
    @centroids_count : Int32 = 0
    @centroids : Array(Float32)

    # Inverted lists: per-centroid list of slot indices into `@vec_buf`
    @lists : Array(Array(Int32))
    @ids : Array(Int64)
    @deleted : Array(Bool)
    @id_to_slot : Hash(Int64, Int32)
    @slot_to_list : Array(Int32)
    @live_count : Int32 = 0
    @vec_cap : Int32 = 0
    @vec_buf : Pointer(Float32) = Pointer(Float32).null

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
      @lists = [] of Array(Int32)
      @ids = [] of Int64
      @deleted = [] of Bool
      @id_to_slot = {} of Int64 => Int32
      @slot_to_list = [] of Int32
      @dimension = nil
    end

    def size : Int32
      @lock.read { @live_count }
    end

    def empty? : Bool
      size == 0
    end

    def trained? : Bool
      @lock.read { @trained }
    end

    def contains?(id : Int64) : Bool
      @lock.read { @id_to_slot.has_key?(id) }
    end

    # Trains `min(nlist, vectors.size)` Voronoi centroids via k-means++ seeding
    # and Lloyd's iterations, then re-assigns any previously inserted vectors.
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
            copy_normalized(vectors[i].to_unsafe, dst, @dim)
          else
            dst.copy_from(vectors[i].to_unsafe, @dim)
          end
        end

        run_kmeans_unlocked(tptr, n)
        reassign_all_live_unlocked
      end
    end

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

        if old_slot = @id_to_slot[id]?
          @deleted[old_slot] = true
          @live_count -= 1
        end

        slot = @ids.size
        ensure_capacity(slot + 1)
        @ids << id
        @deleted << false
        @id_to_slot[id] = slot
        @live_count += 1

        dst = @vec_buf + slot.to_i64 * @dim
        if @metric.cosine?
          copy_normalized(src_ptr, dst, @dim)
        else
          dst.copy_from(src_ptr, @dim)
        end

        if @trained
          cid = nearest_centroid_unlocked(dst)
          @lists[cid] << slot
          @slot_to_list << cid
        else
          @slot_to_list << -1
        end
      end
    end

    def delete(id : Int64) : Bool
      @lock.write do
        slot = @id_to_slot.delete(id)
        return false unless slot
        unless @deleted[slot]
          @deleted[slot] = true
          @live_count -= 1
        end
        true
      end
    end

    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      nprobe : Int32? = nil,
    ) : Array({Int64, Float64})
      search(query, k, nprobe: nprobe) { |_id| true }
    end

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

          q_arr = Array(Float32).new(dim, 0.0_f32)
          if @metric.cosine?
            copy_normalized(query.to_unsafe, q_arr.to_unsafe, dim)
          else
            q_arr.to_unsafe.copy_from(query.to_unsafe, dim)
          end
          qptr = q_arr.to_unsafe
          ids_ptr = @ids.to_unsafe
          del_ptr = @deleted.to_unsafe
          vbuf = @vec_buf

          if !@trained
            collector = TopKCollector.new(Math.min(k, @live_count))
            @ids.size.times do |slot|
              next if del_ptr[slot]
              id = ids_ptr[slot]
              next unless yield id
              collector.consider(id, metric_distance_ptrs(qptr, vbuf + slot.to_i64 * dim, dim))
            end
            next collector.finish
          end

          eff_probe = Math.min(nprobe || @nprobe, @centroids_count)
          cptr = @centroids.to_unsafe
          cdists = Array({Int32, Float64}).new(@centroids_count) do |c|
            {c, centroid_distance_ptrs(qptr, cptr + c.to_i64 * dim, dim)}
          end
          cdists.sort_by!(&.[1])

          collector = TopKCollector.new(Math.min(k, @live_count))
          eff_probe.times do |pi|
            cid = cdists[pi][0]
            list = @lists[cid]
            lptr = list.to_unsafe
            lcnt = list.size
            i = 0
            while i < lcnt
              slot = lptr[i]
              i += 1
              next if del_ptr[slot]
              id = ids_ptr[slot]
              next unless yield id
              d = metric_distance_ptrs(qptr, vbuf + slot.to_i64 * dim, dim)
              collector.consider(id, d)
            end
          end

          collector.finish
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

    private def train_from_live_unlocked : Nil
      dim = @dim
      buf = Array(Float32).new(@live_count * dim, 0.0_f32)
      bptr = buf.to_unsafe
      k = 0
      @ids.size.times do |slot|
        next if @deleted[slot]
        (bptr + k.to_i64 * dim).copy_from(@vec_buf + slot.to_i64 * dim, dim)
        k += 1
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

      # Lloyd's iterations
      assign = Array(Int32).new(n, 0)
      sums = Array(Float64).new(k * dim, 0.0)
      counts = Array(Int32).new(k, 0)

      @max_kmeans_iters.times do
        changed = false
        sums.fill(0.0)
        counts.fill(0)

        n.times do |i|
          vptr = tptr + i.to_i64 * dim
          best_c = 0
          best_d = Float64::INFINITY
          k.times do |c|
            d = VectorDistance.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * dim, dim).to_f64
            if d < best_d
              best_d = d
              best_c = c
            end
          end
          if assign[i] != best_c
            assign[i] = best_c
            changed = true
          end
          counts[best_c] += 1
          sbase = best_c * dim
          dim.times { |d| sums[sbase + d] += vptr[d].to_f64 }
        end

        k.times do |c|
          cnt = counts[c]
          next if cnt == 0
          inv = 1.0 / cnt.to_f64
          cbase = cptr + c.to_i64 * dim
          sbase = c * dim
          dim.times { |d| cbase[d] = (sums[sbase + d] * inv).to_f32 }
          if @metric.cosine?
            copy_normalized(cbase, cbase, dim)
          end
        end

        break unless changed
      end

      @lists = Array(Array(Int32)).new(k) { [] of Int32 }
      @trained = true
    end

    private def reassign_all_live_unlocked : Nil
      @lists.each(&.clear)
      @ids.size.times do |slot|
        if @deleted[slot]
          @slot_to_list[slot] = -1
        else
          cid = nearest_centroid_unlocked(@vec_buf + slot.to_i64 * @dim)
          @lists[cid] << slot
          @slot_to_list[slot] = cid
        end
      end
    end

    @[AlwaysInline]
    private def nearest_centroid_unlocked(vptr : Pointer(Float32)) : Int32
      cptr = @centroids.to_unsafe
      dim = @dim
      best_c = 0
      best_d = Float64::INFINITY
      @centroids_count.times do |c|
        d = VectorDistance.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * dim, dim).to_f64
        if d < best_d
          best_d = d
          best_c = c
        end
      end
      best_c
    end

    @[AlwaysInline]
    private def centroid_distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float64
      case @metric
      when Metric::Cosine
        1.0 - VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64
      when Metric::DotProduct
        -VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64
      else
        VectorDistance.l2_squared_f32_ptr(a, b, dim).to_f64
      end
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

    private def ensure_capacity(needed : Int32) : Nil
      return if needed <= @vec_cap
      new_cap = @vec_cap == 0 ? Math.max(256, needed) : Math.max(@vec_cap * 2, needed)
      @vec_buf = @vec_buf.null? ? Pointer(Float32).malloc(new_cap.to_i64 * @dim) : @vec_buf.realloc(new_cap.to_i64 * @dim)
      @vec_cap = new_cap
    end

    private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
      copy_normalized_checked(src, dst, n)
    end

    # Normalizes `src` into `dst`, returning `true` if `src` has zero norm.
    private def copy_normalized_checked(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Bool
      norm_sq = VectorDistance.dot_product_f32_ptr(src, src, n).to_f64
      if norm_sq <= 0.0
        dst.clear(n)
        return true
      end
      inv = (1.0 / Math.sqrt(norm_sq)).to_f32
      n.times { |i| dst[i] = src[i] * inv }
      false
    end
  end

  # Inverted File with Residual Product Quantization (`IVF-PQ`) vector index.
  #
  # Partitions vectors into `nlist` coarse k-means++ Voronoi cells and encodes
  # each vector's residual `r = x - centroid(x)` into an `m`-byte
  # `VectorDistance::ProductQuantizer` code (achieving `4 * dim / m`x memory
  # compression vs raw `Float32`). At query time, probes the `nprobe` closest
  # centroids and evaluates candidates via Asymmetric Distance Computation (ADC)
  # lookup tables.
  class IvfPqIndex
    getter metric : Metric
    getter nlist : Int32
    property nprobe : Int32
    getter m : Int32
    getter ksub : Int32
    getter max_kmeans_iters : Int32
    getter dimension : Int32?

    @lock = Sync::RWLock.new
    @dim : Int32 = 0
    @rng : Random::PCG32
    @trained : Bool = false
    @pq : VectorDistance::ProductQuantizer

    # Flattened coarse centroid matrix: `@centroids_count * @dim` Float32s
    @centroids_count : Int32 = 0
    @centroids : Array(Float32)

    # Inverted lists of slot indices, compact `m`-byte PQ codes, and staging buffer before training
    @lists : Array(Array(Int32))
    @ids : Array(Int64)
    @deleted : Array(Bool)
    @zero_norm : Array(Bool)
    @id_to_slot : Hash(Int64, Int32)
    @live_count : Int32 = 0

    @code_cap : Int32 = 0
    @code_buf : Pointer(UInt8) = Pointer(UInt8).null
    @staging_vecs : Array(Array(Float32))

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
      @lists = [] of Array(Int32)
      @ids = [] of Int64
      @deleted = [] of Bool
      @zero_norm = [] of Bool
      @id_to_slot = {} of Int64 => Int32
      @staging_vecs = [] of Array(Float32)
      @dimension = nil
    end

    def size : Int32
      @lock.read { @live_count }
    end

    def empty? : Bool
      size == 0
    end

    def trained? : Bool
      @lock.read { @trained }
    end

    def contains?(id : Int64) : Bool
      @lock.read { @id_to_slot.has_key?(id) }
    end

    # Compact PQ code footprint in bytes for active vectors (`size * m` bytes).
    def memory_bytes : Int64
      @lock.read { @live_count.to_i64 * @m.to_i64 }
    end

    # Trains coarse Voronoi centroids and residual Product Quantizer codebooks
    # from `vectors`, then encodes and indexes any previously staged vectors.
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
            copy_normalized(vectors[i].to_unsafe, dst, @dim)
          else
            dst.copy_from(vectors[i].to_unsafe, @dim)
          end
        end

        train_from_buffer_unlocked(tptr, n)
      end
    end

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

        if old_slot = @id_to_slot[id]?
          unless @deleted[old_slot]
            @deleted[old_slot] = true
            @live_count -= 1
          end
        end

        slot = @ids.size
        @ids << id
        @deleted << false
        @id_to_slot[id] = slot
        @live_count += 1

        normed = Array(Float32).new(@dim, 0.0_f32)
        is_zero = false
        if @metric.cosine?
          is_zero = copy_normalized_checked(src_ptr, normed.to_unsafe, @dim)
        else
          normed.to_unsafe.copy_from(src_ptr, @dim)
        end
        @zero_norm << is_zero

        if @trained
          ensure_code_capacity(slot + 1)
          cid = nearest_centroid_unlocked(normed.to_unsafe)
          residual = Array(Float32).new(@dim, 0.0_f32)
          compute_residual(normed.to_unsafe, @centroids.to_unsafe + cid.to_i64 * @dim, residual.to_unsafe, @dim)
          @pq.encode_into(residual.to_unsafe, @code_buf + slot.to_i64 * @m)
          @lists[cid] << slot
        else
          @staging_vecs << normed
        end
      end
    end

    def delete(id : Int64) : Bool
      @lock.write do
        slot = @id_to_slot.delete(id)
        return false unless slot
        unless @deleted[slot]
          @deleted[slot] = true
          @live_count -= 1
        end
        true
      end
    end

    def search(
      query : Array(Float32) | Slice(Float32),
      k : Int32,
      nprobe : Int32? = nil,
    ) : Array({Int64, Float64})
      search(query, k, nprobe: nprobe) { |_id| true }
    end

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

          q_arr = Array(Float32).new(dim, 0.0_f32)
          q_is_zero = false
          if @metric.cosine?
            q_is_zero = copy_normalized_checked(query.to_unsafe, q_arr.to_unsafe, dim)
          else
            q_arr.to_unsafe.copy_from(query.to_unsafe, dim)
          end
          qptr = q_arr.to_unsafe
          ids_ptr = @ids.to_unsafe
          del_ptr = @deleted.to_unsafe
          zero_ptr = @zero_norm.to_unsafe

          # Fallback exact scan on staged vectors when fewer than nlist vectors exist and untrained
          if !@trained
            collector = TopKCollector.new(Math.min(k, @live_count))
            @ids.size.times do |slot|
              next if del_ptr[slot]
              id = ids_ptr[slot]
              next unless yield id
              d = exact_metric_distance_ptrs(qptr, @staging_vecs[slot].to_unsafe, dim)
              collector.consider(id, d)
            end
            next collector.finish
          end

          eff_probe = Math.min(nprobe || @nprobe, @centroids_count)
          cptr = @centroids.to_unsafe
          cdists = Array({Int32, Float64}).new(@centroids_count) do |c|
            {c, centroid_distance_ptrs(qptr, cptr + c.to_i64 * dim, dim)}
          end
          cdists.sort_by!(&.[1])

          collector = TopKCollector.new(Math.min(k, @live_count))
          cbuf = @code_buf
          m_val = @m
          table = Array(Float32).new(@m * @pq.actual_ksub, 0.0_f32)
          tptr = table.to_unsafe
          q_res = Array(Float32).new(dim, 0.0_f32)
          q_res_ptr = q_res.to_unsafe

          if @metric.dot_product?
            # Inner product decomposes cleanly: q · (c + r) = (q · c) + (q · r)
            @pq.build_dot_table_into(qptr, tptr)
            eff_probe.times do |pi|
              cid = cdists[pi][0]
              q_dot_c = VectorDistance.dot_product_f32_ptr(qptr, cptr + cid.to_i64 * dim, dim).to_f64
              list = @lists[cid]
              lptr = list.to_unsafe
              lcnt = list.size
              i = 0
              while i < lcnt
                slot = lptr[i]
                i += 1
                next if del_ptr[slot]
                id = ids_ptr[slot]
                next unless yield id
                d = -(q_dot_c + @pq.adc_distance(tptr, cbuf + slot.to_i64 * m_val))
                collector.consider(id, d)
              end
            end
          elsif @metric.l2? || @metric.cosine?
            eff_probe.times do |pi|
              cid = cdists[pi][0]
              compute_residual(qptr, cptr + cid.to_i64 * dim, q_res_ptr, dim)
              @pq.build_l2_table_into(q_res_ptr, tptr)
              list = @lists[cid]
              lptr = list.to_unsafe
              lcnt = list.size
              i = 0
              while i < lcnt
                slot = lptr[i]
                i += 1
                next if del_ptr[slot]
                id = ids_ptr[slot]
                next unless yield id
                d = if @metric.cosine?
                      if q_is_zero || zero_ptr[slot]
                        1.0
                      else
                        (0.5 * @pq.adc_distance(tptr, cbuf + slot.to_i64 * m_val)).clamp(0.0, 2.0)
                      end
                    else
                      Math.sqrt(Math.max(0.0, @pq.adc_distance(tptr, cbuf + slot.to_i64 * m_val)))
                    end
                collector.consider(id, d)
              end
            end
          elsif @metric.l1?
            eff_probe.times do |pi|
              cid = cdists[pi][0]
              compute_residual(qptr, cptr + cid.to_i64 * dim, q_res_ptr, dim)
              @pq.build_l1_table_into(q_res_ptr, tptr)
              list = @lists[cid]
              lptr = list.to_unsafe
              lcnt = list.size
              i = 0
              while i < lcnt
                slot = lptr[i]
                i += 1
                next if del_ptr[slot]
                id = ids_ptr[slot]
                next unless yield id
                d = @pq.adc_distance(tptr, cbuf + slot.to_i64 * m_val)
                collector.consider(id, d)
              end
            end
          else
            # Hamming / Chebyshev: reconstruct x_hat = centroid + pq.decode(code)
            recon = Array(Float32).new(dim, 0.0_f32)
            rptr = recon.to_unsafe
            eff_probe.times do |pi|
              cid = cdists[pi][0]
              cvec = cptr + cid.to_i64 * dim
              list = @lists[cid]
              lptr = list.to_unsafe
              lcnt = list.size
              i = 0
              while i < lcnt
                slot = lptr[i]
                i += 1
                next if del_ptr[slot]
                id = ids_ptr[slot]
                next unless yield id
                @pq.decode_into(cbuf + slot.to_i64 * m_val, rptr)
                dim.times { |di| rptr[di] += cvec[di] }
                d = exact_metric_distance_ptrs(qptr, rptr, dim)
                collector.consider(id, d)
              end
            end
          end

          collector.finish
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

    private def train_from_staging_unlocked : Nil
      dim = @dim
      buf = Array(Float32).new(@live_count * dim, 0.0_f32)
      bptr = buf.to_unsafe
      k = 0
      @ids.size.times do |slot|
        next if @deleted[slot]
        (bptr + k.to_i64 * dim).copy_from(@staging_vecs[slot].to_unsafe, dim)
        k += 1
      end
      train_from_buffer_unlocked(bptr, k)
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
        cid = nearest_centroid_unlocked(vptr)
        compute_residual(vptr, cptr + cid.to_i64 * dim, rptr + i.to_i64 * dim, dim)
      end

      # 3. Train residual Product Quantizer codebooks
      @pq.train_contiguous(rptr, n, dim)
      @lists = Array(Array(Int32)).new(@centroids_count) { [] of Int32 }
      @trained = true

      # 4. Encode any staged vectors and free staging storage
      unless @staging_vecs.empty?
        ensure_code_capacity(@ids.size)
        res_tmp = Array(Float32).new(dim, 0.0_f32)
        @ids.size.times do |slot|
          next if @deleted[slot]
          vptr = @staging_vecs[slot].to_unsafe
          cid = nearest_centroid_unlocked(vptr)
          compute_residual(vptr, cptr + cid.to_i64 * dim, res_tmp.to_unsafe, dim)
          @pq.encode_into(res_tmp.to_unsafe, @code_buf + slot.to_i64 * @m)
          @lists[cid] << slot
        end
        @staging_vecs.clear
      end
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
          best_c = 0
          best_d = Float64::INFINITY
          k.times do |c|
            d = VectorDistance.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * dim, dim).to_f64
            if d < best_d
              best_d = d
              best_c = c
            end
          end
          if assign[i] != best_c
            assign[i] = best_c
            changed = true
          end
          counts[best_c] += 1
          sbase = best_c * dim
          dim.times { |d| sums[sbase + d] += vptr[d].to_f64 }
        end

        k.times do |c|
          cnt = counts[c]
          next if cnt == 0
          inv = 1.0 / cnt.to_f64
          cbase = cptr + c.to_i64 * dim
          sbase = c * dim
          dim.times { |d| cbase[d] = (sums[sbase + d] * inv).to_f32 }
        end

        break unless changed
      end
    end

    @[AlwaysInline]
    private def compute_residual(vec : Pointer(Float32), centroid : Pointer(Float32), dst : Pointer(Float32), dim : Int32) : Nil
      i = 0
      while i < dim
        dst[i] = vec[i] - centroid[i]
        i += 1
      end
    end

    @[AlwaysInline]
    private def nearest_centroid_unlocked(vptr : Pointer(Float32)) : Int32
      cptr = @centroids.to_unsafe
      dim = @dim
      best_c = 0
      best_d = Float64::INFINITY
      @centroids_count.times do |c|
        d = VectorDistance.l2_squared_f32_ptr(vptr, cptr + c.to_i64 * dim, dim).to_f64
        if d < best_d
          best_d = d
          best_c = c
        end
      end
      best_c
    end

    @[AlwaysInline]
    private def centroid_distance_ptrs(a : Pointer(Float32), b : Pointer(Float32), dim : Int32) : Float64
      case @metric
      when Metric::DotProduct
        -VectorDistance.dot_product_f32_ptr(a, b, dim).to_f64
      else
        VectorDistance.l2_squared_f32_ptr(a, b, dim).to_f64
      end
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

    private def ensure_code_capacity(needed : Int32) : Nil
      return if needed <= @code_cap
      new_cap = @code_cap == 0 ? Math.max(256, needed) : Math.max(@code_cap * 2, needed)
      @code_buf = @code_buf.null? ? Pointer(UInt8).malloc(new_cap.to_i64 * @m) : @code_buf.realloc(new_cap.to_i64 * @m)
      @code_cap = new_cap
    end

    private def copy_normalized(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Nil
      copy_normalized_checked(src, dst, n)
    end

    # Normalizes `src` into `dst`, returning `true` if `src` has zero norm.
    private def copy_normalized_checked(src : Pointer(Float32), dst : Pointer(Float32), n : Int32) : Bool
      norm_sq = VectorDistance.dot_product_f32_ptr(src, src, n).to_f64
      if norm_sq <= 0.0
        dst.clear(n)
        return true
      end
      inv = (1.0 / Math.sqrt(norm_sq)).to_f32
      n.times { |i| dst[i] = src[i] * inv }
      false
    end
  end
end
