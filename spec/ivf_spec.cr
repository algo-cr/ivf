require "./spec_helper"

describe Ivf do
  it "exposes VERSION, Error, and Metric aliases" do
    Ivf::VERSION.should eq("1.0.0")
    Ivf::Error.should eq(VectorDistance::Error)
    Ivf::Metric.should eq(VectorDistance::Metric)
    Ivf::Sq8Index.should eq(Ivf::ScalarQuantizedIndex)
  end

  describe Ivf::FlatIndex do
    it "achieves 100% exact recall across all supported metrics" do
      vectors = make_clustered_vectors(200, 16, clusters: 8, seed: 101_u64)
      queries = make_clustered_vectors(15, 16, clusters: 8, seed: 202_u64)

      [
        Ivf::Metric::Cosine,
        Ivf::Metric::L2,
        Ivf::Metric::DotProduct,
        Ivf::Metric::L1,
        Ivf::Metric::Hamming,
        Ivf::Metric::Chebyshev,
      ].each do |metric|
        flat = Ivf::FlatIndex.new(metric: metric)
        vectors.each_with_index { |v, i| flat.add(i.to_i64, v) }
        flat.size.should eq(200)
        flat.dimension.should eq(16)

        queries.each do |q|
          expected = brute_force_top_k(vectors, q, metric, 10)
          actual = flat.search(q, 10)
          actual.size.should eq(10)
          actual.map(&.[0]).should eq(expected.map(&.[0]))
          actual.each_with_index do |(_, dist), idx|
            dist.should be_close(expected[idx][1], 1e-4)
          end
        end
      end
    end

    it "supports upsert overwrite, deletion, and predicate filtering" do
      flat = Ivf::FlatIndex.new(metric: Ivf::Metric::L2)
      flat.add(1_i64, [1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32])
      flat.add(2_i64, [0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32])
      flat.add(3_i64, [0.0_f32, 0.0_f32, 1.0_f32, 0.0_f32])

      # Overwrite existing id
      flat.add(1_i64, [0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32])
      flat.size.should eq(3)
      flat.search([0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32], 1).first[0].should eq(1_i64)

      # Predicate filtering
      filtered = flat.search([0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32], 2) { |id| id != 2_i64 }
      filtered.size.should eq(2)
      filtered.none? { |id, _| id == 2_i64 }.should be_true

      # Deletion
      flat.contains?(2_i64).should be_true
      flat.delete(2_i64).should be_true
      flat.delete(2_i64).should be_false
      flat.contains?(2_i64).should be_false
      flat.size.should eq(2)
    end
  end

  describe Ivf::ScalarQuantizedIndex do
    it "achieves high recall@10 with 4x compression across Cosine, L2, DotProduct, and L1" do
      vectors = make_clustered_vectors(500, 32, clusters: 12, seed: 404_u64)
      queries = make_clustered_vectors(25, 32, clusters: 12, seed: 505_u64)

      [
        Ivf::Metric::Cosine,
        Ivf::Metric::L2,
        Ivf::Metric::DotProduct,
        Ivf::Metric::L1,
      ].each do |metric|
        flat = Ivf::FlatIndex.new(metric: metric)
        sq8 = Ivf::Sq8Index.new(metric: metric)
        sq8.trained?.should be_false
        sq8.train(vectors)
        sq8.trained?.should be_true

        vectors.each_with_index do |v, i|
          flat.add(i.to_i64, v)
          sq8.add(i.to_i64, v)
        end

        sq8.size.should eq(500)
        sq8.memory_bytes.should eq(500_i64 * 32_i64) # 1 byte/dim vs 4 bytes/dim Float32 (4x compression)

        hits = 0
        total = 0
        queries.each do |q|
          exact_ids = flat.search(q, 10).map(&.[0]).to_set
          sq8.search(q, 10).each { |id, _| hits += 1 if exact_ids.includes?(id) }
          total += 10
        end

        (hits.to_f64 / total.to_f64).should be > 0.90
      end
    end

    it "supports deletion and upsert after training" do
      vectors = make_clustered_vectors(64, 16, clusters: 4, seed: 301_u64)
      sq8 = Ivf::Sq8Index.new(metric: Ivf::Metric::Cosine)
      sq8.train(vectors)
      vectors.each_with_index { |v, i| sq8.add(i.to_i64, v) }

      sq8.delete(0_i64).should be_true
      sq8.delete(0_i64).should be_false
      sq8.contains?(0_i64).should be_false
      sq8.size.should eq(63)

      # Upsert existing id
      sq8.add(1_i64, vectors[0])
      sq8.size.should eq(63)
      sq8.search(vectors[0], 1).first[0].should eq(1_i64)
    end
  end

  describe Ivf::IvfFlatIndex do
    it "achieves high recall@10 across Cosine, L2, and DotProduct metrics and 100% recall at full nprobe" do
      vectors = make_clustered_vectors(500, 32, clusters: 12, seed: 404_u64)
      queries = make_clustered_vectors(25, 32, clusters: 12, seed: 505_u64)

      [
        Ivf::Metric::Cosine,
        Ivf::Metric::L2,
        Ivf::Metric::DotProduct,
      ].each do |metric|
        flat = Ivf::FlatIndex.new(metric: metric)
        ivf = Ivf::IvfFlatIndex.new(metric: metric, nlist: 16, nprobe: 8, seed: 42_u64)
        ivf.train(vectors)
        ivf.trained?.should be_true

        vectors.each_with_index do |v, i|
          flat.add(i.to_i64, v)
          ivf.add(i.to_i64, v)
        end

        ivf.size.should eq(500)

        partial_hits = 0
        exact_hits = 0
        total = 0
        queries.each do |q|
          exact_ids = flat.search(q, 10).map(&.[0]).to_set
          ivf.search(q, 10).each { |id, _| partial_hits += 1 if exact_ids.includes?(id) }
          ivf.search(q, 10, nprobe: 16).each { |id, _| exact_hits += 1 if exact_ids.includes?(id) }
          total += 10
        end

        (partial_hits.to_f64 / total.to_f64).should be >= 0.85
        (exact_hits.to_f64 / total.to_f64).should eq(1.0)
      end
    end

    it "assigns DotProduct vectors to L2 Voronoi centroids for accurate partial-nprobe MIPS" do
      cluster_a = Array(Array(Float32)).new(20) { |i| [3.0_f32 + i * 0.01_f32, 0.0_f32] }
      cluster_b = Array(Array(Float32)).new(20) { |i| [0.25_f32, 0.8_f32 + i * 0.01_f32] }
      all_vecs = cluster_a + cluster_b

      ivf = Ivf::IvfFlatIndex.new(
        metric: Ivf::Metric::DotProduct,
        nlist: 2,
        nprobe: 1,
        seed: 42_u64,
      )
      ivf.train(all_vecs)
      all_vecs.each_with_index { |v, i| ivf.add(i.to_i64, v) }

      hits = ivf.search([0.0_f32, 1.0_f32], 5, nprobe: 1)
      hits.size.should eq(5)
      hits.map(&.[0]).should eq([39_i64, 38_i64, 37_i64, 36_i64, 35_i64])
    end

    it "handles deletions and re-insertion of IDs" do
      vectors = make_clustered_vectors(100, 16, clusters: 4, seed: 77_u64)
      ivf = Ivf::IvfFlatIndex.new(metric: Ivf::Metric::Cosine, nlist: 4, nprobe: 4, seed: 7_u64)
      ivf.train(vectors)
      vectors.each_with_index { |v, i| ivf.add(i.to_i64, v) }

      ivf.delete(0_i64).should be_true
      ivf.delete(0_i64).should be_false
      ivf.contains?(0_i64).should be_false
      ivf.size.should eq(99)

      ivf.add(1_i64, vectors[0])
      ivf.size.should eq(99)
      ivf.search(vectors[0], 1).first[0].should eq(1_i64)
    end
  end

  describe Ivf::IvfPqIndex do
    it "achieves high residual PQ recall@10 with strong memory compression on Cosine" do
      vectors = make_clustered_vectors(500, 32, clusters: 12, seed: 404_u64)
      queries = make_clustered_vectors(25, 32, clusters: 12, seed: 505_u64)

      flat = Ivf::FlatIndex.new(metric: Ivf::Metric::Cosine)
      ivf_pq = Ivf::IvfPqIndex.new(metric: Ivf::Metric::Cosine, nlist: 16, nprobe: 8, m: 16, ksub: 64, seed: 42_u64)
      ivf_pq.train(vectors)
      ivf_pq.trained?.should be_true

      vectors.each_with_index do |v, i|
        flat.add(i.to_i64, v)
        ivf_pq.add(i.to_i64, v)
      end

      ivf_pq.size.should eq(500)
      ivf_pq.memory_bytes.should eq(500_i64 * 16_i64) # 16 bytes/vec vs 128 bytes/vec Float32 (8x compression)

      hits = 0
      total = 0
      queries.each do |q|
        exact_ids = flat.search(q, 10).map(&.[0]).to_set
        ivf_pq.search(q, 10).each { |id, _| hits += 1 if exact_ids.includes?(id) }
        total += 10
      end

      (hits.to_f64 / total.to_f64).should be > 0.75

      ivf_pq.delete(0_i64).should be_true
      ivf_pq.delete(0_i64).should be_false
      ivf_pq.contains?(0_i64).should be_false
      ivf_pq.size.should eq(499)
      ivf_pq.memory_bytes.should eq(499_i64 * 16_i64)
    end

    it "supports L2, DotProduct, L1, and Chebyshev metrics with high recall" do
      vectors = make_clustered_vectors(300, 16, clusters: 8, seed: 612_u64)
      queries = make_clustered_vectors(15, 16, clusters: 8, seed: 712_u64)

      [
        Ivf::Metric::L2,
        Ivf::Metric::DotProduct,
        Ivf::Metric::L1,
        Ivf::Metric::Chebyshev,
      ].each do |metric|
        flat = Ivf::FlatIndex.new(metric: metric)
        ivf_pq = Ivf::IvfPqIndex.new(metric: metric, nlist: 8, nprobe: 8, m: 8, ksub: 64, seed: 11_u64)
        ivf_pq.train(vectors)
        vectors.each_with_index do |v, i|
          flat.add(i.to_i64, v)
          ivf_pq.add(i.to_i64, v)
        end

        hits = 0
        total = 0
        queries.each do |q|
          exact = flat.search(q, 10).map(&.[0]).to_set
          approx = ivf_pq.search(q, 10)
          approx.size.should eq(10)
          approx.each { |id, _| hits += 1 if exact.includes?(id) }
          total += 10
        end
        (hits.to_f64 / total.to_f64).should be >= 0.75
      end
    end
  end

  describe "Lazy auto-training and predicate filtering" do
    it "auto-trains on first search and applies filter predicates across Sq8Index, IvfFlatIndex, and IvfPqIndex" do
      vectors = make_clustered_vectors(100, 16, clusters: 4, seed: 88_u64)

      sq8 = Ivf::Sq8Index.new(metric: Ivf::Metric::L2)
      ivf = Ivf::IvfFlatIndex.new(metric: Ivf::Metric::L2, nlist: 4, nprobe: 4)
      ivf_pq = Ivf::IvfPqIndex.new(metric: Ivf::Metric::L2, nlist: 4, nprobe: 4, m: 4, ksub: 16)

      [sq8, ivf, ivf_pq].each do |idx|
        idx.trained?.should be_false
        vectors.each_with_index { |v, i| idx.add(i.to_i64, v) }
        res = idx.search(vectors[0], 5) { |id| id.even? }
        idx.trained?.should be_true
        res.size.should eq(5)
        res.all? { |id, _| id.even? }.should be_true
        res.first[0].should eq(0_i64)
      end
    end
  end

  describe "Edge cases" do
    it "handles empty, k<=0, k>size, dim mismatch, NaN/Inf, and zero-norm cosine consistently across all 4 indexes" do
      nan_vec = [1.0_f32, Float32::NAN, 0.0_f32, 0.0_f32]
      inf_vec = [1.0_f32, Float32::INFINITY, 0.0_f32, 0.0_f32]
      neg_inf_vec = [1.0_f32, -Float32::INFINITY, 0.0_f32, 0.0_f32]
      zero_vec = [0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]
      unit_vec = [1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]
      other_vec = [0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32]

      indexes = [
        Ivf::FlatIndex.new(metric: Ivf::Metric::Cosine),
        Ivf::Sq8Index.new(metric: Ivf::Metric::Cosine),
        Ivf::IvfFlatIndex.new(metric: Ivf::Metric::Cosine, nlist: 2, nprobe: 2, seed: 1_u64),
        Ivf::IvfPqIndex.new(metric: Ivf::Metric::Cosine, nlist: 2, nprobe: 2, m: 2, ksub: 4, seed: 1_u64),
      ]

      indexes.each do |idx|
        # Empty index
        idx.empty?.should be_true
        idx.size.should eq(0)
        idx.dimension.should be_nil
        idx.search(unit_vec, 5).should be_empty
        idx.search(unit_vec, 0).should be_empty
        idx.search(unit_vec, -3).should be_empty

        # Empty vector & non-finite rejection on add
        expect_raises(ArgumentError) { idx.add(1_i64, [] of Float32) }
        expect_raises(ArgumentError, /non-finite/) { idx.add(1_i64, nan_vec) }
        expect_raises(ArgumentError, /non-finite/) { idx.add(1_i64, inf_vec) }
        expect_raises(ArgumentError, /non-finite/) { idx.add(1_i64, neg_inf_vec) }

        # Insert 3 vectors including zero-norm
        idx.add(1_i64, unit_vec)
        idx.add(2_i64, other_vec)
        idx.add(3_i64, zero_vec)
        idx.size.should eq(3)
        idx.dimension.should eq(4)

        # Non-finite rejection on search
        expect_raises(ArgumentError, /non-finite/) { idx.search(nan_vec, 1) }
        expect_raises(ArgumentError, /non-finite/) { idx.search(inf_vec, 1) }
        expect_raises(ArgumentError, /non-finite/) { idx.search(neg_inf_vec, 1) }

        # Dimension mismatch on add & search
        expect_raises(ArgumentError, /dimension mismatch/) { idx.add(4_i64, [1.0_f32, 2.0_f32]) }
        expect_raises(ArgumentError, /dimension mismatch/) { idx.search([1.0_f32, 2.0_f32], 1) }

        # k <= 0 returns empty; k > size returns all live items
        idx.search(unit_vec, 0).should be_empty
        idx.search(unit_vec, -5).should be_empty
        all_hits = idx.search(unit_vec, 25)
        all_hits.size.should eq(3)
        all_hits.each { |_, dist| dist.finite?.should be_true }

        # Zero-norm query against Cosine index produces finite distances (~1.0), never NaN
        zero_hits = idx.search(zero_vec, 3)
        zero_hits.size.should eq(3)
        zero_hits.each do |_, dist|
          dist.finite?.should be_true
          dist.should be_close(1.0, 1e-4)
        end
      end
    end

    it "validates constructor arguments and training inputs" do
      expect_raises(ArgumentError) { Ivf::IvfFlatIndex.new(nlist: 0) }
      expect_raises(ArgumentError) { Ivf::IvfFlatIndex.new(nprobe: 0) }
      expect_raises(ArgumentError) { Ivf::IvfPqIndex.new(nlist: 0) }
      expect_raises(ArgumentError) { Ivf::IvfPqIndex.new(nprobe: 0) }
      expect_raises(ArgumentError) { Ivf::IvfPqIndex.new(m: 0) }
      expect_raises(ArgumentError) { Ivf::IvfPqIndex.new(ksub: 0) }
      expect_raises(ArgumentError) { Ivf::IvfPqIndex.new(ksub: 257) }

      expect_raises(ArgumentError, /evenly divisible/) do
        bad_pq = Ivf::IvfPqIndex.new(m: 3)
        bad_pq.add(1_i64, [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32])
      end

      expect_raises(ArgumentError) { Ivf::Sq8Index.new.train([] of Array(Float32)) }
      expect_raises(ArgumentError) { Ivf::IvfFlatIndex.new.train([] of Array(Float32)) }
      expect_raises(ArgumentError) { Ivf::IvfPqIndex.new.train([] of Array(Float32)) }
    end
  end

  describe "Concurrency" do
    it "handles concurrent multi-fiber reads and mixed writes safely across all 4 indexes" do
      vectors = make_clustered_vectors(300, 32, clusters: 8, seed: 303_u64)
      queries = make_clustered_vectors(25, 32, clusters: 8, seed: 808_u64)

      flat = Ivf::FlatIndex.new(metric: Ivf::Metric::Cosine)
      sq8 = Ivf::Sq8Index.new(metric: Ivf::Metric::Cosine)
      ivf = Ivf::IvfFlatIndex.new(metric: Ivf::Metric::Cosine, nlist: 8, nprobe: 4, seed: 42_u64)
      ivf_pq = Ivf::IvfPqIndex.new(metric: Ivf::Metric::Cosine, nlist: 8, nprobe: 4, m: 8, ksub: 32, seed: 42_u64)

      sq8.train(vectors)
      ivf.train(vectors)
      ivf_pq.train(vectors)

      indexes = [flat, sq8, ivf, ivf_pq]
      indexes.each do |idx|
        vectors.each_with_index { |v, i| idx.add(i.to_i64, v) }
      end

      indexes.each do |idx|
        expected = queries.map { |q| idx.search(q, 10) }

        {% if flag?(:execution_context) %}
          ctx = Fiber::ExecutionContext::Parallel.new("ivf-read-stress", maximum: 4)
          done = Channel(Bool).new(8)
          8.times do
            ctx.spawn do
              ok = true
              queries.each_with_index do |q, qi|
                actual = idx.search(q, 10)
                if actual.size != 10 || actual.map(&.[0]) != expected[qi].map(&.[0])
                  ok = false
                  break
                end
              end
              done.send(ok)
            end
          end
          8.times { done.receive.should be_true }

          mixed_done = Channel(Nil).new(5)
          4.times do
            ctx.spawn do
              25.times do |i|
                res = idx.search(queries[i % queries.size], 5)
                res.size.should be <= 5
              end
              mixed_done.send(nil)
            end
          end
          ctx.spawn do
            40.times do |i|
              id = (10_000 + i).to_i64
              idx.add(id, vectors[i])
              idx.delete(id) if i.even?
            end
            mixed_done.send(nil)
          end
          5.times { mixed_done.receive }
          idx.size.should eq(320)
        {% else %}
          done = Channel(Bool).new(8)
          8.times do
            spawn do
              ok = true
              queries.each_with_index do |q, qi|
                actual = idx.search(q, 10)
                if actual.size != 10 || actual.map(&.[0]) != expected[qi].map(&.[0])
                  ok = false
                  break
                end
                Fiber.yield
              end
              done.send(ok)
            end
          end
          8.times { done.receive.should be_true }

          mixed_done = Channel(Nil).new(5)
          4.times do
            spawn do
              25.times do |i|
                res = idx.search(queries[i % queries.size], 5)
                res.size.should be <= 5
                Fiber.yield
              end
              mixed_done.send(nil)
            end
          end
          spawn do
            40.times do |i|
              id = (10_000 + i).to_i64
              idx.add(id, vectors[i])
              idx.delete(id) if i.even?
              Fiber.yield
            end
            mixed_done.send(nil)
          end
          5.times { mixed_done.receive }
          idx.size.should eq(320)
        {% end %}
      end
    end
  end
end
