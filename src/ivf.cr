require "vector-distance"

module Ivf
  VERSION = "0.1.0"

  alias Error = VectorDistance::Error
  alias Metric = VectorDistance::Metric
end

require "./ivf/indexes"
