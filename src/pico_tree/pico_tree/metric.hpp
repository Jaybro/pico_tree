#pragma once

#include <algorithm>
#include <cmath>
#include <iterator>

#include "pico_tree/distance.hpp"

namespace pico_tree {

namespace internal {

//! \brief Calculates the distance between two coordinates.
struct r1_distance_fn {
  template <typename Scalar_>
  constexpr Scalar_ operator()(Scalar_ x, Scalar_ y) const {
    return r1_distance(x, y);
  }
};

//! \brief Calculates the squared distance between two coordinates.
struct squared_r1_distance_fn {
  template <typename Scalar_>
  constexpr Scalar_ operator()(Scalar_ x, Scalar_ y) const {
    return squared_r1_distance(x, y);
  }
};

//! \private
template <
    typename InputIterator1_,
    typename InputSentinel1_,
    typename InputIterator2_,
    typename BinaryOperator>
constexpr auto sum(
    InputIterator1_ begin1,
    InputSentinel1_ end1,
    InputIterator2_ begin2,
    BinaryOperator op) {
  using scalar_type =
      typename std::iterator_traits<InputIterator1_>::value_type;

  scalar_type d{};

  for (; begin1 != end1; ++begin1, ++begin2) {
    d += op(*begin1, *begin2);
  }

  return d;
}

}  // namespace internal

//! \brief This opt-in trait indicates that a metric advertises itself as a
//! topological metric instead of a Euclidean metric.
//! \details Setting trait enable_topological_metric to true allows support for
//! identifications in point sets. A practical example is that of the unit
//! circle represented by the interval [0, 1]. Here, 0 and 1 are the same point
//! on the circle and performing a radius query around both values should result
//! in the same point set.
template <typename T_>
inline constexpr bool enable_topological_metric = false;

//! \brief This opt-in trait indicates that a metric combines per-coordinate
//! distances using the maximum instead of a sum.
//! \details Setting trait enable_max_metric to true updates node bounding-box
//! distances with std::max instead of the default additive update during
//! search. A practical example is the Chebyshev (L-infinity) metric. For a
//! query at (0, 0), split offsets of 3 and 4 along separate axes give a lower
//! bound of max(3, 4) = 4. Summing them gives 7 and can falsely prune a valid
//! neighbor at (3, 4) whose actual distance is 4.
template <typename T_>
inline constexpr bool enable_max_metric = false;

//! \brief metric_l1 metric for measuring the Taxicab or Manhattan distance
//! between points.
//! \details For more details:
//! * https://en.wikipedia.org/wiki/Metric_space
//! * https://en.wikipedia.org/wiki/Lp_space
struct metric_l1 {
  template <
      typename InputIterator1_,
      typename InputSentinel1_,
      typename InputIterator2_>
  constexpr auto operator()(
      InputIterator1_ begin1,
      InputSentinel1_ end1,
      InputIterator2_ begin2) const {
    return internal::sum(begin1, end1, begin2, internal::r1_distance_fn());
  }

  //! \brief Returns the absolute value of \p x.
  template <typename Scalar_>
  constexpr Scalar_ operator()(Scalar_ x) const {
    return std::abs(x);
  }
};

//! \brief The metric_l2_squared semi-metric measures squared Euclidean
//! distances between points. It does not satisfy the triangle inequality.
//! \see metric_l1
struct metric_l2_squared {
  template <
      typename InputIterator1_,
      typename InputSentinel1_,
      typename InputIterator2_>
  constexpr auto operator()(
      InputIterator1_ begin1,
      InputSentinel1_ end1,
      InputIterator2_ begin2) const {
    return internal::sum(
        begin1, end1, begin2, internal::squared_r1_distance_fn());
  }

  //! \brief Returns the squared value of \p x.
  template <typename Scalar_>
  constexpr Scalar_ operator()(Scalar_ x) const {
    return squared(x);
  }
};

struct metric_linf {
  template <
      typename InputIterator1_,
      typename InputSentinel1_,
      typename InputIterator2_>
  constexpr auto operator()(
      InputIterator1_ begin1,
      InputSentinel1_ end1,
      InputIterator2_ begin2) const {
    using scalar_type =
        typename std::iterator_traits<InputIterator1_>::value_type;

    scalar_type d{};

    for (; begin1 != end1; ++begin1, ++begin2) {
      d = std::max(d, r1_distance(*begin1, *begin2));
    }

    return d;
  }

  //! \brief Returns the absolute value of \p x.
  template <typename Scalar_>
  constexpr Scalar_ operator()(Scalar_ x) const {
    return std::abs(x);
  }
};

template <>
inline constexpr bool enable_max_metric<metric_linf> = true;

//! \brief The metric_so2 measures distances on the unit circle S1. The
//! coordinate of each point is expected to be within the range [0...1].
//! \details  It is the intrinsic metric of points in R2 on S1 given by the
//! great-circle distance. Named after the Special Orthogonal Group of
//! dimension 2. The circle S1 is represented by the range [0...1] / 0 ~ 1.
//!
//! For more details:
//! * https://en.wikipedia.org/wiki/Intrinsic_metric
//! * https://en.wikipedia.org/wiki/Great-circle_distance
struct metric_so2 {
  template <
      typename InputIterator1_,
      typename InputSentinel1_,
      typename InputIterator2_>
  constexpr auto operator()(
      InputIterator1_ begin1, InputSentinel1_, InputIterator2_ begin2) const {
    return s1_distance(*begin1, *begin2);
  }

  //! \brief Returns the absolute value of \p x.
  template <typename Scalar_>
  constexpr Scalar_ operator()(Scalar_ x) const {
    return std::abs(x);
  }

  template <typename UnaryPredicate_>
  void apply_dim_space([[maybe_unused]] int dim, UnaryPredicate_ p) const {
    p(one_space_s1{});
  }
};

template <>
inline constexpr bool enable_topological_metric<metric_so2> = true;

//! \brief The metric_se2_squared measures distances in Euclidean space between
//! Euclidean motions. The third coordinate of each point is expected to be
//! within the range [0...1].
//! \details Named after the Special Euclidean group of dimension 2.
//! For more details:
//! * https://en.wikipedia.org/wiki/Euclidean_group
struct metric_se2_squared {
  template <
      typename InputIterator1_,
      typename InputSentinel1_,
      typename InputIterator2_>
  constexpr auto operator()(
      InputIterator1_ begin1, InputSentinel1_, InputIterator2_ begin2) const {
    return internal::sum(
               begin1, begin1 + 2, begin2, internal::squared_r1_distance_fn()) +
        squared_s1_distance(*(begin1 + 2), *(begin2 + 2));
  }

  //! \brief Returns the squared value of \p x.
  template <typename Scalar_>
  constexpr Scalar_ operator()(Scalar_ x) const {
    return squared(x);
  }

  template <typename UnaryPredicate_>
  void apply_dim_space(int dim, UnaryPredicate_ p) const {
    if (dim < 2) {
      p(one_space_r1{});
    } else {
      p(one_space_s1{});
    }
  }
};

template <>
inline constexpr bool enable_topological_metric<metric_se2_squared> = true;

}  // namespace pico_tree
