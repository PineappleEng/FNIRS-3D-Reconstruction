#pragma once

#include <cstddef>
#include <vector>

namespace fhr {

double Median(std::vector<double> values);  // throws on empty input
/// Median absolute deviation (unscaled).
double MedianAbsoluteDeviation(const std::vector<double>& values);

struct RobustEstimate {
  double value = 0.0;      // mean of inliers
  double median = 0.0;     // median of all samples
  double std_dev = 0.0;    // sample std of inliers (0 if < 2 inliers)
  double std_error = 0.0;  // std_dev / sqrt(n_inliers)
  std::size_t n_samples = 0;
  std::size_t n_inliers = 0;
  std::vector<bool> inlier_mask;
};

/// 1-D robust consensus: inliers are samples within `k_sigma` robust sigmas
/// (1.4826 * MAD) of the median; with a floor of `min_rel_tolerance * |median|`
/// so that perfectly consistent samples (MAD == 0) are not over-rejected.
RobustEstimate RobustMean(const std::vector<double>& samples, double k_sigma = 3.0, double min_rel_tolerance = 1e-6);

}  // namespace fhr
