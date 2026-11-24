#include "fhr/geometry/robust_stats.hpp"

#include <algorithm>
#include <cmath>

#include "fhr/core/error.hpp"

namespace fhr {

double Median(std::vector<double> values) {
  FHR_CHECK_T(NumericalError, !values.empty(), "median of empty set");
  const auto mid = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
  double m = values[mid];
  if (values.size() % 2 == 0) {
    const double lower = *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid));
    m = 0.5 * (m + lower);
  }
  return m;
}

double MedianAbsoluteDeviation(const std::vector<double>& values) {
  const double med = Median(values);
  std::vector<double> dev;
  dev.reserve(values.size());
  for (double v : values) {
    dev.push_back(std::abs(v - med));
  }
  return Median(dev);
}

RobustEstimate RobustMean(const std::vector<double>& samples, double k_sigma, double min_rel_tolerance) {
  FHR_CHECK_T(NumericalError, !samples.empty(), "robust mean of empty set");
  for (double s : samples) {
    FHR_CHECK_T(NumericalError, std::isfinite(s), "non-finite sample in robust mean");
  }
  RobustEstimate est;
  est.n_samples = samples.size();
  est.median = Median(samples);
  const double sigma = 1.4826 * MedianAbsoluteDeviation(samples);
  const double tol = std::max(k_sigma * sigma, min_rel_tolerance * std::abs(est.median));

  est.inlier_mask.resize(samples.size());
  double sum = 0.0;
  for (std::size_t i = 0; i < samples.size(); ++i) {
    est.inlier_mask[i] = std::abs(samples[i] - est.median) <= tol;
    if (est.inlier_mask[i]) {
      sum += samples[i];
      ++est.n_inliers;
    }
  }
  est.value = sum / static_cast<double>(est.n_inliers);  // median is always an inlier-ish; n_inliers >= 1
  if (est.n_inliers >= 2) {
    double ss = 0.0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
      if (est.inlier_mask[i]) {
        ss += (samples[i] - est.value) * (samples[i] - est.value);
      }
    }
    est.std_dev = std::sqrt(ss / static_cast<double>(est.n_inliers - 1));
    est.std_error = est.std_dev / std::sqrt(static_cast<double>(est.n_inliers));
  }
  return est;
}

}  // namespace fhr
