#include "fhr/backends/opencv/opencv_backend.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#include <opencv2/objdetect/charuco_detector.hpp>
#include <spdlog/spdlog.h>

#include "fhr/core/error.hpp"
#include "fhr/geometry/camera_model.hpp"
#include "fhr/scale/marker_scale_estimator.hpp"

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

int ArucoDictionaryFromName(const std::string& name) {
  namespace a = cv::aruco;
  static const std::map<std::string, int> kDicts = {
      {"DICT_4X4_50", a::DICT_4X4_50},
      {"DICT_4X4_100", a::DICT_4X4_100},
      {"DICT_4X4_250", a::DICT_4X4_250},
      {"DICT_4X4_1000", a::DICT_4X4_1000},
      {"DICT_5X5_50", a::DICT_5X5_50},
      {"DICT_5X5_100", a::DICT_5X5_100},
      {"DICT_5X5_250", a::DICT_5X5_250},
      {"DICT_5X5_1000", a::DICT_5X5_1000},
      {"DICT_6X6_50", a::DICT_6X6_50},
      {"DICT_6X6_100", a::DICT_6X6_100},
      {"DICT_6X6_250", a::DICT_6X6_250},
      {"DICT_6X6_1000", a::DICT_6X6_1000},
      {"DICT_7X7_50", a::DICT_7X7_50},
      {"DICT_7X7_100", a::DICT_7X7_100},
      {"DICT_7X7_250", a::DICT_7X7_250},
      {"DICT_7X7_1000", a::DICT_7X7_1000},
      {"DICT_ARUCO_ORIGINAL", a::DICT_ARUCO_ORIGINAL},
      {"DICT_APRILTAG_36h11", a::DICT_APRILTAG_36h11},
  };
  const auto it = kDicts.find(name);
  FHR_CHECK_T(ConfigError, it != kDicts.end(), "unknown ArUco dictionary '" << name << "'");
  return it->second;
}

struct OpenCvMarkerDetector::Impl {
  cv::aruco::Dictionary dictionary;
  cv::aruco::DetectorParameters params;
  std::set<int> wanted_aruco_ids;
  std::set<int> board_marker_ids;  // excluded from single-marker output (same dictionary)
  std::vector<std::unique_ptr<cv::aruco::CharucoDetector>> charuco;
};

OpenCvMarkerDetector::OpenCvMarkerDetector(const json& m) : impl_(std::make_unique<Impl>()) {
  const std::string dict_name = m.at("dictionary").get<std::string>();
  impl_->dictionary = cv::aruco::getPredefinedDictionary(ArucoDictionaryFromName(dict_name));
  // Sub-pixel corner refinement is essential for sub-mm scale accuracy.
  impl_->params.cornerRefinementMethod = static_cast<int>(cv::aruco::CORNER_REFINE_SUBPIX);

  for (const auto& e : m.at("aruco_markers")) {
    if (e.contains("id")) impl_->wanted_aruco_ids.insert(e.at("id").get<int>());
    if (e.contains("ids"))
      for (const auto& i : e.at("ids")) impl_->wanted_aruco_ids.insert(i.get<int>());
  }
  for (const auto& b : m.at("scale_bars")) {
    impl_->wanted_aruco_ids.insert(b.at("marker_a").get<int>());
    impl_->wanted_aruco_ids.insert(b.at("marker_b").get<int>());
  }

  int board_idx = 0;
  for (const auto& b : m.at("charuco_boards")) {
    CharucoBoardSpec spec;
    spec.squares_x = b.at("squares_x").get<int>();
    spec.squares_y = b.at("squares_y").get<int>();
    spec.square_mm = b.at("square_mm").get<double>();
    spec.marker_mm = b.at("marker_mm").get<double>();
    spec.dictionary = b.value("dictionary", dict_name);
    spec.legacy_pattern = b.value("legacy_pattern", false);
    const int first_id = b.value("first_marker_id", 0);

    const cv::aruco::Dictionary bdict = cv::aruco::getPredefinedDictionary(ArucoDictionaryFromName(spec.dictionary));
    const int n_markers = (spec.squares_x * spec.squares_y) / 2;
    std::vector<int> ids(static_cast<std::size_t>(n_markers));
    for (int i = 0; i < n_markers; ++i) {
      ids[static_cast<std::size_t>(i)] = first_id + i;
      if (spec.dictionary == dict_name) impl_->board_marker_ids.insert(first_id + i);
    }
    cv::aruco::CharucoBoard board(cv::Size(spec.squares_x, spec.squares_y), static_cast<float>(spec.square_mm),
                                  static_cast<float>(spec.marker_mm), bdict, ids);
    board.setLegacyPattern(spec.legacy_pattern);

    // Verify that our backend-independent corner layout (used by the scale
    // estimator) matches OpenCV's corner id ordering.
    const TargetLayout layout = MakeCharucoLayout(board_idx, spec);
    const std::vector<cv::Point3f> cv_corners = board.getChessboardCorners();
    FHR_CHECK_T(StageError, cv_corners.size() == layout.points_mm.size(),
                "ChArUco corner count mismatch with OpenCV for board " << board_idx);
    for (std::size_t i = 0; i < cv_corners.size(); ++i) {
      const Eigen::Vector3d ours = layout.points_mm.at(static_cast<int>(i));
      const Eigen::Vector3d theirs(cv_corners[i].x, cv_corners[i].y, cv_corners[i].z);
      // OpenCV may place the origin differently; only relative layout matters,
      // so compare offsets from corner 0.
      const Eigen::Vector3d ours0 = layout.points_mm.at(0);
      const Eigen::Vector3d theirs0(cv_corners[0].x, cv_corners[0].y, cv_corners[0].z);
      FHR_CHECK_T(StageError, ((ours - ours0) - (theirs - theirs0)).norm() < 1e-3,
                  "ChArUco corner layout differs from OpenCV at corner " << i << " - update MakeCharucoLayout()");
    }
    cv::aruco::CharucoParameters cparams;
    impl_->charuco.push_back(std::make_unique<cv::aruco::CharucoDetector>(board, cparams, impl_->params));
    ++board_idx;
  }
}

OpenCvMarkerDetector::~OpenCvMarkerDetector() = default;

std::vector<TargetObservation> OpenCvMarkerDetector::Detect(const fs::path& image_path, const std::string& image_name) {
  const cv::Mat gray = cv::imread(image_path.string(), cv::IMREAD_GRAYSCALE);
  FHR_CHECK_T(IoError, !gray.empty(), "cannot decode " << image_name);
  std::vector<TargetObservation> out;
  const double off = kOpenCVToColmapPixelOffset;

  if (!impl_->wanted_aruco_ids.empty()) {
    cv::aruco::ArucoDetector det(impl_->dictionary, impl_->params);
    std::vector<std::vector<cv::Point2f>> corners;
    std::vector<int> ids;
    det.detectMarkers(gray, corners, ids);
    for (std::size_t k = 0; k < ids.size(); ++k) {
      if (impl_->wanted_aruco_ids.count(ids[k]) == 0 || impl_->board_marker_ids.count(ids[k]) > 0) continue;
      for (int c = 0; c < 4; ++c) {
        const auto& p = corners[k][static_cast<std::size_t>(c)];
        out.push_back({image_name, "aruco:" + std::to_string(ids[k]), c, Eigen::Vector2d(p.x + off, p.y + off)});
      }
    }
  }

  for (std::size_t b = 0; b < impl_->charuco.size(); ++b) {
    std::vector<cv::Point2f> ccorners;
    std::vector<int> cids;
    impl_->charuco[b]->detectBoard(gray, ccorners, cids);
    for (std::size_t k = 0; k < cids.size(); ++k) {
      out.push_back({image_name, "charuco:" + std::to_string(b), cids[k],
                     Eigen::Vector2d(ccorners[k].x + off, ccorners[k].y + off)});
    }
  }
  return out;
}

ImageInspector MakeOpenCvImageInspector() {
  return [](const fs::path& p) -> std::optional<ImageCheck> {
    const cv::Mat img = cv::imread(p.string(), cv::IMREAD_GRAYSCALE);
    if (img.empty()) return std::nullopt;
    ImageCheck c;
    c.width = img.cols;
    c.height = img.rows;
    cv::Mat small = img;
    const int max_dim = std::max(img.cols, img.rows);
    if (max_dim > 1600) {
      const double s = 1600.0 / max_dim;
      cv::resize(img, small, cv::Size(), s, s, cv::INTER_AREA);
    }
    cv::Mat lap;
    cv::Laplacian(small, lap, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);
    c.sharpness = stddev[0] * stddev[0];
    return c;
  };
}

}  // namespace fhr
