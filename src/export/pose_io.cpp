#include "fhr/export/pose_io.hpp"

#include "fhr/core/error.hpp"
#include "fhr/io/file_utils.hpp"

namespace fhr {

using nlohmann::json;

namespace {

json Mat4ToJson(const Eigen::Matrix4d& m) {
  json rows = json::array();
  for (int r = 0; r < 4; ++r) rows.push_back({m(r, 0), m(r, 1), m(r, 2), m(r, 3)});
  return rows;
}

json Mat3ToJson(const Eigen::Matrix3d& m) {
  json rows = json::array();
  for (int r = 0; r < 3; ++r) rows.push_back({m(r, 0), m(r, 1), m(r, 2)});
  return rows;
}

Eigen::Matrix4d JsonToMat4(const json& j) {
  FHR_CHECK_T(ValidationError, j.is_array() && j.size() == 4, "expected 4x4 matrix");
  Eigen::Matrix4d m;
  for (int r = 0; r < 4; ++r) {
    FHR_CHECK_T(ValidationError, j[r].is_array() && j[r].size() == 4, "expected 4x4 matrix");
    for (int c = 0; c < 4; ++c) m(r, c) = j[r][c].get<double>();
  }
  return m;
}

}  // namespace

std::string WorldFrameDescription(const json& scale_report) {
  const json a = scale_report.is_object() ? scale_report.value("alignment", json()) : json();
  if (a.is_object() && a.value("method", "") == "camera_up") {
    return std::string("Z-up: +Z = vertical estimated from the cameras (ring plane / photo up direction), origin = "
                       "point the cameras look at (head centre), rotation about Z arbitrary; right-handed. Not "
                       "anatomical.") +
           (a.value("valid", false) ? "" : " WARNING: alignment flagged unreliable (see scale_report.json).");
  }
  return "Reconstruction frame (arbitrary origin/orientation from SfM), right-handed. Not anatomical.";
}

json ConventionsJson(const std::string& world_frame) {
  return {
      {"world_frame", world_frame},
      {"units", "millimetre"},
      {"camera_frame", "right-handed; +X right, +Y down, +Z forward along the optical axis (OpenCV/COLMAP)"},
      {"world_to_camera", "X_cam = R * X_world + t; 4x4 [[R,t],[0,0,0,1]] (COLMAP cam_from_world)"},
      {"camera_to_world", "inverse of world_to_camera; last column = camera centre in world coordinates"},
      {"matrix_layout", "row-major nested arrays M[row][col]"},
      {"rotation_representation",
       "rotation matrix inside the 4x4; plus unit Hamilton quaternion [w,x,y,z] of world_to_camera rotation"},
      {"pixel_convention",
       "COLMAP: centre of top-left pixel at (0.5,0.5); OpenCV centre at (0,0) => cx_opencv = cx - 0.5"},
      {"projection",
       "x_n = X_cam.xy / X_cam.z; x_d = distort(x_n) per COLMAP model equations; u = fx*x_d.x + cx; v = fy*x_d.y + cy"},
  };
}

json BuildPoseJson(const SparseModel& model, const PoseExportMetadata& meta) {
  json j;
  j["format"] = "fhr.camera_poses";
  j["version"] = 1;
  j["variant"] = meta.variant;
  j["units"] = meta.metric ? "millimetre" : "model_units (NOT metric)";
  j["metric"] = meta.metric;
  j["scale_mm_per_sfm_unit"] = meta.scale_mm_per_model_unit;
  j["scale_relative_uncertainty"] = meta.scale_relative_uncertainty;
  j["image_dir"] = meta.image_dir_relative;
  j["conventions"] = ConventionsJson(meta.world_frame);
  j["images"] = json::array();
  for (const auto& [id, img] : model.images) {
    const Camera& cam = model.cameras.at(img.camera_id);
    const Eigen::Matrix4d w2c = img.cam_from_world.ToMatrix4();
    const Eigen::Matrix4d c2w = img.cam_from_world.Inverse().ToMatrix4();
    const auto& q = img.cam_from_world.rotation;
    const Eigen::Vector3d center = CameraCenter(img.cam_from_world);

    json dist = json::object();
    const auto names = CameraModelParamNames(cam.model);
    const auto dparams = cam.DistortionParams();
    for (std::size_t k = 0; k < dparams.size(); ++k) {
      dist[names[names.size() - dparams.size() + k]] = dparams[k];
    }
    j["images"].push_back({
        {"image_id", id},
        {"name", img.name},
        {"camera_id", img.camera_id},
        {"camera",
         {{"model", CameraModelName(cam.model)},
          {"width", cam.width},
          {"height", cam.height},
          {"params", cam.params},
          {"param_names", names},
          {"intrinsics",
           {{"fx", cam.FocalX()},
            {"fy", cam.FocalY()},
            {"cx", cam.PrincipalX()},
            {"cy", cam.PrincipalY()},
            {"cx_opencv", cam.PrincipalX() - kOpenCVToColmapPixelOffset},
            {"cy_opencv", cam.PrincipalY() - kOpenCVToColmapPixelOffset}}},
          {"distortion", dist},
          {"K", Mat3ToJson(cam.CalibrationMatrix())}}},
        {"world_to_camera", Mat4ToJson(w2c)},
        {"camera_to_world", Mat4ToJson(c2w)},
        {"rotation_quaternion_wxyz", {q.w(), q.x(), q.y(), q.z()}},
        {"translation",
         {img.cam_from_world.translation.x(), img.cam_from_world.translation.y(), img.cam_from_world.translation.z()}},
        {"camera_center", {center.x(), center.y(), center.z()}},
    });
  }
  return j;
}

PoseSet ParsePoseJson(const json& j) {
  FHR_CHECK_T(ValidationError, j.value("format", "") == "fhr.camera_poses", "not an fhr.camera_poses file");
  FHR_CHECK_T(ValidationError, j.value("version", 0) == 1, "unsupported fhr.camera_poses version");
  PoseSet set;
  set.variant = j.value("variant", "");
  set.units = j.value("units", "");
  for (const auto& e : j.at("images")) {
    PosedImage pi;
    pi.name = e.at("name").get<std::string>();
    const json& c = e.at("camera");
    pi.camera.id = e.at("camera_id").get<std::uint32_t>();
    pi.camera.model = CameraModelFromName(c.at("model").get<std::string>());
    pi.camera.width = c.at("width").get<int>();
    pi.camera.height = c.at("height").get<int>();
    pi.camera.params = c.at("params").get<std::vector<double>>();
    pi.camera.Validate();
    pi.world_to_camera = Rigid3::FromMatrix4(JsonToMat4(e.at("world_to_camera")));
    set.images[pi.name] = pi;
  }
  return set;
}

PoseSet LoadPoseJson(const std::filesystem::path& path) {
  return ParsePoseJson(ReadJsonFile(path));
}

std::optional<Eigen::Vector2d> PoseSet::Project(const std::string& name, const Eigen::Vector3d& x_world) const {
  const auto it = images.find(name);
  if (it == images.end()) return std::nullopt;
  return it->second.camera.ImgFromCam(it->second.world_to_camera * x_world);
}

}  // namespace fhr
