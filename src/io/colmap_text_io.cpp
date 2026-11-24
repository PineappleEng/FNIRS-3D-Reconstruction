#include "fhr/io/colmap_text_io.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include "fhr/core/error.hpp"
#include "fhr/io/file_utils.hpp"

namespace fhr {

namespace fs = std::filesystem;

namespace {

bool NextDataLine(std::istream& in, std::string* line) {
  while (std::getline(in, *line)) {
    // trim
    const auto b = line->find_first_not_of(" \t\r");
    if (b == std::string::npos) {
      continue;
    }
    if ((*line)[b] == '#') {
      continue;
    }
    if (line->back() == '\r') {
      line->pop_back();
    }
    return true;
  }
  return false;
}

std::ifstream OpenIn(const fs::path& p) {
  std::ifstream in(p);
  FHR_CHECK_T(IoError, in.good(), "cannot open " << p.filename().string());
  return in;
}

}  // namespace

bool HasColmapTextModel(const fs::path& dir) {
  return fs::exists(dir / "cameras.txt") && fs::exists(dir / "images.txt") && fs::exists(dir / "points3D.txt");
}

SparseModel ReadColmapTextModel(const fs::path& dir) {
  FHR_CHECK_T(IoError, HasColmapTextModel(dir), "no COLMAP text model in " << dir.filename().string());
  SparseModel model;
  std::string line;

  {  // cameras.txt: CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]
    auto in = OpenIn(dir / "cameras.txt");
    while (NextDataLine(in, &line)) {
      std::istringstream ss(line);
      Camera cam;
      std::string model_name;
      ss >> cam.id >> model_name >> cam.width >> cam.height;
      FHR_CHECK_T(IoError, !ss.fail(), "malformed cameras.txt line");
      cam.model = CameraModelFromName(model_name);
      double v = 0.0;
      while (ss >> v) {
        cam.params.push_back(v);
      }
      cam.Validate();
      model.cameras[cam.id] = cam;
    }
  }

  {  // images.txt: two lines per image
    auto in = OpenIn(dir / "images.txt");
    while (NextDataLine(in, &line)) {
      std::istringstream ss(line);
      Image img;
      double qw = 0, qx = 0, qy = 0, qz = 0, tx = 0, ty = 0, tz = 0;
      ss >> img.id >> qw >> qx >> qy >> qz >> tx >> ty >> tz >> img.camera_id;
      FHR_CHECK_T(IoError, !ss.fail(), "malformed images.txt pose line");
      // Name is the rest of the line (may contain spaces in principle).
      std::string name;
      std::getline(ss >> std::ws, name);
      img.name = name;
      img.cam_from_world = Rigid3(Eigen::Quaterniond(qw, qx, qy, qz), Eigen::Vector3d(tx, ty, tz));

      // POINTS2D line may be empty, so read raw (not NextDataLine).
      std::string pts;
      if (!std::getline(in, pts)) {
        pts.clear();
      }
      std::istringstream ps(pts);
      double x = 0, y = 0;
      std::int64_t pid = 0;
      while (ps >> x >> y >> pid) {
        img.points2d.push_back({Eigen::Vector2d(x, y), pid});
      }
      model.images[img.id] = std::move(img);
    }
  }

  {  // points3D.txt: POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)
    auto in = OpenIn(dir / "points3D.txt");
    while (NextDataLine(in, &line)) {
      std::istringstream ss(line);
      Point3D p;
      int r = 0, g = 0, b = 0;
      ss >> p.id >> p.xyz.x() >> p.xyz.y() >> p.xyz.z() >> r >> g >> b >> p.error;
      FHR_CHECK_T(IoError, !ss.fail(), "malformed points3D.txt line");
      p.rgb = {static_cast<std::uint8_t>(r), static_cast<std::uint8_t>(g), static_cast<std::uint8_t>(b)};
      TrackElement te;
      while (ss >> te.image_id >> te.point2d_idx) {
        p.track.push_back(te);
      }
      model.points3d[p.id] = std::move(p);
    }
  }
  model.Validate();
  return model;
}

void WriteColmapTextModel(const SparseModel& model, const fs::path& dir) {
  fs::create_directories(dir);
  {
    AtomicTextWriter w(dir / "cameras.txt");
    auto& out = w.stream();
    out << std::setprecision(17);
    out << "# Camera list with one line of data per camera:\n"
        << "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        << "# Number of cameras: " << model.cameras.size() << "\n";
    for (const auto& [id, c] : model.cameras) {
      out << id << " " << CameraModelName(c.model) << " " << c.width << " " << c.height;
      for (double p : c.params) {
        out << " " << p;
      }
      out << "\n";
    }
    w.Commit();
  }
  {
    AtomicTextWriter w(dir / "images.txt");
    auto& out = w.stream();
    out << std::setprecision(17);
    out << "# Image list with two lines of data per image:\n"
        << "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        << "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        << "# Number of images: " << model.images.size() << "\n";
    for (const auto& [id, img] : model.images) {
      const auto& q = img.cam_from_world.rotation;
      const auto& t = img.cam_from_world.translation;
      out << id << " " << q.w() << " " << q.x() << " " << q.y() << " " << q.z() << " " << t.x() << " " << t.y() << " "
          << t.z() << " " << img.camera_id << " " << img.name << "\n";
      bool first = true;
      for (const auto& p2 : img.points2d) {
        out << (first ? "" : " ") << p2.xy.x() << " " << p2.xy.y() << " " << p2.point3d_id;
        first = false;
      }
      out << "\n";
    }
    w.Commit();
  }
  {
    AtomicTextWriter w(dir / "points3D.txt");
    auto& out = w.stream();
    out << std::setprecision(17);
    out << "# 3D point list with one line of data per point:\n"
        << "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        << "# Number of points: " << model.points3d.size() << "\n";
    for (const auto& [id, p] : model.points3d) {
      out << id << " " << p.xyz.x() << " " << p.xyz.y() << " " << p.xyz.z() << " " << int(p.rgb.x()) << " "
          << int(p.rgb.y()) << " " << int(p.rgb.z()) << " " << p.error;
      for (const auto& te : p.track) {
        out << " " << te.image_id << " " << te.point2d_idx;
      }
      out << "\n";
    }
    w.Commit();
  }
}

}  // namespace fhr
