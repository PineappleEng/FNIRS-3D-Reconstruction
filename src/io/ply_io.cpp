#include "fhr/io/ply_io.hpp"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

#include "fhr/core/error.hpp"
#include "fhr/io/file_utils.hpp"

namespace fhr {

namespace fs = std::filesystem;

namespace {

enum class PlyType { kInt8, kUInt8, kInt16, kUInt16, kInt32, kUInt32, kFloat32, kFloat64 };

PlyType ParseType(const std::string& t) {
  if (t == "char" || t == "int8") return PlyType::kInt8;
  if (t == "uchar" || t == "uint8") return PlyType::kUInt8;
  if (t == "short" || t == "int16") return PlyType::kInt16;
  if (t == "ushort" || t == "uint16") return PlyType::kUInt16;
  if (t == "int" || t == "int32") return PlyType::kInt32;
  if (t == "uint" || t == "uint32") return PlyType::kUInt32;
  if (t == "float" || t == "float32") return PlyType::kFloat32;
  if (t == "double" || t == "float64") return PlyType::kFloat64;
  FHR_THROW(IoError, "unsupported PLY type '" << t << "'");
}

struct PlyProperty {
  std::string name;
  PlyType type = PlyType::kFloat32;
  bool is_list = false;
  PlyType count_type = PlyType::kUInt8;
};

struct PlyElement {
  std::string name;
  std::size_t count = 0;
  std::vector<PlyProperty> props;
};

template <typename T>
T ReadRaw(std::istream& in) {
  T v{};
  in.read(reinterpret_cast<char*>(&v), sizeof(T));
  return v;  // assumes little-endian host (checked below)
}

double ReadBinaryValue(std::istream& in, PlyType t) {
  switch (t) {
    case PlyType::kInt8:
      return ReadRaw<std::int8_t>(in);
    case PlyType::kUInt8:
      return ReadRaw<std::uint8_t>(in);
    case PlyType::kInt16:
      return ReadRaw<std::int16_t>(in);
    case PlyType::kUInt16:
      return ReadRaw<std::uint16_t>(in);
    case PlyType::kInt32:
      return ReadRaw<std::int32_t>(in);
    case PlyType::kUInt32:
      return ReadRaw<std::uint32_t>(in);
    case PlyType::kFloat32:
      return ReadRaw<float>(in);
    case PlyType::kFloat64:
      return ReadRaw<double>(in);
  }
  return 0.0;
}

bool HostIsLittleEndian() {
  const std::uint16_t x = 1;
  std::uint8_t b = 0;
  std::memcpy(&b, &x, 1);
  return b == 1;
}

}  // namespace

TriangleMesh ReadPly(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  FHR_CHECK_T(IoError, in.good(), "cannot open " << path.filename().string());
  std::string line;
  std::getline(in, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  FHR_CHECK_T(IoError, line == "ply", path.filename().string() << " is not a PLY file");

  std::string format;
  std::vector<PlyElement> elements;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream ss(line);
    std::string kw;
    ss >> kw;
    if (kw == "format") {
      ss >> format;
    } else if (kw == "element") {
      PlyElement e;
      ss >> e.name >> e.count;
      elements.push_back(e);
    } else if (kw == "property") {
      FHR_CHECK_T(IoError, !elements.empty(), "PLY property before element");
      PlyProperty p;
      std::string t;
      ss >> t;
      if (t == "list") {
        std::string ct, it;
        ss >> ct >> it >> p.name;
        p.is_list = true;
        p.count_type = ParseType(ct);
        p.type = ParseType(it);
      } else {
        p.type = ParseType(t);
        ss >> p.name;
      }
      elements.back().props.push_back(p);
    } else if (kw == "end_header") {
      break;
    }
  }
  const bool ascii = format == "ascii";
  FHR_CHECK_T(IoError, ascii || format == "binary_little_endian",
              "unsupported PLY format '" << format << "' (ascii / binary_little_endian only)");
  FHR_CHECK_T(IoError, ascii || HostIsLittleEndian(), "big-endian hosts are not supported");

  TriangleMesh mesh;
  for (const auto& e : elements) {
    auto prop_index = [&](const char* name) -> int {
      for (std::size_t i = 0; i < e.props.size(); ++i)
        if (e.props[i].name == name) return static_cast<int>(i);
      return -1;
    };
    const bool is_vertex = e.name == "vertex";
    const bool is_face = e.name == "face";
    const int ix = prop_index("x"), iy = prop_index("y"), iz = prop_index("z");
    const int inx = prop_index("nx"), iny = prop_index("ny"), inz = prop_index("nz");
    const int ir = prop_index("red"), ig = prop_index("green"), ib = prop_index("blue");
    int ifc = prop_index("vertex_indices");
    if (ifc < 0) ifc = prop_index("vertex_index");
    if (is_vertex) {
      FHR_CHECK_T(IoError, ix >= 0 && iy >= 0 && iz >= 0, "PLY vertex element lacks x/y/z");
      mesh.vertices.reserve(e.count);
      if (inx >= 0 && iny >= 0 && inz >= 0) mesh.normals.reserve(e.count);
      if (ir >= 0 && ig >= 0 && ib >= 0) mesh.colors.reserve(e.count);
    }

    std::istringstream line_stream;
    std::vector<double> scalars(e.props.size());
    std::vector<std::vector<double>> lists(e.props.size());
    for (std::size_t k = 0; k < e.count; ++k) {
      if (ascii) {
        FHR_CHECK_T(IoError, static_cast<bool>(std::getline(in, line)), "truncated ASCII PLY");
        line_stream.clear();
        line_stream.str(line);
      }
      std::istream& src = ascii ? static_cast<std::istream&>(line_stream) : in;
      for (std::size_t p = 0; p < e.props.size(); ++p) {
        const auto& pr = e.props[p];
        if (pr.is_list) {
          double cnt = 0;
          if (ascii)
            src >> cnt;
          else
            cnt = ReadBinaryValue(src, pr.count_type);
          lists[p].resize(static_cast<std::size_t>(cnt));
          for (auto& v : lists[p]) {
            if (ascii)
              src >> v;
            else
              v = ReadBinaryValue(src, pr.type);
          }
        } else {
          if (ascii)
            src >> scalars[p];
          else
            scalars[p] = ReadBinaryValue(src, pr.type);
        }
      }
      FHR_CHECK_T(IoError, !src.fail(), "truncated or malformed PLY data in element '" << e.name << "'");
      if (is_vertex) {
        mesh.vertices.emplace_back(scalars[ix], scalars[iy], scalars[iz]);
        if (inx >= 0 && iny >= 0 && inz >= 0)
          mesh.normals.emplace_back(static_cast<float>(scalars[inx]), static_cast<float>(scalars[iny]),
                                    static_cast<float>(scalars[inz]));
        if (ir >= 0 && ig >= 0 && ib >= 0)
          mesh.colors.push_back({static_cast<std::uint8_t>(scalars[ir]), static_cast<std::uint8_t>(scalars[ig]),
                                 static_cast<std::uint8_t>(scalars[ib])});
      } else if (is_face && ifc >= 0) {
        const auto& idx = lists[ifc];
        for (std::size_t t = 1; t + 1 < idx.size(); ++t) {
          mesh.faces.emplace_back(static_cast<int>(idx[0]), static_cast<int>(idx[t]), static_cast<int>(idx[t + 1]));
        }
      }
    }
  }
  for (const auto& f : mesh.faces) {
    for (int c = 0; c < 3; ++c) {
      FHR_CHECK_T(IoError, f(c) >= 0 && static_cast<std::size_t>(f(c)) < mesh.vertices.size(),
                  "PLY face index out of range");
    }
  }
  return mesh;
}

void WritePly(const fs::path& path, const TriangleMesh& mesh, bool double_precision) {
  FHR_CHECK_T(IoError, HostIsLittleEndian(), "big-endian hosts are not supported");
  fs::create_directories(path.parent_path());
  const fs::path tmp = fs::path(path).concat(".tmp");
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    FHR_CHECK_T(IoError, out.good(), "cannot write " << path.filename().string());
    const char* vt = double_precision ? "double" : "float";
    out << "ply\nformat binary_little_endian 1.0\ncomment generated by fnirs_head_recon; units: see metadata.json\n"
        << "element vertex " << mesh.vertices.size() << "\n"
        << "property " << vt << " x\nproperty " << vt << " y\nproperty " << vt << " z\n";
    if (mesh.HasNormals()) out << "property float nx\nproperty float ny\nproperty float nz\n";
    if (mesh.HasColors()) out << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    if (!mesh.faces.empty())
      out << "element face " << mesh.faces.size() << "\nproperty list uchar int vertex_indices\n";
    out << "end_header\n";
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
      const auto& v = mesh.vertices[i];
      if (double_precision) {
        out.write(reinterpret_cast<const char*>(v.data()), 3 * sizeof(double));
      } else {
        const Eigen::Vector3f vf = v.cast<float>();
        out.write(reinterpret_cast<const char*>(vf.data()), 3 * sizeof(float));
      }
      if (mesh.HasNormals()) out.write(reinterpret_cast<const char*>(mesh.normals[i].data()), 3 * sizeof(float));
      if (mesh.HasColors()) out.write(reinterpret_cast<const char*>(mesh.colors[i].data()), 3);
    }
    for (const auto& f : mesh.faces) {
      const std::uint8_t n = 3;
      out.write(reinterpret_cast<const char*>(&n), 1);
      const std::int32_t idx[3] = {f(0), f(1), f(2)};
      out.write(reinterpret_cast<const char*>(idx), sizeof(idx));
    }
    out.flush();
    FHR_CHECK_T(IoError, out.good(), "write failed: " << path.filename().string());
  }
  fs::rename(tmp, path);
}

void WriteObj(const fs::path& path, const TriangleMesh& mesh) {
  AtomicTextWriter w(path);
  auto& out = w.stream();
  out << "# generated by fnirs_head_recon (units: see metadata.json)\n" << std::setprecision(10);
  for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
    const auto& v = mesh.vertices[i];
    out << "v " << v.x() << " " << v.y() << " " << v.z();
    if (mesh.HasColors()) {
      out << " " << mesh.colors[i][0] / 255.0 << " " << mesh.colors[i][1] / 255.0 << " " << mesh.colors[i][2] / 255.0;
    }
    out << "\n";
  }
  if (mesh.HasNormals()) {
    for (const auto& n : mesh.normals) out << "vn " << n.x() << " " << n.y() << " " << n.z() << "\n";
  }
  for (const auto& f : mesh.faces) {
    // OBJ indices are 1-based.
    if (mesh.HasNormals()) {
      out << "f " << f(0) + 1 << "//" << f(0) + 1 << " " << f(1) + 1 << "//" << f(1) + 1 << " " << f(2) + 1 << "//"
          << f(2) + 1 << "\n";
    } else {
      out << "f " << f(0) + 1 << " " << f(1) + 1 << " " << f(2) + 1 << "\n";
    }
  }
  w.Commit();
}

}  // namespace fhr
