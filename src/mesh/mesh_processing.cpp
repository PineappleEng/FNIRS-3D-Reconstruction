#include "fhr/mesh/mesh_processing.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "fhr/geometry/robust_stats.hpp"

namespace fhr {

namespace {

std::uint64_t EdgeKey(int a, int b) {
  if (a > b) std::swap(a, b);
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32) | static_cast<std::uint32_t>(b);
}

bool IsDegenerate(const TriangleMesh& m, const Eigen::Vector3i& f) {
  if (f(0) == f(1) || f(1) == f(2) || f(0) == f(2)) return true;
  const Eigen::Vector3d n = (m.vertices[f(1)] - m.vertices[f(0)]).cross(m.vertices[f(2)] - m.vertices[f(0)]);
  return n.squaredNorm() < 1e-30;
}

struct UnionFind {
  std::vector<int> parent;
  explicit UnionFind(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
  int Find(int x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void Union(int a, int b) { parent[Find(a)] = Find(b); }
};

/// Face-connected components via shared vertices. Returns component id per face.
std::vector<int> FaceComponents(const TriangleMesh& m, std::size_t* num_components) {
  UnionFind uf(m.vertices.size());
  for (const auto& f : m.faces) {
    uf.Union(f(0), f(1));
    uf.Union(f(1), f(2));
  }
  std::unordered_map<int, int> root_to_comp;
  std::vector<int> comp(m.faces.size());
  for (std::size_t i = 0; i < m.faces.size(); ++i) {
    const int r = uf.Find(m.faces[i](0));
    auto it = root_to_comp.find(r);
    if (it == root_to_comp.end()) it = root_to_comp.emplace(r, static_cast<int>(root_to_comp.size())).first;
    comp[i] = it->second;
  }
  *num_components = root_to_comp.size();
  return comp;
}

void RemoveUnreferenced(TriangleMesh& m) {
  std::vector<int> remap(m.vertices.size(), -1);
  for (const auto& f : m.faces)
    for (int c = 0; c < 3; ++c) remap[f(c)] = 0;
  int next = 0;
  for (auto& r : remap)
    if (r == 0) r = next++;
  TriangleMesh out;
  out.vertices.reserve(next);
  for (std::size_t i = 0; i < m.vertices.size(); ++i) {
    if (remap[i] < 0) continue;
    out.vertices.push_back(m.vertices[i]);
    if (m.HasNormals()) out.normals.push_back(m.normals[i]);
    if (m.HasColors()) out.colors.push_back(m.colors[i]);
  }
  out.faces.reserve(m.faces.size());
  for (const auto& f : m.faces) out.faces.emplace_back(remap[f(0)], remap[f(1)], remap[f(2)]);
  m = std::move(out);
}

}  // namespace

nlohmann::json MeshStats::ToJson() const {
  return {{"num_vertices", num_vertices},
          {"num_faces", num_faces},
          {"num_components", num_components},
          {"num_boundary_edges", num_boundary_edges},
          {"num_nonmanifold_edges", num_nonmanifold_edges},
          {"num_degenerate_faces", num_degenerate_faces},
          {"watertight", IsWatertight()},
          {"surface_area", surface_area},
          {"volume", volume},
          {"bbox_min", {bbox_min.x(), bbox_min.y(), bbox_min.z()}},
          {"bbox_max", {bbox_max.x(), bbox_max.y(), bbox_max.z()}},
          {"mean_edge_length", mean_edge_length}};
}

MeshStats ComputeMeshStats(const TriangleMesh& m) {
  MeshStats s;
  s.num_vertices = m.vertices.size();
  s.num_faces = m.faces.size();
  if (!m.vertices.empty()) {
    s.bbox_min = s.bbox_max = m.vertices[0];
    for (const auto& v : m.vertices) {
      s.bbox_min = s.bbox_min.cwiseMin(v);
      s.bbox_max = s.bbox_max.cwiseMax(v);
    }
  }
  std::unordered_map<std::uint64_t, int> edge_count;
  edge_count.reserve(m.faces.size() * 2);
  double edge_sum = 0.0;
  for (const auto& f : m.faces) {
    const Eigen::Vector3d& a = m.vertices[f(0)];
    const Eigen::Vector3d& b = m.vertices[f(1)];
    const Eigen::Vector3d& c = m.vertices[f(2)];
    if (IsDegenerate(m, f)) ++s.num_degenerate_faces;
    s.surface_area += 0.5 * (b - a).cross(c - a).norm();
    s.volume += a.dot(b.cross(c)) / 6.0;
    for (int k = 0; k < 3; ++k) {
      const int i0 = f(k), i1 = f((k + 1) % 3);
      if (++edge_count[EdgeKey(i0, i1)] == 1) edge_sum += (m.vertices[i0] - m.vertices[i1]).norm();
    }
  }
  s.volume = std::abs(s.volume);
  for (const auto& [k, c] : edge_count) {
    if (c == 1) ++s.num_boundary_edges;
    if (c > 2) ++s.num_nonmanifold_edges;
  }
  s.mean_edge_length = edge_count.empty() ? 0.0 : edge_sum / static_cast<double>(edge_count.size());
  if (!m.faces.empty()) FaceComponents(m, &s.num_components);
  return s;
}

nlohmann::json CleanupMesh(TriangleMesh& m, const MeshCleanupOptions& o) {
  nlohmann::json summary;
  const std::size_t faces_in = m.faces.size();
  summary["faces_in"] = faces_in;
  summary["vertices_in"] = m.vertices.size();

  if (o.remove_degenerate_faces) {
    const auto before = m.faces.size();
    m.faces.erase(std::remove_if(m.faces.begin(), m.faces.end(), [&](const auto& f) { return IsDegenerate(m, f); }),
                  m.faces.end());
    summary["removed_degenerate_faces"] = before - m.faces.size();
  }

  if (o.crop_radius_factor > 0.0 && !m.vertices.empty()) {
    std::vector<double> xs, ys, zs;
    for (const auto& v : m.vertices) {
      xs.push_back(v.x());
      ys.push_back(v.y());
      zs.push_back(v.z());
    }
    const Eigen::Vector3d c(Median(xs), Median(ys), Median(zs));
    std::vector<double> r;
    r.reserve(m.vertices.size());
    for (const auto& v : m.vertices) r.push_back((v - c).norm());
    const double radius = o.crop_radius_factor * Median(r);
    const auto before = m.faces.size();
    m.faces.erase(std::remove_if(m.faces.begin(), m.faces.end(),
                                 [&](const auto& f) {
                                   const Eigen::Vector3d centroid =
                                       (m.vertices[f(0)] + m.vertices[f(1)] + m.vertices[f(2)]) / 3.0;
                                   return (centroid - c).norm() > radius;
                                 }),
                  m.faces.end());
    summary["removed_cropped_faces"] = before - m.faces.size();
  }

  if (o.keep_largest_component && !m.faces.empty()) {
    std::size_t ncomp = 0;
    const auto comp = FaceComponents(m, &ncomp);
    std::vector<std::size_t> sizes(ncomp, 0);
    for (int c : comp) ++sizes[c];
    const std::size_t largest = *std::max_element(sizes.begin(), sizes.end());
    const auto keep_threshold =
        std::max<std::size_t>(1, static_cast<std::size_t>(o.min_component_fraction * static_cast<double>(largest)));
    std::vector<Eigen::Vector3i> kept;
    kept.reserve(m.faces.size());
    std::size_t kept_components = 0;
    for (std::size_t c = 0; c < ncomp; ++c) {
      if (sizes[c] == largest || (o.min_component_fraction > 0 && sizes[c] >= keep_threshold)) ++kept_components;
    }
    for (std::size_t i = 0; i < m.faces.size(); ++i) {
      const std::size_t sz = sizes[comp[i]];
      if (sz == largest || (o.min_component_fraction > 0 && sz >= keep_threshold)) kept.push_back(m.faces[i]);
    }
    summary["components_in"] = ncomp;
    summary["components_kept"] = kept_components;
    summary["removed_component_faces"] = m.faces.size() - kept.size();
    m.faces = std::move(kept);
  }

  if (o.remove_unreferenced_vertices) RemoveUnreferenced(m);
  summary["faces_out"] = m.faces.size();
  summary["vertices_out"] = m.vertices.size();
  return summary;
}

void TransformMesh(TriangleMesh& m, double scale, const Eigen::Matrix3d& r, const Eigen::Vector3d& t) {
  for (auto& v : m.vertices) v = scale * (r * v) + t;
  const Eigen::Matrix3f rf = r.cast<float>();
  for (auto& n : m.normals) n = rf * n;
}

}  // namespace fhr
