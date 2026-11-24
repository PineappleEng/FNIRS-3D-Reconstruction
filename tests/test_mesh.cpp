#include <gtest/gtest.h>

#include "fhr/mesh/mesh_processing.hpp"

using namespace fhr;

namespace {
TriangleMesh Cube(const Eigen::Vector3d& o, double s) {
  TriangleMesh m;
  for (int i = 0; i < 8; ++i) m.vertices.push_back(o + s * Eigen::Vector3d(i & 1, (i >> 1) & 1, (i >> 2) & 1));
  const int f[12][3] = {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4},
                        {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}};
  for (const auto& t : f) m.faces.emplace_back(t[0], t[1], t[2]);
  return m;
}
}  // namespace

TEST(Mesh, CubeStats) {
  const MeshStats s = ComputeMeshStats(Cube({0, 0, 0}, 10));
  EXPECT_EQ(s.num_faces, 12u);
  EXPECT_TRUE(s.IsWatertight());
  EXPECT_NEAR(s.surface_area, 600.0, 1e-9);
  EXPECT_NEAR(s.volume, 1000.0, 1e-9);
  EXPECT_EQ(s.num_components, 1u);
}

TEST(Mesh, CleanupKeepsLargestComponentAndDropsDegenerates) {
  TriangleMesh big = Cube({0, 0, 0}, 10);
  const TriangleMesh small = Cube({100, 0, 0}, 1);
  const int off = static_cast<int>(big.vertices.size());
  big.vertices.insert(big.vertices.end(), small.vertices.begin(), small.vertices.end());
  for (const auto& f : small.faces) big.faces.emplace_back(f + Eigen::Vector3i::Constant(off));
  big.faces.emplace_back(0, 0, 1);  // degenerate
  big.faces.emplace_back(0, 0, 1);  // degenerate
  // a second, larger copy of the small cube's faces does not exist: only 12 faces each
  MeshCleanupOptions o;
  const auto summary = CleanupMesh(big, o);
  EXPECT_EQ(summary["removed_degenerate_faces"], 2);
  // Both cubes have 12 faces (tie): both are "largest" and kept.
  EXPECT_EQ(big.faces.size(), 24u);

  TriangleMesh m2 = Cube({0, 0, 0}, 10);
  TriangleMesh tri;
  tri.vertices = {{50, 0, 0}, {51, 0, 0}, {50, 1, 0}};
  tri.faces = {{0, 1, 2}};
  const int off2 = static_cast<int>(m2.vertices.size());
  m2.vertices.insert(m2.vertices.end(), tri.vertices.begin(), tri.vertices.end());
  m2.faces.emplace_back(off2, off2 + 1, off2 + 2);
  CleanupMesh(m2, o);
  EXPECT_EQ(m2.faces.size(), 12u);
  EXPECT_EQ(m2.vertices.size(), 8u);  // unreferenced removed
  EXPECT_TRUE(ComputeMeshStats(m2).IsWatertight());
}

TEST(Mesh, TransformScalesArea) {
  TriangleMesh m = Cube({0, 0, 0}, 1);
  TransformMesh(m, 10.0, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
  EXPECT_NEAR(ComputeMeshStats(m).surface_area, 600.0, 1e-9);
}
