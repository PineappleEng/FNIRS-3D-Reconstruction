// End-to-end orchestration test with fake backends: verifies stage order,
// checkpoint skipping/invalidation, metric scaling, exports and the QA report
// without COLMAP, OpenMVS or a GPU.

#include <cstdio>

#include <gtest/gtest.h>

#include "fhr/export/exporters.hpp"
#include "fhr/export/pose_io.hpp"
#include "fhr/io/colmap_text_io.hpp"
#include "fhr/io/file_utils.hpp"
#include "fhr/io/ply_io.hpp"
#include "fhr/pipeline/pipeline.hpp"
#include "fhr/scale/scale_common.hpp"

#include "test_utils.hpp"

using namespace fhr;
using namespace fhr::test;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr int kImages = 20;
constexpr double kTrueScale = 25.0;  // mm per fake SfM unit

struct Counters {
  int extract = 0, match = 0, sfm = 0, undistort = 0, dense = 0, mesh = 0;
};

SparseModel FakeWorld() {
  SparseModel m = MakeRingScene(kImages, CameraModelId::kOpenCV);
  for (auto& [id, img] : m.images) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "img_%04u.png", id);
    img.name = buf;
  }
  AddSpherePoints(m, 120);
  return m;
}

class FakeExtractor : public IFeatureExtractor {
 public:
  explicit FakeExtractor(Counters* c) : c_(c) {}
  std::string Name() const override { return "fake"; }
  json Extract(const FeatureExtractionRequest& r) override {
    ++c_->extract;
    std::ofstream(r.database_path) << "db";
    return {{"num_images", r.image_names.size()}};
  }
  Counters* c_;
};

class FakeMatcher : public IMatcher {
 public:
  explicit FakeMatcher(Counters* c) : c_(c) {}
  std::string Name() const override { return "fake"; }
  json Match(const MatchingRequest& r) override {
    ++c_->match;
    EXPECT_EQ(r.strategy, MatchingStrategy::kExhaustive);
    return {{"verified_pairs", 1}};
  }
  Counters* c_;
};

class FakeSfM : public ISfMSolver {
 public:
  explicit FakeSfM(Counters* c) : c_(c) {}
  std::string Name() const override { return "fake"; }
  json Reconstruct(const SfMRequest& r) override {
    ++c_->sfm;
    SparseModel m = FakeWorld();
    m.Transform(Sim3::PureScale(1.0 / kTrueScale));
    WriteColmapTextModel(m, r.output_model_dir);
    return {};
  }
  void TransformModel(const fs::path& in, const fs::path& out, const Sim3& s) override {
    SparseModel m = ReadColmapTextModel(in);
    m.Transform(s);
    WriteColmapTextModel(m, out);
  }
  Counters* c_;
};

class FakeUndistorter : public IUndistorter {
 public:
  explicit FakeUndistorter(Counters* c) : c_(c) {}
  std::string Name() const override { return "fake"; }
  json Undistort(const UndistortionRequest& r) override {
    ++c_->undistort;
    SparseModel m = ReadColmapTextModel(r.model_dir);
    for (auto& [id, cam] : m.cameras) {
      cam.params = {cam.FocalX(), cam.FocalY(), cam.PrincipalX(), cam.PrincipalY()};
      cam.model = CameraModelId::kPinhole;
    }
    WriteColmapTextModel(m, r.output_dir / "sparse");
    fs::create_directories(r.output_dir / "images");
    for (const auto& [id, img] : m.images) {
      WriteFakePng(r.output_dir / "images" / img.name, 4000, 3000, "Software: test");
    }
    return {};
  }
  Counters* c_;
};

class FakeDense : public IDenseReconstructor {
 public:
  explicit FakeDense(Counters* c) : c_(c) {}
  std::string Name() const override { return "fake"; }
  json Reconstruct(const DenseRequest& r) override {
    ++c_->dense;
    TriangleMesh cloud;
    for (int i = 0; i < 500; ++i) cloud.vertices.emplace_back(std::cos(i) * 90, std::sin(i) * 90, i % 50);
    WritePly(r.output_ply, cloud);
    return {};
  }
  Counters* c_;
};

class FakeMesher : public IMesher {
 public:
  explicit FakeMesher(Counters* c) : c_(c) {}
  std::string Name() const override { return "fake"; }
  json Mesh(const MeshRequest& r) override {
    ++c_->mesh;
    TriangleMesh m;  // octahedron, radius 90 mm (closed)
    m.vertices = {{90, 0, 0}, {-90, 0, 0}, {0, 90, 0}, {0, -90, 0}, {0, 0, 90}, {0, 0, -90}};
    m.faces = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
    WritePly(r.output_ply, m);
    return {};
  }
  Counters* c_;
};

Config MakeConfig(const fs::path& root, const SparseModel& world, std::vector<std::string> extra = {}) {
  // Manual scale from two sparse points with known metric distance.
  const auto& p1 = world.points3d.begin()->second;
  const auto& p2 = std::next(world.points3d.begin(), 7)->second;
  json distances = json::array({{{"label", "ab"},
                                 {"distance_mm", (p1.xyz - p2.xyz).norm()},
                                 {"point_a", {{"point3d_id", p1.id}}},
                                 {"point_b", {{"point3d_id", p2.id}}}}});
  std::vector<std::string> o = {
      "scan_id=\"TEST_001\"",
      "paths.images=" + json((root / "input").string()).dump(),
      "paths.workspace=" + json((root / "ws").string()).dump(),
      "paths.output=" + json((root / "out").string()).dump(),
      "scale.method=\"manual\"",
      "scale.manual.distances=" + distances.dump(),
      "scale.min_measurements=1",
      "export.colmap_binary=false",
      "mesh.texture=false",
      "qa.min_sparse_points=10",
      "qa.min_dense_points=100",
      "qa.min_mesh_faces=8",
      "gpu.require=false",
  };
  o.insert(o.end(), extra.begin(), extra.end());
  Config c = Config::FromJson(json::object(), o);
  c.Validate();
  return c;
}

Backends MakeFakeBackends(const Config& c, Counters* counters) {
  Backends b;
  b.masker = std::make_unique<NoMaskProvider>();
  b.extractor = std::make_unique<FakeExtractor>(counters);
  b.matcher = std::make_unique<FakeMatcher>(counters);
  b.sfm = std::make_unique<FakeSfM>(counters);
  b.scale = CreateScaleEstimator(c.Section("scale"), nullptr);
  b.undistorter = std::make_unique<FakeUndistorter>(counters);
  b.dense = std::make_unique<FakeDense>(counters);
  b.mesher = std::make_unique<FakeMesher>(counters);
  b.exporters = CreateDefaultExporters(c);
  return b;
}

}  // namespace

TEST(Pipeline, EndToEndWithCheckpoints) {
  const fs::path root = TempDir("pipeline");
  fs::create_directories(root / "input");
  // Original names deliberately look identifying: they must never reach outputs.
  for (int i = 1; i <= kImages; ++i) {
    WriteFakePng(root / "input" / ("DOE_JOHN_" + std::to_string(i) + ".png"), 4000, 3000, "GPS " + std::to_string(i));
  }
  const SparseModel world = FakeWorld();
  Counters n;

  {
    Config c = MakeConfig(root, world);
    Pipeline p(c, MakeFakeBackends(c, &n));
    EXPECT_EQ(p.Run({}), kExitOk);
  }
  EXPECT_EQ(n.sfm, 1);
  EXPECT_EQ(n.mesh, 1);

  // Ingest anonymised names (natural order: DOE_JOHN_2 before DOE_JOHN_10).
  EXPECT_TRUE(fs::exists(root / "ws" / "images" / "img_0001.png"));
  const json name_map = ReadJsonFile(root / "ws" / "private" / "name_map.json");
  EXPECT_EQ(name_map["workspace_to_original"]["img_0002.png"], "DOE_JOHN_2.png");

  // Scale recovered and applied, and the frame aligned (align.method=camera_up
  // by default): the synthetic world is already Z-up with every camera looking
  // at (0, 0, 20), so metric centres = world centres - (0, 0, 20).
  const json scale = ReadJsonFile(root / "out" / "scale_report.json");
  EXPECT_NEAR(scale["scale_mm_per_model_unit"].get<double>(), kTrueScale, 1e-6 * kTrueScale);
  const PoseSet poses = LoadPoseJson(root / "out" / "cameras" / "poses_undistorted.json");
  EXPECT_EQ(poses.units, "millimetre");
  const auto& img1 = poses.images.at("img_0001.png");
  EXPECT_EQ(img1.camera.model, CameraModelId::kPinhole);
  for (const auto& [name, pi] : poses.images) {
    const auto wid = static_cast<std::uint32_t>(std::stoul(name.substr(4, 4)));
    const Eigen::Vector3d expected = CameraCenter(world.images.at(wid).cam_from_world) - Eigen::Vector3d(0, 0, 20);
    EXPECT_NEAR((CameraCenter(pi.world_to_camera) - expected).norm(), 0.0, 1e-6) << name;
  }
  EXPECT_TRUE(scale["alignment"]["valid"].get<bool>());
  const json pose_json = ReadJsonFile(root / "out" / "cameras" / "poses_undistorted.json");
  EXPECT_NE(pose_json["conventions"]["world_frame"].get<std::string>().find("Z-up"), std::string::npos);
  const json qa_align = ReadJsonFile(root / "out" / "qa_report.json");
  bool has_align_check = false;
  for (const auto& c : qa_align["checks"]) has_align_check |= c["name"] == "vertical_alignment" && c["passed"].get<bool>();
  EXPECT_TRUE(has_align_check);
  EXPECT_TRUE(fs::exists(root / "out" / "cameras" / "poses_distorted.json"));
  EXPECT_TRUE(fs::exists(root / "out" / "cameras" / "colmap_distorted" / "text" / "images.txt"));
  EXPECT_TRUE(fs::exists(root / "out" / "mesh" / "head_mesh.ply"));
  EXPECT_TRUE(fs::exists(root / "out" / "mesh" / "head_mesh.obj"));
  EXPECT_TRUE(fs::exists(root / "out" / "dense" / "dense_cloud.ply"));

  // Exported images have metadata stripped.
  std::ifstream exported(root / "out" / "images_undistorted" / "img_0001.png", std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(exported)), std::istreambuf_iterator<char>());
  EXPECT_EQ(bytes.find("Software"), std::string::npos);

  // QA report
  const json qa = ReadJsonFile(root / "out" / "qa_report.json");
  EXPECT_TRUE(qa["passed"].get<bool>()) << qa.dump(2);
  EXPECT_EQ(qa["metrics"]["num_registered_images"], kImages);
  EXPECT_TRUE(qa["metrics"]["mesh"]["watertight"].get<bool>());

  // No original (identifying) names anywhere in outputs or logs.
  for (const auto& e : fs::recursive_directory_iterator(root / "out")) {
    EXPECT_EQ(e.path().string().find("DOE"), std::string::npos);
    if (e.is_regular_file() && (e.path().extension() == ".json" || e.path().extension() == ".txt")) {
      std::ifstream in(e.path());
      const std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      EXPECT_EQ(s.find("DOE_JOHN"), std::string::npos) << e.path();
    }
  }

  // Second run: everything is checkpointed.
  {
    Config c = MakeConfig(root, world);
    Pipeline p(c, MakeFakeBackends(c, &n));
    EXPECT_EQ(p.Run({}), kExitOk);
  }
  EXPECT_EQ(n.sfm, 1);
  EXPECT_EQ(n.dense, 1);

  // Changing a dense parameter re-runs dense and everything downstream only.
  {
    Config c = MakeConfig(root, world, {"dense.window_radius=7"});
    Pipeline p(c, MakeFakeBackends(c, &n));
    EXPECT_EQ(p.Run({}), kExitOk);
  }
  EXPECT_EQ(n.sfm, 1);
  EXPECT_EQ(n.undistort, 1);
  EXPECT_EQ(n.dense, 2);
  EXPECT_EQ(n.mesh, 2);

  // --until stops early; --force re-runs a stage and its dependants.
  {
    Config c = MakeConfig(root, world, {"dense.window_radius=7"});
    Pipeline p(c, MakeFakeBackends(c, &n));
    RunOptions o;
    o.force = {Stage::kUndistort};
    o.until = Stage::kDense;
    p.Run(o);
  }
  EXPECT_EQ(n.undistort, 2);
  EXPECT_EQ(n.dense, 3);
  EXPECT_EQ(n.mesh, 2);

  // A strict QA threshold yields the "QA failed" exit code (outputs still written).
  {
    Config c = MakeConfig(root, world, {"dense.window_radius=7", "qa.min_dense_points=100000"});
    Pipeline p(c, MakeFakeBackends(c, &n));
    EXPECT_EQ(p.Run({}), kExitQaFailed);
  }
}

TEST(Pipeline, MissingBackendFailsBeforeAnyWork) {
  const fs::path root = TempDir("pipeline_missing");
  fs::create_directories(root / "input");
  for (int i = 1; i <= kImages; ++i)
    WriteFakePng(root / "input" / (std::to_string(i) + ".png"), 64, 48, std::to_string(i));
  Counters n;
  Config c = MakeConfig(root, FakeWorld());
  Backends b = MakeFakeBackends(c, &n);
  b.dense.reset();
  Pipeline p(c, std::move(b));
  EXPECT_THROW(p.Run({}), BackendUnavailableError);
  EXPECT_EQ(n.extract, 0);
}

TEST(Pipeline, IngestRejectsDuplicatesAndTooFewImages) {
  const fs::path root = TempDir("pipeline_ingest");
  fs::create_directories(root / "input");
  for (int i = 1; i <= kImages; ++i) WriteFakePng(root / "input" / (std::to_string(i) + ".png"), 64, 48, "same");
  Counters n;
  Config c = MakeConfig(root, FakeWorld(), {"masking.method=\"none\""});
  {
    Pipeline p(c, MakeFakeBackends(c, &n));
    EXPECT_THROW(p.Run({}), ValidationError);  // byte-identical duplicates
  }
  fs::remove_all(root / "input");
  fs::create_directories(root / "input");
  WriteFakePng(root / "input" / "a.png", 64, 48, "a");
  {
    Pipeline p(c, MakeFakeBackends(c, &n));
    EXPECT_THROW(p.Run({}), ValidationError);  // < min_images
  }
}
