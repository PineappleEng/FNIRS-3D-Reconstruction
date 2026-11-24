#include "fhr/backends/openmvs/openmvs_backend.hpp"

#include <spdlog/spdlog.h>

#include "fhr/core/config.hpp"
#include "fhr/core/error.hpp"
#include "fhr/core/process.hpp"
#include "fhr/io/ply_io.hpp"

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {
// Accepts both <bin_dir>/<tool> and the default OpenMVS install layout
// <bin_dir>/OpenMVS/<tool>.
fs::path FindTool(const fs::path& dir, const char* name) {
  std::error_code ec;
  for (const fs::path& p : {dir / name, dir / "OpenMVS" / name}) {
    if (fs::is_regular_file(p, ec)) return p;
  }
  return {};
}
}  // namespace

OpenMvsTools OpenMvsTools::Locate(const fs::path& bin_dir) {
  OpenMvsTools t;
  t.bin_dir = bin_dir;
  t.interface_colmap = FindTool(bin_dir, "InterfaceCOLMAP");
  t.densify = FindTool(bin_dir, "DensifyPointCloud");
  t.reconstruct_mesh = FindTool(bin_dir, "ReconstructMesh");
  t.refine_mesh = FindTool(bin_dir, "RefineMesh");
  t.texture_mesh = FindTool(bin_dir, "TextureMesh");
  return t;
}

fs::path OpenMvsTools::Require(const fs::path& tool, const char* name) const {
  FHR_CHECK_T(BackendUnavailableError, !tool.empty(), "OpenMVS tool " << name << " not found in dense.openmvs.bin_dir");
  return tool;
}

fs::path MakeOpenMvsScene(const OpenMvsTools& t, const fs::path& undistorted_dir, const fs::path& work_dir,
                          const fs::path& log_dir) {
  fs::create_directories(work_dir);
  const fs::path scene = work_dir / "scene.mvs";
  // InterfaceCOLMAP expects the COLMAP *dense* workspace root
  // (containing images/ and sparse/). Some versions require sparse/*.txt -
  // our undistorter writes both .bin and .txt.
  RunProcess({t.Require(t.interface_colmap, "InterfaceCOLMAP").string(), "-i", undistorted_dir.string(), "-o",
              scene.string(), "--image-folder", (undistorted_dir / "images").string(), "-w", work_dir.string()},
             work_dir, log_dir / "openmvs_interface.log");
  FHR_CHECK_T(StageError, fs::exists(scene), "InterfaceCOLMAP produced no scene.mvs");
  return scene;
}

// ---- Dense ------------------------------------------------------------------

OpenMvsDenseReconstructor::OpenMvsDenseReconstructor(const Config& c, OpenMvsTools tools)
    : tools_(std::move(tools)),
      resolution_level_(c.Get<int>("dense.openmvs.resolution_level")),
      number_views_(c.Get<int>("dense.openmvs.number_views")),
      max_image_size_(c.Get<int>("dense.max_image_size")),
      extra_args_(c.Section("dense.openmvs.extra_args").get<std::vector<std::string>>()) {}

json OpenMvsDenseReconstructor::Reconstruct(const DenseRequest& req) {
  const fs::path scene = MakeOpenMvsScene(tools_, req.undistorted_dir, req.work_dir, req.log_dir);
  const fs::path dense_mvs = req.work_dir / "scene_dense.mvs";
  std::vector<std::string> argv = {tools_.Require(tools_.densify, "DensifyPointCloud").string(),
                                   "-i",
                                   scene.string(),
                                   "-o",
                                   dense_mvs.string(),
                                   "-w",
                                   req.work_dir.string(),
                                   "--resolution-level",
                                   std::to_string(resolution_level_),
                                   "--number-views",
                                   std::to_string(number_views_)};
  if (max_image_size_ > 0) {
    argv.insert(argv.end(), {"--max-resolution", std::to_string(max_image_size_)});
  }
  argv.insert(argv.end(), extra_args_.begin(), extra_args_.end());
  RunProcess(argv, req.work_dir, req.log_dir / "openmvs_densify.log");

  // DensifyPointCloud writes <output stem>.ply next to the .mvs.
  const fs::path ply = req.work_dir / "scene_dense.ply";
  FHR_CHECK_T(StageError, fs::exists(ply), "DensifyPointCloud produced no scene_dense.ply");
  // Normalise to our PLY layout (x,y,z,nx,ny,nz,rgb; drops OpenMVS extras).
  WritePly(req.output_ply, ReadPly(ply));
  return {{"backend", "openmvs"}, {"resolution_level", resolution_level_}, {"number_views", number_views_}};
}

// ---- Mesh -------------------------------------------------------------------

OpenMvsMesher::OpenMvsMesher(const Config& c, OpenMvsTools tools)
    : tools_(std::move(tools)), refine_(c.Get<bool>("mesh.openmvs_refine")) {
  FHR_CHECK_T(ConfigError, c.Get<std::string>("dense.backend") == "openmvs",
              "mesh.backend=openmvs requires dense.backend=openmvs (needs scene_dense.mvs)");
}

json OpenMvsMesher::Mesh(const MeshRequest& req) {
  // dense_ply lives in <ws>/dense/; the OpenMVS dense scene is beside it.
  const fs::path dense_mvs = req.dense_ply.parent_path() / "scene_dense.mvs";
  FHR_CHECK_T(StageError, fs::exists(dense_mvs), "scene_dense.mvs not found (run dense with backend openmvs)");
  fs::create_directories(req.work_dir);
  const fs::path mesh_ply = req.work_dir / "scene_mesh.ply";
  RunProcess({tools_.Require(tools_.reconstruct_mesh, "ReconstructMesh").string(), "-i", dense_mvs.string(), "-o",
              mesh_ply.string(), "-w", req.work_dir.string()},
             req.work_dir, req.log_dir / "openmvs_mesh.log");
  FHR_CHECK_T(StageError, fs::exists(mesh_ply), "ReconstructMesh produced no mesh");
  fs::path result = mesh_ply;
  if (refine_) {
    const fs::path refined = req.work_dir / "scene_mesh_refined.ply";
    RunProcess({tools_.Require(tools_.refine_mesh, "RefineMesh").string(), "-i", dense_mvs.string(), "--mesh-file",
                mesh_ply.string(), "-o", refined.string(), "-w", req.work_dir.string()},
               req.work_dir, req.log_dir / "openmvs_refine.log");
    FHR_CHECK_T(StageError, fs::exists(refined), "RefineMesh produced no mesh");
    result = refined;
  }
  fs::copy_file(result, req.output_ply, fs::copy_options::overwrite_existing);
  return {{"backend", "openmvs"}, {"refined", refine_}};
}

// ---- Texture ----------------------------------------------------------------

OpenMvsTexturer::OpenMvsTexturer(const Config& c, OpenMvsTools tools)
    : tools_(std::move(tools)), decimate_(c.Get<double>("mesh.texture_decimate")) {}

json OpenMvsTexturer::Texture(const TextureRequest& req) {
  const fs::path scene = MakeOpenMvsScene(tools_, req.undistorted_dir, req.work_dir, req.log_dir);
  fs::create_directories(req.output_dir);
  const fs::path out = req.output_dir / "head_textured.obj";
  try {
    RunProcess({tools_.Require(tools_.texture_mesh, "TextureMesh").string(), "-i", scene.string(), "--mesh-file",
                req.mesh_ply.string(), "-o", out.string(), "--export-type", "obj", "--decimate",
                std::to_string(decimate_), "-w", req.work_dir.string()},
               req.work_dir, req.log_dir / "openmvs_texture.log");
  } catch (const Error& e) {
    FHR_THROW(StageError, e.what() << ". OpenMVS TextureMesh is known to crash on very dense meshes: lower "
                                      "mesh.texture_decimate (now "
                                   << decimate_ << ") or set mesh.texture=false");
  }
  FHR_CHECK_T(StageError, fs::exists(out), "TextureMesh produced no textured OBJ");
  return {{"backend", "openmvs"}, {"output", out.filename().string()}, {"decimate", decimate_}};
}

}  // namespace fhr
