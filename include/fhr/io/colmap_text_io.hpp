#pragma once

#include <filesystem>

#include "fhr/core/sparse_model.hpp"

namespace fhr {

/// Reader/writer for COLMAP's documented *text* model format
/// (cameras.txt, images.txt, points3D.txt). See
/// https://colmap.github.io/format.html#text-format
///
/// Notes
///  - COLMAP >= 3.12 / 4.x additionally writes rigs.txt and frames.txt. These
///    are ignored on read (each image is treated as its own sensor/frame).
///    The writer emits only the three classic files.
///    TODO(verify): COLMAP 4.x synthesises trivial rigs/frames when those
///    files are missing; confirm with your installed version before feeding
///    models written by this writer back into COLMAP. The COLMAP backend
///    writes authoritative text+binary models itself via colmap::Reconstruction.
///  - Only registered images are listed in images.txt.
///  - Unsupported camera models raise ValidationError.
SparseModel ReadColmapTextModel(const std::filesystem::path& dir);
void WriteColmapTextModel(const SparseModel& model, const std::filesystem::path& dir);

/// True if `dir` contains cameras.txt, images.txt and points3D.txt.
bool HasColmapTextModel(const std::filesystem::path& dir);

}  // namespace fhr
