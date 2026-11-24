#pragma once

#include <filesystem>
#include <optional>
#include <string>

namespace fhr {

struct ImageHeaderInfo {
  std::string format;  // "jpeg" | "png"
  int width = 0;
  int height = 0;
};

/// Parse width/height from a JPEG (SOFn) or PNG (IHDR) header without
/// decoding pixels. Returns nullopt for other formats or corrupt headers.
std::optional<ImageHeaderInfo> ReadImageHeader(const std::filesystem::path& path);

enum class StripResult { kStripped, kUnchanged, kUnsupportedFormat };

/// Losslessly remove identifying metadata (no pixel re-encoding):
///  - JPEG: drops APP1 (EXIF incl. GPS, XMP), APP3..APP13 (IPTC/Photoshop etc.),
///    APP15 and COM segments. Keeps APP0 (JFIF), APP2 ICC_PROFILE and
///    APP14 Adobe (both needed for correct colour decoding).
///  - PNG: drops tEXt, zTXt, iTXt, eXIf, tIME chunks.
/// Writes atomically to `dst` (may equal `src`).
StripResult StripImageMetadata(const std::filesystem::path& src, const std::filesystem::path& dst);

}  // namespace fhr
