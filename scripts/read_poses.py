#!/usr/bin/env python3
"""Minimal reader for fhr camera pose files (format "fhr.camera_poses", v1).

Usage:
    python3 read_poses.py <output>/cameras/poses_undistorted.json [X Y Z]

Loads the JSON, prints every camera and projects a world point (millimetres;
default: centroid of the camera centres) into each image. Only depends on
numpy. Mirrors fhr::PoseSet::Project (apps/fhr_pose_reader).

Conventions (also stored in every file under "conventions"):
  * world frame: reconstruction frame, right-handed, millimetres, NOT anatomical
  * camera frame: +X right, +Y down, +Z forward (OpenCV / COLMAP)
  * world_to_camera: X_cam = R @ X_world + t  (4x4, row-major nested lists)
  * pixels: COLMAP convention, centre of top-left pixel = (0.5, 0.5);
    OpenCV uses (0, 0): subtract 0.5 (or use intrinsics.cx_opencv / cy_opencv)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numpy as np


@dataclass
class PosedImage:
    name: str
    model: str
    width: int
    height: int
    params: np.ndarray
    world_to_camera: np.ndarray  # 4x4

    @property
    def center(self) -> np.ndarray:
        r, t = self.world_to_camera[:3, :3], self.world_to_camera[:3, 3]
        return -r.T @ t


def _distort(model: str, p: np.ndarray, u: float, v: float) -> tuple[float, float]:
    """COLMAP distortion equations on normalised coordinates."""
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    if model in ("SIMPLE_PINHOLE", "PINHOLE"):
        return u, v
    if model == "SIMPLE_RADIAL":
        radial = p[3] * r2
        return u + u * radial, v + v * radial
    if model == "RADIAL":
        radial = p[3] * r2 + p[4] * r2 * r2
        return u + u * radial, v + v * radial
    if model == "OPENCV":
        k1, k2, p1, p2 = p[4:8]
        radial = k1 * r2 + k2 * r2 * r2
        du = u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2)
        dv = v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2)
        return u + du, v + dv
    if model == "FULL_OPENCV":
        k1, k2, p1, p2, k3, k4, k5, k6 = p[4:12]
        r4, r6 = r2 * r2, r2 * r2 * r2
        radial = (1 + k1 * r2 + k2 * r4 + k3 * r6) / (1 + k4 * r2 + k5 * r4 + k6 * r6)
        du = u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2) - u
        dv = v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2) - v
        return u + du, v + dv
    raise ValueError(f"unsupported camera model {model}")


def project(img: PosedImage, x_world: np.ndarray) -> np.ndarray | None:
    """World point (mm) -> pixel (COLMAP convention), None if behind camera."""
    xc = img.world_to_camera[:3, :3] @ x_world + img.world_to_camera[:3, 3]
    if xc[2] <= 1e-12:
        return None
    ud, vd = _distort(img.model, img.params, xc[0] / xc[2], xc[1] / xc[2])
    p = img.params
    if img.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    else:
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    return np.array([fx * ud + cx, fy * vd + cy])


def load_poses(path: str) -> tuple[dict, dict[str, PosedImage]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != "fhr.camera_poses" or data.get("version") != 1:
        raise ValueError("not an fhr.camera_poses v1 file")
    images = {}
    for e in data["images"]:
        c = e["camera"]
        images[e["name"]] = PosedImage(
            name=e["name"],
            model=c["model"],
            width=c["width"],
            height=c["height"],
            params=np.asarray(c["params"], dtype=float),
            world_to_camera=np.asarray(e["world_to_camera"], dtype=float),
        )
    return data, images


def main() -> int:
    if len(sys.argv) not in (2, 5):
        print(__doc__)
        return 64
    meta, images = load_poses(sys.argv[1])
    print(f"variant={meta['variant']} units={meta['units']} images={len(images)}")
    if len(sys.argv) == 5:
        x = np.array([float(v) for v in sys.argv[2:5]])
    else:
        x = np.mean([im.center for im in images.values()], axis=0)
    print("point [mm]:", np.round(x, 3))
    for name, im in sorted(images.items()):
        uv = project(im, x)
        if uv is None:
            print(f"{name:>20}  behind camera")
            continue
        inside = 0 <= uv[0] < im.width and 0 <= uv[1] < im.height
        print(f"{name:>20}  ({uv[0]:9.2f}, {uv[1]:9.2f}){'' if inside else '  [outside]'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
