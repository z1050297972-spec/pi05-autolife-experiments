"""通用二进制 STL 三角面片读取、刚体变换与多连杆网格合并原语（纯 NumPy）。"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

import numpy as np

from se3_math.se3_transform import validate_se3
from se3_math.validators import as_finite_vec, as_real_numeric_array, as_strict_bool


def box_triangles(size_m: Sequence[float]) -> np.ndarray:
    """以原点为中心、沿坐标轴的闭合长方体，面法向朝外。"""
    half = as_finite_vec(size_m, 3, "size_m") / 2
    if np.any(half <= 0):
        raise ValueError("Box dimensions must be positive.")
    corners = half * np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
    ])
    return corners[[
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]]


def read_binary_stl_vertices(stl_path: Path | str) -> np.ndarray:
    """读取二进制 STL 全部三角形顶点，返回形状为 ``(3 * N_tri, 3)`` 的 float64 坐标（米）。"""
    # 顶点接口按角点分组，兼容已有的 v1 全部在前、再 v2、v3 的顺序。
    return read_binary_stl_triangles(stl_path).transpose(1, 0, 2).reshape(-1, 3)


def read_binary_stl_triangles(stl_path: Path | str) -> np.ndarray:
    """读取二进制 STL 全部三角面片，返回形状为 ``(N_tri, 3, 3)`` 的 float64 坐标（米）。"""
    path = Path(stl_path)
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL file too small ({len(raw)} bytes): {path}")
    tri_count = struct.unpack_from("<I", raw, 80)[0]
    expected_bytes = 84 + tri_count * 50
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unsupported or corrupt binary STL {path}: expected {expected_bytes} bytes, got {len(raw)}."
        )
    if tri_count == 0:
        raise ValueError(f"STL contains zero triangles: {path}")
    rec_dtype = np.dtype([("normal", "<3f4"), ("verts", "<9f4"), ("attr", "<u2")])
    records = np.frombuffer(raw, dtype=rec_dtype, offset=84, count=tri_count)
    tris = records["verts"].reshape(tri_count, 3, 3).astype(np.float64)
    if not np.all(np.isfinite(tris)):
        raise ValueError(f"Non-finite vertex coordinates in STL: {path}")
    return tris


def transform_stl_triangles(triangles: Any, T_dst_src: Any) -> np.ndarray:
    """将 ``(N_tri, 3, 3)`` 三角面片按严格 4x4 刚体变换 ``T_{dst <- src}`` 变换到目标坐标系。"""
    tris = as_real_numeric_array(triangles, "triangles", ndim=3, dtype=np.float64)
    if tris.shape[0] == 0 or tris.shape[1:] != (3, 3):
        raise ValueError(f"Expected non-empty triangles array of shape (N, 3, 3), got {tris.shape}.")
    T = validate_se3(T_dst_src)
    pts = tris.reshape(-1, 3)
    pts_dst = (T[:3, :3] @ pts.T).T + T[:3, 3]
    return pts_dst.reshape(tris.shape[0], 3, 3)


def merge_triangle_meshes(
    triangle_batches: Sequence[np.ndarray],
    *,
    vertex_dtype: np.dtype[Any] | type = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """将多组 ``(N_i, 3, 3)`` 三角面片合并为单一 ``(verts[3*N, 3], faces[N, 3] uint32)`` 网格。"""
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    v_offset = 0
    for idx, batch in enumerate(triangle_batches):
        tris = as_real_numeric_array(batch, f"triangle_batches[{idx}]", ndim=3, dtype=np.float64)
        if tris.shape[0] == 0 or tris.shape[1:] != (3, 3):
            raise ValueError(f"Each triangle batch must have shape (N>0, 3, 3), got {tris.shape}.")
        n_tris = tris.shape[0]
        all_verts.append(tris.reshape(-1, 3).astype(vertex_dtype))
        all_faces.append(np.arange(v_offset, v_offset + 3 * n_tris, dtype=np.uint32).reshape(n_tris, 3))
        v_offset += 3 * n_tris
    if not all_verts:
        raise ValueError("No triangle batches provided to merge.")
    return np.vstack(all_verts), np.vstack(all_faces)


def merge_transformed_stl_meshes(
    mesh_entries: Sequence[tuple[Path | str, Any]],
    *,
    vertex_dtype: np.dtype[Any] | type = np.float32,
    skip_missing: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """批量读取 ``(stl_path, T_dst_src)`` 列表、执行刚体变换并合并为 ``(verts, faces)``。"""
    as_strict_bool(skip_missing, "skip_missing")
    batches: list[np.ndarray] = []
    for stl_path, T_dst_src in mesh_entries:
        path = Path(stl_path)
        if skip_missing and not path.is_file():
            continue
        tris = read_binary_stl_triangles(path)
        batches.append(transform_stl_triangles(tris, T_dst_src))
    if not batches:
        raise ValueError("No STL meshes were loaded or merged.")
    return merge_triangle_meshes(batches, vertex_dtype=vertex_dtype)


def build_urdf_links_mesh(
    kin: Any,
    mesh_dir: Path | str,
    link_names: Sequence[str],
    *,
    joint_values_deg: Mapping[str, float] | None = None,
    base_link: str | None = None,
    vertex_dtype: np.dtype[Any] | type = np.float32,
    skip_missing: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """按 ``kin.fk(link, joint_values_deg, base_link=base_link)`` 将多连杆 STL 合并到同一局部系。"""
    as_strict_bool(skip_missing, "skip_missing")
    if isinstance(link_names, (str, bytes, bytearray)) or not isinstance(link_names, Sequence):
        raise ValueError("link_names must be a sequence of link name strings.")
    mdir = Path(mesh_dir)
    entries: list[tuple[Path, np.ndarray]] = []
    for ln in link_names:
        stl_upper = mdir / f"{ln}.STL"
        stl_lower = mdir / f"{ln}.stl"
        stl_path = stl_lower if (not stl_upper.is_file() and stl_lower.is_file()) else stl_upper
        if skip_missing and not stl_path.is_file():
            continue
        T_base_link = kin.fk(ln, joint_values_deg, base_link=base_link)
        entries.append((stl_path, T_base_link))
    return merge_transformed_stl_meshes(entries, vertex_dtype=vertex_dtype, skip_missing=False)


__all__ = [
    "box_triangles",
    "build_urdf_links_mesh",
    "merge_transformed_stl_meshes",
    "merge_triangle_meshes",
    "read_binary_stl_triangles",
    "read_binary_stl_vertices",
    "transform_stl_triangles",
]
