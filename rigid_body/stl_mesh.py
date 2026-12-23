"""二进制 STL 三角面片/顶点读取与刚体变换多网格合并辅助（纯 NumPy）。

用于工作站离线几何分析与 3D 网格可视化（不随 AutoLife 310 机载端同步）。
"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Any, Mapping, Sequence

import numpy as np

from se3_math.se3_transform import validate_se3


def read_binary_stl_vertices(stl_path: Path | str) -> np.ndarray:
    """读取二进制 STL 网格顶点数组，返回形状为 ``(3 * N_tri, 3)`` 的 float64 坐标（米）。"""
    path = Path(stl_path)
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL file too short ({len(data)} bytes): {path}")
    n_tri = struct.unpack_from("<I", data, 80)[0]
    expected_bytes = 84 + 50 * n_tri
    if len(data) != expected_bytes:
        raise ValueError(
            f"Unsupported or corrupted binary STL {path}: size={len(data)}, expected={expected_bytes}."
        )
    if n_tri == 0:
        raise ValueError(f"STL contains zero triangles: {path}")
    dtype = np.dtype([("n", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("v3", "<3f4"), ("attr", "<u2")])
    tris = np.frombuffer(data, dtype=dtype, offset=84, count=n_tri)
    verts = np.vstack([tris["v1"], tris["v2"], tris["v3"]]).astype(np.float64)
    if not np.all(np.isfinite(verts)):
        raise ValueError(f"Non-finite vertex coordinates in STL: {path}")
    return verts


def read_binary_stl_triangles(stl_path: Path | str) -> np.ndarray:
    """读取二进制 STL 全部三角形顶点，返回 ``shape=(N_tri, 3, 3)`` 的 float64 坐标（米）。"""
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
    # 二进制 STL 每条记录 50 字节：3 float normal + 9 float vertices + 2 byte attr
    rec_dtype = np.dtype([("normal", "<3f4"), ("verts", "<9f4"), ("attr", "<u2")])
    records = np.frombuffer(raw, dtype=rec_dtype, offset=84, count=tri_count)
    tris = records["verts"].reshape(tri_count, 3, 3).astype(np.float64)
    if not np.all(np.isfinite(tris)):
        raise ValueError(f"Non-finite vertex coordinates in STL: {path}")
    return tris


load_binary_stl_vertices = read_binary_stl_vertices
load_stl_triangles = read_binary_stl_triangles


def transform_stl_triangles(triangles: np.ndarray, T_dst_src: Any) -> np.ndarray:
    """将 ``(N_tri, 3, 3)`` 三角面片按严格 4x4 刚体变换 ``T_{dst <- src}`` 变换到目标坐标系。"""
    tris = np.asarray(triangles, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or tris.shape[0] == 0:
        raise ValueError(f"Expected non-empty triangles array of shape (N, 3, 3), got {tris.shape}.")
    if not np.all(np.isfinite(tris)):
        raise ValueError("Input STL triangles contain non-finite coordinates.")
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
    for batch in triangle_batches:
        tris = np.asarray(batch, dtype=np.float64)
        if tris.ndim != 3 or tris.shape[1:] != (3, 3) or tris.shape[0] == 0:
            raise ValueError(f"Each triangle batch must have shape (N>0, 3, 3), got {tris.shape}.")
        if not np.all(np.isfinite(tris)):
            raise ValueError("Triangle batch contains non-finite coordinates.")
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
    mdir = Path(mesh_dir)
    entries: list[tuple[Path, np.ndarray]] = []
    for ln in link_names:
        stl_path = mdir / f"{ln}.STL"
        if skip_missing and not stl_path.is_file():
            continue
        T_base_link = kin.fk(ln, joint_values_deg, base_link=base_link)
        entries.append((stl_path, T_base_link))
    return merge_transformed_stl_meshes(entries, vertex_dtype=vertex_dtype, skip_missing=False)


__all__ = [
    "build_urdf_links_mesh",
    "load_binary_stl_vertices",
    "load_stl_triangles",
    "merge_transformed_stl_meshes",
    "merge_triangle_meshes",
    "read_binary_stl_triangles",
    "read_binary_stl_vertices",
    "transform_stl_triangles",
]
