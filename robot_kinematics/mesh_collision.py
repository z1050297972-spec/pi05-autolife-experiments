"""离线三角网格碰撞。所有几何量用米，位姿为局部系到同一世界系的 SE(3)。"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Literal
import weakref

import numpy as np

from se3_math import as_finite_float, as_real_numeric_array, validate_se3


@dataclass(frozen=True)
class MeshContact:
    """原始面下标从零开始。包含时外侧下标为空，闭壳重合时记录两面与共同内部点。"""

    kind: Literal["touching", "crossing", "containment"]
    triangle_a: int | None
    triangle_b: int | None
    point_world_m: tuple[float, float, float]

    @property
    def penetrating(self) -> bool:
        return self.kind != "touching"


class _Hit(ct.Structure):
    _fields_ = [("kind", ct.c_int), ("a", ct.c_int), ("b", ct.c_int), ("point", ct.c_double * 3)]


@cache
def _library() -> ct.CDLL:
    # 仅在私有目录编译本仓源码，装载后立即删除，不复用共享目录中的二进制。
    source = Path(__file__).with_name("mesh_collision.cpp")
    with tempfile.TemporaryDirectory(prefix="mesh-bvh-") as tmp:
        target = Path(tmp) / "mesh.so"
        try:
            subprocess.run(
                ["g++", "-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared", str(source), "-o", str(target)],
                check=True, capture_output=True, text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"Mesh kernel requires g++ with C++17 and Eigen3: {getattr(exc, 'stderr', exc)}") from exc
        lib = ct.CDLL(str(target))
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.mesh_build.argtypes = [array, ct.c_int, ct.POINTER(ct.c_int)]
    lib.mesh_build.restype = ct.c_void_p
    lib.mesh_free.argtypes = [ct.c_void_p]
    lib.mesh_free.restype = None
    lib.mesh_query.argtypes = [
        ct.c_void_p, array, ct.c_int, ct.c_void_p, array, ct.c_int,
        ct.c_size_t, ct.c_double, ct.POINTER(_Hit),
    ]
    lib.mesh_query.restype = ct.c_int
    return lib


class MeshBVH:
    """持有局部坐标三角面副本和只读包围盒树，可跨帧、跨配对复用。"""

    def __init__(self, triangles: Any):
        faces = as_real_numeric_array(triangles, "triangles", ndim=3)
        if not 0 < len(faces) <= np.iinfo(np.int32).max // 2 or faces.shape[1:] != (3, 3):
            raise ValueError(f"Expected non-empty (N, 3, 3) triangles, got {faces.shape}.")
        faces = np.require(faces, requirements=["C", "A"])
        lib = _library()
        closed = ct.c_int()
        handle = lib.mesh_build(faces, len(faces), ct.byref(closed))
        if handle is None:
            if closed.value == -1:
                raise ValueError("Degenerate triangles or invalid triangle area.")
            raise MemoryError("Mesh BVH construction failed.")
        self._handle = ct.c_void_p(handle)
        weakref.finalize(self._handle, lib.mesh_free, handle)
        self.is_closed = bool(closed.value)
        self.triangle_count = len(faces)
        self.bounds_m = np.stack([faces.min(axis=(0, 1)), faces.max(axis=(0, 1))])
        self.bounds_m.setflags(write=False)

    def world_bounds(self, T_world: Any) -> np.ndarray:
        """保守世界系 AABB，单帧 (2,3) 或逐帧 (F,2,3)，倒数第二轴为下界、上界。"""
        poses = _poses(T_world, "T_world")
        R, t = poses[:, :3, :3], poses[:, :3, 3]
        low, high = self.bounds_m
        center = R @ ((low + high) / 2) + t
        abs_R = np.abs(R)
        radius = abs_R @ ((high - low) / 2)
        # 抵消旋转和平移舍入，避免预筛把相切面误判为分离。
        radius += 8 * np.finfo(float).eps * (abs_R @ np.maximum(abs(low), abs(high)) + np.abs(t))
        bounds = np.stack([center - radius, center + radius], axis=1)
        return bounds[0] if np.ndim(T_world) == 2 else bounds


def _poses(value: Any, name: str) -> np.ndarray:
    poses = as_real_numeric_array(value, name)
    if poses.ndim == 2:
        poses = validate_se3(poses)[None]
    elif poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4) or (F, 4, 4), got {poses.shape}.")
    elif len(poses):
        # 对每项 SE(3) 约束只需把误差最大的一帧送入统一校验器，避免逐帧解释器开销。
        R = poses[:, :3, :3]
        for errors in (
            np.abs(poses[:, 3] - [0, 0, 0, 1]).max(axis=1),
            np.abs(R.transpose(0, 2, 1) @ R - np.eye(3)).max(axis=(1, 2)),
            np.abs(np.linalg.det(R) - 1),
        ):
            validate_se3(poses[np.argmax(errors)])
    return np.require(poses, requirements=["C", "A"])


def mesh_collisions(
    a: MeshBVH, T_world_a: Any, b: MeshBVH, T_world_b: Any, *, tolerance_m: float = 1e-9,
) -> list[MeshContact | None]:
    """按帧返回最强见证或 None。两侧输入 (F,4,4)，固定侧可传 (4,4)。"""
    if not isinstance(a, MeshBVH) or not isinstance(b, MeshBVH):
        raise TypeError("a and b must be MeshBVH instances.")
    tol = as_finite_float(tolerance_m, "tolerance_m", min_val=0)
    A, B = _poses(T_world_a, "T_world_a"), _poses(T_world_b, "T_world_b")
    if len(A) != len(B) and len(A) != 1 and len(B) != 1:
        raise ValueError("Pose batch lengths must match or broadcast.")
    count = len(B) if len(A) == 1 else len(A)
    hits = (_Hit * count)()
    code = _library().mesh_query(a._handle, A, int(len(A) != 1), b._handle, B, int(len(B) != 1), count, tol, hits)
    if code != 0:
        raise RuntimeError("Mesh query failed.")
    kinds = (None, "touching", "crossing", "containment")
    return [
        MeshContact(kinds[h.kind], h.a if h.a >= 0 else None, h.b if h.b >= 0 else None, tuple(h.point))
        if h.kind else None for h in hits
    ]


def mesh_collision(
    a: MeshBVH, T_world_a: Any, b: MeshBVH, T_world_b: Any, *, tolerance_m: float = 1e-9,
) -> MeshContact | None:
    """单帧查询，两个位姿均为 (4,4)。"""
    if np.shape(T_world_a) != (4, 4) or np.shape(T_world_b) != (4, 4):
        raise ValueError("Single poses must have shape (4, 4).")
    return mesh_collisions(a, T_world_a, b, T_world_b, tolerance_m=tolerance_m)[0]
