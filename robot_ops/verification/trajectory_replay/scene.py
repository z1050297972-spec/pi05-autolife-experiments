"""URDF 网格与关节反馈的固定观察视角渲染，工作站 CPU 执行。"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from embodiment_specs import (
    AUTOLIFE_ARM_JOINT_NAMES,
    AUTOLIFE_NECK_JOINTS,
    DEFAULT_BASE_LINK,
    VALID_ARM_SIDES,
)
from robot_kinematics import (
    load_urdf_kinematics,
    read_binary_stl_triangles,
    transform_stl_triangles,
)
from robot_posture.config_loader import load_posture_config
from se3_math import make_validated_se3, rpy_to_rotmat

from verification.e2e_sim import make_autolife_gripper_kinematics
from verification.paths import URDF_PATH


def _load_rasterizer():
    with TemporaryDirectory(prefix="pi05-display-") as tmp:
        shared = Path(tmp) / "raster.so"
        subprocess.run(["c++", "-std=c++17", "-fPIC", "-shared", "-O3", str(Path(__file__).with_name("raster.cpp")),
                        "-o", str(shared)], check=True)
        lib = ctypes.CDLL(str(shared))
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    indices = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    pixels = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.add_mesh.argtypes = [ctypes.c_int, floats, ctypes.c_int, indices, floats]
    lib.render.argtypes = [ctypes.c_int, ctypes.c_int, floats, floats, floats, ctypes.c_float, pixels]
    lib.add_mesh.restype = lib.render.restype = None
    return lib


def _color(name: str):
    if any(k in name for k in ("Camera", "Knuckle", "Wrist_Upper", "Lidar")):
        return [58, 85, 104]
    if name.startswith(("Link_Left_", "Link_Right_")):
        left = name.startswith("Link_Left_")
        if name.endswith(("Finger", "_Gripper")):
            return [15, 185, 178] if left else [249, 133, 63]
        if "Shoulder_Outer" in name or "Elbow_to" in name:
            return [158, 214, 215] if left else [245, 201, 165]
    return [220, 231, 237]


class Scene:
    def __init__(self, initial: dict, table: np.ndarray | None, origin_from_left_mm: float | None):
        self.lib = _load_rasterizer()
        self.model = load_urdf_kinematics(URDF_PATH)
        self.gripper = make_autolife_gripper_kinematics(URDF_PATH)
        self.body = dict(initial["leg_waist_deg"])
        self.body.update(zip(AUTOLIFE_NECK_JOINTS, initial["neck_deg"], strict=True))
        self.links = []
        for link, visuals in self.model.visual_meshes.items():
            for visual in visuals:
                pose = make_validated_se3(rpy_to_rotmat(*visual.origin_rpy), visual.origin_xyz)
                tris = transform_stl_triangles(read_binary_stl_triangles(visual.mesh_path), pose)
                self._add(tris, _color(link))
                self.links.append(link)
        self.table = table if origin_from_left_mm is not None else None
        if self.table is not None:
            cfg = load_posture_config().initial_posture_solver
            x, z = cfg.table_depth_m, cfg.table_thickness_m
            left = origin_from_left_mm / 1000
            right = left - cfg.table_width_m
            top = np.array([[0, right, 0], [x, right, 0], [x, left, 0], [0, left, 0]])
            corners = np.vstack([top, top - [0, 0, z]])
            self._add(corners[[[0, 1, 2], [2, 3, 0], [0, 3, 4], [4, 3, 7],
                               [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3]]], [188, 203, 205])

    def _add(self, triangles, color):
        vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        self.lib.add_mesh(len(vertices), np.ascontiguousarray(vertices, np.float32), len(triangles),
                          np.ascontiguousarray(faces, np.int32), np.asarray(color, np.float32))

    def render(self, snapshot: dict, width: int, height: int) -> np.ndarray:
        joints = dict(self.body)
        for side in VALID_ARM_SIDES:
            arm = snapshot[side]
            joints.update(zip(AUTOLIFE_ARM_JOINT_NAMES[side], np.degrees(arm["q_rad"]), strict=True))
            angles = self.gripper.expand_mimic_joints_rad(side, np.radians(arm["urdf_gripper_deg"]))
            joints.update({name: np.degrees(v) for name, v in angles.items()})
        poses = [self.model.fk(link, joints, base_link=DEFAULT_BASE_LINK) for link in self.links]
        if self.table is not None:
            poses.append(self.table)
        canvas = np.full((2 * height, 2 * width, 3), (236, 242, 245), dtype=np.uint8)
        self.lib.render(2 * width, 2 * height, np.asarray(poses, np.float32),
                        np.array([.32, 0, 1.045], np.float32), np.array([1., -.51, .51], np.float32), 1.16, canvas)
        return cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
