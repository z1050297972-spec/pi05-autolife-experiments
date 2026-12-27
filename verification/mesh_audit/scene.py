"""按 URDF 碰撞几何检查机器人回放与桌面系示范。"""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from itertools import combinations

import numpy as np

from embodiment_specs import (
    AUTOLIFE_ARM_JOINT_NAMES, AUTOLIFE_NECK_JOINTS, AUTOLIFE_WRIST_LINKS, DEFAULT_BASE_LINK,
    VALID_ARM_SIDES, canonical_to_autolife_wrist,
)
from gripper_mapping import AutolifeGripperRangeMapper
from policy_contract import unpack_state_20d
from robot_kinematics import load_urdf_kinematics, read_binary_stl_triangles, transform_stl_triangles
from robot_kinematics.mesh_collision import MeshBVH, mesh_collisions
from robot_kinematics.stl_mesh import box_triangles
from robot_kinematics.urdf_loader import load_collision_meshes
from robot_posture.config_loader import load_posture_config
from se3_math import as_finite_float, make_se3, rpy_to_rotmat
from verification.e2e_sim.urdf_sim_backend import make_autolife_gripper_kinematics


class CollisionScene:
    """一次加载三角网格。仅跳过同一刚体及直接由关节连接的装配面。"""

    def __init__(self):
        self.cfg = load_posture_config()
        model = self.cfg.autolife_kinematics
        path = model.model_urdf_path
        self.kin = load_urdf_kinematics(path)
        self.mapper = AutolifeGripperRangeMapper(self.cfg.autolife_gripper)
        self.gripper = make_autolife_gripper_kinematics(path, motor_to_gap_curve=self.mapper.curve)
        specs = load_collision_meshes(path)
        if not specs or set(specs) != set(self.kin.visual_meshes):
            raise ValueError("Incomplete URDF collision coverage")
        self.meshes = {}
        self.assets = {}
        for name, entries in specs.items():
            if len(entries) != 1:
                raise ValueError(f"Expected one collision mesh for {name}")
            spec = entries[0]
            triangles = read_binary_stl_triangles(spec.mesh_path)
            origin = make_se3(rpy_to_rotmat(*spec.origin_rpy), spec.origin_xyz)
            mesh = MeshBVH(transform_stl_triangles(triangles, origin))
            self.meshes[name] = mesh
            self.assets[name] = dict(file=spec.mesh_filename, sha256=sha256(spec.mesh_path.read_bytes()).hexdigest(),
                                     closed=mesh.is_closed, triangles=mesh.triangle_count)
        self.sides = {}
        self.hands = {}
        for side in VALID_ARM_SIDES:
            wrist = AUTOLIFE_WRIST_LINKS[side]
            self.hands[side] = []
            for name in specs:
                chain = self.kin.chain_from_root(name)
                if any(j.name == AUTOLIFE_ARM_JOINT_NAMES[side][0] for j in chain):
                    self.sides[name] = side
                if any(j.child == wrist for j in chain):
                    self.hands[side].append(name)
            if not set(self.gripper.spec.link_names(side)[2:]).issubset(self.hands[side]):
                raise ValueError(f"Missing finger geometry on {side} arm")

        ip = self.cfg.initial_posture_solver
        self.table_size = [ip.table_depth_m, ip.table_width_m, ip.table_thickness_m]
        self.table_origin = [ip.table_front_x_m, 0., ip.table_height_m - model.real_ground_z_offset_m]
        self.table_center = make_se3(np.eye(3), [ip.table_depth_m / 2, 0., -ip.table_thickness_m / 2])
        self.meshes["table"] = MeshBVH(box_triangles(self.table_size))
        self.adjacent = {frozenset((j.parent, j.child)) for j in self.kin.joints_by_name.values()}

    def check_recorded(self, table_states: np.ndarray, *, origin_from_left_mm: float | None = None) -> list[dict]:
        """直接按采集桌面系还原双腕、相机、连杆和手指，不假设示范有机器人关节角。"""
        samples = [unpack_state_20d(row) for row in table_states]
        poses = {}
        for side in VALID_ARM_SIDES:
            wrist, master, *_ = self.gripper.spec.link_names(side)
            tool = self.cfg.T_wrist_from_e_star(side)
            wr = np.stack([canonical_to_autolife_wrist(row[side][0], side, T_robot_E=tool) for row in samples])
            angles = np.degrees([self.gripper.master_angle_rad_for_gap_m(side, row[side][1], clip=True)
                                 for row in samples])
            local = self.kin.fk_trajectory(self.hands[side], {master: angles}, base_link=wrist)
            poses.update({name: wr @ link for name, link in local.items()})
        center = self.table_center.copy()
        if origin_from_left_mm is not None:
            width = self.table_size[1]
            left = as_finite_float(origin_from_left_mm, "origin_from_left_mm", min_val=0, max_val=width * 1000)
            center[1, 3] = left / 1000 - width / 2
        poses["table"] = np.broadcast_to(center, (len(samples), 4, 4))
        return self._contacts(poses)

    def check_robot(self, frames: list[dict], init: dict) -> list[dict]:
        """从仿真实际提交的关节帧还原整机，禁止用目标腕位替代 IK 结果。"""
        q = {name: np.full(len(frames), deg) for name, deg in init["leg_waist_deg"].items()}
        q.update(zip(AUTOLIFE_NECK_JOINTS, np.stack([f["neck_deg"] for f in frames]).T, strict=True))
        for side in VALID_ARM_SIDES:
            arm_deg = np.degrees([f[side]["q_rad"] for f in frames])
            q.update(zip(AUTOLIFE_ARM_JOINT_NAMES[side], arm_deg.T, strict=True))
            master = self.gripper.spec.link_names(side)[1]
            q[master] = np.array([f[side]["urdf_gripper_deg"] for f in frames])
        poses = self.kin.fk_trajectory(list(self.assets), q, base_link=DEFAULT_BASE_LINK)
        for side, wrist in AUTOLIFE_WRIST_LINKS.items():
            if not np.allclose(poses[wrist], [f[side]["T_wrist"] for f in frames], atol=1e-7, rtol=0):
                raise ValueError(f"{side} wrist FK does not match replay")
        center = make_se3(np.eye(3), self.table_origin) @ self.table_center
        poses["table"] = np.broadcast_to(center, (len(frames), 4, 4))
        return self._contacts(poses)

    def _contacts(self, poses: dict[str, np.ndarray]) -> list[dict]:
        hits = []
        bounds = {name: self.meshes[name].world_bounds(ts) for name, ts in poses.items()}
        tolerance_m = 1e-9
        for a, b in combinations(poses, 2):
            if frozenset((a, b)) in self.adjacent:
                continue
            lo = np.maximum(bounds[a][:, 0], bounds[b][:, 0])
            hi = np.minimum(bounds[a][:, 1], bounds[b][:, 1])
            steps = np.flatnonzero((lo <= hi + tolerance_m).all(axis=1))
            if not len(steps):
                continue
            if b == "table":
                group = "table"
            elif a not in self.sides or b not in self.sides:
                group = "body"
            else:
                group = "same_arm" if self.sides[a] == self.sides[b] else "cross_arm"
            contacts = mesh_collisions(self.meshes[a], poses[a][steps], self.meshes[b], poses[b][steps],
                                       tolerance_m=tolerance_m)
            hits.extend(dict(step=int(i), group=group, link_a=a, link_b=b, **asdict(hit))
                        for i, hit in zip(steps, contacts, strict=True) if hit is not None)
        hits.sort(key=lambda h: h["step"])
        # 仅存每类首次命中的姿态，供三角面见证复核，不复制整段轨迹。
        seen = set()
        for hit in hits:
            if hit["group"] not in seen:
                seen.add(hit["group"])
                hit["T_world_link"] = {name: ts[hit["step"]].tolist() for name, ts in poses.items()}
        return hits
