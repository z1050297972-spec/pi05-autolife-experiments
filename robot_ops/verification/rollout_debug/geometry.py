"""由归档的机器人读数还原腕、规范末端和指间中心。长度输出 mm，角度输出度。"""

from functools import lru_cache

import numpy as np
from embodiment_specs import (
    AUTOLIFE_ARM_JOINT_NAMES,
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_WRIST_LINKS,
    DEFAULT_BASE_LINK,
    VALID_ARM_SIDES,
    VALID_GRIPPER_REFS,
    autolife_dynamic_e_transform,
    get_autolife_T_robot_from_e_star,
)
from gripper_mapping import build_gripper_mapper
from policy_contract import rollout_action_chunk_on_autolife
from relative_pose import compute_local_delta_se3, express_pose_in_reference
from rigid_body import attach_distal_frame
from robot_kinematics import load_urdf_kinematics
from se3_math import (
    invert_se3,
    pose_to_se3,
    rotmat_to_quat_xyzw,
    rotmat_to_rotvec,
    rotmat_to_rpy_deg,
    se3_error,
    validate_se3,
)

from verification import URDF_PATH

SIDES = VALID_ARM_SIDES
JOINTS = {
    "leg_waist": AUTOLIFE_LEG_WAIST_JOINTS,
    "neck": AUTOLIFE_NECK_JOINTS,
    **{s + "_arm": AUTOLIFE_ARM_JOINT_NAMES[s] for s in SIDES},
}


def pose(matrix):
    return [*(matrix[:3, 3] * 1000), *rotmat_to_rpy_deg(matrix[:3, :3]), *rotmat_to_quat_xyzw(matrix[:3, :3])]


def transform(values):
    return pose_to_se3(np.asarray(values[:3]) * 0.001, values[6:])


@lru_cache(maxsize=1)
def _tree():
    return load_urdf_kinematics(URDF_PATH)


class Geometry:
    def __init__(self, start):
        self.table = validate_se3(start["T_base_from_table"])
        self.inverse = invert_se3(self.table)
        self.dynamic = bool(start.get("dynamic_e"))
        self.active = "D" if self.dynamic else "E"
        self.ref = start["gripper_reference"]
        self.gm = build_gripper_mapper().autolife
        self.tools = {
            s: {ref: get_autolife_T_robot_from_e_star(s, reference=ref) for ref in VALID_GRIPPER_REFS}
            for s in SIDES
        }

    def calibration(self):
        return {
            "base": DEFAULT_BASE_LINK,
            "wrists": AUTOLIFE_WRIST_LINKS,
            "joints": JOINTS,
            "T_base_from_table": self.table,
            "T_table_from_base": self.inverse,
            "T_wrist_from_reference": self.tools,
            "active": self.active,
            "reference": self.ref,
            "knots_deg_m": self.gm.knots_deg_m,
            "command_mm": [self.gm.gripper_01_to_opening_mm(x) for x in self.gm.command_bounds_01],
        }

    def pair(self, base_pose):
        return {"B": pose(base_pose), "T": pose(express_pose_in_reference(self.table, base_pose))}

    def delta(self, first, last):
        if not first or not last:
            return None
        a, b = transform(first["B"]), transform(last["B"])
        d = compute_local_delta_se3(a, b)
        xyz = d[:3, 3] * 1000
        turn = np.rad2deg(rotmat_to_rotvec(d[:3, :3]))
        # 固定系增量比较同一参考点的位置差。旋转向量用起点姿态换基，避免 RPY 跨 ±180° 跳变。
        rot = a[:3, :3]
        table_rot = self.inverse[:3, :3] @ rot
        return {
            "local": [*xyz, *turn],
            "B": [*(rot @ xyz), *(rot @ turn)],
            "T": [*(table_rot @ xyz), *(table_rot @ turn)],
        }

    def changes(self, first, last):
        if not first or not last:
            return {}
        return {
            s: {
                k: self.delta(v, last[s]["pose"][k])
                for k, v in first[s]["pose"].items()
                if k in last[s]["pose"]
            }
            for s in SIDES
            if s in first and s in last
        }

    def hand(self, side, wrist, opening_mm, *, alternatives=False):
        tool = self.tools[side][self.ref]
        points = {"W": self.pair(wrist), "E": self.pair(attach_distal_frame(wrist, tool))}
        if alternatives:
            for name, matrix in self.tools[side].items():
                if name != self.ref:
                    points[name] = self.pair(attach_distal_frame(wrist, matrix))
        result = {"pose": points, "g": opening_mm}
        if opening_mm is not None:
            dyn = autolife_dynamic_e_transform(tool, opening_mm / 1000.0)
            points["D"] = self.pair(attach_distal_frame(wrist, dyn))
            result["offset_mm"] = compute_local_delta_se3(tool, dyn)[0, 3] * 1000
        return result

    def observation(self, o, *, anchor=False):
        joints = {group: o.get(group + "_deg") for group in JOINTS}
        body = {}
        if o.get("head_pos") is not None and o.get("head_quat_xyzw") is not None:
            body["head"] = self.pair(pose_to_se3(o["head_pos"], o["head_quat_xyzw"]))
        obs = {
            "q": joints,
            "body": body,
            "ts_ns": o.get("ts_ns"),
            "eef_ts": o.get("source_eef_ts_s"),
            "joint_ts": o.get("source_joints_ts_s"),
        }
        for s in SIDES:
            w = pose_to_se3(o[s + "_pos"], o[s + "_quat_xyzw"])
            g = self.gm.gripper_01_to_opening_mm(o[s + "_gripper_01"])
            obs[s] = self.hand(s, w, g, alternatives=anchor)
            if anchor:
                for pair in obs[s]["pose"].values():
                    for ref in ("B", "T"):
                        pair[ref + "axes"] = transform(pair[ref])[:3, :3].T.tolist()
        obs["inter"] = {
            k: pose(
                express_pose_in_reference(
                    transform(obs["left"]["pose"][k]["B"]), transform(obs["right"]["pose"][k]["B"])
                )
            )
            for k in ("W", "E", "D")
        }
        if anchor and all(joints[k] is not None for k in ("leg_waist", "left_arm", "right_arm")):
            self._body(obs)
        return obs

    def _body(self, obs):
        tree = _tree()
        q = {
            n: val
            for k, names in JOINTS.items()
            if obs["q"][k] is not None
            for n, val in zip(names, obs["q"][k], strict=True)
        }

        def fk(link):
            return tree.fk(link, q, base_link=DEFAULT_BASE_LINK)

        for k, index in (("ankle", 0), ("knee", 1), ("waist", -1)):
            joint = AUTOLIFE_LEG_WAIST_JOINTS[index]
            obs["body"][k] = self.pair(fk(tree.joints_by_name[joint].child))
        for s in SIDES:
            for k, index in (("shoulder", 0), ("elbow", 3)):
                joint = AUTOLIFE_ARM_JOINT_NAMES[s][index]
                obs["body"][s + "_" + k] = self.pair(fk(tree.joints_by_name[joint].child))
            w = fk(AUTOLIFE_WRIST_LINKS[s])
            obs[s]["fk"] = self.pair(w)
            obs[s]["fk_error"] = se3_error(w, transform(obs[s]["pose"]["W"]["B"]))

    def predict(self, anchor, chunk):
        if not len(chunk):
            return []
        wrists = [transform(anchor[s]["pose"]["W"]["B"]) for s in SIDES]
        gaps = tuple(anchor[s]["g"] / 1000.0 for s in SIDES)
        path = rollout_action_chunk_on_autolife(
            *wrists,
            chunk,
            reference=self.ref,
            anchor_openings_m=gaps if self.dynamic else None,
            gripper_mapper=self.gm,
        )
        points = []
        for index, row in enumerate(chunk, 1):
            point = {}
            for i, s in enumerate(SIDES):
                p = path[s]
                # T_B_E 是本次策略的活动参考点，动态 E 时不再当作静态 E* 标记。
                point[s] = {
                    "g": float(row[10 * i + 9]) * 1000,
                    "pose": {"W": self.pair(p["T_B_robot"][index]), self.active: self.pair(p["T_B_E"][index])},
                }
            point["anchor_delta"] = self.changes(anchor, point)
            point["step_delta"] = self.changes(points[-1] if points else anchor, point)
            points.append(point)
        return points
