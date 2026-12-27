"""Stage 4 Gate 2：AutoLife 310 前额相机光学系 ``R_z(+90 deg)``、真机快照零截断 FK 与 ``robot_safety`` 桥接核验。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from embodiment_specs import (
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_R_LINK_FROM_OPTICAL,
    DEFAULT_BASE_LINK,
    DEFAULT_CAMERA_LINK,
    DEFAULT_ERGONOMIC_NECK_DEG,
    validate_gripper_ref,
)
from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER
from inference.robot.state_encoder import encode_robot_observation_state_20d
from policy_contract import encode_autolife_state_20d, unpack_state_20d
from robot_kinematics import (
    UrdfKinematics,
    compute_urdf_camera_optical_pose,
    load_urdf_kinematics,
)
from se3_math import (
    as_finite_vec,
    geodesic_angle_deg,
    make_validated_se3 as make_se3,
    quat_xyzw_to_rotmat,
    rpy_to_rotmat,
    se3_error,
    so3_orthogonality_metrics,
    validate_se3,
)
from verification.external_isolation import (
    DEFAULT_ROBOT_SAFETY_PATH,
    load_safety_submodule,
    validate_safety_package_path,
)
from verification.paths import LIVE_SNAPSHOT_EEF_JSON, LIVE_SNAPSHOT_JOINTS_JSON, URDF_PATH
from verification.stage_audits.orientation_audit import parse_autolife_joints_status

# 保留模块级绑定，支持对 R_LINK_FROM_OPTICAL 与 compute_urdf_head_camera_pose 的负向变异测试注入
R_LINK_FROM_OPTICAL: np.ndarray = AUTOLIFE_R_LINK_FROM_OPTICAL


def compute_urdf_head_camera_pose(
    urdf_path: Path | str = URDF_PATH,
    neck_deg: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    *,
    camera_link: str = DEFAULT_CAMERA_LINK,
    base_link: str = DEFAULT_BASE_LINK,
    extra_joints_deg: Mapping[str, float] | None = None,
    kin: UrdfKinematics | None = None,
) -> np.ndarray:
    """用 AutoLife 颈部拓扑与光学系旋转外参调用 ``robot_kinematics.compute_urdf_camera_optical_pose``。"""
    nk = as_finite_vec(neck_deg, 3, "neck_deg")
    q_map: dict[str, float] = {} if extra_joints_deg is None else dict(extra_joints_deg)
    for j_name, val in zip(AUTOLIFE_NECK_JOINTS, nk):
        q_map[j_name] = float(val)
    return compute_urdf_camera_optical_pose(
        kin if kin is not None else Path(urdf_path),
        q_map,
        camera_link=camera_link,
        base_link=base_link,
        R_link_from_optical=R_LINK_FROM_OPTICAL,
    )


def _describe_cam_pose(T_BC: np.ndarray, T_Blink: np.ndarray) -> dict[str, Any]:  # 提取相机光学系在基座系与 link 系下的轴对齐指标
    x_c = T_BC[:3, 0]  # 光学系 X 轴（向右）在基座系下的单位方向向量
    y_c = T_BC[:3, 1]  # 光学系 Y 轴（向下）在基座系下的单位方向向量
    z_c = T_BC[:3, 2]  # 光学系 Z 轴（向前光轴）在基座系下的单位方向向量
    # 计算光轴相对基座水平面 XY 的俯仰角（负值表示向下俯视，单位 deg）
    pitch_down_deg = math.degrees(math.atan2(float(z_c[2]), math.hypot(float(z_c[0]), float(z_c[1]))))
    return {  # 返回保留指定小数位的相机位姿描述字典
        "origin_in_base_m": [round(float(v), 6) for v in T_BC[:3, 3]],  # 光学中心在基座系下的位置（m）
        "optical_x_right_in_base": [round(float(v), 6) for v in x_c],  # 光学系 +X 轴在基座系下的方向
        "optical_y_down_in_base": [round(float(v), 6) for v in y_c],  # 光学系 +Y 轴在基座系下的方向
        "optical_z_forward_in_base": [round(float(v), 6) for v in z_c],  # 光学系 +Z 光轴在基座系下的方向
        "optical_axis_pitch_deg": round(pitch_down_deg, 3),  # 光轴俯仰角（deg）
        # 光学系右轴 +X 与基座右向 [0, -1, 0] 的点积（理想接近 +1）
        "dot_x_c_with_base_right": round(float(np.dot(x_c, np.array([0.0, -1.0, 0.0]))), 6),
        # 光学系下轴 +Y 与基座下向 [0, 0, -1] 的点积
        "dot_y_c_with_base_down": round(float(np.dot(y_c, np.array([0.0, 0.0, -1.0]))), 6),
        # 光学系光轴 +Z 与基座前向 [1, 0, 0] 的点积
        "dot_z_c_with_base_forward": round(float(np.dot(z_c, np.array([1.0, 0.0, 0.0]))), 6),
        # 校验 R_z(+90°) 映射：光学系 +Y 与 link 系 -X 点积应接近 +1
        "dot_y_c_with_link_neg_x": round(float(np.dot(y_c, -T_Blink[:3, 0])), 6),
        # 校验 R_z(+90°) 映射：光学系 +X 与 link 系 +Y 点积应接近 +1
        "dot_x_c_with_link_pos_y": round(float(np.dot(x_c, T_Blink[:3, 1])), 6),
        # 校验 R_z(+90°) 映射：光学系 +Z 与 link 系 +Z 点积应接近 +1
        "dot_z_c_with_link_pos_z": round(float(np.dot(z_c, T_Blink[:3, 2])), 6),
    }


def _check_robot_safety_observation_bridge(  # 校验外部 robot_safety 反馈桥接输出与原始 JSON 一致性
    *,  # 强制后续参数使用关键字传入，避免顺序误传
    eef_payload: dict[str, Any],  # 真机末端与头部反馈原始 JSON 字典
    joints_payload: dict[str, Any],  # 真机颈部、臂部与夹爪关节原始 JSON 字典
    T_B_wl: np.ndarray,  # 原始 JSON 解析出的左腕在基座系下的 SE(3) 位姿
    T_B_wr: np.ndarray,  # 原始 JSON 解析出的右腕在基座系下的 SE(3) 位姿
    T_BC_neck_only_ref: np.ndarray,  # 仅用颈部关节计算的基座系到前额相机 SE(3) 参考位姿
    neck_live_deg: tuple[float, ...],  # 真机颈部三关节实测角度（deg）
    valid_ref: str,  # 已校验的夹爪参考点标识
    kin: UrdfKinematics,  # 已加载的 AutoLife URDF 运动学实例
    robot_safety_path: Path,  # 外部 robot_safety 包根目录路径
) -> tuple[bool, dict[str, Any]]:  # 返回桥接核验通过布尔值与诊断详情字典
    """逐字段核对 ``robot_safety.ros2_parsers.combine_feedback_to_observation`` 与原始真机 JSON。"""
    s_path = Path(robot_safety_path).resolve()
    with load_safety_submodule(s_path, "ros2_parsers") as (bridge_mod, resolved_mod_file):
        obs = bridge_mod.combine_feedback_to_observation(eef_payload, joints_payload)
    # 通过 RobotObservation 路径编码 umi_ego 20D 状态
    s_obs_ego = encode_robot_observation_state_20d(obs, mode="umi_ego", reference=valid_ref, kin=kin)
    # 通过 RobotObservation 路径编码 umi 20D 状态
    s_obs_umi = encode_robot_observation_state_20d(obs, mode="umi", reference=valid_ref, kin=kin)

    raw_gl_deg = float(joints_payload["left_gripper_state"]["position"][0])
    raw_gr_deg = float(joints_payload["right_gripper_state"]["position"][0])
    exp_gl_m = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.motor_deg_to_opening_m(raw_gl_deg, clip=True)
    exp_gr_m = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.motor_deg_to_opening_m(raw_gr_deg, clip=True)
    exp_gl_01 = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.motor_deg_to_01_saturated(raw_gl_deg)
    exp_gr_01 = DEFAULT_AUTOLIFE_GRIPPER_MAPPER.motor_deg_to_01_saturated(raw_gr_deg)

    s_raw_ref_ego = encode_autolife_state_20d(  # 用原始 JSON 字段直接编码 umi_ego 参考 20D 状态（夹爪单位 m）
        T_B_wl, exp_gl_m, T_B_wr, exp_gr_m,  # 传入原始双腕位姿与预期物理米夹爪开度
        mode="umi_ego", T_B_C_robot=T_BC_neck_only_ref, reference=valid_ref,  # 指定仅颈部相机位姿与参考点
    )
    s_raw_ref_umi = encode_autolife_state_20d(  # 用原始 JSON 字段直接编码 umi 参考 20D 状态（夹爪单位 m）
        T_B_wl, exp_gl_m, T_B_wr, exp_gr_m, mode="umi", reference=valid_ref,  # umi 模式不依赖头部相机位姿
    )

    bridge_mismatches: list[str] = []  # 收集所有超阈值的字段不一致项说明
    # 计算观测左腕位置与原始 JSON 左腕位置的欧氏误差（m）
    obs_l_pos_err = float(np.linalg.norm(np.asarray(obs.left_pos, dtype=np.float64) - T_B_wl[:3, 3]))
    # 计算观测右腕位置与原始 JSON 右腕位置的欧氏误差（m）
    obs_r_pos_err = float(np.linalg.norm(np.asarray(obs.right_pos, dtype=np.float64) - T_B_wr[:3, 3]))
    # 计算观测左腕四元数旋转与原始旋转矩阵的测地角误差（deg）
    obs_l_rot_err = float(geodesic_angle_deg(quat_xyzw_to_rotmat(obs.left_quat_xyzw), T_B_wl[:3, :3]))
    # 计算观测右腕四元数旋转与原始旋转矩阵的测地角误差（deg）
    obs_r_rot_err = float(geodesic_angle_deg(quat_xyzw_to_rotmat(obs.right_quat_xyzw), T_B_wr[:3, :3]))
    obs_gl_err = abs(float(obs.left_gripper_01) - exp_gl_01)  # 计算左夹爪归一化开度绝对误差
    obs_gr_err = abs(float(obs.right_gripper_01) - exp_gr_01)  # 计算右夹爪归一化开度绝对误差
    if obs.neck_deg is None:  # 观测对象缺失颈部关节角度时判定失败
        obs_neck_err = float("inf")  # 颈部误差记为无穷大
        bridge_mismatches.append("obs.neck_deg is None")  # 记录颈部角度缺失异常
    else:  # 观测包含颈部角度时逐关节核对最大绝对误差
        # 计算观测颈部角度与原始实测角度的最大分量差（deg）
        obs_neck_err = float(np.max(np.abs(np.asarray(obs.neck_deg, dtype=np.float64) - np.asarray(neck_live_deg))))
        if obs_neck_err >= 1e-6:  # 颈部角度偏差达到或超过 1e-6 deg 时记为失败
            bridge_mismatches.append(f"obs.neck_deg max diff {obs_neck_err:.3e} deg >= 1e-6")  # 写入颈部误差明细
    if max(obs_l_pos_err, obs_r_pos_err) >= 1e-9:  # 双腕位置误差上限为 1e-9 m（1 nm）
        bridge_mismatches.append(f"obs wrist pos diff {max(obs_l_pos_err, obs_r_pos_err):.3e} m >= 1e-9")  # 写入位置误差明细
    if max(obs_l_rot_err, obs_r_rot_err) >= 1e-7:  # 双腕姿态误差上限为 1e-7 deg
        bridge_mismatches.append(f"obs wrist rot diff {max(obs_l_rot_err, obs_r_rot_err):.3e} deg >= 1e-7")  # 写入姿态误差明细
    if max(obs_gl_err, obs_gr_err) >= 1e-6:  # 双侧夹爪开度误差上限为 1e-6
        bridge_mismatches.append(f"obs gripper diff {max(obs_gl_err, obs_gr_err):.3e} >= 1e-6")  # 写入夹爪误差明细

    diff_ego = float(np.max(np.abs(s_obs_ego - s_raw_ref_ego)))  # 计算 umi_ego 20D 状态最大分量差
    diff_umi = float(np.max(np.abs(s_obs_umi - s_raw_ref_umi)))  # 计算 umi 20D 状态最大分量差
    if diff_ego >= 1e-6:  # umi_ego 编码结果须与原始参考在 1e-6 内一致
        bridge_mismatches.append(f"umi_ego state vs raw JSON ref diff {diff_ego:.3e} >= 1e-6")  # 写入 umi_ego 偏差明细
    if diff_umi >= 1e-6:  # umi 编码结果须与原始参考在 1e-6 内一致
        bridge_mismatches.append(f"umi state vs raw JSON ref diff {diff_umi:.3e} >= 1e-6")  # 写入 umi 偏差明细

    s5_ok = (  # 汇总桥接核验通过条件
        bool(np.all(np.isfinite(s_obs_ego)) and np.all(np.isfinite(s_obs_umi)))  # 两个状态向量所有元素均为有限值
        and s_obs_ego.shape == (20,)  # umi_ego 状态维度必须为 20
        and s_obs_umi.shape == (20,)  # umi 状态维度必须为 20
        and len(bridge_mismatches) == 0  # 不得存在任何超阈值字段不一致
        and float(s_obs_ego[2]) > 0.3  # 左手在相机光轴方向深度 z_c > 0.3 m
        and float(s_obs_ego[12]) > 0.3  # 右手在相机光轴方向深度 z_c > 0.3 m
    )
    return s5_ok, {  # 返回桥接判定结果与完整诊断字段
        "status": "PASS" if s5_ok else "FAIL",  # 桥接子项状态文本
        "safety_interface_path": str(s_path),  # 实际校验的外部包路径
        "resolved_module_file": str(resolved_mod_file),  # 实际加载的 ros2_bridge 文件路径
        # 观测颈部角度列表（缺失则为 None）
        "obs_neck_deg": [round(float(v), 6) for v in obs.neck_deg] if obs.neck_deg is not None else None,
        "obs_left_gripper_01": round(float(obs.left_gripper_01), 6),  # 桥接输出左夹爪归一化开度
        "obs_right_gripper_01": round(float(obs.right_gripper_01), 6),  # 桥接输出右夹爪归一化开度
        "expected_left_gripper_01": round(exp_gl_01, 6),  # 原始角度插值得到的左夹爪预期开度
        "expected_right_gripper_01": round(exp_gr_01, 6),  # 原始角度插值得到的右夹爪预期开度
        # 颈部最大角度误差（deg，无观测时记 None 以保证 JSON 可序列化）
        "obs_neck_max_err_deg": None if not math.isfinite(obs_neck_err) else obs_neck_err,
        "obs_gripper_max_err": max(obs_gl_err, obs_gr_err),  # 左右夹爪最大归一化开度误差
        "umi_ego_max_abs_diff_vs_raw_ref": diff_ego,  # umi_ego 与原始参考的 20D 最大绝对差
        "umi_max_abs_diff_vs_raw_ref": diff_umi,  # umi 与原始参考的 20D 最大绝对差
        "mismatches": bridge_mismatches,  # 不一致详情列表
    }


def verify_autolife_head_camera_and_live_snapshot(  # 执行 Stage 4 门禁 2 全部核验逻辑
    *,  # 强制使用关键字参数调用
    urdf_path: Path = URDF_PATH,  # AutoLife 310 URDF 文件路径
    reference: str = "pad_bbox_center",  # 末端夹爪参考点标识
    live_joints_json: Path | None = LIVE_SNAPSHOT_JOINTS_JSON,  # 真机全关节快照 JSON（为 None 时可跳过）
    live_eef_json: Path | None = LIVE_SNAPSHOT_EEF_JSON,  # 真机末端与头部快照 JSON（为 None 时可跳过）
    robot_safety_path: Path | None = DEFAULT_ROBOT_SAFETY_PATH,  # 外部 robot_safety 包路径（为 None 时跳过桥接）
) -> dict[str, Any]:  # 返回门禁 2 结构化验收报告
    """门禁 2：验证 AutoLife 310 前额相机光学系 ``R_LINK_FROM_OPTICAL=R_z(+90 deg)``、零截断 FK 与真机快照。"""
    up = Path(urdf_path).resolve()  # 解析 URDF 绝对路径
    if not up.is_file():  # 检查 URDF 文件是否存在
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")  # 文件缺失时立即抛出异常
    if robot_safety_path is not None:
        validate_safety_package_path(robot_safety_path, "ros2_parsers")
    valid_ref = validate_gripper_ref(reference)  # 校验夹爪参考点参数
    kin = load_urdf_kinematics(up)  # 加载 URDF 运动学树供后续 FK 复用

    R_opt = R_LINK_FROM_OPTICAL  # 读取模块级绑定以支持负向变异注入测试
    orth = so3_orthogonality_metrics(R_opt)  # 评估光学系旋转矩阵的正交误差与行列式误差
    R_z90_ref = rpy_to_rotmat(0.0, 0.0, math.radians(90.0))  # 构造理论参考矩阵 R_z(+90°)
    r_z90_diff = float(geodesic_angle_deg(R_opt, R_z90_ref))  # 计算实际外参与理论 R_z(+90°) 的角度差（deg）

    T_link_opt_ref = make_se3(R_z90_ref, (0.0, 0.0, 0.0))  # 构造零平移的 link 到光学系参考 SE(3)
    T_Blink_0 = kin.fk(DEFAULT_CAMERA_LINK, {}, base_link=DEFAULT_BASE_LINK)  # 零关节角下计算相机 link 在基座系的 FK
    T_BC_0_ref = validate_se3(T_Blink_0 @ T_link_opt_ref)  # 右乘光学系外参得到零位理论相机位姿
    T_BC_0 = compute_urdf_head_camera_pose(up, (0.0, 0.0, 0.0), kin=kin)  # 调用待测函数计算零位相机位姿
    q0_fk_err = se3_error(T_BC_0, T_BC_0_ref)  # 对比待测 FK 与理论参考的位姿误差
    q0_info = _describe_cam_pose(T_BC_0, T_Blink_0)  # 提取零位下相机光学轴与基座/link 轴对齐指标
    q0_ok = (  # 零位几何、正交性与俯仰角全部通过条件
        orth["orthogonality_fro_err"] < 1e-14  # 正交性 Frobenius 误差小于 1e-14
        and orth["det_err"] < 1e-14  # 行列式偏离 +1 的误差小于 1e-14
        and r_z90_diff < 1e-12  # 与理论 R_z(+90°) 的测地角误差小于 1e-12 deg
        and q0_fk_err["pos_err_m"] < 1e-14  # 零位 FK 位置误差小于 1e-14 m
        and q0_fk_err["rot_err_deg"] < 1e-12  # 零位 FK 姿态误差小于 1e-12 deg
        and q0_info["dot_x_c_with_base_right"] > 0.9999  # 光学系右轴严格对齐基座右向
        and q0_info["dot_y_c_with_base_down"] > 0.92  # 光学系下轴大致朝基座下方（含 -22° 安装倾角余弦）
        and q0_info["dot_z_c_with_base_forward"] > 0.92  # 光学系光轴大致朝基座前方（cos 22° ≈ 0.927）
        and q0_info["dot_y_c_with_link_neg_x"] > 0.999999  # 光学系 +Y 与 link -X 严格对齐
        and q0_info["dot_x_c_with_link_pos_y"] > 0.999999  # 光学系 +X 与 link +Y 严格对齐
        and q0_info["dot_z_c_with_link_pos_z"] > 0.999999  # 光学系 +Z 与 link +Z 严格对齐
        and abs(q0_info["optical_axis_pitch_deg"] - (-22.0)) < 0.2  # 零位光轴安装俯仰角应接近 -22°（容差 0.2°）
    )

    q_ergo_map = {j: v for j, v in zip(AUTOLIFE_NECK_JOINTS, DEFAULT_ERGONOMIC_NECK_DEG)}  # 组装人体工学颈部关节角映射表
    T_Blink_ergo = kin.fk(DEFAULT_CAMERA_LINK, q_ergo_map, base_link=DEFAULT_BASE_LINK)  # 人体工学姿态下相机 link 的 FK
    T_BC_ergo_ref = validate_se3(T_Blink_ergo @ T_link_opt_ref)  # 人体工学姿态下理论相机光学系位姿
    T_BC_ergo = compute_urdf_head_camera_pose(up, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)  # 待测函数计算人体工学相机位姿
    ergo_fk_err = se3_error(T_BC_ergo, T_BC_ergo_ref)  # 比较人体工学姿态 FK 与参考误差
    ergo_info = _describe_cam_pose(T_BC_ergo, T_Blink_ergo)  # 提取人体工学姿态轴对齐与俯仰角信息
    ergo_ok = (  # 人体工学桌面俯视姿态通过条件
        ergo_fk_err["pos_err_m"] < 1e-14  # FK 位置误差小于 1e-14 m
        and ergo_fk_err["rot_err_deg"] < 1e-12  # FK 姿态误差小于 1e-12 deg
        and ergo_info["dot_x_c_with_base_right"] > 0.9999  # 相机右轴仍与基座右向严格对齐
        and abs(ergo_info["optical_axis_pitch_deg"] - (-47.0)) < 0.2  # -22° 安装角叠加 -25° 颈部俯仰应接近 -47°
    )

    live_info: dict[str, Any] = {"status": "SKIPPED"}  # 未提供真机快照时默认标记 SKIPPED
    live_ok = True  # 跳过真机快照时该子项默认视为不阻塞
    if live_joints_json is not None or live_eef_json is not None:  # 只要传入任一快照路径即执行真机核验
        if live_joints_json is None or live_eef_json is None:  # 关节与末端快照必须成对提供
            raise ValueError("Both live_joints_json and live_eef_json must be provided together.")  # 仅传其一时报错
        jp = Path(live_joints_json).resolve()  # 解析关节快照绝对路径
        ep = Path(live_eef_json).resolve()  # 解析末端快照绝对路径
        if not jp.is_file():  # 检查关节快照文件存在性
            raise FileNotFoundError(f"Live AutoLife joints snapshot not found: {jp}")  # 缺失时抛出异常
        if not ep.is_file():  # 检查末端快照文件存在性
            raise FileNotFoundError(f"Live AutoLife EEF snapshot not found: {ep}")  # 缺失时抛出异常

        joints_payload = json.loads(jp.read_text(encoding="utf-8"))  # 读取并解析关节快照 JSON
        eef_payload = json.loads(ep.read_text(encoding="utf-8"))  # 读取并解析末端快照 JSON
        q_live = parse_autolife_joints_status(joints_payload)  # 解析全身各关节实测角（deg）
        neck_live_deg = tuple(float(v) for v in joints_payload["neck_joint_state"]["position"])  # 提取颈部三关节角（deg）
        if len(neck_live_deg) != 3:  # 强校验颈部必须包含 3 个关节
            raise ValueError(f"Expected 3 neck joints in {jp}, got {len(neck_live_deg)}.")  # 关节数量不符时报错
        neck_pitch_exceeds_urdf_limit = bool(neck_live_deg[1] < -45.0)  # 记录实测俯仰角是否超出 URDF -45° 下限

        T_B_head_fk = kin.fk("Link_Neck_Yaw_to_Head", q_live, base_link=DEFAULT_BASE_LINK)  # 全关节 FK 计算头部 link 位姿
        head_pose = eef_payload["head_pose"]  # 提取真机控制器上报的头部位姿字段
        T_B_head_live = make_se3(quat_xyzw_to_rotmat(head_pose["rotation"]), head_pose["position"])  # 组装真机头部 SE(3) 位姿
        head_fk_err = se3_error(T_B_head_fk, T_B_head_live)  # 校验 URDF 全关节 FK 与真机上报头部一致

        T_head_to_cam_fixed = kin.fk(DEFAULT_CAMERA_LINK, {}, base_link="Link_Neck_Yaw_to_Head")  # 头部到相机 link 固定变换
        T_BC_from_live_head = validate_se3(T_B_head_live @ T_head_to_cam_fixed @ T_link_opt_ref)  # 由真机头部推算相机位姿
        q_neck_live_map = {j: v for j, v in zip(AUTOLIFE_NECK_JOINTS, neck_live_deg)}  # 组装仅包含颈部关节的角度映射
        T_BC_neck_only_ref = validate_se3(  # 计算仅颈部关节驱动的理论相机位姿（leg/waist 取零）
            kin.fk(DEFAULT_CAMERA_LINK, q_neck_live_map, base_link=DEFAULT_BASE_LINK) @ T_link_opt_ref  # 右乘光学系旋转外参
        )

        T_Blink_live = kin.fk(DEFAULT_CAMERA_LINK, q_live, base_link=DEFAULT_BASE_LINK)  # 全关节下相机 link 的基座系位姿
        # 待测函数计算全关节零截断相机位姿
        T_BC_live_full = compute_urdf_head_camera_pose(up, neck_live_deg, extra_joints_deg=q_live, kin=kin)
        T_BC_live_neck_only = compute_urdf_head_camera_pose(up, neck_live_deg, kin=kin)  # 待测函数计算仅颈部零截断相机位姿
        live_cam_vs_head_pose_err = se3_error(T_BC_live_full, T_BC_from_live_head)  # 比较全关节 FK 与真机头部链推算误差
        live_cam_neck_only_vs_fk_err = se3_error(T_BC_live_neck_only, T_BC_neck_only_ref)  # 比较仅颈部 FK 与参考误差
        neck_only_vs_full_err = se3_error(T_BC_live_neck_only, T_BC_live_full)  # 量化忽略腿腰关节带来的相机位姿差异
        # 构造俯仰角被 URDF 截断到 -45° 时的相机位姿以量化截断影响
        T_BC_clamped_45 = compute_urdf_head_camera_pose(up, (neck_live_deg[0], -45.0, neck_live_deg[2]), kin=kin)
        # 计算零截断与 -45° 截断之间的旋转测地角差异（deg）
        clamp_diff_deg = float(geodesic_angle_deg(T_BC_live_neck_only[:3, :3], T_BC_clamped_45[:3, :3]))

        T_B_wl = make_se3(  # 构建真机左腕在基座系下的 SE(3) 位姿
            quat_xyzw_to_rotmat(eef_payload["left_eef_pose"]["rotation"]),  # 解析左腕 xyzw 四元数
            eef_payload["left_eef_pose"]["position"],  # 解析左腕三维位置（m）
        )
        T_B_wr = make_se3(  # 构建真机右腕在基座系下的 SE(3) 位姿
            quat_xyzw_to_rotmat(eef_payload["right_eef_pose"]["rotation"]),  # 解析右腕 xyzw 四元数
            eef_payload["right_eef_pose"]["position"],  # 解析右腕三维位置（m）
        )
        state_live_ego = encode_autolife_state_20d(  # 将真机双腕以全关节相机位姿编码为 umi_ego 20D 状态
            T_B_wl, 0.045, T_B_wr, 0.045, mode="umi_ego", T_B_C_robot=T_BC_live_full, reference=valid_ref,  # 此处夹爪占位 0.045 m
        )
        un_live = unpack_state_20d(state_live_ego)  # 解包 20D 状态获取双手参考点在相机系下位姿
        p_c_l = un_live["left"][0][:3, 3]  # 左手 E* 在相机光学系下的坐标（m）
        p_c_r = un_live["right"][0][:3, 3]  # 右手 E* 在相机光学系下的坐标（m）

        s5_obs_check: dict[str, Any] = {"status": "SKIPPED"}  # 未指定 robot_safety 路径时桥接子项标记 SKIPPED
        s5_ok = True  # 未启用桥接核验时默认放行
        if robot_safety_path is not None:  # 启用时执行外部 robot_safety.ros2_bridge 逐字段对比
            s5_ok, s5_obs_check = _check_robot_safety_observation_bridge(  # 调用桥接核验辅助函数
                eef_payload=eef_payload,  # 传入真机末端 JSON
                joints_payload=joints_payload,  # 传入真机关节 JSON
                T_B_wl=T_B_wl,  # 传入真机左腕位姿
                T_B_wr=T_B_wr,  # 传入真机右腕位姿
                T_BC_neck_only_ref=T_BC_neck_only_ref,  # 传入仅颈部参考相机位姿
                neck_live_deg=neck_live_deg,  # 传入真机颈部角度（deg）
                valid_ref=valid_ref,  # 传入夹爪参考点标识
                kin=kin,  # 传入 URDF 运动学模型
                robot_safety_path=robot_safety_path,  # 传入外部包路径
            )

        live_ok = (  # 真机快照与桥接综合通过条件
            head_fk_err["pos_err_m"] < 1e-12  # 头部 FK 位置误差小于 1e-12 m
            and head_fk_err["rot_err_deg"] < 1e-10  # 头部 FK 姿态误差小于 1e-10 deg
            and live_cam_vs_head_pose_err["pos_err_m"] < 1e-12  # 相机全关节 FK 与头部链位置差小于 1e-12 m
            and live_cam_vs_head_pose_err["rot_err_deg"] < 1e-10  # 相机全关节 FK 与头部链姿态差小于 1e-10 deg
            and live_cam_neck_only_vs_fk_err["pos_err_m"] < 1e-14  # 仅颈部 FK 位置差小于 1e-14 m
            and live_cam_neck_only_vs_fk_err["rot_err_deg"] < 1e-12  # 仅颈部 FK 姿态差小于 1e-12 deg
            and float(p_c_l[2]) > 0.3  # 左手在光轴前方大于 0.3 m
            and float(p_c_r[2]) > 0.3  # 右手在光轴前方大于 0.3 m
            and float(p_c_l[0]) < 0.0  # 左手位于光轴左侧（x_c < 0）
            and float(p_c_r[0]) > 0.0  # 右手位于光轴右侧（x_c > 0）
            and s5_ok  # Stage 5 robot_safety 观测桥接须通过
        )
        live_info = {  # 组装真机快照诊断结果字典
            "status": "PASS" if live_ok else "FAIL",  # 真机快照子项状态
            "live_joints_json": str(jp),  # 使用的关节快照路径
            "live_eef_json": str(ep),  # 使用的末端快照路径
            "neck_deg": [round(v, 6) for v in neck_live_deg],  # 实测颈部关节角（deg）
            "neck_pitch_exceeds_urdf_minus45_limit": neck_pitch_exceeds_urdf_limit,  # 颈部俯仰是否越过 -45° 下限
            "unclamped_vs_minus45_clamped_rot_diff_deg": round(clamp_diff_deg, 6),  # 零截断与 -45° 截断的旋转差（deg）
            "head_link_fk_vs_live_eef_pos_err_m": head_fk_err["pos_err_m"],  # 头部 FK 与真机上报位置误差（m）
            "head_link_fk_vs_live_eef_rot_err_deg": head_fk_err["rot_err_deg"],  # 头部 FK 与真机上报旋转误差（deg）
            "live_cam_vs_head_pose_pos_err_m": live_cam_vs_head_pose_err["pos_err_m"],  # 全关节相机与头部链位置差（m）
            "live_cam_vs_head_pose_rot_err_deg": live_cam_vs_head_pose_err["rot_err_deg"],  # 全关节相机与头部链姿态差（deg）
            "live_cam_neck_only_vs_fk_pos_err_m": live_cam_neck_only_vs_fk_err["pos_err_m"],  # 仅颈部相机位置差（m）
            "live_cam_neck_only_vs_fk_rot_err_deg": live_cam_neck_only_vs_fk_err["rot_err_deg"],  # 仅颈部相机姿态差（deg）
            "neck_only_vs_full_leg_waist_pos_diff_mm": round(neck_only_vs_full_err["pos_err_mm"], 6),  # 腿腰影响位置差（mm）
            "neck_only_vs_full_leg_waist_rot_diff_deg": round(neck_only_vs_full_err["rot_err_deg"], 6),  # 腿腰影响姿态差（deg）
            "camera_pose_in_base": _describe_cam_pose(T_BC_live_full, T_Blink_live),  # 真机全关节相机轴对齐描述
            "live_left_E_star_in_C_robot_m": [round(float(v), 6) for v in p_c_l],  # 左手 E* 在相机光学系下的坐标（m）
            "live_right_E_star_in_C_robot_m": [round(float(v), 6) for v in p_c_r],  # 右手 E* 在相机光学系下的坐标（m）
            "both_hands_positive_z_c": bool(p_c_l[2] > 0.0 and p_c_r[2] > 0.0),  # 双手是否均在相机光轴正前方
            "left_hand_left_of_optical_axis": bool(p_c_l[0] < 0.0),  # 左手是否位于图像/光轴左侧
            "right_hand_right_of_optical_axis": bool(p_c_r[0] > 0.0),  # 右手是否位于图像/光轴右侧
            "stage5_robot_observation_compat": s5_obs_check,  # robot_safety 观测桥接兼容性明细
        }

    gate_ok = q0_ok and ergo_ok and live_ok  # 汇总零位、人体工学姿态与真机快照三项判定
    return {  # 返回门禁 2 总报告
        "status": "PASS" if gate_ok else "FAIL",  # 门禁 2 总状态
        "urdf_path": str(up),  # 所使用的 URDF 文件绝对路径
        "camera_link": DEFAULT_CAMERA_LINK,  # 核验的前额相机 link 名称
        "R_link_from_optical_matrix": R_opt.tolist(),  # 光学系到 link 系旋转矩阵（列表形式）
        "R_link_from_optical_orth_err": orth["orthogonality_fro_err"],  # 旋转矩阵正交性 Frobenius 误差
        "R_link_from_optical_det_err": orth["det_err"],  # 旋转矩阵行列式与 1 的偏差
        "R_link_from_optical_vs_Rz_plus90_deg": r_z90_diff,  # 实际外参与理论 R_z(+90°) 的角度误差（deg）
        "q_zero": {"status": "PASS" if q0_ok else "FAIL", **q0_info},  # 零位子项核验结果
        "ergonomic_tabletop_neck_minus25deg": {  # 颈部俯仰 -25° 人体工学桌面姿态子项结果
            "status": "PASS" if ergo_ok else "FAIL",  # 人体工学子项状态
            "neck_deg": list(DEFAULT_ERGONOMIC_NECK_DEG),  # 所采用的默认人体工学颈部角（deg）
            **ergo_info,  # 展开人体工学相机轴对齐与俯仰角指标
        },
        "live_snapshot": live_info,  # 真机快照与桥接子项结果
    }


__all__ = [  # 声明模块公开导出符号（含测试注入绑定与主验收函数）
    "R_LINK_FROM_OPTICAL",  # 光学系到相机 link 系旋转矩阵绑定
    "compute_urdf_head_camera_pose",  # 头部相机 FK 计算函数绑定
    "verify_autolife_head_camera_and_live_snapshot",  # 门禁 2 主核验入口
]
