"""Stage 2.1 AutoLife URDF 与真机 EEF 末端朝向统一核心门禁。

底层旋转原语与规范朝向系完全复用 ``se3_math``、``embodiment_specs`` 与 ``robot_kinematics``：
- ``quat_xyzw_to_rotmat`` 采用欧氏范数严格下限（``norm_metric="l2"``）；
- ``rotmat_to_quat_xyzw(R)`` 先严格校验 SO(3) 再转换（``se3_math.strict_rotmat_to_quat_xyzw``）；
- ``_rotmat_to_rotvec(R)`` 保留 180° 分支非规范化列选轴约定（``canonicalize_pi_axis=False``）。
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any

import numpy as np

from embodiment_specs import (
    AUTOLIFE_ARM_JOINT_NAMES,
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_R_ROBOT_FROM_E_STAR as R_AUTOLIFE_FROM_CANONICAL,
    R_PIKA_FROM_CANONICAL,
    THREE_LOCATOR_BAKED_RPY_DEG,
    THREE_LOCATOR_BAKED_TRANS_M,
    ArmSide,
    apply_canonical_delta_rotation,
    autolife_rot_to_canonical,
    canonical_rot_to_autolife,
    canonical_rot_to_pika,
    get_autolife_canonical_rotation,
    get_pika_canonical_rotation,
    pika_rot_to_canonical,
    validate_side,
)
from robot_kinematics import (
    JointSpec as UrdfJointSpec,
    UrdfKinematics,
    compute_urdf_fk,
    load_urdf_kinematics,
    read_binary_stl_vertices,
)
from se3_math import (
    as_finite_float,
    as_finite_vec,
    axis_angle_to_rotmat,
    geodesic_angle_deg,
    geodesic_angle_deg_unchecked,
    quat_xyzw_to_rotmat as _quat_xyzw_to_rotmat,
    rotmat_to_rotvec,
    rotmat_to_rpy_deg,
    rpy_to_rotmat,
    strict_rotmat_to_quat_xyzw,
    validate_rotation_matrix,
)

quat_xyzw_to_rotmat = functools.partial(_quat_xyzw_to_rotmat, norm_metric="l2")

AUTOLIFE_JOINT_GROUPS: dict[str, tuple[str, ...]] = {
    "leg_waist_joint_state": AUTOLIFE_LEG_WAIST_JOINTS,
    "left_arm_joint_state": AUTOLIFE_ARM_JOINT_NAMES["left"],
    "right_arm_joint_state": AUTOLIFE_ARM_JOINT_NAMES["right"],
    "neck_joint_state": AUTOLIFE_NECK_JOINTS,
}


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:  # 将合法 SO(3) 矩阵转为 [qx, qy, qz, qw] 四元数
    """Stage 2 严格版：保留参数名 ``R``，先校验 SO(3) 再转换为单位四元数 ``[qx, qy, qz, qw]``。"""
    return strict_rotmat_to_quat_xyzw(R)  # 委托 se3_math 严格实现执行校验与转换


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:  # 将 SO(3) 矩阵映射为旋转向量（保留 180° 分支旧约定）
    """Stage 2 版 SO(3) 对数映射（180° 分支保持非规范化列选轴约定）。"""
    return rotmat_to_rotvec(R, canonicalize_pi_axis=False)  # 关闭 π 轴规范化以维持 Stage 2.1 数值契约


def verify_autolife_urdf_orientation(urdf_path: Path) -> dict[str, Any]:  # 通过 URDF 正运动学与 STL 几何核验 R_{robot <- E*}
    """基于 AutoLife S2 URDF 与双指/腕相机 STL 网格，全面验证 ``R_{robot <- E*} = Rx(+90°)``。"""
    urdf_path = Path(urdf_path).resolve()  # 解析 URDF 文件绝对路径
    kin = load_urdf_kinematics(urdf_path)  # 解析 URDF 构建正运动学树
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()  # 定位关联的 robot_v2_2 二进制 STL 网格目录
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 构造双臂平伸 90° 的标准参考关节角（度）

    results: dict[str, Any] = {  # 初始化 URDF 朝向核验报告
        "urdf_path": str(urdf_path),  # 记录 URDF 绝对路径
        "R_robot_from_canonical": R_AUTOLIFE_FROM_CANONICAL.tolist(),  # 记录常量 R_{robot <- E*}
        "hardware_live_verification_status": "MODEL_ONLY",  # 显式标明仅覆盖模型验证、不含真机实测
        "arms": {},  # 占位左右臂几何与运动学结果
    }  # 结束报告框架初始化

    for side in ("left", "right"):  # 分别核验左、右臂夹爪连杆与腕部相机
        Side = side.capitalize()  # 首字母大写以匹配 URDF 连杆命名规则
        wrist_link = f"Link_{Side}_Wrist_Lower_to_Gripper"  # 腕部到夹爪基座的安装连杆
        lf_link = f"Link_{Side}_Gripper_Left_Finger"  # 左手指 STL 连杆名
        rf_link = f"Link_{Side}_Gripper_Right_Finger"  # 右手指 STL 连杆名
        cam_link = f"Link_Camera_Gripper_{Side}"  # 腕部相机 STL 连杆名

        T_B_w_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")  # 零位下腕部相对基座原点的齐次变换
        T_B_w_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")  # 平伸 90° 下腕部相对基座原点的齐次变换
        R_B_E_zero = autolife_rot_to_canonical(T_B_w_zero[:3, :3], side=side)  # 零位下规范系 E* 在基座系中的姿态
        R_B_E_reach = autolife_rot_to_canonical(T_B_w_reach[:3, :3], side=side)  # 平伸下规范系 E* 在基座系中的姿态

        def _mesh_center_in_wrist(link_name: str) -> np.ndarray:  # 计算指定连杆 STL 包围盒中心在腕部系下的坐标（米）
            T_rel = kin.fk(link_name, base_link=wrist_link)  # 求子连杆相对腕部连杆的齐次变换
            pts = read_binary_stl_vertices(mesh_dir / f"{link_name}.STL")  # 读取对应二进制 STL 顶点数组 (N, 3)
            pts_w = (T_rel[:3, :3] @ pts.T).T + T_rel[:3, 3]  # 将全部顶点刚体变换至腕部坐标系
            return 0.5 * (pts_w.min(axis=0) + pts_w.max(axis=0))  # 返回轴对齐包围盒几何中心（米）

        c_left = _mesh_center_in_wrist(lf_link)  # 左手指包围盒中心（腕部系，米）
        c_right = _mesh_center_in_wrist(rf_link)  # 右手指包围盒中心（腕部系，米）
        c_cam = _mesh_center_in_wrist(cam_link)  # 腕部相机包围盒中心（腕部系，米）
        c_mid = 0.5 * (c_left + c_right)  # 双指中点作为夹爪几何中心（腕部系，米）

        p_out_mid = 0.5 * (  # 计算夹爪后侧外指节连杆原点中点（腕部系，米）
            kin.fk(f"Link_{Side}_Gripper", base_link=wrist_link)[:3, 3]  # 左/基座侧外指节原点
            + kin.fk(f"Link_{Side}_Gripper_Right_Outer_Knuckle", base_link=wrist_link)[:3, 3]  # 右外指节原点
        )  # 结束外侧指节中点计算
        p_in_mid = 0.5 * (  # 计算夹爪内指节连杆原点中点（腕部系，米）
            kin.fk(f"Link_{Side}_Gripper_Left_Inner_Knuckle", base_link=wrist_link)[:3, 3]  # 左内指节原点
            + kin.fk(f"Link_{Side}_Gripper_Right_Inner_Knuckle", base_link=wrist_link)[:3, 3]  # 右内指节原点
        )  # 结束内侧指节中点计算
        y_geom = c_left - c_right  # 规范系 +Y 轴定义为由右指指向左指
        y_geom /= np.linalg.norm(y_geom)  # 归一化为 +Y 单位方向向量
        x_raw = p_in_mid - p_out_mid  # 由外指节指向内指节得到夹爪前向初始向量
        if float(np.dot(x_raw, c_mid - p_out_mid)) < 0.0:  # 若与外指节到双指中点的向量反向则翻转符号
            x_raw = -x_raw  # 保证 +X 指向指尖前方
        x_geom = x_raw - np.dot(x_raw, y_geom) * y_geom  # 施密特正交化去除 +Y 方向分量
        x_geom /= np.linalg.norm(x_geom)  # 归一化为 +X 单位方向向量
        z_geom = np.cross(x_geom, y_geom)  # 由右手定则 +X × +Y 构造 +Z 轴
        z_geom /= np.linalg.norm(z_geom)  # 归一化为 +Z 单位方向向量
        R_geom = np.column_stack([x_geom, y_geom, z_geom])  # 组合几何推导的腕部系相对规范系旋转矩阵

        cam_rel_E = R_AUTOLIFE_FROM_CANONICAL.T @ (c_cam - c_mid)  # 将腕相机相对双指中点的偏移投影至规范系（米）

        results["arms"][side] = {  # 写入当前臂 URDF 与 STL 几何核验结果
            "wrist_link": wrist_link,  # 腕部参考连杆名
            "q_zero_wrist_axes_in_base": T_B_w_zero[:3, :3].tolist(),  # 零位下腕部三轴在基座系的方向矩阵
            "q_zero_canonical_axes_in_base": R_B_E_zero.tolist(),  # 零位下规范系 E* 三轴在基座系的方向矩阵
            "q_reach_wrist_axes_in_base": T_B_w_reach[:3, :3].tolist(),  # 平伸下腕部三轴在基座系的方向矩阵
            "q_reach_canonical_axes_in_base": R_B_E_reach.tolist(),  # 平伸下规范系 E* 三轴在基座系的方向矩阵
            "q_reach_canonical_vs_base_I_deg": geodesic_angle_deg(R_B_E_reach, np.eye(3)),  # 平伸姿态相对单位阵 I_3 的测地偏差（度）
            "finger_left_minus_right_in_wrist_m": (c_left - c_right).tolist(),  # 双指矢量（左减右）在腕部系的坐标（米）
            # 双指矢量（左减右）投影至规范系 E*（米）
            "finger_left_minus_right_in_canonical_m": (R_AUTOLIFE_FROM_CANONICAL.T @ (c_left - c_right)).tolist(),
            "R_wrist_from_finger_geometry": R_geom.tolist(),  # 由双指 STL 与指节几何独立推导的旋转矩阵
            "geom_derived_vs_Rx90_deg": geodesic_angle_deg(R_geom, R_AUTOLIFE_FROM_CANONICAL),  # 几何矩阵与 Rx(+90°) 理论常量的测地偏差（度）
            "wrist_camera_offset_from_finger_mid_in_canonical_m": cam_rel_E.tolist(),  # 腕摄相对双指中点在规范系的偏移（米）
        }  # 结束单臂结果字典

    return results  # 返回完整 URDF 朝向核验报告


def parse_autolife_joints_status(  # 解析 AutoLife ROS 2 整机关节状态 JSON 载荷
    joints_payload: dict[str, Any],  # 话题消息反序列化后的 JSON 字典
    *,  # 以下参数强制关键字传参
    required_groups: tuple[str, ...] = (  # 默认强制要求存在腿腰与双臂三个核心关节组
        "leg_waist_joint_state",  # 腿腰关节组必需
        "left_arm_joint_state",  # 左臂关节组必需
        "right_arm_joint_state",  # 右臂关节组必需
    ),  # 结束必需关节组元组
) -> dict[str, float]:  # 返回 URDF 关节名到关节角度（度）的字典
    """将 ``/topic_arm_whole_body_and_gripper_current_joints_status_0_310`` JSON 转为 URDF 关节角字典（度）。"""
    if not isinstance(joints_payload, dict):  # 顶层载荷必须是 JSON 对象字典
        raise ValueError(f"Expected JSON object for joints status payload, got {type(joints_payload).__name__}.")  # 非法类型直接报错
    q_deg: dict[str, float] = {}  # 保存解析并校验通过的关节角（度）
    for field, names in AUTOLIFE_JOINT_GROUPS.items():  # 遍历所有定义的关节组字段与对应 URDF 关节名
        grp = joints_payload.get(field)  # 获取当前关节组字段值
        if grp is None:  # 字段缺失时按是否必需决定报错或跳过
            if field in required_groups:  # 若属于必需关节组则拒绝继续
                raise ValueError(f"Missing required joint group {field!r} in joints status payload.")  # 报缺少必需组
            continue  # 可选组（如颈部）缺失时跳过
        if not isinstance(grp, dict) or "position" not in grp:  # 关节组必须为含 position 键的字典
            raise ValueError(f"Malformed joint group {field!r}: expected dict with 'position'.")  # 结构畸形时报错
        vals = grp["position"]  # 取出关节角列表/元组
        if not isinstance(vals, (list, tuple)):  # 要求 position 字段为序列类型
            raise ValueError(f"Field {field!r}.position must be a numeric array, got {type(vals).__name__}.")  # 类型不符时报错
        if len(vals) != len(names):  # 严格核对关节数组长度与 URDF 定义一致
            raise ValueError(f"Field {field!r} expected {len(names)} joint values, got {len(vals)}.")  # 长度不符立即报错
        for nm, v in zip(names, vals):
            q_deg[nm] = as_finite_float(v, nm)
    return q_deg


def autolife_sync_skew_sec(eef: dict[str, Any], joints: dict[str, Any]) -> float | None:
    """310 在两条消息中写入同一时基的秒数；无采样时间时不得用接收时刻替代。"""
    a, b = eef.get("timestamp"), joints.get("timestamp")
    if a is None or b is None:
        return None
    ta = as_finite_float(a, "eef.timestamp")
    tb = as_finite_float(b, "joints.timestamp")
    if ta <= 0.0 or tb <= 0.0:
        raise ValueError("Invalid AutoLife source timestamp (seconds).")
    return abs(ta - tb)


def verify_autolife_eef_feedback(  # 校验真机 EEF 位姿反馈与 URDF FK、几何轴及平伸条件的数值一致性
    eef_payload: dict[str, Any],  # EEF 位姿状态消息 JSON 字典
    *,  # 以下校验选项强制关键字传参
    urdf_path: Path | None = None,  # 可选 URDF 文件路径（做 FK 校验时必需）
    joints_payload: dict[str, Any] | None = None,  # 可选同步关节状态 JSON 字典
    fk_rot_tol_deg: float = 2.0,  # EEF 与 URDF FK/几何轴最大允许旋转误差（度）
    fk_pos_tol_mm: float = 1.0,  # EEF 与 URDF FK 最大允许位置误差（毫米）
    flat_reach_tol_deg: float = 10.0,  # 平伸姿态相对单位阵 I_3 的最大允许偏差（度）
    max_sync_skew_sec: float = 0.005,  # EEF 与关节消息允许的最大源时间戳偏差（秒，默认 5 ms）
) -> dict[str, Any]:  # 返回包含总状态、同步状态与左右臂详细误差的报告字典
    """检查手腕 FK、模型夹爪轴与平伸条件（``PASS`` 仅表示数值条件满足，实物轴向须独立核验）。"""
    if not isinstance(eef_payload, dict):  # 校验 EEF 顶层载荷为 JSON 对象
        raise ValueError(f"Expected JSON object for EEF payload, got {type(eef_payload).__name__}.")  # 非字典立即报错
    if (joints_payload is not None) and (urdf_path is None):  # 传入关节状态做 FK 时必须同时提供 URDF 路径
        raise ValueError("urdf_path must be provided when joints_payload is supplied for FK verification.")  # 防止无模型跳过 FK
    for tol in (fk_rot_tol_deg, fk_pos_tol_mm, flat_reach_tol_deg, max_sync_skew_sec):  # 逐项校验容差门限
        if not math.isfinite(tol) or tol < 0:  # 容差必须为有限非负数
            raise ValueError("Tolerances must be finite and non-negative.")  # 拒绝 NaN/Inf/负阈值
    # 同时提供 URDF 与关节载荷时加载运动学模型
    kin = load_urdf_kinematics(urdf_path) if (urdf_path is not None and joints_payload is not None) else None
    # 运动学模型就绪时解析整机关节角（度）
    q_deg = parse_autolife_joints_status(joints_payload) if (kin is not None and joints_payload is not None) else None
    geom = verify_autolife_urdf_orientation(urdf_path)["arms"] if kin is not None else {}  # 预计算双指几何参考旋转矩阵
    skew = autolife_sync_skew_sec(eef_payload, joints_payload) if joints_payload is not None else None  # 计算消息源时间差（秒）
    # 根据源时间差判定同步门禁状态：缺时间→UNVERIFIED，超限→FAIL，其余→PASS
    sync_status = "UNVERIFIED" if skew is None else ("PASS" if skew <= max_sync_skew_sec else "FAIL")

    arms_out: dict[str, Any] = {}  # 保存左右臂 EEF 数值检验结果
    for side in ("left", "right"):  # 依次核验左、右末端位姿
        key = f"{side}_eef_pose"  # 构造 JSON 字段名
        side_data = eef_payload.get(key)  # 获取单臂末端位姿字典
        if not isinstance(side_data, dict):  # 缺少字段或非对象时报错
            raise ValueError(f"Missing or malformed {key!r} in EEF payload.")  # 拒绝残缺消息
        raw_pos = side_data.get("position")  # 读取位置数组 [x, y, z]（米）
        raw_rot = side_data.get("rotation")  # 读取旋转四元数 [qx, qy, qz, qw]
        pos = as_finite_vec(raw_pos, 3, f"{key}.position")
        raw_quat = as_finite_vec(raw_rot, 4, f"{key}.rotation")
        R_br = quat_xyzw_to_rotmat(raw_quat)
        R_be = R_br @ validate_rotation_matrix(R_AUTOLIFE_FROM_CANONICAL)  # 右乘 Rx(+90°) 得到 R_{base <- E*}
        flat_err_deg = geodesic_angle_deg_unchecked(R_be, np.eye(3))  # 计算规范系相对单位阵 I_3 的平伸误差（度）
        flat_ok = flat_err_deg <= flat_reach_tol_deg  # 判断是否满足平伸姿态容差
        entry: dict[str, Any] = {  # 初始化单臂核验报告条目
            "position_m": pos.tolist(),  # 记录末端位置（米）
            "quat_xyzw": [float(v) for v in raw_rot],  # 记录原始单位四元数 [qx, qy, qz, qw]
            "R_base_robot": R_br.tolist(),  # 记录基座到腕部系旋转矩阵
            "R_base_canonical": R_be.tolist(),  # 记录基座到规范系 E* 旋转矩阵
            "canonical_rpy_deg": [round(v, 3) for v in rotmat_to_rpy_deg(R_be)],  # 记录规范系 RPY 欧拉角（度）
            "flat_reach_vs_I_deg": round(flat_err_deg, 4),  # 记录平伸角度误差（度，保留 4 位小数）
            "flat_reach_ok": flat_ok,  # 平伸判定布尔标记
            "flat_reach_status": "FLAT_POSE" if flat_ok else "NON_FLAT_POSE",  # 平伸判定可读状态标签
            "fk_status": "UNVERIFIED",  # 默认 FK 状态为未核验（无关节载荷时维持）
            "geometry_status": "UNVERIFIED",  # 默认几何轴状态为未核验
        }  # 结束基础条目构造
        if kin is not None and q_deg is not None:  # 具备 URDF 模型与关节状态时执行 FK 及几何轴比对
            wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"  # 目标腕部参考连杆名
            T_fk = kin.fk(wrist_link, q_deg, base_link="Link_Zero_Point")  # 计算当前关节角下的正运动学变换
            fk_rot_err = geodesic_angle_deg_unchecked(R_br, T_fk[:3, :3])  # EEF 报告姿态与 URDF FK 姿态的测地误差（度）
            fk_pos_err_mm = float(np.linalg.norm(pos - T_fk[:3, 3]) * 1000.0)  # EEF 位置与 FK 位置的欧氏误差（毫米）
            entry["urdf_fk_rot_err_deg"] = fk_rot_err  # 写入 FK 旋转误差（度）
            entry["urdf_fk_pos_err_mm"] = fk_pos_err_mm  # 写入 FK 位置误差（毫米）
            entry["urdf_fk_rot_ok"] = fk_rot_err <= fk_rot_tol_deg  # FK 旋转误差门禁判定
            entry["urdf_fk_pos_ok"] = fk_pos_err_mm <= fk_pos_tol_mm  # FK 位置误差门禁判定
            # 旋转与位置均达标方记为 FK PASS
            entry["fk_status"] = "PASS" if entry["urdf_fk_rot_ok"] and entry["urdf_fk_pos_ok"] else "FAIL"
            R_geom = np.asarray(geom[side]["R_wrist_from_finger_geometry"])  # 读取双指 STL 几何推导的腕部旋转矩阵
            geom_err = geodesic_angle_deg(R_be, R_br @ R_geom)  # 比较规范系姿态与几何推导姿态的测地误差（度）
            entry["geometry_err_deg"] = geom_err  # 写入几何轴一致性误差（度）
            entry["geometry_status"] = "PASS" if geom_err <= fk_rot_tol_deg else "FAIL"  # 几何轴门禁判定
        arms_out[side] = entry  # 写入当前臂 EEF 校验结果

    if kin is None:  # 未提供 FK 对比条件时仅能给出朝向换算结果
        overall_status = "ORIENTATION_ONLY_UNVERIFIED_VS_FK"  # 标记未执行 FK 交叉核验
    elif sync_status == "FAIL" or any(  # 任一时间同步失败或任一臂 FK/几何校验失败则判总 FAIL
        a["fk_status"] == "FAIL" or a["geometry_status"] == "FAIL" for a in arms_out.values()  # 遍历双臂门禁状态
    ):  # 结束总 FAIL 条件
        overall_status = "FAIL"  # 置总体状态为 FAIL
    elif sync_status != "PASS":  # 同步时间戳缺失时处于挂起待补采状态
        overall_status = "PENDING_TIMESTAMPS"  # 标记缺少源采样时间戳
    elif not all(a["flat_reach_ok"] for a in arms_out.values()):  # 若双臂未同时处于平伸参考位姿
        overall_status = "PENDING_FLAT_POSE"  # 标记等待平伸姿态样本
    else:  # 同步、FK、几何与平伸四重门禁全部满足
        overall_status = "PASS"  # 仅表示数值平伸条件通过

    return {  # 组装完整 EEF 数值验收报告
        "overall_status": overall_status,  # 综合门禁结论
        "status_scope": "NUMERICAL_FLAT_POSE_CHECK",  # 限定结论仅针对数值平伸核验
        "physical_axes_status": "UNVERIFIED",  # 显式提醒实物物理轴向仍须独立核验
        "sync_status": sync_status,  # 源时间戳同步状态
        "source_skew_ms": None if skew is None else skew * 1000,  # 源时间差换算为毫秒（无时间则为 None）
        "max_sync_skew_ms": max_sync_skew_sec * 1000,  # 同步容差上限（毫秒）
        "fk_rot_tol_deg": fk_rot_tol_deg,  # 旋转容差（度）
        "fk_pos_tol_mm": fk_pos_tol_mm,  # 位置容差（毫米）
        "flat_reach_tol_deg": flat_reach_tol_deg,  # 平伸偏差容差（度）
        "arms": arms_out,  # 左右臂逐项验收明细
    }  # 结束返回报告字典


__all__ = [  # 显式声明模块公开及重导出的符号列表
    "AUTOLIFE_JOINT_GROUPS",  # AutoLife 关节组字段到 URDF 关节名映射表
    "ArmSide",  # 左右臂标识类型别名
    "R_AUTOLIFE_FROM_CANONICAL",  # AutoLife 腕部系到规范系旋转常量
    "R_PIKA_FROM_CANONICAL",  # Pika 壳体系到规范系旋转常量
    "THREE_LOCATOR_BAKED_RPY_DEG",  # 三定位器预烘焙欧拉角常量（度）
    "THREE_LOCATOR_BAKED_TRANS_M",  # 三定位器预烘焙平移常量（米）
    "UrdfJointSpec",  # URDF 关节规格类型
    "UrdfKinematics",  # URDF 运动学求解器类
    "_rotmat_to_rotvec",  # Stage 2 兼容旋转矩阵转旋转向量函数
    "apply_canonical_delta_rotation",  # 规范系增量旋转函数
    "autolife_rot_to_canonical",  # AutoLife 旋转转规范系函数
    "autolife_sync_skew_sec",  # EEF 与关节消息源时间差计算函数
    "axis_angle_to_rotmat",  # 轴角转旋转矩阵函数
    "canonical_rot_to_autolife",  # 规范系转 AutoLife 旋转函数
    "canonical_rot_to_pika",  # 规范系转 Pika 旋转函数
    "compute_urdf_fk",  # URDF 正运动学计算函数
    "geodesic_angle_deg",  # SO(3) 测地角（度）计算函数
    "get_autolife_canonical_rotation",  # 查询 AutoLife 规范系旋转常量函数
    "get_pika_canonical_rotation",  # 查询 Pika 规范系旋转常量函数
    "load_urdf_kinematics",  # 加载 URDF 运动学模型函数
    "parse_autolife_joints_status",  # 解析 AutoLife 关节状态 JSON 函数
    "pika_rot_to_canonical",  # Pika 旋转转规范系函数
    "quat_xyzw_to_rotmat",  # 严格欧氏范数四元数转旋转矩阵函数
    "read_binary_stl_vertices",  # 读取二进制 STL 顶点函数
    "rotmat_to_quat_xyzw",  # 严格 SO(3) 旋转矩阵转四元数函数
    "rotmat_to_rotvec",  # 旋转矩阵转旋转向量函数
    "rotmat_to_rpy_deg",  # 旋转矩阵转欧拉角（度）函数
    "rpy_to_rotmat",  # 欧拉角转旋转矩阵函数
    "validate_rotation_matrix",  # SO(3) 旋转矩阵校验函数
    "validate_side",  # 左右臂参数校验函数
    "verify_autolife_eef_feedback",  # AutoLife EEF 反馈数值验收函数
    "verify_autolife_urdf_orientation",  # AutoLife URDF 与 STL 朝向核验函数
]  # 结束公开符号列表
