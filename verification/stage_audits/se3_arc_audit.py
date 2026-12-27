"""Stage 2.3 指尖原地圆弧 ``SE(3)`` 闭环验收、群同态律与跨本体轨迹等价性核验。

底层 ``SE(3)`` 原语、规范指尖系外参与相似变换全部复用 ``se3_math``、``rigid_body``、
``embodiment_specs``、``spatial_calibration`` 与 ``robot_kinematics``。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from embodiment_specs import (
    AUTOLIFE_CANONICAL_TRANSLATION_M,
    ArmSide,
    GripperRef,
    VALID_GRIPPER_REFS,
    apply_canonical_delta_to_autolife_wrist,
    autolife_wrist_to_canonical,
    canonical_pose_to_pika,
    canonical_to_autolife_wrist,
    get_autolife_T_robot_from_e_star as get_autolife_canonical_transform,
    get_nominal_pika_canonical_transform,
    get_pika_canonical_rotation,
    pika_pose_to_canonical,
    validate_gripper_ref,
    validate_side,
)
from rigid_body import conjugate_rigid_delta_se3 as apply_canonical_delta_se3
from robot_kinematics import load_urdf_kinematics
from se3_math import (
    as_finite_float,
    as_finite_vec,
    as_positive_int,
    delta_se3_from_axis_angle,
    invert_se3,
    make_validated_se3 as make_se3,
    reject_booleans,
    rpy_to_rotmat,
    se3_error,
    validate_se3,
)
from spatial_calibration import load_calibrated_pivot_translation, load_pose_json_se3
from verification.paths import DEFAULT_RAW_EPISODE, URDF_PATH
from verification.stage_audits.translation_audit import compute_autolife_translation_offsets

DEFAULT_URDF = URDF_PATH
DEFAULT_SAMPLE_EPISODE = DEFAULT_RAW_EPISODE


def get_pika_canonical_transform(
    side: str = "left",
    *,
    reference: str = "pad_bbox_center",
    pivot_calibration_json: Path | str | None = None,
    t_override_m: Any | None = None,
    allow_warn: bool = False,
) -> np.ndarray:
    """组装 Pika 规范指尖系 4×4 外参 ``T_{pika <- E*}``（委托 ``spatial_calibration`` 与 ``embodiment_specs``）。"""
    valid_side = validate_side(side)
    valid_ref = validate_gripper_ref(reference)
    if pivot_calibration_json is not None and t_override_m is not None:
        raise ValueError("Specify either pivot_calibration_json or t_override_m, not both.")
    if pivot_calibration_json is not None:
        t_cal = load_calibrated_pivot_translation(
            pivot_calibration_json,
            valid_side,
            expected_reference=valid_ref,
            allow_warn=allow_warn,
        )
        return get_nominal_pika_canonical_transform(valid_side, t_override_m=t_cal)
    return get_nominal_pika_canonical_transform(valid_side, t_override_m=t_override_m)


# 逐度验证指尖原地旋转轨迹精度、腕部圆弧几何特征及三组消融误差
def verify_in_place_fingertip_rotation(
    T_B_robot_init: Any,  # 基座系到机器人腕部初始位姿 T_{B <- r}(0)
    side: str,  # 手臂侧标识（"left" 或 "right"）
    *,
    axis_E: tuple[float, float, float] = (0.0, 0.0, 1.0),  # 规范系 E* 下的旋转轴（默认 +Z 偏航）
    angle_deg: float = 90.0,  # 目标总旋转角（默认 90°）
    n_steps: int = 90,  # 轨迹离散步数（默认每 1° 采样一点）
    reference: str = "pad_bbox_center",  # 夹爪规范参考点名称
    T_robot_E: Any | None = None,  # 可选外部覆盖的腕部到规范系变换 T_{r <- E}
    pos_tol_m: float = 1e-6,  # 指尖最大位置漂移容差（默认 1 μm）
    rot_tol_deg: float = 1e-6,  # 指尖最大旋转误差容差（默认 1e-6 deg）
) -> dict[str, Any]:
    """对「指尖原地绕 ``axis_E`` 旋转 ``angle_deg``」做逐度圆弧轨迹与三组消融定量验证。"""
    valid_side = validate_side(side)
    n_steps = as_positive_int(n_steps, "n_steps")
    T_br0 = validate_se3(T_B_robot_init)
    T_re_true = (  # 确定真值腕部到规范系固定外参 T_{r <- E}
        get_autolife_canonical_transform(valid_side, reference=reference)  # 未显式传入时读取标定/URDF 常量外参
        if T_robot_E is None  # 判断是否使用默认外参
        else validate_se3(T_robot_E)  # 显式传入时同样执行 SE(3) 严格校验
    )
    ax = as_finite_vec(axis_E, 3, "axis_E")  # 将旋转轴转为有限 3 维向量
    ax_norm = float(np.linalg.norm(ax))  # 计算旋转轴欧氏范数
    if ax_norm < 1e-12:  # 拒绝零向量或数值退化轴
        raise ValueError("axis_E must be non-zero.")  # 抛出零轴错误
    ax_unit = ax / ax_norm  # 归一化为单位旋转轴
    total_deg = as_finite_float(angle_deg, "angle_deg")  # 校验总旋转角度为有限标量

    T_be0 = autolife_wrist_to_canonical(T_br0, valid_side, T_robot_E=T_re_true)  # 计算初始规范指尖位姿 T_{B <- E}(0)
    p_e0 = T_be0[:3, 3]  # 记录初始指尖原点位置（基座系，m）
    p_w0 = T_br0[:3, 3]  # 记录初始腕部原点位置（基座系，m）
    u_B = T_be0[:3, :3] @ ax_unit  # 将旋转轴从规范系 E* 变换至基座系 B

    t_in_E = T_re_true[:3, :3].T @ T_re_true[:3, 3]  # 将腕部到规范系平移表达在规范系 E* 下
    r_expected_m = float(np.linalg.norm(t_in_E - float(np.dot(t_in_E, ax_unit)) * ax_unit))  # 求垂直于旋转轴的理论腕部圆弧半径（m）
    axial_0 = float(np.dot(p_w0 - p_e0, u_B))  # 计算初始腕部相对指尖沿旋转轴的轴向分量（m）

    T_re_naive = np.eye(4, dtype=np.float64)  # 消融 1：单位阵假设（忽略旋转与平移对齐）
    T_re_rot_only = make_se3(T_re_true[:3, :3], np.zeros(3, dtype=np.float64))  # 消融 2：仅对齐朝向，平移置零
    # 消融 3：仅保留前向 X 偏置，将横向 Y/Z 偏心置零
    T_re_no_ecc = make_se3(T_re_true[:3, :3], np.array([T_re_true[0, 3], 0.0, 0.0], dtype=np.float64))

    max_tip_pos_err_m = 0.0  # 初始化全程最大指尖位置漂移（m）
    max_tip_rot_err_deg = 0.0  # 初始化全程最大指尖朝向误差（deg）
    max_radius_err_m = 0.0  # 初始化腕部圆弧半径最大偏差（m）
    max_axial_drift_m = 0.0  # 初始化腕部轴向漂移最大值（m）
    max_chord_err_m = 0.0  # 初始化腕部弦长与理论值最大偏差（m）

    angles = np.linspace(0.0, total_deg, n_steps + 1)  # 生成包含 0° 与终点的均匀角度采样序列
    for theta in angles:  # 逐角度校验圆弧运动学与指尖不动性
        dT = delta_se3_from_axis_angle(ax_unit, float(theta))  # 构造绕规范轴旋转 theta 度的纯旋转 SE(3) 增量
        T_br_cmd = apply_canonical_delta_se3(T_br0, dT, T_re_true)  # 通过相似变换算出对应的腕部指令位姿
        T_be_actual = validate_se3(T_br_cmd @ T_re_true)  # 前向合成执行该指令后的实际指尖位姿
        T_be_expected = validate_se3(T_be0 @ dT)  # 理论期望指尖位姿（原点不动、原地右乘旋转）

        err = se3_error(T_be_actual, T_be_expected)  # 计算实际与期望指尖位姿误差
        max_tip_pos_err_m = max(max_tip_pos_err_m, err["pos_err_m"])  # 更新最大指尖位置误差
        max_tip_rot_err_deg = max(max_tip_rot_err_deg, err["rot_err_deg"])  # 更新最大指尖旋转误差

        rel_w = T_br_cmd[:3, 3] - p_e0  # 腕部相对于固定指尖原点的位置矢量
        axial = float(np.dot(rel_w, u_B))  # 腕部相对矢量在旋转轴上的投影长度
        radial = float(np.linalg.norm(rel_w - axial * u_B))  # 腕部到旋转轴的实际垂直半径（m）
        chord = float(np.linalg.norm(T_br_cmd[:3, 3] - p_w0))  # 腕部相对起点的实际弦长位移（m）
        chord_expected = 2.0 * r_expected_m * abs(math.sin(math.radians(float(theta)) / 2.0))  # 理论圆弧弦长 2R|sin(θ/2)|

        max_radius_err_m = max(max_radius_err_m, abs(radial - r_expected_m))  # 更新半径恒定性最大误差
        max_axial_drift_m = max(max_axial_drift_m, abs(axial - axial_0))  # 更新轴向平面漂移最大误差
        max_chord_err_m = max(max_chord_err_m, abs(chord - chord_expected))  # 更新弦长几何最大误差

    dT_end = delta_se3_from_axis_angle(ax_unit, total_deg)  # 构造终点角度的纯旋转 SE(3) 增量
    T_be_target = validate_se3(T_be0 @ dT_end)  # 计算终点理论目标指尖位姿
    T_br_aligned = apply_canonical_delta_se3(T_br0, dT_end, T_re_true)  # 用完整真值外参计算终点腕部指令
    wrist_disp_m = float(np.linalg.norm(T_br_aligned[:3, 3] - p_w0))  # 测量对齐方案在终点产生的腕部弦长位移（m）
    wrist_disp_expected_m = 2.0 * r_expected_m * abs(math.sin(math.radians(total_deg) / 2.0))  # 终点理论弦长位移（m）

    def _eval_ablation(T_re_assumed: np.ndarray) -> dict[str, float]:  # 评估给定错误/完整外参假设在终点的实际指尖偏差
        T_br_bad = apply_canonical_delta_se3(T_br0, dT_end, T_re_assumed)  # 按假设外参下发腕部目标位姿
        T_be_phys = validate_se3(T_br_bad @ T_re_true)  # 乘以真实物理外参还原实际指尖位姿
        e = se3_error(T_be_phys, T_be_target)  # 对比实际指尖位姿与目标位姿误差
        return {  # 返回便于报告展示与断言的消融误差指标
            "fingertip_pos_err_mm": round(e["pos_err_mm"], 3),  # 指尖位置误差（mm，保留 3 位小数）
            "fingertip_pos_err_m": e["pos_err_m"],  # 指尖位置误差原始值（m）
            "fingertip_rot_err_deg": round(e["rot_err_deg"], 4),  # 指尖旋转误差（deg，保留 4 位小数）
            "wrist_disp_mm": round(float(np.linalg.norm(T_br_bad[:3, 3] - p_w0)) * 1000.0, 3),  # 腕部实际移动弦长（mm）
        }

    passed = (  # 汇总五项数值与几何精度判定阈值
        max_tip_pos_err_m < pos_tol_m  # 全程指尖位置漂移低于容差
        and max_tip_rot_err_deg < rot_tol_deg  # 全程指尖旋转误差低于容差
        and max_radius_err_m < 1e-10  # 腕部圆弧半径误差低于 0.1 nm
        and max_axial_drift_m < 1e-10  # 腕部轴向漂移低于 0.1 nm
        and max_chord_err_m < 1e-10  # 腕部弦长误差低于 0.1 nm
    )

    return {  # 返回单次原地旋转实验完整指标与消融对照表
        "side": valid_side,  # 手臂侧标识
        "axis_E": ax_unit.tolist(),  # 归一化后的规范系旋转轴
        "angle_deg": total_deg,  # 目标旋转总角度（deg）
        "n_steps": n_steps,  # 采样步数
        "status": "PASS" if passed else "FAIL",  # 单项通过状态
        "max_fingertip_pos_err_m": max_tip_pos_err_m,  # 最大指尖位置漂移（m）
        "max_fingertip_pos_err_mm": max_tip_pos_err_m * 1000.0,  # 最大指尖位置漂移（mm）
        "max_fingertip_rot_err_deg": max_tip_rot_err_deg,  # 最大指尖旋转误差（deg）
        "wrist_arc_radius_mm": round(r_expected_m * 1000.0, 4),  # 理论腕部圆弧半径（mm）
        "max_wrist_arc_radius_err_m": max_radius_err_m,  # 最大半径误差（m）
        "max_wrist_axial_drift_m": max_axial_drift_m,  # 最大轴向漂移（m）
        "wrist_end_chord_mm": round(wrist_disp_m * 1000.0, 4),  # 实测终点腕部弦长（mm）
        "wrist_end_chord_expected_mm": round(wrist_disp_expected_m * 1000.0, 4),  # 理论终点腕部弦长（mm）
        "max_wrist_chord_err_m": max_chord_err_m,  # 全程最大弦长误差（m）
        "ablations_at_end_angle": {  # 终点角度下四组外参假设对照结果
            "full_stage_2_3_aligned": _eval_ablation(T_re_true),  # 完整 SE(3) 对齐方案（误差应趋近零）
            "naive_unaligned_I4": _eval_ablation(T_re_naive),  # 单位阵未对齐消融
            "rotation_only_no_translation": _eval_ablation(T_re_rot_only),  # 仅旋转对齐消融
            "forward_x_only_no_lateral_eccentricity": _eval_ablation(T_re_no_ecc),  # 忽略横向偏心消融
        },
    }


# 执行 Stage 2.3 全套闭环验收（常量一致性、原地圆弧、群同态律、跨本体轨迹）
def verify_stage_2_3_alignment(
    *,  # 强制后续配置参数使用关键字传入，避免位置参数错配
    urdf_path: Path = DEFAULT_URDF,  # 待核验的 AutoLife URDF 模型路径
    reference: str = "pad_bbox_center",  # 待核验的夹爪规范参考点名称
    pika_pivot_left_json: Path | None = None,  # 可选左手 Pika Pivot 标定 JSON
    pika_pivot_right_json: Path | None = None,  # 可选右手 Pika Pivot 标定 JSON
    sample_episode_dir: Path | None = DEFAULT_SAMPLE_EPISODE,  # 可选跨本体真实轨迹 episode 目录
) -> dict[str, Any]:
    """执行 Stage 2.3 全套数值与运动学闭环验收，生成可审计报告。"""
    urdf_path = Path(urdf_path).resolve()  # 规范化 URDF 为绝对路径
    valid_ref = validate_gripper_ref(reference)  # 校验夹爪参考点名称合法性

    s22_auto = compute_autolife_translation_offsets(urdf_path)
    const_max_diff_m = 0.0
    for side in ("left", "right"):
        for ref_name in VALID_GRIPPER_REFS:
            t_live = np.asarray(
                s22_auto["arms"][side]["references"][ref_name]["t_wrist_from_tool_m"],
                dtype=np.float64,
            )
            t_const = np.asarray(AUTOLIFE_CANONICAL_TRANSLATION_M[side][ref_name], dtype=np.float64)
            const_max_diff_m = max(const_max_diff_m, float(np.linalg.norm(t_live - t_const)))

    kin = load_urdf_kinematics(urdf_path)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    R_rand = rpy_to_rotmat(0.41, -0.63, 1.27)
    T_general = make_se3(R_rand, [0.55, -0.22, 1.08])

    arm_reports: dict[str, Any] = {}
    all_checks_ok = bool(s22_auto["sha256_all_matched"]) and (const_max_diff_m < 1e-9)

    for side in ("left", "right"):  # 逐臂执行原地圆弧、群律检查与 Pika 外参加载
        cap = side.capitalize()  # 首字母大写以匹配 URDF 命名
        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"  # 目标腕部连杆名
        T_re = get_autolife_canonical_transform(side, reference=valid_ref)  # 获取腕部到规范系 4×4 固定外参
        T_B_w_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")  # 计算伸展姿态下的基座到腕部位姿
        T_B_w_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")  # 计算零位关节角下的基座到腕部位姿

        # 伸展态绕规范 +Z 轴原地旋转 90°（每 1° 采样）
        yaw_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=90, reference=valid_ref  # 90 步逐度校验偏航圆弧
        )
        # 伸展态绕规范 +Y 轴俯仰旋转 90°（每 3° 采样）
        pitch_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(0.0, 1.0, 0.0), angle_deg=90.0, n_steps=30, reference=valid_ref  # 30 步校验俯仰圆弧
        )
        # 伸展态绕规范 +X 轴滚转旋转 90°（每 3° 采样）
        roll_reach = verify_in_place_fingertip_rotation(
            T_B_w_reach, side, axis_E=(1.0, 0.0, 0.0), angle_deg=90.0, n_steps=30, reference=valid_ref  # 30 步校验滚转圆弧
        )
        # 零位姿态下绕规范 +Z 轴原地旋转 90°
        yaw_zero = verify_in_place_fingertip_rotation(
            T_B_w_zero, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=30, reference=valid_ref  # 校验零位构型下的偏航圆弧
        )
        # 任意一般 3D 位姿下绕规范 +Z 轴原地旋转 90°
        yaw_general = verify_in_place_fingertip_rotation(
            T_general, side, axis_E=(0.0, 0.0, 1.0), angle_deg=90.0, n_steps=30, reference=valid_ref  # 校验一般 SE(3) 基座下的偏航圆弧
        )

        dT_1 = delta_se3_from_axis_angle((0.3, -0.5, 0.8), 37.5, (0.045, -0.028, 0.019))  # 通用 6-DoF 测试增量 1（37.5° + 平移）
        dT_2 = delta_se3_from_axis_angle((-0.7, 0.2, 0.6), -52.0, (-0.015, 0.032, -0.024))  # 通用 6-DoF 测试增量 2（-52° + 平移）
        T_step1 = apply_canonical_delta_to_autolife_wrist(T_B_w_reach, dT_1, side, reference=valid_ref)  # 先施加增量 dT_1
        T_step12 = apply_canonical_delta_to_autolife_wrist(T_step1, dT_2, side, reference=valid_ref)  # 在 step1 基础上再施加 dT_2
        T_direct = apply_canonical_delta_to_autolife_wrist(  # 一次性施加复合增量 dT_1 @ dT_2 用于验证群同态律
            T_B_w_reach, validate_se3(dT_1 @ dT_2), side, reference=valid_ref  # 先校验复合增量矩阵合法性
        )
        comp_err = se3_error(T_step12, T_direct)  # 计算分步施加与直接复合的误差

        # 施加 dT_1^{-1} 验证群逆元往返一致性
        T_roundtrip = apply_canonical_delta_to_autolife_wrist(T_step1, invert_se3(dT_1), side, reference=valid_ref)
        inv_err = se3_error(T_roundtrip, T_B_w_reach)  # 计算往返后相对初始腕部位姿的误差

        T_be_cmd = autolife_wrist_to_canonical(T_step1, side, reference=valid_ref)  # 将 step1 腕部位姿投影回规范 TCP 系
        # 计算理论期望 TCP 位姿 T_{B <- E}(0) @ dT_1
        T_be_exp = validate_se3(autolife_wrist_to_canonical(T_B_w_reach, side, reference=valid_ref) @ dT_1)
        gen_6dof_err = se3_error(T_be_cmd, T_be_exp)  # 评估通用 6-DoF 增量的 TCP 等价误差

        pika_json = pika_pivot_left_json if side == "left" else pika_pivot_right_json
        if pika_json is not None:
            t_pika = load_calibrated_pivot_translation(
                pika_json, side, expected_reference=valid_ref
            )
            T_pe = make_se3(get_pika_canonical_rotation(side), t_pika)
            pika_meta = {
                "source": "pivot_calibration_json",
                "calibration_json": str(Path(pika_json).resolve()),
                "reference": valid_ref,
                "t_pika_from_canonical_m": t_pika.tolist(),
            }
        else:
            T_pe = get_pika_canonical_transform(side, reference=valid_ref)
            pika_meta = {
                "source": "nominal_zero_pending_pivot",
                "status": "PENDING_PIVOT_CAPTURE",
                "reference": valid_ref,
                "note": "驱动已内置 (+172, 0, -76) mm；实机 Pivot 采集完成后传入 --pika-pivot-{left,right} 无缝热替换。",
            }

        sub_ok = (  # 判定当前手臂的全部 5 组原地旋转及 3 项群同态律是否通过
            all(c["status"] == "PASS" for c in (yaw_reach, pitch_reach, roll_reach, yaw_zero, yaw_general))  # 五组圆弧实验全 PASS
            and comp_err["pos_err_m"] < 1e-12  # 复合律位置误差 < 1e-12 m
            and comp_err["rot_err_deg"] < 1e-10  # 复合律旋转误差 < 1e-10 deg
            and inv_err["pos_err_m"] < 1e-12  # 逆元往返位置误差 < 1e-12 m
            and inv_err["rot_err_deg"] < 1e-10  # 逆元往返旋转误差 < 1e-10 deg
            and gen_6dof_err["pos_err_m"] < 1e-12  # 6-DoF TCP 位置误差 < 1e-12 m
            and gen_6dof_err["rot_err_deg"] < 1e-10  # 6-DoF TCP 旋转误差 < 1e-10 deg
        )
        all_checks_ok = all_checks_ok and sub_ok  # 将当前手臂结果合入全局通过标志

        arm_reports[side] = {  # 组装单臂完整审计报告
            "status": "PASS" if sub_ok else "FAIL",  # 单臂验收状态
            "wrist_link": wrist_link,  # URDF 腕部连杆名
            "T_robot_from_canonical": T_re.tolist(),  # AutoLife 腕部到规范系 4×4 变换矩阵
            "T_pika_from_canonical": T_pe.tolist(),  # Pika 追踪器到规范系 4×4 变换矩阵
            "pika_translation_meta": pika_meta,  # Pika 平移来源与状态元数据
            "in_place_90deg_yaw_reach": yaw_reach,  # 伸展态偏航 90° 验证结果
            "in_place_90deg_pitch_reach": pitch_reach,  # 伸展态俯仰 90° 验证结果
            "in_place_90deg_roll_reach": roll_reach,  # 伸展态滚转 90° 验证结果
            "in_place_90deg_yaw_q_zero": yaw_zero,  # 零位态偏航 90° 验证结果
            "in_place_90deg_yaw_arbitrary_3d_base": yaw_general,  # 一般 3D 基座偏航 90° 验证结果
            "group_laws": {  # SE(3) 群同态律与 6-DoF TCP 等价误差记录
                "general_6dof_tcp_pos_err_m": gen_6dof_err["pos_err_m"],  # 6-DoF 位置误差（m）
                "general_6dof_tcp_rot_err_deg": gen_6dof_err["rot_err_deg"],  # 6-DoF 旋转误差（deg）
                "composition_pos_err_m": comp_err["pos_err_m"],  # 群复合位置误差（m）
                "composition_rot_err_deg": comp_err["rot_err_deg"],  # 群复合旋转误差（deg）
                "inverse_roundtrip_pos_err_m": inv_err["pos_err_m"],  # 逆元往返位置误差（m）
                "inverse_roundtrip_rot_err_deg": inv_err["rot_err_deg"],  # 逆元往返旋转误差（deg）
            },
        }

    cross_embodiment: dict[str, Any] = {"status": "SKIPPED"}  # 默认在缺少真实 episode 时标记跨本体核验跳过
    if sample_episode_dir is not None and Path(sample_episode_dir).is_dir():  # 若采样目录存在则执行真实轨迹转移校验
        ep_dir = Path(sample_episode_dir).resolve()  # 规范化 episode 根目录绝对路径
        side_results: dict[str, Any] = {}  # 保存左右臂跨本体等价误差
        cross_ok = True  # 初始化跨本体核验总体标志
        for side, pkey in (("left", "pika_l"), ("right", "pika_r")):  # 遍历左右手对应的松灵位姿目录名
            pose_files = sorted((ep_dir / "localization" / "pose" / pkey).glob("*.json"))  # 按文件名排序收集位姿 JSON
            if len(pose_files) < 20:  # 帧数不足 20 时视为样本不足并判失败
                cross_ok = False  # 置跨本体校验失败
                side_results[side] = {"status": "FAIL", "reason": "insufficient_pose_files"}  # 记录失败原因
                continue  # 跳过当前侧轨迹比对
            sample_indices = np.linspace(0, len(pose_files) - 1, 11, dtype=int)  # 均匀抽取 11 帧构成 10 段帧间转移
            max_pos_active = 0.0  # 激活 Pika 外参下的最大位置误差（m）
            max_rot_active = 0.0  # 激活 Pika 外参下的最大旋转误差（deg）
            max_pos_syn = 0.0  # 合成非零平移外参下的最大位置误差（m）
            max_rot_syn = 0.0  # 合成非零平移外参下的最大旋转误差（deg）
            T_pe_active = np.asarray(arm_reports[side]["T_pika_from_canonical"], dtype=np.float64)  # 取出当前生效的 T_{pika <- E}
            T_pe_syn = get_pika_canonical_transform(  # 构造非零合成平移 (+20, -15, +10) mm 验证通用性
                side, reference=valid_ref, t_override_m=[0.020, -0.015, 0.010]  # 覆盖平移外参为非零测试向量
            )
            wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"  # 目标腕部连杆名
            T_br_start = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")  # 以伸展位姿作为 AutoLife 迁移起点

            for idx_a, idx_b in zip(sample_indices[:-1], sample_indices[1:]):
                T_wp_a = load_pose_json_se3(pose_files[int(idx_a)])
                T_wp_b = load_pose_json_se3(pose_files[int(idx_b)])
                for T_pe_use, is_syn in ((T_pe_active, False), (T_pe_syn, True)):  # 同时校验激活外参与合成非零外参
                    T_we_a = pika_pose_to_canonical(T_wp_a, side, T_pika_E=T_pe_use)  # 将 Pika 起点映射到规范 TCP 系
                    T_we_b = pika_pose_to_canonical(T_wp_b, side, T_pika_E=T_pe_use)  # 将 Pika 终点映射到规范 TCP 系
                    dT_E = validate_se3(invert_se3(T_we_a) @ T_we_b)  # 计算规范系右乘相对位姿增量 dT_E
                    # 将同一 dT_E 施加到 AutoLife 伸展腕部
                    T_br_cmd = apply_canonical_delta_to_autolife_wrist(T_br_start, dT_E, side, reference=valid_ref)
                    T_be_0 = autolife_wrist_to_canonical(T_br_start, side, reference=valid_ref)  # 计算 AutoLife 初始规范 TCP
                    T_be_1 = autolife_wrist_to_canonical(T_br_cmd, side, reference=valid_ref)  # 计算 AutoLife 执行后规范 TCP
                    dT_auto_actual = validate_se3(invert_se3(T_be_0) @ T_be_1)  # 反解 AutoLife 实际产生的规范系增量
                    err = se3_error(dT_auto_actual, dT_E)  # 比对跨本体相对增量是否严格一致
                    if is_syn:  # 按当前外参类型累加最大误差
                        max_pos_syn = max(max_pos_syn, err["pos_err_m"])  # 更新合成外参位置误差上界
                        max_rot_syn = max(max_rot_syn, err["rot_err_deg"])  # 更新合成外参旋转误差上界
                    else:  # 否则归入激活外参误差统计
                        max_pos_active = max(max_pos_active, err["pos_err_m"])  # 更新激活外参位置误差上界
                        max_rot_active = max(max_rot_active, err["rot_err_deg"])  # 更新激活外参旋转误差上界

            s_ok = max(max_pos_active, max_pos_syn) < 1e-12 and max(max_rot_active, max_rot_syn) < 1e-10  # 校验误差达机器精度
            cross_ok = cross_ok and s_ok  # 更新跨本体总标志
            side_results[side] = {  # 写入单侧跨本体轨迹验收统计
                "status": "PASS" if s_ok else "FAIL",  # 单侧通过状态
                "n_transitions": len(sample_indices) - 1,  # 检验的帧间转移段数（10）
                "active_pika_source": arm_reports[side]["pika_translation_meta"]["source"],  # 激活 Pika 外参来源标识
                "active_t_pika_from_canonical_m": T_pe_active[:3, 3].tolist(),  # 激活 Pika 平移外参（m）
                "active_t_pika_max_pos_err_m": max_pos_active,  # 激活外参最大位置误差（m）
                "active_t_pika_max_rot_err_deg": max_rot_active,  # 激活外参最大旋转误差（deg）
                "nonzero_t_pika_20_-15_10mm_max_pos_err_m": max_pos_syn,  # 合成偏置外参最大位置误差（m）
                "nonzero_t_pika_20_-15_10mm_max_rot_err_deg": max_rot_syn,  # 合成偏置外参最大旋转误差（deg）
            }
        all_checks_ok = all_checks_ok and cross_ok  # 将跨本体轨迹结果合入全局通过标志
        cross_embodiment = {  # 汇总跨本体核验报告区块
            "status": "PASS" if cross_ok else "FAIL",  # 跨本体总状态
            "episode_dir": str(ep_dir),  # 实际使用的采样 episode 绝对路径
            "arms": side_results,  # 左右臂明细结果
        }

    return {
        "stage": "2.3",
        "overall_status": "PASS" if all_checks_ok else "FAIL",
        "reference": valid_ref,
        "urdf_path": str(urdf_path),
        "onboard_sha256_all_matched": bool(s22_auto["sha256_all_matched"]),
        "constant_vs_live_urdf_max_diff_m": const_max_diff_m,
        "fixed_tcp_opening_note": {
            "neutral_reference": valid_ref,
            "autolife_4bar_retraction_at_45mm_mm": s22_auto["arms"]["right"]["mid_x_retraction_vs_closed_mm"],
            "autolife_4bar_retraction_at_90mm_mm": s22_auto["arms"]["right"]["open_max_state"]["x_retraction_vs_closed_mm"],
            "pika_linear_rail_retraction_mm": 0.0,
        },
        "arms": arm_reports,
        "cross_embodiment_real_trajectory": cross_embodiment,
    }


__all__ = [
    "AUTOLIFE_CANONICAL_TRANSLATION_M",
    "ArmSide",
    "DEFAULT_SAMPLE_EPISODE",
    "DEFAULT_URDF",
    "GripperRef",
    "VALID_GRIPPER_REFS",
    "apply_canonical_delta_se3",
    "apply_canonical_delta_to_autolife_wrist",
    "autolife_wrist_to_canonical",
    "canonical_pose_to_pika",
    "canonical_to_autolife_wrist",
    "delta_se3_from_axis_angle",
    "get_autolife_canonical_transform",
    "get_pika_canonical_transform",
    "invert_se3",
    "load_calibrated_pivot_translation",
    "load_pose_json_se3",
    "make_se3",
    "pika_pose_to_canonical",
    "reject_booleans",
    "se3_error",
    "validate_gripper_ref",
    "validate_se3",
    "verify_in_place_fingertip_rotation",
    "verify_stage_2_3_alignment",
]
