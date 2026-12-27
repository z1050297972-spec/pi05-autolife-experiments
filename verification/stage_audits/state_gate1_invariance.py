"""Stage 4 Gate 1：世界/底座 6 姿态刚体变换不变性、胸前映射往返与纯 UMI 一致性核验。"""

from __future__ import annotations  # 延迟解析类型注解，兼容前向引用

import math  # 提供角度到弧度的转换
from pathlib import Path  # 跨平台路径处理
from typing import Any  # 通用类型注解

import numpy as np  # 数值数组与线性代数运算

from embodiment_specs import (
    DEFAULT_ERGONOMIC_NECK_DEG,
    autolife_wrist_to_canonical,
    validate_gripper_ref,
)
from policy_contract import (
    encode_autolife_state_20d,
    encode_pika_state_20d,
    map_camera_state_to_autolife_chest as _map_camera_state_to_autolife_chest,
    unpack_state_20d,
)
from robot_kinematics import load_urdf_kinematics
from se3_math import invert_se3, make_validated_se3 as make_se3, rpy_to_rotmat, se3_error, validate_se3
from verification.paths import URDF_PATH
from verification.stage_audits.state_gate2_head_fk import (
    compute_urdf_head_camera_pose as _compute_urdf_head_camera_pose,
)

# 保留模块级符号，便于负向变异测试通过 monkeypatch 注入故障
map_camera_state_to_autolife_chest = _map_camera_state_to_autolife_chest  # 重导出胸前映射函数供测试打桩
compute_urdf_head_camera_pose = _compute_urdf_head_camera_pose  # 重导出头相机位姿函数供测试打桩


def verify_frame_invariance_and_roundtrip(  # 校验参考系刚体变换不变性与双向往返精度
    T_W_head: np.ndarray,  # 世界系 W 到头部系 head 的 SE(3) 位姿
    T_head_C: np.ndarray,  # 头部系 head 到头相机光学系 C 的外参
    T_W_El: np.ndarray,  # 世界系 W 下左夹爪规范位姿
    g_l_01: float,  # 左夹爪归一化开合度 [0, 1]
    T_W_Er: np.ndarray,  # 世界系 W 下右夹爪规范位姿
    g_r_01: float,  # 右夹爪归一化开合度 [0, 1]
    *,  # 强制后续配置参数使用关键字传入
    urdf_path: Path = URDF_PATH,  # 用于胸前映射验证的 URDF 路径
    reference: str = "pad_bbox_center",  # 夹爪规范中心参考点
) -> dict[str, Any]:  # 返回各误差指标、逐项判定与总状态字典
    """门禁 1：验证 6 组任意 3D 外部参考系变换下 ``umi_ego`` 与 ``umi`` 20D state 严格不变，且胸前映射往返精确。"""
    valid_ref = validate_gripper_ref(reference)  # 校验参考点名称合法性
    kin = load_urdf_kinematics(Path(urdf_path).resolve())  # 解析规范化 URDF 的运动学模型
    T_B_C_ergo = compute_urdf_head_camera_pose(urdf_path, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)  # 计算人体工学颈角下底座到头相机位姿

    base_ego = encode_pika_state_20d(  # 计算基准 umi_ego 20D 状态（头相机系 C）
        T_W_El, g_l_01, T_W_Er, g_r_01, mode="umi_ego", T_W_head=T_W_head, T_head_C=T_head_C  # 传入双臂与头部相机位姿
    )
    base_umi = encode_pika_state_20d(T_W_El, g_l_01, T_W_Er, g_r_01, mode="umi")  # 计算基准纯 UMI 20D 状态（左臂规范系为原点）

    un_ego = unpack_state_20d(base_ego)  # 解包基准 umi_ego 状态
    un_umi = unpack_state_20d(base_umi)  # 解包基准纯 UMI 状态
    T_W_C = validate_se3(T_W_head @ T_head_C)  # 组合并校验世界到头相机变换 T_W_C
    inv_T_W_C = invert_se3(T_W_C)  # 求逆得到头相机到世界变换 T_C_W
    rt_l = se3_error(un_ego["left"][0], inv_T_W_C @ T_W_El)  # 核算左臂编码解包与解析真值的 SE(3) 误差
    rt_r = se3_error(un_ego["right"][0], inv_T_W_C @ T_W_Er)  # 核算右臂编码解包与解析真值的 SE(3) 误差
    rt_state_pos_m = max(rt_l["pos_err_m"], rt_r["pos_err_m"])  # 取双臂位置往返误差上界（米）
    rt_state_rot_deg = max(rt_l["rot_err_deg"], rt_r["rot_err_deg"])  # 取双臂旋转往返误差上界（度）
    rt_state_grip = max(abs(un_ego["left"][1] - g_l_01), abs(un_ego["right"][1] - g_r_01))  # 取双臂夹爪开合度往返误差上界

    mapped = map_camera_state_to_autolife_chest(base_ego, T_B_C_robot=T_B_C_ergo, reference=valid_ref)  # 映射到 AutoLife 胸前工作空间
    mapped_tip_pos_m = 0.0  # 初始化指尖一致性最大位置误差（米）
    mapped_tip_rot_deg = 0.0  # 初始化指尖一致性最大旋转误差（度）
    for side in ("left", "right"):  # 逐臂交叉校验映射指尖位姿与腕部反算位姿
        T_B_E_expected = validate_se3(T_B_C_ergo @ un_ego[side][0])  # 由相机系状态直算底座下期望指尖位姿
        # 由映射腕部法兰经刚体偏置反算规范指尖位姿
        T_B_E_from_wrist = autolife_wrist_to_canonical(mapped[side]["T_B_robot_mapped"], side, reference=valid_ref)
        for ref_T in (T_B_E_expected, T_B_E_from_wrist):  # 分别与两种独立参考解比较
            err_tip = se3_error(mapped[side]["T_B_E_mapped"], ref_T)  # 计算 SE(3) 位姿误差
            mapped_tip_pos_m = max(mapped_tip_pos_m, err_tip["pos_err_m"])  # 更新最大位置误差（米）
            mapped_tip_rot_deg = max(mapped_tip_rot_deg, err_tip["rot_err_deg"])  # 更新最大旋转误差（度）

    re_ego = encode_autolife_state_20d(  # 将映射后的机器人腕部重新编码回 umi_ego 20D 状态
        mapped["left"]["T_B_robot_mapped"],  # 映射后的左腕法兰位姿（底座系 B）
        mapped["left"]["gripper_m"],  # 左夹爪物理开口宽度（米）
        mapped["right"]["T_B_robot_mapped"],  # 映射后的右腕法兰位姿（底座系 B）
        mapped["right"]["gripper_m"],  # 右夹爪物理开口宽度（米）
        mode="umi_ego",  # 使用头相机相对编码模式
        T_B_C_robot=T_B_C_ergo,  # 机器人底座到头相机位姿
        reference=valid_ref,  # 保持与正向映射一致的夹爪参考点
    )
    un_re = unpack_state_20d(re_ego)  # 解包往返重编码后的 20D 状态
    chest_rt_l = se3_error(un_re["left"][0], un_ego["left"][0])  # 核算左臂胸前映射往返 SE(3) 误差
    chest_rt_r = se3_error(un_re["right"][0], un_ego["right"][0])  # 核算右臂胸前映射往返 SE(3) 误差
    chest_rt_pos_m = max(chest_rt_l["pos_err_m"], chest_rt_r["pos_err_m"])  # 双臂胸前往返最大位置误差（米）
    chest_rt_rot_deg = max(chest_rt_l["rot_err_deg"], chest_rt_r["rot_err_deg"])  # 双臂胸前往返最大旋转误差（度）
    chest_rt_vec_max = float(np.max(np.abs(re_ego - base_ego)))  # 原始 20D 向量分量最大绝对差
    chest_rt_grip = max(abs(un_re["left"][1] - g_l_01), abs(un_re["right"][1] - g_r_01))  # 胸前往返最大夹爪误差

    H_from_ego = invert_se3(un_ego["left"][0]) @ un_ego["right"][0]  # 由 umi_ego 双臂位姿推导左手到右手相对变换 H_t
    umi_left_id_err = se3_error(un_umi["left"][0], np.eye(4))  # 检查纯 UMI 左臂位姿是否严格为单位阵 I_4
    umi_inter_err = se3_error(un_umi["right"][0], H_from_ego)  # 检查纯 UMI 右臂位姿是否与 H_t 严格一致

    world_transforms: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [  # 6 组外部参考系刚体扰动（RPY 度 + 平移米）
        ("identity_0deg", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),  # 恒等参考基准
        ("yaw_-90deg_+shift", (0.0, 0.0, -90.0), (1.25, -0.80, 0.35)),  # 偏航 -90° 叠加三维平移
        ("yaw_+180deg_+shift", (0.0, 0.0, 180.0), (-2.40, 1.35, -0.55)),  # 偏航 +180° 叠加三维平移
        ("pitch_+35deg", (0.0, 35.0, 0.0), (0.45, 0.72, -0.25)),  # 俯仰 +35° 叠加三维平移
        ("roll_-45deg", (-45.0, 0.0, 0.0), (-0.65, -1.10, 0.90)),  # 横滚 -45° 叠加三维平移
        ("arbitrary_3d_rpy_37_-52_141", (37.0, -52.0, 141.0), (1.70, -2.30, 0.65)),  # 任意一般 3D 旋转与平移组合
    ]

    def _state_pair_err(s_test: np.ndarray, s_ref: np.ndarray) -> tuple[float, float, float, float]:  # 比较两组 20D 状态的综合误差
        u_t = unpack_state_20d(s_test)  # 解包待测状态
        u_r = unpack_state_20d(s_ref)  # 解包基准状态
        el = se3_error(u_t["left"][0], u_r["left"][0])  # 左臂 SE(3) 误差
        er = se3_error(u_t["right"][0], u_r["right"][0])  # 右臂 SE(3) 误差
        return (  # 返回四元组：(位置误差, 旋转误差, 夹爪误差, 向量分量差)
            max(el["pos_err_m"], er["pos_err_m"]),  # 双臂最大位置误差（米）
            max(el["rot_err_deg"], er["rot_err_deg"]),  # 双臂最大旋转误差（度）
            max(abs(u_t["left"][1] - u_r["left"][1]), abs(u_t["right"][1] - u_r["right"][1])),  # 双臂最大夹爪差
            float(np.max(np.abs(s_test - s_ref))),  # 20D 数值向量最大绝对差
        )

    cases: list[dict[str, Any]] = []  # 记录全部 6 组变换的验证明细
    all_cases_ok = True  # 初始化全部变换用例通过标志
    for name, rpy_deg, shift_m in world_transforms:  # 逐组施加外部刚体变换 T_shift
        T_shift = make_se3(rpy_to_rotmat(*(math.radians(a) for a in rpy_deg)), shift_m)  # 构造并校验左乘刚体变换矩阵
        s_pika_ego = encode_pika_state_20d(  # 变换后重新编码 Pika umi_ego 状态
            T_shift @ T_W_El, g_l_01, T_shift @ T_W_Er, g_r_01,  # 左乘变换双臂位姿
            mode="umi_ego", T_W_head=T_shift @ T_W_head, T_head_C=T_head_C,  # 同步左乘变换头部世界位姿
        )
        s_pika_umi = encode_pika_state_20d(  # 变换后重新编码 Pika 纯 UMI 状态
            T_shift @ T_W_El, g_l_01, T_shift @ T_W_Er, g_r_01, mode="umi",  # 纯相对双臂模式不依赖头部
        )
        s_auto_ego = encode_autolife_state_20d(  # 变换后重新编码 AutoLife umi_ego 状态
            T_shift @ mapped["left"]["T_B_robot_mapped"], g_l_01,  # 左腕随底座同步变换
            T_shift @ mapped["right"]["T_B_robot_mapped"], g_r_01,  # 右腕随底座同步变换
            mode="umi_ego", T_B_C_robot=T_shift @ T_B_C_ergo, reference=valid_ref,  # 头相机随底座同步变换
        )
        s_auto_umi = encode_autolife_state_20d(  # 变换后重新编码 AutoLife 纯 UMI 状态
            T_shift @ mapped["left"]["T_B_robot_mapped"], g_l_01,  # 左腕随底座同步变换
            T_shift @ mapped["right"]["T_B_robot_mapped"], g_r_01,  # 右腕随底座同步变换
            mode="umi", reference=valid_ref,  # 纯相对双臂模式
        )

        pe_p, pe_r, pe_g, pe_v = _state_pair_err(s_pika_ego, base_ego)  # Pika umi_ego 不变性误差
        pu_p, pu_r, pu_g, pu_v = _state_pair_err(s_pika_umi, base_umi)  # Pika 纯 UMI 不变性误差
        ae_p, ae_r, ae_g, ae_v = _state_pair_err(s_auto_ego, base_ego)  # AutoLife umi_ego 不变性误差
        au_p, au_r, au_g, au_v = _state_pair_err(s_auto_umi, base_umi)  # AutoLife 纯 UMI 不变性误差

        max_pos = max(pe_p, pu_p, ae_p, au_p)  # 四种路径最大位置误差（米）
        max_rot = max(pe_r, pu_r, ae_r, au_r)  # 四种路径最大旋转误差（度）
        max_grip = max(pe_g, pu_g, ae_g, au_g)  # 四种路径最大夹爪误差
        max_vec = max(pe_v, pu_v, ae_v, au_v)  # 四种路径最大 20D 分量差
        case_ok = max_pos < 1e-13 and max_rot < 1e-11 and max_grip == 0.0 and max_vec < 1e-12  # 单组门禁阈值判定
        all_cases_ok = all_cases_ok and case_ok  # 累积全局变换用例通过状态
        cases.append(  # 写入本组变换的详细误差记录
            {  # 单组不变性报告字典
                "frame_transform": name,  # 变换用例名称
                "rpy_deg": list(rpy_deg),  # 旋转欧拉角（度）
                "shift_m": list(shift_m),  # 平移向量（米）
                "status": "PASS" if case_ok else "FAIL",  # 本组门禁结论
                "pika_umi_ego_pos_err_m": pe_p,  # Pika umi_ego 位置误差（米）
                "pika_umi_ego_rot_err_deg": pe_r,  # Pika umi_ego 旋转误差（度）
                "pika_umi_pos_err_m": pu_p,  # Pika 纯 UMI 位置误差（米）
                "pika_umi_rot_err_deg": pu_r,  # Pika 纯 UMI 旋转误差（度）
                "autolife_umi_ego_pos_err_m": ae_p,  # AutoLife umi_ego 位置误差（米）
                "autolife_umi_ego_rot_err_deg": ae_r,  # AutoLife umi_ego 旋转误差（度）
                "autolife_umi_pos_err_m": au_p,  # AutoLife 纯 UMI 位置误差（米）
                "autolife_umi_rot_err_deg": au_r,  # AutoLife 纯 UMI 旋转误差（度）
                "max_pos_err_m": max_pos,  # 综合最大位置误差（米）
                "max_rot_err_deg": max_rot,  # 综合最大旋转误差（度）
                "max_grip_err": max_grip,  # 综合最大夹爪误差
                "max_vec20d_abs_diff": max_vec,  # 综合最大 20D 向量绝对差
            }
        )

    rt_ok = (  # 汇总编码往返、胸前映射与纯 UMI 一致性门禁
        rt_state_pos_m < 1e-14  # 状态编解码位置往返阈值 < 1e-14 m
        and rt_state_rot_deg < 1e-12  # 状态编解码旋转往返阈值 < 1e-12 deg
        and rt_state_grip == 0.0  # 状态编解码夹爪值必须零误差
        and chest_rt_pos_m < 1e-14  # 胸前映射往返位置阈值 < 1e-14 m
        and chest_rt_rot_deg < 1e-12  # 胸前映射往返旋转阈值 < 1e-12 deg
        and chest_rt_grip == 0.0  # 胸前映射往返夹爪必须零误差
        and mapped_tip_pos_m < 1e-14  # 映射指尖交叉校验位置阈值 < 1e-14 m
        and mapped_tip_rot_deg < 1e-12  # 映射指尖交叉校验旋转阈值 < 1e-12 deg
        and umi_left_id_err["pos_err_m"] < 1e-14  # 纯 UMI 左臂平移必须为单位阵
        and umi_left_id_err["rot_err_deg"] < 1e-12  # 纯 UMI 左臂旋转必须为单位阵
        and umi_inter_err["pos_err_m"] < 1e-14  # 纯 UMI 与 umi_ego 手间平移一致
        and umi_inter_err["rot_err_deg"] < 1e-12  # 纯 UMI 与 umi_ego 手间旋转一致
    )
    gate_ok = all_cases_ok and rt_ok  # 门禁 1 最终通过需同时满足全部子项
    return {  # 构造 Gate 1 结构化审计报告
        "status": "PASS" if gate_ok else "FAIL",  # Gate 1 总结论
        "num_world_base_transforms": len(cases),  # 覆盖的外部变换数量（6）
        "state_roundtrip": {  # Pika 状态编解码往返误差
            "max_pos_err_m": rt_state_pos_m,  # 最大位置误差（米）
            "max_rot_err_deg": rt_state_rot_deg,  # 最大旋转误差（度）
            "max_grip_err": rt_state_grip,  # 最大夹爪误差
        },
        "chest_mapping_roundtrip": {  # AutoLife 胸前映射往返与一致性误差
            "ergonomic_neck_deg": list(DEFAULT_ERGONOMIC_NECK_DEG),  # 所用人体工学颈部角度（度）
            "max_pos_err_m": chest_rt_pos_m,  # 往返最大位置误差（米）
            "max_rot_err_deg": chest_rt_rot_deg,  # 往返最大旋转误差（度）
            "max_vec20d_abs_diff": chest_rt_vec_max,  # 往返 20D 分量最大绝对差
            "max_grip_err": chest_rt_grip,  # 往返最大夹爪误差
            "mapped_tip_consistency_pos_err_m": mapped_tip_pos_m,  # 指尖交叉校验位置误差（米）
            "mapped_tip_consistency_rot_err_deg": mapped_tip_rot_deg,  # 指尖交叉校验旋转误差（度）
        },
        "umi_ego_vs_umi_inter_hand_consistency": {  # 两种相对模式之间的几何一致性
            "umi_left_identity_pos_err_m": umi_left_id_err["pos_err_m"],  # 左臂单位阵位置误差（米）
            "umi_left_identity_rot_err_deg": umi_left_id_err["rot_err_deg"],  # 左臂单位阵旋转误差（度）
            "inter_hand_pos_err_m": umi_inter_err["pos_err_m"],  # 左右手相对变换位置误差（米）
            "inter_hand_rot_err_deg": umi_inter_err["rot_err_deg"],  # 左右手相对变换旋转误差（度）
        },
        "cases": cases,  # 6 组变换逐项误差明细
    }


__all__ = [  # 模块公开导出符号列表
    "compute_urdf_head_camera_pose",  # 头相机位姿计算（保留供测试打桩）
    "map_camera_state_to_autolife_chest",  # 胸前映射函数（保留供测试打桩）
    "verify_frame_invariance_and_roundtrip",  # Gate 1 核心核验入口
]
