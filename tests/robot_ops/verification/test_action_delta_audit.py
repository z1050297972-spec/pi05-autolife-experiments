#!/usr/bin/env python3
"""Stage 3 单元测试：列优先 rot6d、Gram-Schmidt、单步与块锚定双表示互转、加噪抗漂移、跨底座不变性与跨契约一致。"""

from __future__ import annotations  # 启用延迟求值类型注解以支持前向引用

import json  # 序列化与反序列化测试报告及元数据
import math  # 提供浮点比较与三角函数运算
from pathlib import Path  # 统一处理跨平台文件路径对象
import shutil  # 复制临时目录以构造隔离的外部模块副本
import sys  # 检查并验证动态加载后 sys.modules 与 sys.path 还原
import xml.etree.ElementTree as ET  # 解析生成的 SVG 以校验标签越界与遮挡

import numpy as np  # 矩阵运算与随机扰动生成
import pytest  # 测试框架与异常/跳过断言工具

from policy_contract import (
    ACTION_20D_NAMES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    STATE_20D_NAMES,
    compose_step_deltas_to_chunk_anchored,
)
from se3_math import rot6d_col_major_to_rotmat, rotmat_to_rot6d_col_major, so3_orthogonality_metrics  # 导入列优先 rot6d 互转及 SO(3) 正交度指标
from verification.paths import EXP_ROOT  # 实验仓库根目录路径常量
from verification.stage_audits import (  # 导入 Stage 3 及复用的 Stage 2 校验模块
    action_delta_cli as s3,  # Stage 3 动作增量校验与 CLI 入口
    action_roundtrip_audit as s3_rt,  # Stage 3 往返及不变性核心审计函数
    orientation_cli as s21,  # Stage 2.1 姿态转换与测地角计算工具
    se3_arc_cli as s23,  # Stage 2.3 SE(3) 构造与轴角增量工具
)


def test_rot6d_col_major_order_gram_schmidt_and_rejections() -> None:  # 验证列优先 rot6d 顺序、Gram-Schmidt 正交化与非法输入拒绝
    R = s21.rpy_to_rotmat(0.42, -0.71, 1.33)  # 由非平凡 RPY 欧拉角（弧度）构造参考旋转矩阵
    r6 = rotmat_to_rot6d_col_major(R)  # 编码为列优先 6D 旋转表示 [col0, col1]
    assert np.allclose(r6[0:3], R[:, 0], atol=1e-15)  # 断言前 3 维严格等于旋转矩阵第 1 列
    assert np.allclose(r6[3:6], R[:, 1], atol=1e-15)  # 断言后 3 维严格等于旋转矩阵第 2 列
    assert not np.allclose(r6[0:3], R[0, :], atol=1e-2)  # 确认不是行优先第 1 行，防止行列混淆

    R_rec = rot6d_col_major_to_rotmat(r6)  # 由列优先 rot6d 还原 3x3 旋转矩阵
    assert s21.geodesic_angle_deg(R, R_rec) < 1e-12  # 断言还原姿态测地角误差小于 1e-12 度
    m_clean = so3_orthogonality_metrics(R_rec)  # 计算无噪还原矩阵的正交度与行列式误差
    assert m_clean["orthogonality_fro_err"] < 1e-14 and m_clean["det_err"] < 1e-14  # 断言满足严格 SO(3) 约束（容差 1e-14）

    rng = np.random.default_rng(7)  # 固定随机种子以保证加噪测试可复现
    for _ in range(50):  # 重复 50 次高斯加噪检验 Gram-Schmidt 鲁棒性
        noisy = r6 + rng.normal(0.0, 0.15, size=6)  # 叠加标准差 0.15 的各向同性高斯噪声
        R_gs = rot6d_col_major_to_rotmat(noisy)  # 经 Gram-Schmidt 正交化投回 SO(3)
        m = so3_orthogonality_metrics(R_gs)  # 评估投影矩阵的正交性与行列式偏差
        assert m["orthogonality_fro_err"] < 1e-14  # 断言正交误差 ||R^T R - I||_F < 1e-14
        assert m["det_err"] < 1e-14  # 断言行列式误差 |det(R) - 1| < 1e-14

    for bad in [  # 枚举应触发 ValueError 的非法 rot6d 输入样本
        [True, 0, 0, 0, 1, 0],  # 含布尔值元素（防止 bool 隐式转为数值）
        np.array([1, 0, 0, 0, 1, 0], dtype=bool),  # 布尔类型数组
        [float("nan"), 0, 0, 0, 1, 0],  # 含 NaN 非有限值
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # 第一列为零向量导致无法归一化
        [1.0, 0.0, 0.0, -2.5, 0.0, 0.0],  # 两列反向共线，正交化后退化
        [1.0, 2.0, 3.0, 1e8, 2e8, 3e8],  # 第二列共线且量级过大易引发浮点消去
        [1e8, 2e8, 3e8, 1.0, 2.0, 3.0],  # 第一列量级过大且两列共线
        [1e8, 0.0, 0.0, 1e8, 1e-5, 0.0],  # 高条件数近共线输入导致数值失稳
        [1.0, 0.0, 0.0],  # 维度不足 6 维
    ]:
        with pytest.raises(ValueError):  # 断言非法输入必须显式抛出 ValueError
            rot6d_col_major_to_rotmat(bad)  # 调用解码函数触发输入校验

    for ok_vec in (  # 枚举数值极端但仍可良态正交化的合法样本
        [1e-6, 0.0, 0.0, 0.0, 1e-6, 0.0],  # 小量级但严格正交的两列向量
        [1.0, 0.0, 0.0, 1.0, 1e-7, 0.0],  # 含微小正交分量的非共线向量
    ):
        R_ok = rot6d_col_major_to_rotmat(ok_vec)  # 验证边界合法向量能稳定重建旋转矩阵
        m_ok = so3_orthogonality_metrics(R_ok)  # 计算正交度与行列式误差
        assert m_ok["orthogonality_fro_err"] < 1e-13  # 断言正交误差低于 1e-13
        assert m_ok["det_err"] < 1e-13  # 断言行列式误差低于 1e-13


def test_gripper_normalization_and_absolute_passthrough() -> None:  # 验证夹爪 1:1 物理米量程校验与分块合成时绝对值透传
    assert math.isclose(s3.clamp_gripper_m(0.0), 0.0, abs_tol=1e-15)  # 全闭合 0.0 m 无损透传
    assert math.isclose(s3.clamp_gripper_m(0.0967), 0.0967, abs_tol=1e-15)  # 最大张开 0.0967 m 无损透传
    assert math.isclose(s3.clamp_gripper_m(0.045), 0.045, abs_tol=1e-15)  # 45 mm 无损透传为 0.045 m
    assert s3.clamp_gripper_m(0.15) == pytest.approx(0.0967)  # 超上限夹爪钳制为 0.0967 m
    assert s3.clamp_gripper_m(-0.01) == 0.0  # 负开度钳制为 0.0 m
    assert s3.parse_gripper_m(float(np.float32(0.0900)), "d", max_open_m=0.0900, clip=False) == (0.0900, False)  # 吸收 Parquet float32 单 ULP 舍入
    assert s3.parse_gripper_m(float(np.float32(0.0967)), "d", clip=False)[0] == pytest.approx(0.0967, abs=1e-8)

    with pytest.raises(ValueError):  # 未开启裁剪时越界开度应抛 ValueError
        s3.parse_gripper_m(0.15, "d", clip=False)  # 传入超上限 0.15 m 且禁止裁剪
    with pytest.raises(ValueError):  # 布尔类型开度应抛 ValueError 防止误用
        # 传入 True 测试布尔类型拦截（保留 type: ignore 以抑制静态检查报错）
        s3.parse_gripper_m(True, "d")  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # 上下限相等时应抛 ValueError
        s3.parse_gripper_m(0.0, "d", max_open_m=0.0, min_close_m=0.0)  # 传入零跨度区间

    step_a = s3.pack_bimanual_action_20d(  # 打包第 1 步双臂增量及绝对物理米夹爪开度
        s23.delta_se3_from_axis_angle((0, 0, 1), 10.0, (0.01, 0.0, 0.0)),  # 左臂绕 z 轴转 10° 并平移 x+0.01 m
        0.035,  # 左夹爪物理米绝对目标 0.035 m
        s23.delta_se3_from_axis_angle((0, 0, 1), -10.0, (0.0, 0.01, 0.0)),  # 右臂绕 z 轴转 -10° 并平移 y+0.01 m
        0.072,  # 右夹爪物理米绝对目标 0.072 m
    )
    step_b = s3.pack_bimanual_action_20d(  # 打包第 2 步双臂增量及绝对物理米夹爪开度
        s23.delta_se3_from_axis_angle((0, 0, 1), 15.0, (0.02, 0.0, 0.0)),  # 左臂绕 z 轴转 15° 并平移 x+0.02 m
        0.048,  # 左夹爪物理米绝对目标 0.048 m
        s23.delta_se3_from_axis_angle((0, 0, 1), -5.0, (0.0, -0.01, 0.0)),  # 右臂绕 z 轴转 -5° 并平移 y-0.01 m
        0.091,  # 右夹爪物理米绝对目标 0.091 m
    )
    comp = compose_step_deltas_to_chunk_anchored(np.vstack([step_a, step_b]))  # 将两步动作合成为块锚定表示
    assert math.isclose(comp[0, 9], 0.035, abs_tol=1e-15)  # 断言第 0 步左夹爪（索引 9）原样透传不叠加
    assert math.isclose(comp[1, 9], 0.048, abs_tol=1e-15)  # 断言第 1 步左夹爪原样透传为 0.048 m
    assert math.isclose(comp[0, 19], 0.072, abs_tol=1e-15)  # 断言第 0 步右夹爪（索引 19）原样透传为 0.072 m
    assert math.isclose(comp[1, 19], 0.091, abs_tol=1e-15)  # 断言第 1 步右夹爪原样透传为 0.091 m


def _make_synthetic_trajectory(L: int) -> tuple[list[np.ndarray], list[float], list[np.ndarray], list[float]]:  # 构造长度为 L 的平滑双臂合成 SE(3) 与夹爪轨迹
    ts = np.linspace(0.0, 3.0, L)  # 在 [0, 3] 秒参数区间均匀采样 L 帧
    Tl = [  # 生成左臂随时间平滑变化的 4x4 SE(3) 位姿序列
        s23.make_se3(  # 组合左臂旋转矩阵与平移向量（米）
            s21.rpy_to_rotmat(0.35 * math.sin(t), -0.25 * math.cos(t), 0.7 * t),  # 左臂连续变化的 RPY 姿态（弧度）
            [0.25 + 0.12 * math.sin(t), 0.18 + 0.07 * math.cos(t), 0.10 + 0.05 * math.sin(2 * t)],  # 左臂正弦轨迹位置（米）
        )
        for t in ts  # 遍历所有采样时刻
    ]
    Tr = [  # 生成右臂随时间平滑变化的 4x4 SE(3) 位姿序列
        s23.make_se3(  # 组合右臂旋转矩阵与平移向量（米）
            s21.rpy_to_rotmat(-0.3 * math.cos(t), 0.4 * math.sin(t), -0.6 * t),  # 右臂与左臂非对称的 RPY 姿态（弧度）
            [0.22 + 0.09 * math.cos(t), -0.16 + 0.08 * math.sin(t), 0.14 + 0.04 * math.cos(2 * t)],  # 右臂正弦轨迹位置（米）
        )
        for t in ts  # 遍历所有采样时刻
    ]
    gl = [0.045 + 0.040 * math.sin(t) for t in ts]  # 左夹爪 1:1 物理米开度轨迹，范围 [0.005, 0.085] m
    gr = [0.045 - 0.040 * math.cos(t) for t in ts]  # 右夹爪 1:1 物理米开度轨迹，范围 [0.005, 0.085] m
    return Tl, gl, Tr, gr  # 返回双臂 SE(3) 位姿列表与夹爪列表


def test_chunk_anchored_roundtrip_batched_compose_and_tail_hold(monkeypatch: pytest.MonkeyPatch) -> None:  # 验证 20D 往返一致性、批量合成、尾帧保持与加噪抗漂移
    L = 80  # 合成 80 帧标准测试轨迹
    Tl, gl, Tr, gr = _make_synthetic_trajectory(L)  # 生成双臂位姿与夹爪测试轨迹

    rt = s3.verify_roundtrip_and_noise_stress(Tl, gl, Tr, gr, chunk_size=50)  # 在块长 50 下运行往返与加噪压测
    assert rt["status"] == "PASS"  # 断言整体往返及抗漂移压测通过
    assert rt["clean_full_trajectory_roundtrip"]["max_pos_err_m"] < 1e-6  # 断言无噪全轨迹位置往返误差 < 1 μm
    assert rt["clean_full_trajectory_roundtrip"]["max_rot_err_deg"] < 1e-5  # 断言无噪全轨迹姿态往返误差 < 1e-5°
    assert rt["step_chunk_bijection"]["compose_vs_direct_max_pos_err_m"] < 1e-12  # 断言合成与直接计算块锚定位置一致
    assert rt["step_chunk_bijection"]["compose_vs_direct_max_grip_err"] < 1e-12  # 断言合成与直接计算块锚定夹爪一致
    assert rt["step_chunk_bijection"]["decompose_roundtrip_max_pos_err_m"] < 1e-12  # 断言分解回单步后位置往返误差 < 1e-12 m
    assert rt["step_chunk_bijection"]["decompose_roundtrip_max_grip_err"] < 1e-12  # 断言分解回单步后夹爪往返误差 < 1e-12
    assert rt["noisy_prediction_gram_schmidt"]["max_so3_orthogonality_fro_err"] < 1e-13  # 断言加噪预测经正交化后正交误差 < 1e-13
    assert rt["noisy_prediction_gram_schmidt"]["max_so3_det_err"] < 1e-13  # 断言加噪预测经正交化后行列式误差 < 1e-13
    assert (  # 断言块锚定终点误差严格小于逐步累乘链式误差（验证抗漂移）
        rt["noisy_prediction_gram_schmidt"]["chunk_anchored_end_pos_err_mm"]  # 块锚定末端位置误差（毫米）
        < rt["noisy_prediction_gram_schmidt"]["step_chained_end_pos_err_mm"]  # 单步链式累积末端位置误差（毫米）
    )

    Tl10, gl10, Tr10, gr10 = _make_synthetic_trajectory(10)  # 构造短于 chunk_size=50 的 10 帧短轨迹
    rt_short = s3.verify_roundtrip_and_noise_stress(Tl10, gl10, Tr10, gr10, chunk_size=50)  # 验证短轨迹尾帧补齐逻辑
    assert rt_short["status"] == "PASS"  # 断言短轨迹压测同样通过
    assert len(rt_short["noisy_prediction_gram_schmidt"]["chunk_anchored_curve_mm"]) == 50  # 断言输出误差曲线按 chunk_size 补足 50 步

    orig_decomp = s3_rt.decompose_chunk_anchored_to_step_deltas  # 备份原分解函数以便注入缺陷后恢复

    def _buggy_swapped_grip_decomp(chunk_actions: np.ndarray, *, clip_gripper: bool = False) -> np.ndarray:  # 构造对调左右夹爪的缺陷分解桩
        out = orig_decomp(chunk_actions, clip_gripper=clip_gripper)  # 先调用真实分解获取基准结果
        out[:, [9, 19]] = out[:, [19, 9]]  # 故意互换左夹爪（9）与右夹爪（19）列
        return out  # 返回被篡改的分解动作

    monkeypatch.setattr(s3_rt, "decompose_chunk_anchored_to_step_deltas", _buggy_swapped_grip_decomp)  # 临时注入缺陷函数验证审计可捕获回归
    rt_bad = s3.verify_roundtrip_and_noise_stress(Tl, gl, Tr, gr, chunk_size=20)  # 在块长 20 下复跑审计
    assert rt_bad["status"] == "FAIL"  # 断言审计必须判为失败
    assert rt_bad["step_chunk_bijection"]["passed"] is False  # 断言双射检查子项未通过
    assert rt_bad["step_chunk_bijection"]["decompose_roundtrip_max_grip_err"] > 0.01  # 断言捕获到显著夹爪往返误差 (>10 mm)
    monkeypatch.setattr(s3_rt, "decompose_chunk_anchored_to_step_deltas", orig_decomp)  # 显式还原真实分解函数以免影响后续断言

    steps = s3.encode_trajectory_step_actions_20d(Tl, gl, Tr, gr)  # 将合成轨迹编码为 20D 单步增量动作序列
    w1 = steps[10:35]  # 截取中段长度 25 的常规动作窗口
    w2 = steps[[min(L - 10 + k, L - 1) for k in range(25)]]  # 构造尾部越界时重复末帧的 25 步窗口
    batched = compose_step_deltas_to_chunk_anchored(np.stack([w1, w2], axis=0))  # 以 batch=2 并行合成为块锚定动作
    assert np.allclose(batched[0], compose_step_deltas_to_chunk_anchored(w1), atol=1e-14)  # 断言批处理第 0 项与单条合成一致
    assert np.allclose(batched[1], compose_step_deltas_to_chunk_anchored(w2), atol=1e-14)  # 断言批处理第 1 项与单条合成一致
    for k in range(10, 25):  # 遍历尾部保持区索引 10..24
        assert np.allclose(batched[1, k], batched[1, 9], atol=1e-14)  # 断言超尾帧部分均保持第 9 步位姿与夹爪不变

    bad_g = steps[0].copy()  # 复制首帧动作以免污染原始数组
    bad_g[9] = 0.25  # 将左夹爪开度设为超量程 0.25 m (> 0.0967 m)
    with pytest.raises(ValueError):  # 未开启裁剪时解包越界夹爪应抛 ValueError
        s3.unpack_bimanual_action_20d(bad_g, clip_gripper=False)  # 严格模式解包触发异常
    clamped = s3.unpack_bimanual_action_20d(bad_g, clip_gripper=True)  # 开启裁剪模式解包动作
    assert clamped["left"][1] == pytest.approx(s3.DEFAULT_PIKA_MAX_OPEN_M)  # 断言越界左夹爪被钳制到物理上限 0.0967 m

    bad_nan = steps[0:2].copy()  # 复制前两步动作构造异常输入
    bad_nan[0, 0] = float("nan")  # 将左臂平移 x 分量置为 NaN
    with pytest.raises(ValueError):  # 合成函数遇 NaN 应抛 ValueError
        compose_step_deltas_to_chunk_anchored(bad_nan)  # 调用合成校验 NaN 拒绝
    with pytest.raises(ValueError):  # 分解函数遇 NaN 应抛 ValueError
        s3.decompose_chunk_anchored_to_step_deltas(bad_nan)  # 调用分解校验 NaN 拒绝


def test_base_frame_invariance_all_six_poses(monkeypatch: pytest.MonkeyPatch) -> None:  # 验证 6 组底座位姿下的 SE(3) 跨底座不变性
    dTs_l = [  # 构造 20 步左臂轴角旋转与线性平移增量序列
        s23.delta_se3_from_axis_angle((0.2, -0.4, 0.9), 2.5 * (k + 1), (0.003 * (k + 1), -0.002 * k, 0.001 * k))  # 第 k 步左臂相对位姿增量（度、米）
        for k in range(20)  # 生成 20 个时间步
    ]
    dTs_r = [  # 构造 20 步右臂轴角旋转与线性平移增量序列
        s23.delta_se3_from_axis_angle((-0.3, 0.5, 0.8), -1.8 * (k + 1), (-0.002 * (k + 1), 0.003 * k, -0.001 * k))  # 第 k 步右臂相对位姿增量（度、米）
        for k in range(20)  # 生成 20 个时间步
    ]
    chunk = np.vstack([s3.pack_bimanual_action_20d(dl, 0.035, dr, 0.075) for dl, dr in zip(dTs_l, dTs_r)])  # 打包为 (20, 20) 双臂块锚定动作矩阵
    inv = s3.verify_base_frame_invariance(chunk, urdf_path=s23.DEFAULT_URDF, reference="pad_bbox_center")  # 基于默认 URDF 与夹爪垫中心参考点执行不变性校验
    assert inv["status"] == "PASS"  # 断言全部底座位姿通过不变性测试
    assert inv["num_base_poses"] == 6  # 断言覆盖全部 6 组典型底座位姿
    for c in inv["cases"]:  # 逐一校验每组底座位姿的数值误差
        assert c["status"] == "PASS"  # 断言单组底座位姿状态为 PASS
        assert c["probe_6dir_max_pos_err_m"] < 1e-12  # 断言 6 方向探针位置误差 < 1e-12 m
        assert c["probe_6dir_max_grip_err"] < 1e-12  # 断言 6 方向探针夹爪误差 < 1e-12
        assert c["real_chunk_max_pos_err_m"] < 1e-12  # 断言真实动作块位置误差 < 1e-12 m
        assert c["real_chunk_max_rot_err_deg"] < 1e-10  # 断言真实动作块旋转误差 < 1e-10°
        assert c["real_chunk_max_grip_err"] < 1e-12  # 断言真实动作块夹爪误差 < 1e-12

    orig_rollout = s3_rt.rollout_action_chunk_on_autolife  # 备份原 rollout 函数用于负向变异测试

    def _buggy_swapped_arms_rollout(  # 构造互换左右臂动作块的缺陷 rollout 桩
        T_l0: np.ndarray,  # 左腕初始 4x4 SE(3) 位姿
        T_r0: np.ndarray,  # 右腕初始 4x4 SE(3) 位姿
        actions_20d: np.ndarray,  # 输入的 (H, 20) 双臂动作序列
        **kwargs: object,  # 透传额外关键字参数（如 URDF 与参考点）
    ) -> dict[str, dict[str, object]]:  # 返回双臂 rollout 结果字典
        swapped = np.asarray(actions_20d, dtype=np.float64).copy()  # 转为 float64 副本避免原地改写
        swapped[:, :10], swapped[:, 10:] = swapped[:, 10:].copy(), swapped[:, :10].copy()  # 互换左臂（0:10）与右臂（10:20）动作通道
        # 保留 type: ignore 兼容 kwargs 解包转发给原函数
        return orig_rollout(T_l0, T_r0, swapped, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(s3_rt, "rollout_action_chunk_on_autolife", _buggy_swapped_arms_rollout)  # 注入左右臂动作互换缺陷
    inv_bad = s3.verify_base_frame_invariance(chunk, urdf_path=s23.DEFAULT_URDF, reference="pad_bbox_center")  # 复跑跨底座不变性检查
    assert inv_bad["status"] == "FAIL"  # 断言审计必须检出动作左右臂互换缺陷
    assert any(c["real_chunk_max_pos_err_m"] > 0.01 for c in inv_bad["cases"])  # 断言至少一组用例位置误差超过 1 cm
    monkeypatch.setattr(s3_rt, "rollout_action_chunk_on_autolife", orig_rollout)  # 还原真实 rollout 函数

    def _buggy_swapped_start_wrists_rollout(  # 构造互换初始左右腕位姿的缺陷 rollout 桩
        T_l0: np.ndarray,  # 左腕初始 4x4 SE(3) 位姿
        T_r0: np.ndarray,  # 右腕初始 4x4 SE(3) 位姿
        actions_20d: np.ndarray,  # 输入的 (H, 20) 双臂动作序列
        **kwargs: object,  # 透传额外关键字参数
    ) -> dict[str, dict[str, object]]:  # 返回双臂 rollout 结果字典
        # 故意对调 T_r0 与 T_l0 检验审计能否识别初始腕部颠倒（保留 type: ignore）
        return orig_rollout(T_r0, T_l0, actions_20d, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(s3_rt, "rollout_action_chunk_on_autolife", _buggy_swapped_start_wrists_rollout)  # 注入初始腕位姿互换缺陷
    inv_bad_start = s3.verify_base_frame_invariance(chunk, urdf_path=s23.DEFAULT_URDF, reference="pad_bbox_center")  # 复跑不变性审计
    assert inv_bad_start["status"] == "FAIL"  # 断言审计必须判为 FAIL
    assert any(c["real_chunk_max_pos_err_m"] > 0.1 for c in inv_bad_start["cases"])  # 断言捕获到超过 10 cm 的显著位姿偏差
    monkeypatch.setattr(s3_rt, "rollout_action_chunk_on_autolife", orig_rollout)  # 恢复原 rollout 函数


def test_verify_stage_3_offline_opt_in_strict_paths_and_svg_clearance(tmp_path: Path) -> None:  # 验证离线显式开启、路径缺失严格报错与 SVG 标签防遮挡
    with pytest.raises(FileNotFoundError):  # 即使开启离线模式，显式传入不存在的原始 episode 目录也必须报错
        s3.verify_stage_3_action_alignment(  # 调用 Stage 3 主审计入口
            urdf_path=s23.DEFAULT_URDF,  # 使用默认机器人 URDF
            raw_episode_dir=tmp_path / "missing_raw_ep",  # 不存在的原始 episode 路径
            lerobot_dataset_dir=None,  # 不指定 LeRobot 数据集目录
            allow_offline_synthetic=True,  # 显式允许离线合成（不应吞掉显式坏路径）
        )
    with pytest.raises(FileNotFoundError):  # 显式传入不存在的 LeRobot 数据集目录也必须抛 FileNotFoundError
        s3.verify_stage_3_action_alignment(  # 调用 Stage 3 主审计入口
            urdf_path=s23.DEFAULT_URDF,  # 使用默认机器人 URDF
            raw_episode_dir=None,  # 不指定原始 episode 目录
            lerobot_dataset_dir=tmp_path / "missing_ds",  # 不存在的 LeRobot 数据集路径
            allow_offline_synthetic=True,  # 显式允许离线合成（不应吞掉显式坏路径）
        )
    with pytest.raises(ValueError):  # 未提供任何数据路径且未显式允许离线模式时必须抛 ValueError
        s3.verify_stage_3_action_alignment(  # 调用 Stage 3 主审计入口
            urdf_path=s23.DEFAULT_URDF,  # 使用默认机器人 URDF
            raw_episode_dir=None,  # 无原始 episode 路径
            lerobot_dataset_dir=None,  # 无 LeRobot 数据集路径
        )
    with pytest.raises(FileNotFoundError):  # CLI 传入不存在的原始 episode 路径应抛 FileNotFoundError
        s3.main(["--raw-episode", str(tmp_path / "no_such_ep"), "--skip-rerun", "--out-report", str(tmp_path / "r.json")])  # 触发 CLI 路径校验
    with pytest.raises(FileNotFoundError):  # CLI 传入不存在的 LeRobot 数据集路径应抛 FileNotFoundError
        s3.main(["--lerobot-dataset", str(tmp_path / "no_such_ds"), "--skip-rerun", "--out-report", str(tmp_path / "r.json")])  # 触发 CLI 路径校验

    report = s3.verify_stage_3_action_alignment(  # 显式启用离线合成模式生成完整 Stage 3 审计报告
        urdf_path=s23.DEFAULT_URDF,  # 使用默认机器人 URDF
        raw_episode_dir=None,  # 离线模式不读取原始 episode
        lerobot_dataset_dir=None,  # 离线模式不读取 LeRobot 数据集
        chunk_size=30,  # 设置测试动作分块长度为 30
        allow_offline_synthetic=True,  # 显式开启离线合成
    )
    assert report["overall_status"] == "PASS"  # 断言离线综合审计通过
    assert report["offline_synthetic_mode"] is True  # 断言报告如实标记为离线合成模式
    dumped = json.dumps(report, allow_nan=False)  # 严格序列化并禁止 NaN/Infinity 输出
    assert len(dumped) > 500  # 断言报告包含充足的结构化校验字段

    rc = s3.main(  # 运行 CLI 离线合成模式端到端生成 JSON 报告与 SVG 图
        [
            "--offline-synthetic",  # 显式开启离线合成模式
            "--skip-rerun",  # 跳过 Rerun 可视化录制
            "--chunk-size",  # 指定分块长度参数名
            "20",  # 设置 CLI 分块长度为 20
            "--out-report",  # 指定输出 JSON 报告路径参数名
            str(tmp_path / "offline_report.json"),  # 临时输出报告文件路径
            "--out-svg",  # 指定输出 SVG 证明图路径参数名
            str(tmp_path / "offline_proof.svg"),  # 临时输出 SVG 文件路径
        ]
    )
    assert rc == 0  # 断言 CLI 返回成功退出码 0
    cli_rep = json.loads((tmp_path / "offline_report.json").read_text(encoding="utf-8"))  # 读取 CLI 生成的 JSON 报告
    assert cli_rep["offline_synthetic_mode"] is True  # 断言 CLI 报告包含离线模式标记

    svg_path = s3.generate_stage_3_proof_svg(tmp_path / "proof.svg", report)  # 直接基于报告生成 SVG 证明图
    assert svg_path.is_file()  # 断言 SVG 文件已成功落盘
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))  # 解析 SVG XML 根节点
    assert root.tag.endswith("svg")  # 断言根标签为 svg（兼容命名空间前缀）
    svg_w = float(root.attrib["width"])  # 读取画布宽度（像素）
    svg_h = float(root.attrib["height"])  # 读取画布高度（像素）

    poly_pts: list[tuple[float, float]] = []  # 收集图中所有折线曲线顶点坐标
    for elem in root.iter():  # 遍历 SVG 所有 XML 节点
        if elem.tag.endswith("polyline") and "points" in elem.attrib:  # 筛选带 points 属性的折线元素
            for tok in elem.attrib["points"].split():  # 按空白拆分每个坐标对 token
                px, py = tok.split(",")  # 拆出折线顶点横纵坐标字符串
                poly_pts.append((float(px), float(py)))  # 转为浮点坐标并记录

    text_boxes: list[tuple[float, float, float, float, str]] = []  # 收集所有文本标签的估算包围盒与内容
    for elem in root.iter():  # 遍历 SVG 所有 XML 节点
        if elem.tag.endswith("text") and "x" in elem.attrib and "y" in elem.attrib:  # 筛选带定位坐标的文本元素
            tx = float(elem.attrib["x"])  # 文本基准点横坐标（像素）
            ty = float(elem.attrib["y"])  # 文本基线纵坐标（像素）
            fs = float(elem.attrib.get("font-size", "12"))  # 字号（默认 12 px）
            txt = elem.text or ""  # 提取文本内容（空则置为空串）
            est_w = sum(fs if ord(ch) > 127 else 0.58 * fs for ch in txt)  # 按宽字符 1.0x、ASCII 0.58x 估算文本宽度
            x0, y0, x1, y1 = tx, ty - fs, tx + est_w, ty + 3.0  # 计算文本包围盒（含 3 px 下行余量）
            assert x0 >= 0.0 and x1 <= svg_w and y0 >= 0.0 and y1 <= svg_h, f"Clipped SVG label: {txt!r}"  # 断言标签未超出 SVG 画布边界
            text_boxes.append((x0, y0, x1, y1, txt))  # 存入包围盒列表供后续碰撞检测

    for i in range(len(text_boxes)):  # 两两比对所有文本包围盒并检验曲线净空
        ax0, ay0, ax1, ay1, at = text_boxes[i]  # 取出第 i 个文本标签的包围盒与文本
        for j in range(i + 1, len(text_boxes)):  # 与其后每个文本标签进行重叠判断
            bx0, by0, bx1, by1, bt = text_boxes[j]  # 取出第 j 个文本标签的包围盒与文本
            assert not ((ax0 < bx1) and (ax1 > bx0) and (ay0 < by1) and (ay1 > by0)), (  # 断言两个文本包围盒无交集
                f"Overlapping SVG labels: {at!r} vs {bt!r}"  # 报告发生重叠的标签内容
            )
        if ay0 >= 70.0:  # 跳过顶部标题区，仅对图表主体区标签检查曲线遮挡
            for px, py in poly_pts:  # 遍历全部折线曲线顶点
                assert not ((ax0 - 2.0 <= px <= ax1 + 2.0) and (ay0 - 2.0 <= py <= ay1 + 2.0)), (  # 断言曲线点未落入标签外扩 2 px 净空内
                    f"SVG label intersects curve: {at!r} @ ({px:.1f},{py:.1f})"  # 报告相交标签与冲突坐标
                )


def _write_synthetic_lerobot_dataset(  # 在临时目录生成带可注入变异项的合成 LeRobot v3.0 数据集
    ds_dir: Path,  # 目标数据集根目录路径
    *,  # 以下参数强制以关键字传入
    ep_len: int,  # 单条合成 episode 的帧数
    chunk_size: int,  # 动作分块长度（用于生成块锚定统计量）
    info_overrides: dict[str, object] | None = None,  # 可选覆盖 meta/info.json 顶层字段
    action_feat_overrides: dict[str, object] | None = None,  # 可选覆盖 action 特征定义
    state_feat_overrides: dict[str, object] | None = None,  # 可选覆盖 observation.state 特征定义
    deploy_meta_overrides: dict[str, object] | None = None,  # 可选覆盖部署元数据字段
    stats_meta_overrides: dict[str, object] | None = None,  # 可选覆盖统计信息 _meta 字段
    action_stats_overrides: dict[str, object] | None = None,  # 可选覆盖 action 统计值字段
    info_state_names: list[str] | None = None,  # 可选替换 info.json 中的状态字段名列表
    mutate_actions: object | None = None,  # 可选动作矩阵变异回调函数
) -> Path:  # 返回写入完成的数据集根目录路径
    import pyarrow as pa  # 延迟导入 PyArrow 构造定长列表列
    import pyarrow.parquet as pq  # 延迟导入 Parquet 写入器落盘数据分片

    Tl, gl, Tr, gr = _make_synthetic_trajectory(ep_len)  # 生成双臂合成 SE(3) 位姿与夹爪轨迹
    states = np.empty((ep_len, 20), dtype=np.float32)  # 预分配 (T, 20) float32 状态矩阵
    for t in range(ep_len):  # 逐帧编码左右臂 9D 列优先位姿与绝对夹爪开度
        states[t, 0:9] = s3.se3_to_pose9d_col_major(Tl[t])  # 写入左臂 [x, y, z, r6_col_major]
        states[t, 9] = gl[t]  # 写入左夹爪归一化绝对开度（索引 9）
        states[t, 10:19] = s3.se3_to_pose9d_col_major(Tr[t])  # 写入右臂 [x, y, z, r6_col_major]
        states[t, 19] = gr[t]  # 写入右夹爪归一化绝对开度（索引 19）
    actions = s3.encode_trajectory_step_actions_20d(Tl, gl, Tr, gr).astype(np.float32)  # 编码单步增量动作并转为 float32
    if callable(mutate_actions):  # 若提供了变异回调则对动作副本注入故障
        actions = mutate_actions(actions.copy())  # 在副本上执行动作篡改以模拟数据缺陷

    chunks = [  # 按每帧起点构造所有块锚定动作窗口（尾帧越界重复末帧）
        compose_step_deltas_to_chunk_anchored(actions[[min(t0 + k, ep_len - 1) for k in range(chunk_size)]]).astype(  # 合成为块锚定表示并转为 float32
            np.float32  # 与训练/导出精度保持一致
        )
        for t0 in range(ep_len)  # 遍历 episode 内每一帧作为分块起点
    ]
    flat = np.vstack(chunks).astype(np.float64)  # 展平为 (T*chunk_size, 20) float64 以精确计算统计量

    (ds_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)  # 创建 LeRobot 数据分片目录
    (ds_dir / "meta").mkdir(parents=True, exist_ok=True)  # 创建元数据目录
    tbl = pa.table(  # 构建与 LeRobot v3.0 Schema 对齐的 Arrow 表
        {
            "observation.state": pa.array([row.tolist() for row in states], type=pa.list_(pa.float32(), 20)),  # 20 维定长 float32 状态列
            "action": pa.array([row.tolist() for row in actions], type=pa.list_(pa.float32(), 20)),  # 20 维定长 float32 动作列
            "episode_index": pa.array([0] * ep_len, type=pa.int64()),  # 全部归属 episode 0 的 int64 索引列
            "index": pa.array(list(range(ep_len)), type=pa.int64()),  # 全局连续帧索引列
        }
    )
    pq.write_table(tbl, ds_dir / "data" / "chunk-000" / "file-000.parquet")  # 写入首个 Parquet 数据文件

    state_feat: dict[str, object] = {  # 构造默认 observation.state 特征契约描述
        "dtype": "float32",  # 状态元素精度
        "shape": [20],  # 单帧状态向量维度
        "names": list(info_state_names or STATE_20D_NAMES),  # 状态字段名（支持注入错误列序）
    }
    if state_feat_overrides:  # 按需合并状态特征变异字段
        state_feat.update(state_feat_overrides)  # 覆盖指定键以触发契约不匹配测试
    action_feat: dict[str, object] = {  # 构造默认 action 特征契约描述
        "dtype": "float32",  # 动作元素精度
        "shape": [20],  # 单帧动作向量维度
        "names": list(ACTION_20D_NAMES),  # 标准 20D 动作字段名列表
    }
    if action_feat_overrides:  # 按需合并动作特征变异字段
        action_feat.update(action_feat_overrides)  # 覆盖指定键以触发契约不匹配测试
    info: dict[str, object] = {  # 构造 LeRobot meta/info.json 主元数据
        "codebase_version": "v3.0",  # LeRobot 数据集格式版本
        "fps": 30,  # 采样帧率 30 Hz
        "total_episodes": 1,  # 合成数据集包含 1 条 episode
        "total_frames": ep_len,  # 声明总帧数与实际表格行数一致
        "features": {  # 声明特征字典
            "observation.state": state_feat,  # 挂载状态特征定义
            "action": action_feat,  # 挂载动作特征定义
        },
    }
    if info_overrides:  # 按需合并 info.json 顶层变异字段
        info.update(info_overrides)  # 覆盖指定字段测试元数据一致性校验
    deploy_meta: dict[str, object] = {  # 构造 autolife_deploy_meta.json 部署契约元数据
        "schema_version": "1.0",  # 部署契约版本号
        "action_semantics": EXPECTED_ACTION_SEMANTICS,  # 动作语义标识
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,  # 块锚定动作表示标识
        "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,  # Parquet 中动作存储形式
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,  # 列优先 6D 旋转排列约定
        "state_dim": 20,  # 声明状态维度 20
        "action_dim": 20,  # 声明动作维度 20
        "chunk_size": chunk_size,  # 声明动作分块长度
        "gripper_unit": s3.EXPECTED_GRIPPER_UNIT,  # 1:1 物理米夹爪单位契约
    }
    if deploy_meta_overrides:  # 按需合并部署元数据变异字段
        deploy_meta.update(deploy_meta_overrides)  # 覆盖指定键用于负向契约测试

    stats_meta: dict[str, object] = {  # 构造分块统计文件 _meta 校验头
        "schema": EXPECTED_CHUNK_STATS_SCHEMA,  # 统计 Schema 标识
        "chunk_size": chunk_size,  # 统计所用的分块长度
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,  # 统计对应的动作表示
        "state_dim": 20,  # 状态维度 20
        "action_dim": 20,  # 动作维度 20
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,  # 列优先旋转约定
        "num_segments": 1,  # 统计涵盖的片段数
        "num_state_frames": ep_len,  # 参与统计的状态帧总数
        "num_chunk_action_samples": int(flat.shape[0]),  # 参与统计的展开动作样本总数
    }
    if stats_meta_overrides:  # 按需合并统计头变异字段
        stats_meta.update(stats_meta_overrides)  # 覆盖指定键测试统计头校验

    action_stats: dict[str, object] = {  # 计算展开后块锚定动作的各维精确统计量
        "min": np.min(flat, axis=0).tolist(),  # 每维最小值
        "max": np.max(flat, axis=0).tolist(),  # 每维最大值
        "mean": np.mean(flat, axis=0).tolist(),  # 每维均值
        "std": np.std(flat, axis=0).tolist(),  # 每维总体标准差
        "count": [int(flat.shape[0])],  # 样本计数数组
        "q01": np.quantile(flat, 0.01, axis=0).tolist(),  # 每维 1% 分位数
        "q99": np.quantile(flat, 0.99, axis=0).tolist(),  # 每维 99% 分位数
    }
    if action_stats_overrides:  # 按需合并动作统计值变异字段
        action_stats.update(action_stats_overrides)  # 覆盖指定键用于统计重算负向测试
    chunk_stats = {  # 组装完整统计文件 JSON 对象
        "action": action_stats,  # 写入动作统计字典
        "_meta": stats_meta,  # 写入统计元信息头
    }
    (ds_dir / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")  # 写出 meta/info.json
    (ds_dir / "meta" / "autolife_deploy_meta.json").write_text(json.dumps(deploy_meta), encoding="utf-8")  # 写出部署契约元数据文件
    (ds_dir / "meta" / "pi05_chunk_anchored_stats.json").write_text(json.dumps(chunk_stats), encoding="utf-8")  # 写出块锚定统计文件
    return ds_dir  # 返回生成的合成数据集目录


def test_dataset_manifest_gripper_alignment_and_short_horizons(tmp_path: Path) -> None:  # 验证数据集清单契约、夹爪对齐、短时域与隔离加载回归
    pytest.importorskip("pyarrow")  # 环境缺失 pyarrow 时跳过该数据集测试
    for ep_len, cs in ((30, 50), (140, 50), (200, 20)):  # 覆盖 ep_len < chunk_size、常规及长轨迹三组长度组合
        ds_ok = _write_synthetic_lerobot_dataset(tmp_path / f"ok_{ep_len}_{cs}", ep_len=ep_len, chunk_size=cs)  # 生成合法合成数据集
        res = s3.verify_lerobot_dataset_and_cross_contracts(ds_ok)  # 运行清单与跨模块契约校验
        assert res["status"] == "PASS", f"Failed for ep_len={ep_len}, chunk_size={cs}: {res}"  # 断言该组合整体通过
        assert res["manifest_contract_passed"] is True  # 断言元数据清单契约通过
        assert res["chunk_stats_recompute_passed"] is True  # 断言分块统计量重算一致
        assert res["stage5_safety_adapter_parity"]["resolved_module_file"] == str(  # 断言默认解析到本仓 robot_safety 包入口
            (EXP_ROOT / "robot_ops" / "robot_safety" / "__init__.py").resolve()  # 本仓 robot_ops/robot_safety/__init__.py 规范化绝对路径
        )
        assert res["episodes"][0]["action_vs_next_state_gripper_max_err"] < 1e-6  # 断言动作夹爪与下一帧状态夹爪误差 < 1e-6
        assert res["episodes"][0]["inter_arm_closure_max_pos_err_m"] < 1e-4  # 断言双臂相对闭合位置误差 < 0.1 mm
        assert res["episodes"][0]["inter_arm_closure_max_rot_err_deg"] < 1e-2  # 断言双臂相对闭合姿态误差 < 0.01°

    # P1-02 回归：传入非安全包文件（如 README.md）必须抛 ValueError；外部副本必须同时隔离 se3_math/ 与 robot_safety/
    ds_p102 = _write_synthetic_lerobot_dataset(tmp_path / "p102_ds", ep_len=30, chunk_size=15)  # 构造 P1-02 回归测试共用数据集
    with pytest.raises(ValueError, match="Invalid robot safety path"):  # 传入非法安全包路径应抛带提示的 ValueError
        s3.verify_lerobot_dataset_and_cross_contracts(  # 调用跨契约验证触发路径校验
            ds_p102, pika_exporter_path=None, robot_safety_path=EXP_ROOT / "README.md"  # 故意将 README.md 冒充安全模块路径
        )
    orig_rs_mod = sys.modules.get("robot_safety")
    orig_se3_mod = sys.modules.get("se3_math")
    orig_sys_path = list(sys.path)
    safety_dep_pkgs = (
        ("core/se3_math", "se3_math"),
        ("core/rigid_body", "rigid_body"),
        ("core/relative_pose", "relative_pose"),
        ("embodiment/embodiment_specs", "embodiment_specs"),
        ("embodiment/device_connect", "device_connect"),
        ("embodiment/gripper_mapping", "gripper_mapping"),
        ("policy/policy_contract", "policy_contract"),
        ("robot_ops/robot_safety", "robot_safety"),
    )

    ext_full_root = tmp_path / "ext_repo_full"
    for src_rel, pkg in safety_dep_pkgs:
        shutil.copytree(
            EXP_ROOT / src_rel,
            ext_full_root / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "tests"),
        )
    res_ext = s3.verify_lerobot_dataset_and_cross_contracts(
        ds_p102, pika_exporter_path=None, robot_safety_path=ext_full_root / "robot_safety" / "safe_executor.py"
    )
    assert res_ext["status"] == "PASS"
    assert res_ext["stage5_safety_adapter_parity"]["resolved_module_file"] == str(
        (ext_full_root / "robot_safety" / "__init__.py").resolve()
    )
    assert sys.modules.get("robot_safety") is orig_rs_mod
    assert sys.modules.get("se3_math") is orig_se3_mod
    assert sys.path == orig_sys_path

    ext_no_se3 = tmp_path / "ext_repo_no_se3"
    for src_rel, pkg in safety_dep_pkgs:
        if pkg != "se3_math":
            shutil.copytree(
                EXP_ROOT / src_rel,
                ext_no_se3 / pkg,
                ignore=shutil.ignore_patterns("__pycache__", "tests"),
            )
    with pytest.raises(ModuleNotFoundError, match="se3_math"):
        s3.verify_lerobot_dataset_and_cross_contracts(
            ds_p102, pika_exporter_path=None, robot_safety_path=ext_no_se3 / "robot_safety" / "safe_executor.py"
        )
    assert sys.modules.get("robot_safety") is orig_rs_mod
    assert sys.modules.get("se3_math") is orig_se3_mod
    assert sys.path == orig_sys_path

    ext_bad_se3 = tmp_path / "ext_repo_bad_se3"
    (ext_bad_se3 / "se3_math").mkdir(parents=True)
    (ext_bad_se3 / "se3_math" / "__init__.py").write_text("", encoding="utf-8")
    (ext_bad_se3 / "se3_math" / "quaternion.py").write_text("# incompatible stub\n", encoding="utf-8")
    (ext_bad_se3 / "se3_math" / "piecewise_linear.py").write_text("# incompatible stub\n", encoding="utf-8")
    for src_rel, pkg in safety_dep_pkgs:
        if pkg != "se3_math":
            shutil.copytree(
                EXP_ROOT / src_rel,
                ext_bad_se3 / pkg,
                ignore=shutil.ignore_patterns("__pycache__", "tests"),
            )
    with pytest.raises(ImportError):
        s3.verify_lerobot_dataset_and_cross_contracts(
            ds_p102, pika_exporter_path=None, robot_safety_path=ext_bad_se3 / "robot_safety" / "safe_executor.py"
        )
    assert sys.modules.get("robot_safety") is orig_rs_mod
    assert sys.modules.get("se3_math") is orig_se3_mod
    assert sys.path == orig_sys_path

    bad_manifest_cases: list[tuple[str, dict[str, object]]] = [  # 枚举 15 类元数据清单契约负向变异用例
        ("bad_semantics", {"deploy_meta_overrides": {"action_semantics": "raw_world_20d"}}),  # 错误的动作语义标识
        ("bad_gripper_unit", {"deploy_meta_overrides": {"gripper_unit": "normalized_01"}}),  # 旧版归一化夹爪单位被拒
        ("bad_deploy_rep", {"deploy_meta_overrides": {"action_chunk_representation": "step_delta"}}),  # 部署元数据分块表示不匹配
        ("bad_storage", {"deploy_meta_overrides": {"parquet_action_storage": "chunk_anchored_se3"}}),  # Parquet 动作存储格式不匹配
        ("bad_deploy_rot6d", {"deploy_meta_overrides": {"rotation_6d_order": "row_major_r00_r01_r02_r10_r11_r12"}}),  # 部署元数据误标为行优先 rot6d
        ("bad_stats_rep", {"stats_meta_overrides": {"action_chunk_representation": "step_delta"}}),  # 统计头分块表示不匹配
        ("bad_stats_rot6d", {"stats_meta_overrides": {"rotation_6d_order": "row_major_r00_r01_r02_r10_r11_r12"}}),  # 统计头误标为行优先 rot6d
        ("bad_stats_cs", {"stats_meta_overrides": {"chunk_size": 25}}),  # 统计头 chunk_size 与部署元数据 15 冲突
        ("bad_action_dtype", {"action_feat_overrides": {"dtype": "int64"}}),  # 动作特征 dtype 非 float32
        ("bad_state_dtype", {"state_feat_overrides": {"dtype": "int64"}}),  # 状态特征 dtype 非 float32
        ("bad_total_frames", {"info_overrides": {"total_frames": 999}}),  # 声明总帧数与实际 Parquet 行数不符
        ("bad_total_episodes", {"info_overrides": {"total_episodes": 9}}),  # 声明总 episode 数与实际不符
        ("null_action_names", {"action_feat_overrides": {"names": None}}),  # 动作字段名缺失为 None
        ("null_state_names", {"state_feat_overrides": {"names": None}}),  # 状态字段名缺失为 None
        (  # info.json 状态字段名被篡改为行优先旋转元素命名
            "bad_info_state_row_major",  # 用例标签名
            {
                "info_state_names": [  # 覆盖为错误的行优先 [r00,r01,r02,r10,r11,r12] 列名
                    "left_x", "left_y", "left_z", "left_r00", "left_r01", "left_r02",  # 左臂位置与旋转矩阵第 1 行
                    "left_r10", "left_r11", "left_r12", "left_gripper",  # 左臂旋转矩阵第 2 行与左夹爪
                    "right_x", "right_y", "right_z", "right_r00", "right_r01", "right_r02",  # 右臂位置与旋转矩阵第 1 行
                    "right_r10", "right_r11", "right_r12", "right_gripper",  # 右臂旋转矩阵第 2 行与右夹爪
                ]
            },
        ),
    ]
    for tag, kwargs in bad_manifest_cases:  # 逐项执行元数据契约变异负向断言
        # 动态解包 kwargs 传给辅助函数（保留 type: ignore）
        ds_bad = _write_synthetic_lerobot_dataset(tmp_path / tag, ep_len=30, chunk_size=15, **kwargs)  # type: ignore[arg-type]
        res_bad = s3.verify_lerobot_dataset_and_cross_contracts(  # 对变异数据集执行校验（关闭外部模块）
            ds_bad, pika_exporter_path=None, robot_safety_path=None  # 仅验证数据集清单契约
        )
        assert res_bad["status"] == "FAIL", f"Mutation {tag} unexpectedly passed!"  # 断言每项变异都必须被检出为 FAIL
        assert res_bad["manifest_contract_passed"] is False  # 断言清单契约标记为未通过
        assert len(res_bad["manifest_mismatches"]) >= 1  # 断言至少记录一条明确的不匹配明细
        json.dumps(res_bad, allow_nan=False)  # 确认失败报告仍可严格 JSON 序列化

    def _swap_pose_cols(a: np.ndarray) -> np.ndarray:  # 构造互换左右臂 9D 位姿列的变异函数
        a[:, 0:9], a[:, 10:19] = a[:, 10:19].copy(), a[:, 0:9].copy()  # 对调左臂（0:9）与右臂（10:19）位姿通道
        return a  # 返回篡改后的动作矩阵

    ds_swap_pose = _write_synthetic_lerobot_dataset(  # 生成左右臂位姿被对调的变异数据集
        tmp_path / "swap_pose_cols", ep_len=30, chunk_size=15, mutate_actions=_swap_pose_cols  # 注入位姿对调回调
    )
    res_swap_pose = s3.verify_lerobot_dataset_and_cross_contracts(  # 执行数据集跨契约验证
        ds_swap_pose, pika_exporter_path=None, robot_safety_path=None  # 聚焦数据集内部闭环检验
    )
    assert res_swap_pose["status"] == "FAIL"  # 断言左右臂位姿互换必须判 FAIL
    assert res_swap_pose["episodes"][0]["inter_arm_closure_max_pos_err_m"] > 1e-3  # 断言双臂闭环位置误差突破 1 mm
    assert res_swap_pose["episodes"][0]["inter_arm_closure_max_rot_err_deg"] > 0.1  # 断言双臂闭环姿态误差突破 0.1°

    def _swap_left_g(a: np.ndarray) -> np.ndarray:  # 构造交换两帧左夹爪目标的变异函数
        a[5, 9], a[20, 9] = a[20, 9], a[5, 9]  # 对调第 5 帧与第 20 帧的左夹爪值（列 9）
        return a  # 返回篡改后的动作矩阵

    ds_swap = _write_synthetic_lerobot_dataset(  # 生成左夹爪错位的数据集
        tmp_path / "swap_grip", ep_len=30, chunk_size=15, mutate_actions=_swap_left_g  # 注入夹爪对调回调
    )
    res_swap = s3.verify_lerobot_dataset_and_cross_contracts(  # 执行数据集校验
        ds_swap, pika_exporter_path=None, robot_safety_path=None  # 聚焦夹爪与下一帧状态对齐检验
    )
    assert res_swap["status"] == "FAIL"  # 断言夹爪错位必须判 FAIL
    assert res_swap["episodes"][0]["action_vs_next_state_gripper_max_err"] > 0.008  # 断言捕获到超过 8 mm 的夹爪误差

    def _corrupt_tail_g(a: np.ndarray) -> np.ndarray:  # 构造篡改末帧右夹爪目标的变异函数
        a[-1, 19] = 0.090 - a[-1, 19]  # 翻转末帧右夹爪物理米开度（列 19）检验边界检查
        return a  # 返回篡改后的动作矩阵

    ds_tail = _write_synthetic_lerobot_dataset(  # 生成末帧右夹爪损坏的数据集
        tmp_path / "tail_grip", ep_len=30, chunk_size=15, mutate_actions=_corrupt_tail_g  # 注入末帧夹爪变异回调
    )
    res_tail = s3.verify_lerobot_dataset_and_cross_contracts(  # 执行数据集校验
        ds_tail, pika_exporter_path=None, robot_safety_path=None  # 聚焦末帧边界对齐校验
    )
    assert res_tail["status"] == "FAIL"  # 断言末帧夹爪损坏必须判 FAIL
    assert res_tail["episodes"][0]["action_vs_next_state_gripper_max_err"] > 0.01  # 断言末帧夹爪误差 (>10 mm) 被显著检出

    bad_stats_cases: list[tuple[str, dict[str, object]]] = [  # 枚举 5 类分块统计信息负向变异用例
        ("nan_std", {"action_stats_overrides": {"std": [float("nan")] + [0.01] * 19}}),  # 标准差首维含 NaN
        ("short_std_19", {"action_stats_overrides": {"std": [0.01] * 19}}),  # 标准差数组长度仅 19（少于 20）
        ("bad_count", {"action_stats_overrides": {"count": [9999]}}),  # 样本计数 count 与实际不符
        ("bad_num_samples", {"stats_meta_overrides": {"num_chunk_action_samples": 9999}}),  # 元信息样本总数与实际不符
        ("perturbed_mean", {"action_stats_overrides": {"mean": [0.5] * 20}}),  # 均值被人为扰动为全 0.5
    ]
    for tag, kwargs in bad_stats_cases:  # 逐项执行统计文件负向变异断言
        # 动态解包 kwargs 传给辅助函数（保留 type: ignore）
        ds_bs = _write_synthetic_lerobot_dataset(tmp_path / tag, ep_len=30, chunk_size=15, **kwargs)  # type: ignore[arg-type]
        res_bs = s3.verify_lerobot_dataset_and_cross_contracts(  # 对统计变异数据集执行重算比对
            ds_bs, pika_exporter_path=None, robot_safety_path=None  # 聚焦统计量重算一致性检验
        )
        assert res_bs["status"] == "FAIL", f"Stats mutation {tag} unexpectedly passed!"  # 断言统计变异必须判 FAIL
        assert res_bs["chunk_stats_recompute_passed"] is False  # 断言统计重算标记为失败
        assert len(res_bs["chunk_stats_mismatches"]) >= 1  # 断言记录至少一条统计不匹配详情
        json.dumps(res_bs, allow_nan=False)  # 确保含 NaN 变异的失败报告仍可无 NaN 严格序列化


def test_real_lerobot_dataset_and_cross_contracts_when_available() -> None:  # 在本机存在导出数据集时验证真实数据与跨模块契约
    pytest.importorskip("pyarrow")  # 缺少 pyarrow 依赖时跳过
    if not s3.DEFAULT_LEROBOT_DATASET.is_dir():  # 默认真实 LeRobot 数据集目录不存在时
        pytest.skip("Exported LeRobot dataset not present")  # 跳过真实数据集测试避免无数据环境误报
    res = s3.verify_lerobot_dataset_and_cross_contracts(s3.DEFAULT_LEROBOT_DATASET)  # 执行真实数据集与跨模块全量校验
    assert res["status"] == "PASS"  # 断言整体状态 PASS
    assert res["action_schema_matches_20d"] is True  # 断言动作 Schema 严格匹配 20D 约定
    assert res["manifest_contract_passed"] is True  # 断言清单契约通过
    assert res["manifest_mismatches"] == []  # 断言清单无任何不匹配项
    assert res["chunk_stats_recompute_passed"] is True  # 断言分块统计量重算通过
    assert res["chunk_stats_mismatches"] == []  # 断言统计重算无任何偏差项
    assert res["pika_exporter_parity"]["status"] == "PASS"  # 断言与 pika 导出器约定一致
    assert res["stage5_safety_adapter_parity"]["status"] == "PASS"  # 断言与 Stage 5 安全适配器接口一致
    for ep in res["episodes"]:  # 逐 episode 断言物理与对齐误差阈值
        assert ep["action_vs_next_state_gripper_max_err"] < 1e-6  # 夹爪指令与次帧状态误差 < 1e-6
        assert ep["inter_arm_closure_max_pos_err_m"] < 1e-4  # 双臂相对闭环位置误差 < 0.1 mm
        assert ep["inter_arm_closure_max_rot_err_deg"] < 1e-2  # 双臂相对闭环旋转误差 < 0.01°


def test_generate_stage_3_rerun_when_installed(tmp_path: Path) -> None:  # 在安装 rerun 且存在真实数据集时验证 .rrd 可视化导出
    pytest.importorskip("rerun")  # 未安装 rerun 时跳过
    pytest.importorskip("pyarrow")  # 未安装 pyarrow 时跳过
    if not s3.DEFAULT_LEROBOT_DATASET.is_dir():  # 默认真实 LeRobot 数据集目录不存在时
        pytest.skip("Exported LeRobot dataset not present")  # 跳过 Rerun 录制测试
    info = s3.generate_stage_3_rerun(  # 生成抽稀后的 Stage 3 Rerun 证明录制文件
        tmp_path / "mini_s3.rrd",  # 临时输出 .rrd 文件路径
        dataset_dir=s3.DEFAULT_LEROBOT_DATASET,  # 输入默认真实数据集目录
        episode_index=0,  # 仅录制第 0 条 episode
        stride=60,  # 每 60 帧采样 1 帧以缩短测试耗时
        include_video=False,  # 关闭视频流减小临时文件体积
    )
    assert Path(info["rrd_path"]).is_file()  # 断言生成的 .rrd 文件存在
    assert info["logged_frames"] >= 10  # 断言至少写入 10 个采样帧
    assert info["chunk_vs_step_max_diff_um"] < 1e-3  # 断言块锚定与单步轨迹最大差异 < 0.001 μm
