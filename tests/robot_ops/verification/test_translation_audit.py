#!/usr/bin/env python3
"""Stage 2.2 自动化单元测试与回归测试：AutoLife 310 URDF+STL 平移提取、Pika 驱动核验与 3D 定点旋转标定。"""

from __future__ import annotations  # 启用延迟类型注解求值

import json  # 读写 JSON 报告与夹具文件
import math  # 提供三角函数与角度弧度换算
from pathlib import Path  # 处理跨平台文件路径对象
import subprocess  # 调用子进程执行 CLI 端到端测试
import sys  # 获取当前 Python 解释器路径及注入模拟模块
import types  # 动态构造模拟 ROS2 模块与消息命名空间
from typing import Any  # 声明泛型/动态类型注解

import numpy as np  # 数值数组与线性代数运算
import pytest  # 测试断言与夹具（tmp_path/monkeypatch）

from device_connect import pika_ros2_capture as live_cap
from spatial_calibration import pivot_cli as cap_cli
from verification.paths import EXP_ROOT
from verification.stage_audits import orientation_cli as s21, translation_cli as s22


def test_autolife_urdf_stl_translation_precision_and_symmetry() -> None:
    res = s22.compute_autolife_translation_offsets()
    assert res["sha256_all_matched"] is True
    assert res["left_right_symmetric_within_0_5mm"] is True
    assert res["left_right_diff_mm"] < 0.25

    for side in ("left", "right"):
        arm = res["arms"][side]
        tw = np.asarray(arm["t_wrist_from_tool_m"]) * 1000.0
        tc = np.asarray(arm["t_in_tool_dirs_m"]) * 1000.0
        assert abs(tw[0] - 229.08) < 0.05
        assert abs(tw[1]) < 0.25
        assert abs(tw[2] - (-30.35)) < 0.05
        assert np.allclose(s21.R_AUTOLIFE_FROM_CANONICAL.T @ tw, tc, atol=1e-9)
        assert abs(arm["closed_state"]["residual_gap_mm"]) < 1e-3
        assert abs(arm["contact_pad_geometry"]["length_x_mm"] - 25.0) < 0.05
        assert abs(arm["contact_pad_geometry"]["area_per_finger_mm2"] - 463.29) < 0.5
        assert abs(arm["references"]["pad_bbox_center"]["setback_from_distal_tip_mm"] - 12.5) < 0.02
        xs = [pt["pad_bbox_x_mm"] for pt in arm["opening_curve"]]
        assert abs(xs[1] - xs[0]) < 0.15
        assert all(xs[i] > xs[i + 1] for i in range(1, len(xs) - 1))
        assert abs(arm["open_max_state"]["x_retraction_vs_closed_mm"] - (-18.089)) < 0.05
        assert abs(arm["lever_arm_90deg_yaw_error_if_ignored_mm"]["ignore_lateral_eccentricity_only"] - 42.92) < 0.05


def test_pika_driver_binary_constants_verified() -> None:  # 验证 Pika 驱动二进制中的平移常量与乘法顺序检查逻辑
    info = s22.inspect_pika_driver_offset()  # 读取并核验 Pika 驱动二进制偏置信息
    assert info["binary_exists"] is True  # 断言目标驱动二进制文件存在
    assert info["constants_verified_in_binary"] is True  # 断言二进制中平移常量校验通过
    assert info["multiplication_order_verified_in_binary"] is True  # 断言二进制中位姿乘法顺序校验通过
    assert info["expected_trans_m"] == [0.172, 0.0, -0.076]  # 断言预期驱动平移常量为 [0.172, 0.0, -0.076] m
    assert info["pika_linear_rail_x_retraction_mm"] == 0.0  # 断言 Pika 直线导轨夹爪无 X 向后退量（0.0 mm）
    good_asm = (  # 构造乘法顺序符合预期的反汇编片段
        "lea 0x480(%rax),%rbx\nlea 0x400(%rax),%rdx\nmov %rdx,%rsi\ncall ::operator*<\n"  # 先加载两偏移并传入 %rdx（0x400）作为左乘数 %rsi
        "mov %rbx,%rdx\ncall ::operator*<\n"  # 再传入 %rbx（0x480）作为右乘数 %rdx
    )
    reversed_asm = (  # 构造乘法顺序被反转的反汇编片段
        "lea 0x480(%rax),%rbx\nlea 0x400(%rax),%rdx\nmov %rbx,%rsi\ncall ::operator*<\n"  # 错误地先传入 %rbx（0x480）作为 %rsi
        "mov %rdx,%rdx\ncall ::operator*<\n"  # 随后再调用一次乘法运算符
    )
    assert s22._verify_publish_pose_mul_order(good_asm) is True  # 断言正确反汇编顺序通过校验
    assert s22._verify_publish_pose_mul_order(reversed_asm) is False  # 断言反转反汇编顺序被拒绝


def test_pivot_calibration_exact_noiseless_recovery_and_setback() -> None:  # 验证无噪声定点旋转标定能精确恢复偏置并扣减后退量
    t_true = np.array([0.0213, -0.0047, 0.0089], dtype=np.float64)  # 设定真实指尖在驱动坐标系下的平移向量（m）
    p_pivot = np.array([-0.32, 0.61, 1.12], dtype=np.float64)  # 设定世界系下固定支点的三维坐标（m）
    n = 120  # 设置合成采样帧数
    ts = np.linspace(0.0, 6.0, n)  # 生成 0 到 6 s 均匀递增的时间戳数组
    rots = np.array(  # 按三轴正余弦激励轨迹生成旋转矩阵序列
        [
            s21.rpy_to_rotmat(  # 将欧拉角（rad）转换为 3x3 旋转矩阵
                math.radians(30.0 * math.sin(1.1 * t)),  # 横滚角：幅值 30 度
                math.radians(25.0 * math.cos(0.8 * t)),  # 俯仰角：幅值 25 度
                math.radians(35.0 * math.sin(0.6 * t + 0.5)),  # 偏航角：幅值 35 度且带初相 0.5 rad
            )
            for t in ts  # 遍历每一帧时间戳
        ]
    )
    pos = np.array([p_pivot - R @ t_true for R in rots])  # 由固定支点方程反算各帧驱动原点位置（m）

    res = s22.solve_pivot_calibration(
        pos, rots, timestamps=ts, reference_name="pad_bbox_center", setback_m=0.0125
    )
    assert res["status"] == "PASS"
    assert res["observable_3axis"] is True
    assert np.allclose(res["t_body_from_pivot_m"], t_true, atol=1e-12)
    assert np.allclose(res["t_body_from_reference_m"], t_true - np.array([0.0125, 0.0, 0.0]), atol=1e-12)
    assert np.allclose(res["p_pivot_world_m"], p_pivot, atol=1e-12)
    assert res["residuals_mm"]["rms"] < 1e-9
    assert res["stability_mm"]["chronological_pivot_slip"] < 1e-9


def test_pivot_calibration_robust_to_25_percent_gross_jumps() -> None:
    res, _, _ = s22.run_synthetic_pivot_benchmark(
        true_residual_m=(0.0185, -0.0024, -0.0072),
        n_frames=320,
        pos_noise_std_m=0.0004,
        rot_noise_std_deg=0.15,
        outlier_fraction=0.25,
        seed=7,
    )
    assert res["estimation_error_mm"] < 0.5
    assert res["residuals_mm"]["rms"] < 1.5
    assert 0.70 <= res["inlier_ratio"] <= 0.78
    assert res["raw_origin_scatter_mm"]["reduction_factor"] > 5.0


def test_pivot_calibration_rejects_1axis_degeneracy_and_hand_slip() -> None:  # 验证标定器能拒绝单轴退化与手持滑移数据
    t_true = np.array([0.020, 0.005, -0.010], dtype=np.float64)  # 设定真实平移偏置（m）
    p_pivot = np.array([0.4, 0.2, 0.8], dtype=np.float64)  # 设定初始支点位置（m）
    n = 100  # 设定采样帧数
    ts = np.linspace(0.0, 5.0, n)  # 生成 0 到 5 s 均匀时间戳

    rots_1d = np.array([s21.rpy_to_rotmat(0.0, 0.0, math.radians(40.0 * math.sin(t))) for t in ts])  # 构造仅偏航角变化的单轴退化旋转序列
    pos_1d = np.array([p_pivot - R @ t_true for R in rots_1d])  # 计算对应的驱动原点位置序列
    res_1d = s22.solve_pivot_calibration(pos_1d, rots_1d, timestamps=ts)  # 对单轴退化数据执行标定
    assert res_1d["observable_3axis"] is False  # 断言三轴可观性判定为 False
    assert res_1d["excitation_eigvals"][2] < 1e-9  # 断言最小激励特征值趋近于零
    assert res_1d["status"] == "FAIL"  # 断言标定判定为 FAIL

    rots_3d = np.array(  # 构造激励充分的三轴旋转序列
        [
            s21.rpy_to_rotmat(  # 生成当前时刻旋转矩阵
                math.radians(30.0 * math.sin(1.2 * t)),  # 横滚角激励（度转弧度）
                math.radians(25.0 * math.cos(0.9 * t)),  # 俯仰角激励（度转弧度）
                math.radians(35.0 * math.sin(0.7 * t)),  # 偏航角激励（度转弧度）
            )
            for t in ts  # 遍历所有时间戳
        ]
    )
    pos_slip = np.empty((n, 3), dtype=np.float64)  # 预分配注入滑移后的位置数组
    for i, R in enumerate(rots_3d):  # 遍历帧索引与旋转矩阵
        c = p_pivot if i < n // 2 else p_pivot + np.array([0.008, 0.0, 0.0])  # 后半段将支点沿 X 阶跃平移 8 mm 模拟滑移
        pos_slip[i] = c - R @ t_true  # 计算当前帧带滑移的驱动原点位置
    res_slip = s22.solve_pivot_calibration(pos_slip, rots_3d, timestamps=ts)  # 对阶跃滑移数据执行标定
    assert res_slip["stability_mm"]["chronological_pivot_slip"] > 4.0  # 断言检测到大于 4.0 mm 的时序支点滑移
    assert res_slip["status"] == "FAIL"  # 断言滑移场景判定为 FAIL

    res_clean20, pos20, rot20 = s22.run_synthetic_pivot_benchmark(n_frames=20, outlier_fraction=0.0, seed=42)  # 生成 20 帧无外点最小样本基准
    assert res_clean20["status"] == "PASS" and res_clean20["stability_mm"]["slip_window_count"] == 5  # 断言 20 帧洁净数据通过且滑移窗口数为 5
    pos20_tri = pos20.copy()  # 复制 20 帧位置以注入三角波漂移
    pos20_tri[:, 1] += 0.005 * (1.0 - np.abs(np.linspace(-1.0, 1.0, 20)))  # 在 Y 轴叠加峰值 5 mm 的对称三角波偏移
    res20_tri = s22.solve_pivot_calibration(pos20_tri, rot20)  # 对 20 帧三角漂移数据执行标定
    assert res20_tri["stability_mm"]["chronological_pivot_slip"] > 2.0  # 断言检测到大于 2.0 mm 的支点滑移
    assert res20_tri["status"] != "PASS"  # 断言 20 帧漂移数据未通过标定

    _, pos360, rot360 = s22.run_synthetic_pivot_benchmark(n_frames=360, outlier_fraction=0.0, seed=42)  # 生成 360 帧无外点长序列基准
    pos360_tri = pos360.copy()  # 复制 360 帧位置以注入三角波漂移
    pos360_tri[:, 1] += 0.005 * (1.0 - np.abs(np.linspace(-1.0, 1.0, 360)))  # 在 Y 轴叠加峰值 5 mm 的对称三角波偏移
    res360_tri = s22.solve_pivot_calibration(pos360_tri, rot360)  # 对 360 帧三角漂移数据执行标定
    assert res360_tri["stability_mm"]["slip_window_count"] == 6  # 断言长序列滑移检测窗口数为 6
    assert res360_tri["stability_mm"]["chronological_pivot_slip"] > 2.5  # 断言检测到大于 2.5 mm 的支点滑移
    assert res360_tri["status"] == "FAIL"  # 断言 360 帧漂移数据判定为 FAIL


def test_pivot_calibration_invalid_inputs_fail_fast(tmp_path: Path) -> None:  # 验证非法输入数据在求解与加载阶段均快速失败
    good_pos = np.zeros((25, 3), dtype=np.float64)  # 构造 25 帧合法零位置数组
    good_rot = np.repeat(np.eye(3)[None, :, :], 25, axis=0)  # 构造 25 帧单位旋转矩阵数组
    with pytest.raises(ValueError):  # 预期帧数过少时抛出 ValueError
        s22.solve_pivot_calibration(good_pos[:5], good_rot[:5])  # 仅传入 5 帧数据触发最小帧数校验
    bad_rot = good_rot.copy()  # 复制合法旋转矩阵以注入异常
    bad_rot[0] = np.diag([1.0, 1.0, -1.0])  # 将首帧改为行列式为 -1 的镜像矩阵
    with pytest.raises(ValueError):  # 预期非 SO(3) 矩阵触发 ValueError
        s22.solve_pivot_calibration(good_pos, bad_rot)  # 传入含反射矩阵的旋转序列
    bad_pos = good_pos.copy()  # 复制合法位置以注入 NaN
    bad_pos[3, 1] = float("nan")  # 将第 4 帧 Y 坐标设为 NaN
    with pytest.raises(ValueError):  # 预期含 NaN 位置触发 ValueError
        s22.solve_pivot_calibration(bad_pos, good_rot)  # 传入含 NaN 的位置序列
    ts_bad = np.linspace(0.0, 1.0, 25)  # 生成 25 帧递增时间戳
    ts_bad[10] = ts_bad[9] - 0.1  # 令第 11 帧时间戳回退以破坏单调性
    with pytest.raises(ValueError):  # 预期时间戳倒退触发 ValueError
        s22.solve_pivot_calibration(good_pos, good_rot, timestamps=ts_bad)  # 传入非单调时间戳序列
    bool_json = tmp_path / "bool_pos.json"  # 准备含布尔位置字段的 JSON 路径
    bool_json.write_text(  # 写入布尔位置夹具文件
        json.dumps({"poses": [{"t": 0.0, "position": [False, False, False], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}]}),  # 使用布尔值伪装位置数值
        encoding="utf-8",  # 指定 UTF-8 编码
    )
    with pytest.raises(ValueError):  # 预期拒绝布尔类型位置坐标
        s22.load_pivot_capture_with_metadata(bool_json)  # 调用带元数据加载函数
    bool_ts_json = tmp_path / "bool_ts.json"  # 准备含布尔时间戳字段的 JSON 路径
    bool_ts_json.write_text(  # 写入布尔时间戳夹具文件
        json.dumps({"poses": [{"t": True, "position": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}]}),  # 使用布尔值 True 伪装时间戳
        encoding="utf-8",  # 指定 UTF-8 编码
    )
    with pytest.raises(ValueError):  # 预期拒绝布尔类型时间戳
        s22.load_pivot_capture_with_metadata(bool_ts_json)  # 调用带元数据加载函数
    bad_dir = tmp_path / "bad_pose_dir"  # 准备含非法位姿 JSON 的目录路径
    bad_dir.mkdir()  # 创建临时位姿目录
    (bad_dir / "1797600000.0.json").write_text(  # 写入单帧位姿 JSON 文件
        json.dumps({"x": False, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}),  # 将 x 设为布尔值 False
        encoding="utf-8",  # 指定 UTF-8 编码
    )
    with pytest.raises(ValueError):
        s22.load_pose_dir(bad_dir)


def test_calibrate_pika_pivot_cli_pose_dir_and_json_roundtrip(tmp_path: Path) -> None:
    cli = EXP_ROOT / "core" / "spatial_calibration" / "pivot_cli.py"
    t_true = np.array([0.015, -0.003, 0.006], dtype=np.float64)  # 设定真实指尖偏置向量（m）
    p_pivot = np.array([0.5, 0.1, 0.9], dtype=np.float64)  # 设定固定支点世界坐标（m）
    pose_dir = tmp_path / "pika_l"  # 准备左侧位姿目录路径
    pose_dir.mkdir()  # 创建临时位姿目录
    json_records = []  # 收集用于 JSON 文件的位姿记录列表
    for i in range(60):  # 生成 60 帧三轴激励位姿
        tau = i * 0.05  # 按 20 Hz（0.05 s 步长）推进相对时间
        r, p, y = 0.5 * math.sin(1.2 * tau), 0.45 * math.cos(0.9 * tau), 0.6 * math.sin(0.7 * tau + 0.4)  # 生成三轴欧拉角（rad）
        R = s21.rpy_to_rotmat(r, p, y)  # 将欧拉角转为旋转矩阵
        pos = p_pivot - R @ t_true  # 计算当前帧驱动原点位置（m）
        t_stamp = 1797600000.0 + tau  # 构造单调递增的 Unix 时间戳（s）
        (pose_dir / f"{t_stamp:.6f}.json").write_text(  # 将单帧位姿写入以时间戳命名的 JSON 文件
            json.dumps({"x": pos[0], "y": pos[1], "z": pos[2], "roll": r, "pitch": p, "yaw": y}),  # 序列化位置与欧拉角字典
            encoding="utf-8",  # 指定 UTF-8 编码
        )
        json_records.append({"t": t_stamp, "position": pos.tolist(), "quat_xyzw": s21.rotmat_to_quat_xyzw(R).tolist()})  # 追加四元数格式记录到 JSON 列表

    out_dir_json = tmp_path / "out_dir.json"  # 指定目录模式 CLI 输出报告路径
    r1 = subprocess.run(  # 启动子进程测试左侧位姿目录标定
        [sys.executable, str(cli), "--side", "left", "--pose-dir", str(pose_dir), "--out-json", str(out_dir_json)],  # 传入左侧与目录参数
        capture_output=True,  # 捕获标准输出与标准错误
        text=True,  # 以文本模式解码输出
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout  # 断言子进程正常退出，失败时打印输出
    d1 = json.loads(out_dir_json.read_text(encoding="utf-8"))  # 读取并解析目录模式输出 JSON
    assert d1["status"] == "PASS"  # 断言目录模式标定通过
    assert np.allclose(d1["t_pika_from_pivot_point_m"], t_true, atol=1e-9)  # 断言恢复的指尖偏置误差小于 1e-9 m
    assert np.allclose(d1["t_pika_from_canonical_m"], t_true - np.array([0.0125, 0.0, 0.0]), atol=1e-9)  # 断言默认远端指尖后退 12.5 mm 得到规范系偏置

    cap_json = tmp_path / "capture_pad_right.json"  # 指定带元数据的右侧 JSON 采集文件路径
    cap_json.write_text(  # 写入采集元数据与位姿记录
        json.dumps({"side": "right", "pivot_point": "pad_bbox_center", "poses": json_records}),  # 标记右侧与接触垫中心支点
        encoding="utf-8",  # 指定 UTF-8 编码
    )
    out_cap_json = tmp_path / "out_cap.json"  # 指定 JSON 模式 CLI 输出报告路径
    r2 = subprocess.run(  # 启动子进程测试右侧 JSON 采集文件标定
        [sys.executable, str(cli), "--side", "right", "--pose-json", str(cap_json), "--out-json", str(out_cap_json)],  # 传入右侧与 JSON 文件参数
        capture_output=True,  # 捕获标准输出与标准错误
        text=True,  # 以文本模式解码输出
    )
    assert r2.returncode == 0, r2.stderr + r2.stdout  # 断言子进程正常退出
    d2 = json.loads(out_cap_json.read_text(encoding="utf-8"))  # 读取并解析 JSON 模式输出报告
    assert d2["pivot_point_name"] == "pad_bbox_center"  # 断言支点名称保留元数据中的 pad_bbox_center
    assert d2["tip_to_canonical_setback_m"] == 0.0  # 断言接触垫中心支点后退量为 0.0 m
    assert np.allclose(d2["t_pika_from_canonical_m"], t_true, atol=1e-9)  # 断言规范系偏置直接等于真实平移

    r_side_bad = subprocess.run(  # 测试 CLI 侧别与 JSON 元数据冲突时是否拒绝
        [sys.executable, str(cli), "--side", "left", "--pose-json", str(cap_json)],  # 用 --side left 读取 right 元数据文件
        capture_output=True,  # 捕获标准输出与标准错误
        text=True,  # 以文本模式解码输出
    )
    assert r_side_bad.returncode != 0  # 断言侧别不匹配时返回非零退出码
    r_pp_bad = subprocess.run(  # 测试 CLI 支点名与 JSON 元数据冲突时是否拒绝
        [sys.executable, str(cli), "--side", "right", "--pose-json", str(cap_json), "--pivot-point", "distal_tip"],  # 用 distal_tip 覆盖 pad_bbox_center 元数据
        capture_output=True,  # 捕获标准输出与标准错误
        text=True,  # 以文本模式解码输出
    )
    assert r_pp_bad.returncode != 0  # 断言支点名不匹配时返回非零退出码

    for bad_args in (  # 遍历三组非法数值命令行参数
        ["--side", "left", "--live", "--duration", "inf"],  # 非有限采集时长 inf
        ["--side", "left", "--live", "--duration", "-2"],  # 负采集时长 -2
        ["--side", "right", "--pose-json", str(cap_json), "--setback-mm", "nan"],  # 非有限后退量 nan
    ):
        rb = subprocess.run([sys.executable, str(cli), *bad_args], capture_output=True, text=True)  # 执行非法参数 CLI 调用
        assert rb.returncode != 0  # 断言非法参数均返回非零退出码

    bad_records = [  # 构造 40 帧固定位置、仅偏航旋转的退化位姿记录
        {"t": i * 0.05, "position": [0.1, 0.2, 0.3], "rpy_rad": [0.0, 0.0, 0.5 * math.sin(i * 0.1)]}  # 单轴偏航退化样本
        for i in range(40)  # 生成 40 帧
    ]
    bad_json = tmp_path / "bad.json"  # 指定退化样本 JSON 路径
    bad_json.write_text(json.dumps({"poses": bad_records}), encoding="utf-8")  # 写入退化位姿 JSON 文件
    r3 = subprocess.run(  # 运行 CLI 标定退化样本
        [sys.executable, str(cli), "--side", "left", "--pose-json", str(bad_json)],  # 传入退化数据文件
        capture_output=True,  # 捕获输出
        text=True,  # 文本模式解码
    )
    assert r3.returncode == 1  # 断言退化标定失败返回退出码 1


def test_combined_report_replay_metadata_and_live_capture_contracts(  # 验证汇总报告元数据回放与实时采集契约
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # 使用临时目录与 monkeypatch 夹具
) -> None:
    t_true = np.array([0.012, -0.002, 0.005], dtype=np.float64)  # 设定真实平移向量（m）
    p_pivot = np.array([0.3, 0.4, 0.9], dtype=np.float64)  # 设定支点世界坐标（m）
    recs = []  # 初始化合成位姿记录列表
    for i in range(60):  # 生成 60 帧三轴激励记录
        tau = i * 0.05  # 相对时间（0.05 s 步长）
        R = s21.rpy_to_rotmat(0.5 * math.sin(1.2 * tau), 0.45 * math.cos(0.9 * tau), 0.6 * math.sin(0.7 * tau))  # 计算三轴旋转矩阵
        recs.append(  # 追加当前帧位姿字典
            {
                "t": 1797600000.0 + tau,  # 帧时间戳（s）
                "position": (p_pivot - R @ t_true).tolist(),  # 驱动原点位置列表（m）
                "quat_xyzw": s21.rotmat_to_quat_xyzw(R).tolist(),  # xyzw 四元数列表
            }
        )
    pad_right = tmp_path / "pad_right.json"  # 指定右侧接触垫中心元数据文件路径
    pad_right.write_text(  # 写入右侧位姿与元数据 JSON
        json.dumps({"side": "right", "pivot_point": "pad_bbox_center", "poses": recs}), encoding="utf-8"  # 指定 right 与 pad_bbox_center 元数据
    )
    out_rep = tmp_path / "combined_report.json"  # 指定汇总报告 JSON 输出路径
    out_rrd = tmp_path / "combined.rrd"  # 指定占位 Rerun rrd 输出路径
    monkeypatch.setattr(  # 替换 Rerun 生成函数以避免耗时可视化导出
        s22,  # 目标模块 translation_cli
        "generate_stage_2_2_rerun",  # 被替换函数名
        lambda *_a, **_k: {"rrd_path": str(out_rrd), "rrd_size_mb": 0.0, "frames_logged": 0},  # 返回最小占位结果字典
    )
    s22.main(["--pika-pivot-right", str(pad_right), "--out-json", str(out_rep), "--out-rrd", str(out_rrd)])  # 运行 Stage 2.2 汇总 CLI 主入口
    rep = json.loads(out_rep.read_text(encoding="utf-8"))  # 读取汇总报告 JSON
    pr = rep["pika_pivot_calibration"]["right"]
    assert pr["pivot_point_name"] == "pad_bbox_center" and pr["reference_name"] == "pad_bbox_center" and pr["setback_m"] == 0.0
    assert np.allclose(pr["t_body_from_reference_m"], t_true, atol=1e-9)
    with pytest.raises(ValueError):
        s22.main(["--pika-pivot-left", str(pad_right), "--out-json", str(out_rep), "--out-rrd", str(out_rrd)])

    with pytest.raises(ValueError):
        live_cap.capture_live_pika_poses("/pika_pose_l", float("inf"))
    with pytest.raises(ValueError):
        live_cap.capture_live_pika_poses("/pika_pose_l", -1.0)

    saved_raw = tmp_path / "saved_live_raw.json"
    with monkeypatch.context() as mp:
        mp.setattr(
            live_cap,
            "capture_live_pika_poses",
            lambda _topic, _dur, **_kw: (
                np.array([r["t"] for r in recs]),
                np.array([r["position"] for r in recs]),
                np.array([s21.quat_xyzw_to_rotmat(r["quat_xyzw"]) for r in recs]),
                recs,
            ),
        )
        with pytest.raises(SystemExit) as exc_info:
            cap_cli.main(
                [
                    "--side",
                    "right",
                    "--live",
                    "--duration",
                    "5",
                    "--pivot-point",
                    "pad_bbox_center",
                    "--save-raw",
                    str(saved_raw),
                ]
            )
        assert exc_info.value.code == 0
    raw_obj = json.loads(saved_raw.read_text(encoding="utf-8"))  # 解析保存的原始实时采集 JSON
    assert raw_obj["side"] == "right" and raw_obj["pivot_point"] == "pad_bbox_center"  # 断言保存文件保留侧别与支点元数据

    events: list[str] = []  # 记录模拟 ROS 生命周期与倒计时事件顺序

    def _make_msg(sec: int, nsec: int) -> Any:  # 构造模拟 PoseStamped ROS 消息对象
        return types.SimpleNamespace(  # 使用 SimpleNamespace 模拟消息层级属性
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=sec, nanosec=nsec)),  # 消息头时间戳（秒与纳秒）
            pose=types.SimpleNamespace(  # 位姿字段
                position=types.SimpleNamespace(x=0.1, y=0.2, z=0.3),  # 固定位置（m）
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),  # 单位四元数姿态
            ),
        )

    def _run_mock(msgs: list[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:  # 在模拟 rclpy 环境中运行实时采集函数
        events.clear()  # 清空上一轮事件记录
        idx = {"i": 0}  # 用可变字典保存待回放消息游标
        cb_holder: dict[str, Any] = {}  # 保存订阅回调函数引用

        class _Node:  # 模拟 rclpy.node.Node 基类
            def __init__(self, *_a: Any, **_k: Any) -> None:  # 模拟节点初始化
                events.append("node")  # 记录节点创建事件

            def create_subscription(self, _t: Any, _topic: str, cb: Any, _qos: Any) -> None:  # 模拟创建话题订阅
                events.append("subscribe")  # 记录订阅事件
                cb_holder["cb"] = cb  # 缓存回调供 spin_once 驱动

            def destroy_node(self) -> None:  # 模拟销毁节点
                events.append("destroy")  # 记录节点销毁事件

        fake_rclpy = types.ModuleType("rclpy")  # 构造伪造 rclpy 模块
        # 记录初始化事件（保留原类型忽略注释）
        fake_rclpy.init = lambda **_k: events.append("init")  # type: ignore[attr-defined]
        # 记录关闭事件（保留原类型忽略注释）
        fake_rclpy.shutdown = lambda: events.append("shutdown")  # type: ignore[attr-defined]

        def _spin_once(_node: Any, timeout_sec: float = 0.02) -> None:  # 模拟单次 ROS 事件循环派发
            if idx["i"] < len(msgs):  # 若仍有未派发消息
                cb_holder["cb"](msgs[idx["i"]])  # 调用订阅回调投递当前消息
                idx["i"] += 1  # 游标前移一帧

        # 挂载模拟 spin_once 方法（保留原类型忽略注释）
        fake_rclpy.spin_once = _spin_once  # type: ignore[attr-defined]
        fake_node_mod = types.ModuleType("rclpy.node")  # 构造伪造 rclpy.node 子模块
        # 挂载模拟 Node 类（保留原类型忽略注释）
        fake_node_mod.Node = _Node  # type: ignore[attr-defined]
        fake_qos_mod = types.ModuleType("rclpy.qos")  # 构造伪造 rclpy.qos 子模块
        # 设置模拟传感器 QoS 深度常量（保留原类型忽略注释）
        fake_qos_mod.qos_profile_sensor_data = 10  # type: ignore[attr-defined]
        fake_geom = types.ModuleType("geometry_msgs")  # 构造伪造 geometry_msgs 包
        fake_geom_msg = types.ModuleType("geometry_msgs.msg")  # 构造伪造 geometry_msgs.msg 子模块
        # 挂载占位 PoseStamped 消息类型（保留原类型忽略注释）
        fake_geom_msg.PoseStamped = object  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)  # 注入伪造 rclpy 模块
        monkeypatch.setitem(sys.modules, "rclpy.node", fake_node_mod)  # 注入伪造 rclpy.node 模块
        monkeypatch.setitem(sys.modules, "rclpy.qos", fake_qos_mod)  # 注入伪造 rclpy.qos 模块
        monkeypatch.setitem(sys.modules, "geometry_msgs", fake_geom)  # 注入伪造 geometry_msgs 模块
        monkeypatch.setitem(sys.modules, "geometry_msgs.msg", fake_geom_msg)  # 注入伪造 geometry_msgs.msg 模块
        monkeypatch.setattr(live_cap.time, "sleep", lambda _s: events.append("sleep"))
        t_seq = iter([100.0, 100.01, 100.02, 100.03, 100.5])
        monkeypatch.setattr(live_cap.time, "monotonic", lambda: next(t_seq, 101.0))
        return live_cap.capture_live_pika_poses("/pika_pose_l", 0.2, countdown_sec=2)

    ts_m, _, _, recs_m = _run_mock([_make_msg(0, 0), _make_msg(0, 0)])  # 投递两帧零时间戳消息模拟缺省 stamp
    assert events.index("sleep") < events.index("subscribe")  # 断言倒计时睡眠发生在建立话题订阅之前
    assert len(recs_m) == 2 and np.all(np.diff(ts_m) >= 0.0)  # 断言收齐两帧且回退时间戳保持非递减

    with pytest.raises(ValueError):  # 预期消息头时间戳倒退时抛出 ValueError
        _run_mock([_make_msg(1700000000, 0), _make_msg(0, 0)])  # 投递从 1700000000 s 回退到 0 s 的异常消息序列
