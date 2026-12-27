"""Unit tests for ``verification.interactive_probe`` multi-step interactive probe CLI."""

from __future__ import annotations  # 启用延迟求值类型注解

import json  # 解析导出的 JSON 报告
from pathlib import Path  # 处理临时输出文件路径

import pytest  # 引入测试框架与参数化/近似断言工具

from verification.interactive_probe import main, run_interactive_session  # 导入 CLI 入口与交互会话函数


# 参数化覆盖三个内置预设场景
@pytest.mark.parametrize("preset", ["default_3step", "arc_90deg", "clamp_stress"])
def test_all_presets_pass_and_export_json(preset: str, tmp_path: Path) -> None:  # 验证全部预设运行通过并正确导出报告
    out_json = tmp_path / f"{preset}_report.json"  # 构造临时目录中的报告输出路径
    rc = main(["--preset", preset, "--out-json", str(out_json)])  # 以预设模式运行 CLI 并导出 JSON
    assert rc == 0  # 断言 CLI 返回成功退出码 0
    assert out_json.exists()  # 断言目标 JSON 报告文件已生成

    report = json.loads(out_json.read_text(encoding="utf-8"))  # 按 UTF-8 读取并反序列化报告内容
    assert report["overall_pass"] is True  # 断言整体探针验证通过
    assert report["stage2_state"]["state_format"] == "canonical_table_e_star_20d"
    assert report["stage2_state"]["table_calibration_source"] == "offline_synthetic"
    assert report["stage2_state"]["pass"] is True  # 断言 Stage 2 状态构造检查通过
    assert report["stage4_chunk_and_safety"]["pass"] is True  # 断言 Stage 4 动作块与安全限幅检查通过
    assert report["stage4_chunk_and_safety"]["min_quat_dot"] >= -1e-12  # 断言相邻四元数点积非负（避免半球翻转）

    if preset == "default_3step":  # 默认 3 步预设的专项断言
        assert report["stage4_chunk_and_safety"]["k_steps"] == 3  # 断言动作块包含 3 步
        assert report["stage4_chunk_and_safety"]["clamped_steps"] == 0  # 断言默认小步长未触发安全限幅
        assert report["stage1_gripper"]["left"]["policy_open_m"] == pytest.approx(0.045, abs=1e-12)
        assert report["stage1_gripper"]["left"]["g_01_actual"] == pytest.approx(0.5, abs=1e-12)  # 45 mm -> AutoLife C1 0.5
        assert report["stage1_gripper"]["left"]["autolife_mm_actual"] == pytest.approx(45.0, abs=1e-10)  # 1:1 物理对齐 45.0 mm
        assert report["stage1_gripper"]["right"]["policy_open_m"] == pytest.approx(0.0225, abs=1e-12)
        assert report["stage1_gripper"]["right"]["g_01_actual"] == pytest.approx(0.25, abs=1e-12)  # 22.5 mm -> AutoLife C1 0.25
    elif preset == "arc_90deg":  # 90° 纯指尖旋转预设的专项断言
        step0, step1 = report["stage3_steps"]  # 解包前两步正反 90° 旋转结果
        # Pure +-90-deg fingertip rotations move the wrist along lever-arm arc (>100 mm) while fingertip stays stationary (<1e-9 mm)（纯 ±90° 指尖旋转时腕部沿力臂走弧线 >100 mm，指尖保持静止 <1e-9 mm）
        assert step0["left_wrist_shift_mm"] > 100.0  # 断言第 0 步左腕位移超过 100 mm
        assert step0["left_tip_shift_mm"] < 1e-9  # 断言第 0 步左指尖漂移小于 1e-9 mm
        assert step1["left_wrist_shift_mm"] > 100.0  # 断言第 1 步左腕位移超过 100 mm
        assert step1["left_tip_shift_mm"] < 1e-9  # 断言第 1 步左指尖漂移小于 1e-9 mm
        assert report["stage4_chunk_and_safety"]["clamped_steps"] >= 1  # 断言大角度步长至少触发 1 次安全限幅
    elif preset == "clamp_stress":  # 限幅压力测试预设的专项断言
        assert report["stage4_chunk_and_safety"]["clamped_steps"] >= 1  # 断言压力场景至少触发 1 次安全限幅


def test_interactive_default_enter_flow_and_undo_retry() -> None:  # 验证交互式默认回车流程、非法输入重试与撤销逻辑
    # Simulate a real user pressing Enter for defaults, trying invalid input, recording 2 steps,（模拟真实用户回车采用默认值、输入非法值并记录 2 步）
    # undoing 1 step ('u'), listing ('l'), adding a custom step ('4'), then finishing ('d').（撤销 1 步 'u'、列出 'l'、追加自定义步 '4' 后输入 'd' 结束）
    answers = iter(  # 构造模拟交互输入序列的迭代器
        [
            "3",  # custom initial wrist pose（选择自定义初始腕部位姿）
            "0.30 0.22 0.82 -90 0 0",  # 左臂初始腕部位姿（x y z 单位 m，rpy 单位 deg）
            "0.30 -0.22 0.82 -90 0 0",  # 右臂初始腕部位姿（x y z 单位 m，rpy 单位 deg）
            "bad_input",  # triggers retry on gripper mm（非法夹爪开度输入，触发重试）
            "45.0 45.0",  # 左右臂合法 1:1 物理夹爪开度（单位 mm）
            "d",  # cannot finish with 0 steps -> prompts again（0 步时不允许结束，继续提示录入）
            "",  # step 1 default ('1' -> +10mm forward)（第 1 步回车选用默认前移 +10 mm）
            "3",  # step 2 (+60mm oversized)（第 2 步选择超大幅度 +60 mm 以便随后撤销）
            "u",  # undo step 2（撤销第 2 步）
            "l",  # list remaining 1 step（列出当前保留的 1 step）
            "4",  # step 2 custom delta（选择自定义双臂增量作为第 2 步）
            "0.01 0.0 0.005 0 0 2 0.050",  # 左臂自定义增量（xyz 单位 m，rpy 单位 deg，夹爪 0.050 m）
            "0.01 0.0 -0.005 0 0 -2 0.040",  # 右臂自定义增量（xyz 单位 m，rpy 单位 deg，夹爪 0.040 m）
            "",  # default after >=1 step is 'd' (done)（已有 ≥1 步时回车默认 'd' 结束录入）
            "n",  # no quat flip injection（不注入四元数半球翻转故障）
        ]
    )
    logs: list[str] = []  # 收集交互会话的全部输出日志行
    summary = run_interactive_session(  # 运行无终端依赖的模拟交互会话
        input_fn=lambda _p: next(answers),  # 每次提示时从预设序列按序取出回答
        output_fn=logs.append,  # 将每条提示与状态日志追加到列表
    )

    assert summary["overall_pass"] is True  # 断言交互会话整体校验通过
    assert summary["initial_pose_label"] == "custom_wrist_pose"  # 断言记录的初始位姿标签为自定义腕部位姿
    assert len(summary["stage3_steps"]) == 2  # 断言撤销并重录后最终恰好保留 2 步
    assert summary["stage3_steps"][0]["label"] == "preset_forward_10mm"  # 断言第 1 步为预设前移 10 mm
    assert summary["stage3_steps"][1]["label"] == "custom_bimanual_delta"  # 断言第 2 步为自定义双臂增量
    assert summary["stage4_chunk_and_safety"]["published_steps"] == 2  # 断言最终发布 2 步动作
    assert summary["stage4_chunk_and_safety"]["clamped_steps"] == 0  # 断言自定义小步长未触发安全限幅
    assert any("[已撤销]" in line for line in logs)  # 断言日志中记录了撤销操作反馈
    assert any("[输入错误]" in line for line in logs)  # 断言日志中记录了非法输入错误提示


def test_custom_gripper_knots_propagate_to_stage4_executor(tmp_path: Path) -> None:
    custom_grip = tmp_path / "custom_gripper.yaml"
    custom_grip.write_text(
        "pika:\n  gripper: {min_open_m: 0.0, max_open_m: 0.100}\n"
        "autolife:\n  gripper:\n    motor_min_deg: 0.0\n    motor_max_deg: 360.0\n"
        "    encoder_overshoot_tol_deg: 5.0\n"
        "    calibration_knots_deg_m:\n      - [0.0, 0.100]\n      - [180.0, 0.055]\n      - [360.0, 0.010]\n",
        encoding="utf-8",
    )
    answers = iter(["1", "55.0 55.0", "1", "d", "n"])
    summary = run_interactive_session(
        input_fn=lambda _p: next(answers),
        output_fn=lambda _s: None,
        config_path=custom_grip,
    )
    assert summary["overall_pass"] is True
    assert summary["stage1_gripper"]["left"]["autolife_motor_deg"] == pytest.approx(180.0, abs=1e-9)
    assert summary["stage4_chunk_and_safety"]["pass"] is True
