"""Stage 1 -> Stage 5 端到端闭环验证与 AutoLife 310 全臂操作回放包。

模块划分（依赖自下而上，无循环依赖）：

- ``validation``：基于 ``common.geometry`` 的严格数值 / SE(3) / 纯 ASCII / JSON 校验原语
- ``kinematics``：AutoLife 310 全身/双臂 7-DOF IK、4 连杆夹爪运动学与实机初姿快照解析（供 ``pika_studio`` 复用）
- ``sim_backend``：确定性虚拟时钟 ``VirtualClock`` 与原子提交仿真后端 ``AutolifeUrdfSimBackend``
- ``dataset_loader``：导出器动态加载、原始/LeRobot Parquet 严格对齐、离线合成轨迹与 AV1 视频解码
- ``stage_checks``：Stage 1->3 前置门禁核验、跨源身份绑定、块锚定窗口合成与实机初姿 FK 核验
- ``metrics``：四组曲线构造与 Stage 4/5 闭环追踪/速度/工作空间/四元数连续性量化门禁
- ``pipeline``：前置平滑过渡（preroll）、Stage 5 闭环执行、反号压力测试与端到端编排主入口
- ``rerun_viz``：100% 纯 ASCII Rerun 3D AutoLife URDF + 三时间轴 + 4-Tab 曲线 + 相机 ``.rrd`` 生成
- ``svg_report``：6 面板工程证明 SVG 渲染
- ``playback``：CLI 参数解析、``main()`` 入口与顶层符号重导出
"""

from __future__ import annotations

from e2e.kinematics import (
    AUTOLIFE_ARM_JOINT_SUFFIXES,
    AUTOLIFE_GRIPPER_MIMICS,
    AUTOLIFE_LEG_WAIST_JOINTS,
    Autolife7DofArmIK,
    AutolifeGripperKinematics,
    DEFAULT_INIT_POSE_JSON,
    DEFAULT_NECK_DEG,
    DEFAULT_URDF,
    load_rollout_init_pose_json,
)
from e2e.pipeline import run_stage_1_to_5_e2e
from e2e.rerun_viz import generate_stage_1_to_5_rerun
from e2e.sim_backend import AutolifeUrdfSimBackend, VirtualClock
from e2e.svg_report import generate_stage_1_to_5_svg

__all__ = [
    "AUTOLIFE_ARM_JOINT_SUFFIXES",
    "AUTOLIFE_GRIPPER_MIMICS",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "Autolife7DofArmIK",
    "AutolifeGripperKinematics",
    "AutolifeUrdfSimBackend",
    "DEFAULT_INIT_POSE_JSON",
    "DEFAULT_NECK_DEG",
    "DEFAULT_URDF",
    "VirtualClock",
    "generate_stage_1_to_5_rerun",
    "generate_stage_1_to_5_svg",
    "load_rollout_init_pose_json",
    "run_stage_1_to_5_e2e",
]
