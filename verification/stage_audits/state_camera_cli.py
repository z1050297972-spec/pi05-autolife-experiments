#!/usr/bin/env python3
"""Stage 4 CLI 入口：20D 头摄光学系状态对齐、视觉重投影与纯 UMI 消融验收。"""

from __future__ import annotations  # 启用延迟类型注解求值，兼容前向类型引用

import argparse  # 导入命令行参数解析库
import json  # 导入 JSON 报告序列化工具
from pathlib import Path  # 导入跨平台路径对象
import sys  # 导入解释器模块搜索路径操作接口
from typing import Any  # 导入通用动态类型标注

if __package__ in (None, ""):  # 直接以脚本方式运行时补充仓库根目录到 sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # 将项目根路径插入模块导入优先级首位

from embodiment_specs import (
    AUTOLIFE_NECK_JOINTS,
    ArmSide,
    DEFAULT_BASE_LINK,
    DEFAULT_CAMERA_LINK,
    DEFAULT_ERGONOMIC_NECK_DEG,
    DEFAULT_SAFE_WS_MAX_M as STAGE5_DEFAULT_WS_MAX_M,
    DEFAULT_SAFE_WS_MIN_M as STAGE5_DEFAULT_WS_MIN_M,
    VALID_GRIPPER_REFS,
)
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from inference.robot.state_encoder import encode_robot_observation_state_20d
from policy_contract import (
    ACTION_20D_NAMES,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_ROTATION_6D_ORDER,
    EXPECTED_STATE_FORMAT_BY_MODE,
    STATE_20D_NAMES,
    StateMode,
    VALID_STATE_MODES,
    encode_autolife_state_20d,
    encode_pika_state_20d,
    map_camera_state_to_autolife_chest,
    unpack_state_20d,
)
from verification.external_isolation import DEFAULT_ROBOT_SAFETY_PATH
from verification.paths import (
    HANDEYE_YAML,
    LIVE_SNAPSHOT_EEF_JSON,
    LIVE_SNAPSHOT_JOINTS_JSON,
    PIKA_EXPORTER,
    URDF_PATH,
    artifacts_dir,
)
from verification.pinhole_reprojection import project_canonical_axes_to_head_image
from verification.stage_audits.action_dataset_audit import (
    DEFAULT_LEROBOT_DATASET,
    DEFAULT_RAW_EPISODE,
)
from verification.stage_audits.state_camera_viz import (
    generate_stage_4_proof_svg,
    generate_stage_4_rerun,
)
from verification.stage_audits.state_gate1_invariance import (
    verify_frame_invariance_and_roundtrip,
)
from verification.stage_audits.state_gate2_head_fk import (
    R_LINK_FROM_OPTICAL,
    compute_urdf_head_camera_pose,
    verify_autolife_head_camera_and_live_snapshot,
)
from verification.stage_audits.state_gate3_reprojection import (
    verify_real_episode_reprojection_and_chest_mapping,
)
from verification.stage_audits.state_gate4_dataset import (
    verify_lerobot_state_and_umi_ablation,
    verify_stage_4_state_alignment,
)
from verification.stage_audits.state_sequence_loader import _load_raw_episode_with_head
from virtual_camera import load_camera_intrinsics, load_ego_extrinsics_se3

ARTIFACTS_DIR = artifacts_dir("stage_4")  # Stage 4 验收工件默认输出根目录
DEFAULT_URDF = URDF_PATH  # 导出默认 URDF 路径别名
DEFAULT_HANDEYE_YAML = HANDEYE_YAML  # 导出默认手眼标定 YAML 路径别名
DEFAULT_LIVE_JOINTS_JSON = LIVE_SNAPSHOT_JOINTS_JSON  # 导出默认实机关节快照路径别名
DEFAULT_LIVE_EEF_JSON = LIVE_SNAPSHOT_EEF_JSON  # 导出默认实机末端快照路径别名
DEFAULT_PIKA_EXPORTER = PIKA_EXPORTER  # 导出默认 Pika 导出器路径别名


def build_arg_parser() -> argparse.ArgumentParser:  # 构建 Stage 4 CLI 参数解析器
    parser = argparse.ArgumentParser(  # 实例化参数解析器并设置阶段说明
        # CLI 帮助信息：说明 Stage 4 相机系 20D 状态对齐、重投影与纯 UMI 验证职责
        description="Stage 4: Camera-frame 20D observation.state alignment, reprojection & Pure UMI verification"
    )  # 结束 ArgumentParser 构造
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)  # 指定 AutoLife URDF 模型路径
    parser.add_argument("--reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center")  # 指定规范指尖参考点
    parser.add_argument("--handeye-yaml", type=Path, default=None)  # 可选覆盖手眼标定 YAML 路径
    parser.add_argument("--raw-episode", type=Path, default=None)  # 可选覆盖原始录制 episode 目录
    parser.add_argument("--lerobot-dataset", type=Path, default=None)  # 可选覆盖 LeRobot 数据集目录
    parser.add_argument("--live-joints", type=Path, default=None)  # 可选覆盖实机关节快照 JSON
    parser.add_argument("--live-eef", type=Path, default=None)  # 可选覆盖实机末端位姿快照 JSON
    # 允许在无真实录制和数据集的环境下显式运行离线合成验证
    parser.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成模式（跳过缺失的真实录制与数据集）")
    parser.add_argument("--stride", type=int, default=4)  # 指定写入 Rerun 时的抽帧步长
    parser.add_argument("--out-report", type=Path, default=ARTIFACTS_DIR / "stage_4_report.json")  # 验收报告 JSON 输出路径
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_4_verify.rrd")  # Rerun 验证文件输出路径
    parser.add_argument(  # 注册头摄重投影拼图接触表输出参数
        "--out-contact-sheet",  # 接触表图片参数名
        type=Path,  # 解析为 Path 对象
        default=ARTIFACTS_DIR / "images" / "stage_4_head_reprojection_grid.jpg",  # 默认重投影拼图保存路径
    )  # 结束接触表参数注册
    parser.add_argument(  # 注册状态对齐证明 SVG 输出参数
        "--out-svg",  # 证明 SVG 参数名
        type=Path,  # 解析为 Path 对象
        default=ARTIFACTS_DIR / "images" / "stage_4_state_alignment_proof.svg",  # 默认证明图保存路径
    )  # 结束 SVG 参数注册
    parser.add_argument("--skip-rerun", action="store_true")  # 开启后跳过 .rrd 可视化录制生成
    parser.add_argument("--no-video", action="store_true")  # 开启后不在 .rrd 中嵌入视频帧以减小体积
    # 支持在 CLI 中显式登记人工重投影视觉签收状态（ASCII 标识）
    parser.add_argument("--visual-signoff-status", type=str, default=None, help="显式记录实拍人工视觉重投影签收状态（ASCII）")
    parser.add_argument("--visual-signoff-note", type=str, default=None, help="显式视觉签收说明")  # 附加人工签收说明备注
    return parser  # 返回配置完毕的参数解析器


def main(argv: list[str] | None = None) -> int:  # Stage 4 CLI 主入口，返回进程退出码
    args = build_arg_parser().parse_args(argv)  # 解析命令行参数列表

    # 未显式传参时，离线合成模式置 None，否则回退到默认手眼标定 YAML
    hy = args.handeye_yaml if args.handeye_yaml is not None else (None if args.offline_synthetic else DEFAULT_HANDEYE_YAML)
    # 未显式传参时，离线合成模式置 None，否则回退到默认原始录制 episode 目录
    raw_ep = args.raw_episode if args.raw_episode is not None else (None if args.offline_synthetic else DEFAULT_RAW_EPISODE)
    ds_dir = (  # 解析 LeRobot 数据集目录路径
        # 未显式传参时，离线合成模式置 None，否则回退到默认数据集目录
        args.lerobot_dataset if args.lerobot_dataset is not None else (None if args.offline_synthetic else DEFAULT_LEROBOT_DATASET)
    )  # 结束数据集目录解析
    # 未显式传参时，离线合成模式置 None，否则回退到默认实机关节快照
    lj = args.live_joints if args.live_joints is not None else (None if args.offline_synthetic else DEFAULT_LIVE_JOINTS_JSON)
    # 未显式传参时，离线合成模式置 None，否则回退到默认实机末端快照
    le = args.live_eef if args.live_eef is not None else (None if args.offline_synthetic else DEFAULT_LIVE_EEF_JSON)
    sheet_path = args.out_contact_sheet if raw_ep is not None else None  # 仅在提供原始 episode 时生成重投影拼图

    preloaded_raw: dict[str, Any] | None = None  # 初始化预加载原始 episode 缓存变量
    if raw_ep is not None:  # 存在原始录制目录时提前校验并加载一次以供验收与 Rerun 复用
        if not Path(raw_ep).resolve().is_dir():  # 确认目标 episode 路径是真实存在的目录
            raise FileNotFoundError(f"Raw episode directory not found: {Path(raw_ep).resolve()}")  # 目录缺失时立即报错
        preloaded_raw = _load_raw_episode_with_head(raw_ep)  # 加载含头摄图像的原始录制序列

    report = verify_stage_4_state_alignment(  # 执行 Stage 4 四道门禁总验收
        urdf_path=args.urdf,  # 传入 URDF 模型路径
        reference=args.reference,  # 传入规范夹爪参考点
        handeye_yaml=hy,  # 传入解析后的手眼标定路径
        raw_episode_dir=raw_ep,  # 传入原始 episode 目录
        lerobot_dataset_dir=ds_dir,  # 传入 LeRobot 数据集目录
        live_joints_json=lj,  # 传入实机关节快照路径
        live_eef_json=le,  # 传入实机末端快照路径
        out_contact_sheet=sheet_path,  # 传入重投影拼图输出路径
        allow_offline_synthetic=args.offline_synthetic,  # 透传是否允许离线合成模式
        raw_data=preloaded_raw,  # 复用已预加载的原始录制数据避免重复读盘
        visual_signoff_status_override=args.visual_signoff_status,  # 传入人工视觉签收状态覆盖值
        visual_signoff_note=args.visual_signoff_note,  # 传入人工视觉签收说明
    )  # 结束总验收调用

    if not args.skip_rerun and raw_ep is not None and hy is not None:  # 未跳过且具备真实序列与标定时生成 Rerun 产物
        rrd_info = generate_stage_4_rerun(  # 构建并保存 Stage 4 .rrd 验证流
            args.out_rrd,  # 输出 .rrd 文件路径
            raw_episode_dir=raw_ep,  # 原始 episode 目录
            handeye_yaml=hy,  # 手眼标定 YAML 路径
            urdf_path=args.urdf,  # AutoLife URDF 模型路径
            reference=args.reference,  # 规范指尖参考点
            neck_deg=DEFAULT_ERGONOMIC_NECK_DEG,  # 默认人体工学颈部姿态角（度）
            stride=args.stride,  # 录制抽帧步长
            include_video=not args.no_video,  # 未传 --no-video 时嵌入头摄视频帧
            raw_data=preloaded_raw,  # 复用预加载原始数据字典
        )  # 结束 Rerun 产物生成
        report["rerun_artifact"] = rrd_info  # 将 .rrd 摘要信息写入报告字典

    svg_path = generate_stage_4_proof_svg(args.out_svg, report)  # 生成 Stage 4 状态对齐证明 SVG 矢量图
    report["proof_svg"] = str(svg_path)  # 在报告中记录证明 SVG 路径

    args.out_report.parent.mkdir(parents=True, exist_ok=True)  # 确保报告输出目录存在
    args.out_report.write_text(  # 将验收报告以严格 JSON 格式落盘
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",  # 禁止 NaN/Inf 并保留中文字符
        encoding="utf-8",  # 使用 UTF-8 编码保存
    )  # 结束报告写入

    g1 = report["gate_1_frame_invariance_and_roundtrip"]  # 提取 Gate 1 六位姿不变性与往返报告
    g2 = report["gate_2_autolife_head_camera_and_live_snapshot"]  # 提取 Gate 2 头摄光学系与实机快照报告
    g3 = report["gate_3_reprojection_and_chest_mapping"]  # 提取 Gate 3 视觉重投影与胸系映射报告
    g4 = report["gate_4_lerobot_state_and_umi_ablation"]  # 提取 Gate 4 LeRobot 统计与纯 UMI 消融报告
    print(  # 打印 Stage 4 总体状态、视觉签收与参考点摘要
        f"[Stage 4] overall_status={report['overall_status']} | "  # 总验收状态
        f"visual_signoff={report.get('visual_reprojection_signoff_status')} | ref={report['reference']}"  # 签收状态与参考点
    )  # 结束总状态打印
    print(  # 打印 Gate 1 状态与胸系往返最大位置/姿态误差
        f"  Gate 1 (6-pose invariance & round-trip): {g1['status']} | "  # Gate 1 通过状态
        f"chest_rt={g1['chest_mapping_roundtrip']['max_pos_err_m']:.2e} m / "  # 胸系往返最大位置误差（m）
        f"{g1['chest_mapping_roundtrip']['max_rot_err_deg']:.2e} deg"  # 胸系往返最大旋转误差（度）
    )  # 结束 Gate 1 摘要打印
    print(  # 打印 Gate 2 状态与实机快照子状态
        f"  Gate 2 (AutoLife head optical frame & live snapshot): {g2['status']} | "  # Gate 2 通过状态
        f"live={g2['live_snapshot'].get('status')}"  # 实机快照检查状态
    )  # 结束 Gate 2 摘要打印
    print(  # 打印 Gate 3 帧数、状态及左右臂落在相机前方的比例
        f"  Gate 3 (Reprojection & chest mapping, {g3['n_frames']}f): {g3['status']} | "  # Gate 3 帧数与状态
        f"L_z>0={g3['arms']['left']['positive_z_fraction']*100:.1f}% "  # 左臂深度 Z>0 占比（%）
        f"R_z>0={g3['arms']['right']['positive_z_fraction']*100:.1f}%"  # 右臂深度 Z>0 占比（%）
    )  # 结束 Gate 3 摘要打印
    print(  # 打印 Gate 4 状态、状态统计重算结果与导出器一致性
        f"  Gate 4 (LeRobot state & Pure UMI ablation): {g4['status']} | "  # Gate 4 通过状态
        f"stats_ok={g4.get('state_stats_recompute_passed')} | "  # state 统计量重算是否通过
        f"exporter={g4.get('pika_exporter_parity', {}).get('status')}"  # Pika 导出器对齐状态
    )  # 结束 Gate 4 摘要打印
    if "rerun_artifact" in report:  # 若本次生成了 Rerun 产物则打印其路径与规模
        r = report["rerun_artifact"]  # 取出 Rerun 产物摘要字典
        print(  # 打印 .rrd 保存路径、文件大小与录制帧数
            f"  RRD saved: {r['rrd_path']} ({r['size_mb']} MB, {r['logged_frames']} frames, "  # 路径、体积与总帧数
            f"video={r['video_frames_embedded']} frames)"  # 嵌入的视频帧数
        )  # 结束 Rerun 信息打印
    print(f"  Report saved: {args.out_report}")  # 打印报告 JSON 保存路径
    return 0 if report["overall_status"] == "PASS" else 1  # PASS 返回 0，其余状态返回非零退出码 1


__all__ = [  # 声明本 CLI 模块对外公开的重导出符号集合
    "ACTION_20D_NAMES",  # 20D 动作字段名常量
    "ARTIFACTS_DIR",  # Stage 4 工件输出目录
    "AUTOLIFE_NECK_JOINTS",  # AutoLife 颈部关节名集合
    "ArmSide",  # 左右臂类型别名
    "DEFAULT_BASE_LINK",  # 默认机器人基准连杆名
    "DEFAULT_CAMERA_LINK",  # 默认头摄连杆名
    "DEFAULT_ERGONOMIC_NECK_DEG",  # 默认颈部姿态角（度）
    "DEFAULT_HANDEYE_YAML",  # 默认手眼标定 YAML 路径
    "DEFAULT_LEROBOT_DATASET",  # 默认 LeRobot 数据集目录
    "DEFAULT_LIVE_EEF_JSON",  # 默认实机末端快照路径
    "DEFAULT_LIVE_JOINTS_JSON",  # 默认实机关节快照路径
    "DEFAULT_PIKA_EXPORTER",  # 默认 Pika 导出器路径
    "DEFAULT_PIKA_MAX_OPEN_M",  # Pika 夹爪最大开口（m）
    "DEFAULT_RAW_EPISODE",  # 默认原始录制 episode 目录
    "DEFAULT_ROBOT_SAFETY_PATH",  # 默认外部安全模块路径
    "DEFAULT_URDF",  # 默认 URDF 模型路径
    "EXPECTED_CAMERA_FEATURE_MAP_BY_MODE",  # 按模式期望的相机特征映射
    "EXPECTED_CHUNK_STATS_SCHEMA",  # 期望的 chunk 统计结构
    "EXPECTED_EMPTY_CAMERAS_BY_MODE",  # 按模式期望留空的相机列表
    "EXPECTED_ROTATION_6D_ORDER",  # 期望的 6D 旋转分量顺序
    "EXPECTED_STATE_FORMAT_BY_MODE",  # 按模式期望的 state 格式
    "R_LINK_FROM_OPTICAL",  # 光学系到连杆系的固定旋转矩阵
    "STAGE5_DEFAULT_WS_MAX_M",  # Stage 5 默认工作空间上界（m）
    "STAGE5_DEFAULT_WS_MIN_M",  # Stage 5 默认工作空间下界（m）
    "STATE_20D_NAMES",  # 20D 状态字段名常量
    "StateMode",  # 状态模式类型别名
    "VALID_STATE_MODES",  # 合法状态模式集合
    "_load_raw_episode_with_head",  # 带头摄图像的原始序列加载函数
    "build_arg_parser",  # CLI 参数解析器构造函数
    "compute_urdf_head_camera_pose",  # URDF 头摄位姿正运动学计算函数
    "encode_autolife_state_20d",  # AutoLife 20D 状态编码函数
    "encode_pika_state_20d",  # Pika 20D 状态编码函数
    "encode_robot_observation_state_20d",  # 通用机器人观测 20D 状态编码函数
    "generate_stage_4_proof_svg",  # Stage 4 证明 SVG 生成函数
    "generate_stage_4_rerun",  # Stage 4 Rerun 录制生成函数
    "load_camera_intrinsics",  # 相机内参加载函数
    "load_ego_extrinsics_se3",  # 头摄外参 SE(3) 加载函数
    "main",  # CLI 主入口函数
    "map_camera_state_to_autolife_chest",  # 相机系状态到胸系映射函数
    "project_canonical_axes_to_head_image",  # 规范坐标轴重投影到头摄图像函数
    "unpack_state_20d",  # 20D 状态向量解包函数
    "verify_autolife_head_camera_and_live_snapshot",  # Gate 2 头摄与实机快照校验函数
    "verify_frame_invariance_and_roundtrip",  # Gate 1 六位姿不变性与往返校验函数
    "verify_lerobot_state_and_umi_ablation",  # Gate 4 数据集统计与纯 UMI 消融校验函数
    "verify_real_episode_reprojection_and_chest_mapping",  # Gate 3 实拍重投影与胸系映射校验函数
    "verify_stage_4_state_alignment",  # Stage 4 四门禁总验收函数
]  # 结束导出符号列表定义

if __name__ == "__main__":  # 作为独立命令行脚本执行时调用 main()
    raise SystemExit(main())  # 将 main() 返回值作为进程退出码抛出
