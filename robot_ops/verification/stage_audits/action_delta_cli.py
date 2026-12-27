#!/usr/bin/env python3
"""Stage 3 CLI 入口：20D 局部相对 ``SE(3)`` 动作编解码、抗漂移与跨端契约验收。"""

from __future__ import annotations  # 启用类型注解延迟求值

import argparse  # 解析命令行参数
import json  # 序列化 Stage 3 验收报告 JSON
from pathlib import Path  # 引入跨平台路径对象
import sys  # 用于直接以脚本启动时补充仓库根目录到 sys.path

if __package__ in (None, ""):  # 兼容直接 python3 运行脚本（非 -m 模块方式）
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[3],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from embodiment_specs import ArmSide, VALID_GRIPPER_REFS
from gripper_mapping import (
    DEFAULT_PIKA_MAX_OPEN_M,
    clamp_gripper_m,
    parse_gripper_01,
    parse_gripper_m,
)
from policy_contract import (
    ACTION_20D_NAMES,
    ActionRepresentation,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_GRIPPER_UNIT,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    STATE_20D_NAMES,
    apply_action_20d_to_autolife_wrists,
    compose_step_deltas_to_chunk_anchored,
    decompose_chunk_anchored_to_step_deltas,
    encode_chunk_anchored_actions_20d,
    encode_trajectory_step_actions_20d,
    pack_bimanual_action_20d,
    rollout_action_chunk_on_autolife,
    unpack_bimanual_action_20d,
)
from relative_pose import compute_local_delta_se3
from se3_math import (  # 导入并透传 SE(3) 与 6D 旋转数学原语
    as_float_array,  # 转换为定形有限 float64 数组
    pose9d_col_major_to_se3,  # 9D（平移 + 列主序 6D 旋转）转 SE(3)
    reject_booleans,  # 拒绝布尔值混入数值输入
    rot6d_col_major_to_rotmat,  # 列主序 6D 旋转经 Gram-Schmidt 还原为旋转矩阵
    rotmat_to_rot6d_col_major,  # 旋转矩阵取前两列按列主序展平为 6D 旋转
    se3_to_pose9d_col_major,  # SE(3) 矩阵编码为 9D 列主序向量
    so3_orthogonality_metrics,  # 计算 SO(3) 正交误差与行列式偏差
)
from verification.paths import EXP_ROOT, PIKA_EXPORTER, URDF_PATH, artifacts_dir  # 导入仓库默认路径与产物目录工厂
from verification.stage_audits.action_dataset_audit import (  # 导入数据集与 Stage 3 总控验收入口
    DEFAULT_LEROBOT_DATASET,  # 默认 LeRobot 20D 数据集路径
    DEFAULT_PIKA_EXPORTER,  # 默认 Pika 导出器脚本路径
    DEFAULT_RAW_EPISODE,  # 默认原始 Pika episode 路径
    DEFAULT_ROBOT_SAFETY_PATH,  # 默认 robot_safety 源码路径
    verify_lerobot_dataset_and_cross_contracts,  # 门禁 4 数据集与双端契约核验函数
    verify_stage_3_action_alignment,  # Stage 3 闭环验收总控函数
)
from verification.stage_audits.action_delta_viz import (  # 导入可视化产物生成函数
    generate_stage_3_proof_svg,  # 生成往返误差与底座不变性 SVG 证明图
    generate_stage_3_rerun,  # 生成 Rerun 三维回放校验文件 (.rrd)
)
from verification.stage_audits.action_roundtrip_audit import (  # 导入往返精度与跨底座不变性审计函数
    verify_base_frame_invariance,  # 校验不同底座位姿下的动作不变性
    verify_roundtrip_and_noise_stress,  # 校验无噪声双射往返与加噪抗漂移压力测试
)

ARTIFACTS_DIR = artifacts_dir("stage_3")  # 解析 Stage 3 默认产物输出目录


def main(argv: list[str] | None = None) -> int:  # 定义 CLI 主入口并返回进程退出码
    parser = argparse.ArgumentParser(description="Stage 3: 20D local relative SE(3) action alignment & verification")  # 创建 Stage 3 命令行解析器
    parser.add_argument("--urdf", type=Path, default=URDF_PATH)  # 指定 Autolife URDF 模型路径
    parser.add_argument("--reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center")  # 指定夹爪规范指尖系参考点
    parser.add_argument("--raw-episode", type=Path, default=None)  # 可选覆盖默认原始 Pika episode 目录
    parser.add_argument("--lerobot-dataset", type=Path, default=None)  # 可选覆盖默认 LeRobot 数据集目录
    parser.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成轨迹并跳过 LeRobot 数据集校验")  # 允许无外部数据时用合成轨迹验收
    parser.add_argument("--episode-index", type=int, default=0)  # Rerun 回放所选的 episode 索引
    parser.add_argument("--chunk-size", type=int, default=50)  # 动作块长度（步数，默认 50）
    parser.add_argument("--stride", type=int, default=4)  # Rerun 可视化抽帧步长
    parser.add_argument("--out-report", type=Path, default=ARTIFACTS_DIR / "stage_3_report.json")  # JSON 验收报告输出路径
    parser.add_argument("--out-rrd", type=Path, default=ARTIFACTS_DIR / "stage_3_verify.rrd")  # Rerun 校验产物输出路径
    parser.add_argument(  # 注册 SVG 证明图输出路径参数
        "--out-svg", type=Path, default=ARTIFACTS_DIR / "images" / "stage_3_roundtrip_and_invariance.svg"  # 默认 SVG 证明图保存位置
    )
    parser.add_argument("--skip-rerun", action="store_true")  # 跳过耗时的 Rerun RRD 文件生成
    parser.add_argument("--no-video", action="store_true")  # 生成 RRD 时不嵌入视频帧以减小体积
    args = parser.parse_args(argv)  # 解析命令行参数

    raw_ep = args.raw_episode if args.raw_episode is not None else (None if args.offline_synthetic else DEFAULT_RAW_EPISODE)  # 合成模式下未显式传路径则置 None，否则回退默认原始 episode
    ds_dir = (  # 解析 LeRobot 数据集路径
        args.lerobot_dataset if args.lerobot_dataset is not None else (None if args.offline_synthetic else DEFAULT_LEROBOT_DATASET)  # 合成模式下未显式传路径则置 None，否则回退默认数据集
    )
    report = verify_stage_3_action_alignment(  # 执行 Stage 3 全套闭环验收
        urdf_path=args.urdf,  # 传入 URDF 路径
        reference=args.reference,  # 传入夹爪参考点
        raw_episode_dir=raw_ep,  # 传入原始轨迹目录或 None
        lerobot_dataset_dir=ds_dir,  # 传入数据集目录或 None
        chunk_size=args.chunk_size,  # 传入动作块步数
        allow_offline_synthetic=args.offline_synthetic,  # 传入离线合成授权开关
    )

    if not args.skip_rerun and ds_dir is not None:  # 未跳过 Rerun 且存在真实数据集时生成三维回放产物
        rrd_info = generate_stage_3_rerun(  # 构建并写出 .rrd 可视化文件
            args.out_rrd,  # RRD 输出路径
            dataset_dir=ds_dir,  # 数据集根目录
            episode_index=args.episode_index,  # 目标回放 episode 编号
            urdf_path=args.urdf,  # URDF 几何模型路径
            reference=args.reference,  # 夹爪参考点
            stride=args.stride,  # 可视化采样步长
            chunk_size=args.chunk_size,  # 动作块长度
            include_video=not args.no_video,  # 根据 --no-video 决定是否内嵌相机视频
        )
        report["rerun_artifact"] = rrd_info  # 将 RRD 元信息写入报告字典

    svg_path = generate_stage_3_proof_svg(args.out_svg, report)  # 生成往返与不变性指标 SVG 证明图
    report["proof_svg"] = str(svg_path)  # 在报告中记录 SVG 产物绝对路径

    args.out_report.parent.mkdir(parents=True, exist_ok=True)  # 自动创建报告父目录
    args.out_report.write_text(  # 将结构化报告落盘为 UTF-8 JSON
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",  # 保留中文字符并禁止 NaN/Inf 写出
        encoding="utf-8",  # 使用 UTF-8 编码
    )

    rt = report["roundtrip_and_noise"]  # 取出往返与抗噪测试子报告
    c = rt["clean_full_trajectory_roundtrip"]  # 取出无噪声全轨迹往返误差摘要
    n = rt["noisy_prediction_gram_schmidt"]  # 取出加噪 Gram-Schmidt 抗漂移摘要
    inv = report["base_frame_invariance"]  # 取出跨底座不变性子报告
    ds = report["lerobot_dataset_and_contracts"]  # 取出数据集与跨端契约子报告
    print(f"[Stage 3] overall_status={report['overall_status']} | ref={report['reference']}")  # 打印总验收状态与夹爪参考点
    print(  # 打印无噪声往返与单步<->块锚定双射误差
        f"  Clean round-trip ({rt['n_frames']}f): pos={c['max_pos_err_m']:.3e} m, "  # 输出帧数与最大平移误差（米）
        f"rot={c['max_rot_err_deg']:.3e} deg | step-chunk bijection: "  # 输出最大旋转误差（度）及双射标签
        f"pos={rt['step_chunk_bijection']['compose_vs_direct_max_pos_err_m']:.3e} m"  # 输出累乘与直接编码的最大位置差（米）
    )
    print(  # 打印加噪正交化与 50 步漂移对比
        f"  Noisy Gram-Schmidt: orth={n['max_so3_orthogonality_fro_err']:.3e}, det_err={n['max_so3_det_err']:.3e} "  # 输出 SO(3) 正交误差与行列式偏差
        f"| 50-step drift: chunk_anchored={n['chunk_anchored_end_pos_err_mm']:.2f} mm "  # 输出 chunk_anchored 末端漂移（毫米）
        f"vs step_chained={n['step_chained_end_pos_err_mm']:.2f} mm ({n['drift_reduction_factor']}x)"  # 对比逐帧链式漂移（毫米）与降漂倍率
    )
    print(f"  Base-frame invariance ({inv['num_base_poses']} poses): {inv['status']}")  # 打印跨底座位姿样本数与通过状态
    print(  # 打印数据集与双端契约核验汇总
        f"  Dataset & contracts: {ds['status']} | stats_ok={ds.get('chunk_stats_recompute_passed')} "  # 输出数据集状态与统计复算结果
        f"| exporter={ds.get('pika_exporter_parity', {}).get('status')} "  # 输出 Pika 导出器对齐状态
        f"| robot_safety={ds.get('stage5_safety_adapter_parity', {}).get('status')}"  # 输出 robot_safety 适配层对齐状态
    )
    if "rerun_artifact" in report:  # 若生成了 RRD 产物则打印其统计信息
        r = report["rerun_artifact"]  # 取出 RRD 摘要字典
        print(  # 打印 RRD 路径、体积、帧数与最大差异
            f"  RRD saved: {r['rrd_path']} ({r['size_mb']} MB, {r['logged_frames']} frames, "  # 输出 RRD 文件路径、大小（MB）和记录帧数
            f"video={r['video_frames_embedded']} frames, chunk_vs_step={r['chunk_vs_step_max_diff_um']} um)"  # 输出内嵌视频帧数与微米级表征差
        )
    print(f"  Report saved: {args.out_report}")  # 打印 JSON 报告落盘路径
    return 0 if report["overall_status"] == "PASS" else 1  # 通过返回退出码 0，失败返回 1


__all__ = [  # 显式声明 CLI 模块兼容导出的全部公共符号
    "ACTION_20D_NAMES",  # 透传 20D 动作字段名
    "ARTIFACTS_DIR",  # 导出 Stage 3 默认产物目录
    "ActionRepresentation",  # 透传动作表征类型
    "ArmSide",  # 透传左右臂类型
    "DEFAULT_LEROBOT_DATASET",  # 透传默认 LeRobot 数据集路径
    "DEFAULT_PIKA_EXPORTER",  # 透传默认 Pika 导出器路径
    "DEFAULT_PIKA_MAX_OPEN_M",  # 透传 Pika 夹爪最大开口（米）
    "DEFAULT_RAW_EPISODE",  # 透传默认原始 episode 路径
    "DEFAULT_ROBOT_SAFETY_PATH",  # 透传默认 robot_safety 路径
    "EXPECTED_ACTION_CHUNK_REPRESENTATION",  # 透传期望动作块表征名
    "EXPECTED_ACTION_SEMANTICS",  # 透传期望动作语义标识
    "EXPECTED_CHUNK_STATS_SCHEMA",  # 透传期望统计 JSON schema 名
    "EXPECTED_GRIPPER_UNIT",  # 透传期望 20D 夹爪物理量纲
    "EXPECTED_PARQUET_ACTION_STORAGE",  # 透传期望 Parquet 动作存储名
    "EXPECTED_ROTATION_6D_ORDER",  # 透传期望 6D 旋转顺序
    "EXP_ROOT",  # 透传实验根目录
    "PIKA_EXPORTER",  # 透传 Pika 导出器配置路径
    "STATE_20D_NAMES",  # 透传 20D 状态字段名
    "apply_action_20d_to_autolife_wrists",  # 透传 20D 动作腕部映射函数
    "artifacts_dir",  # 透传产物目录构造函数
    "as_float_array",  # 透传有限浮点数组校验函数
    "clamp_gripper_m",  # 透传 1:1 物理夹爪开度钳制函数
    "compose_step_deltas_to_chunk_anchored",  # 透传增量累乘合成函数
    "compute_local_delta_se3",  # 透传局部 SE(3) 增量计算函数
    "decompose_chunk_anchored_to_step_deltas",  # 透传动作块反解增量函数
    "encode_chunk_anchored_actions_20d",  # 透传 chunk_anchored 动作编码函数
    "encode_trajectory_step_actions_20d",  # 透传整轨逐帧动作编码函数
    "generate_stage_3_proof_svg",  # 透传 SVG 证明图生成函数
    "generate_stage_3_rerun",  # 透传 Rerun RRD 生成函数
    "main",  # 导出 CLI 主入口函数
    "pack_bimanual_action_20d",  # 透传 20D 动作打包函数
    "parse_gripper_01",  # 透传 C1 行程比夹爪解析函数
    "parse_gripper_m",  # 透传物理夹爪开度（米）解析函数
    "pose9d_col_major_to_se3",  # 透传 9D 转 SE(3) 函数
    "reject_booleans",  # 透传布尔输入拒绝校验函数
    "rollout_action_chunk_on_autolife",  # 透传动作块推演函数
    "rot6d_col_major_to_rotmat",  # 透传列主序 6D 转旋转矩阵函数
    "rotmat_to_rot6d_col_major",  # 透传旋转矩阵转列主序 6D 函数
    "se3_to_pose9d_col_major",  # 透传 SE(3) 转 9D 函数
    "so3_orthogonality_metrics",  # 透传 SO(3) 正交度量函数
    "unpack_bimanual_action_20d",  # 透传 20D 动作解包函数
    "verify_base_frame_invariance",  # 透传底座不变性验收函数
    "verify_lerobot_dataset_and_cross_contracts",  # 透传门禁 4 数据集契约验收函数
    "verify_roundtrip_and_noise_stress",  # 透传往返与抗噪压力测试函数
    "verify_stage_3_action_alignment",  # 透传 Stage 3 总控验收函数
]

if __name__ == "__main__":  # 仅在直接执行本文件时触发 CLI 主流程
    raise SystemExit(main())  # 将 main() 返回的退出码传递给操作系统
