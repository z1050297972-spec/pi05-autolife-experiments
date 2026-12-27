#!/usr/bin/env python3
"""Stage 4 桌面系双爪状态检查，使用离线文件和模拟数据。"""

from __future__ import annotations  # 启用延迟类型注解求值，兼容前向类型引用

import argparse  # 导入命令行参数解析库
import json  # 导入 JSON 报告序列化工具
from pathlib import Path  # 导入跨平台路径对象
import sys  # 导入解释器模块搜索路径操作接口
from typing import Any  # 导入通用动态类型标注

if __package__ in (None, ""):  # 直接以脚本方式运行时补充仓库根目录及分类目录到 sys.path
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

from embodiment_specs import VALID_GRIPPER_REFS
from verification.external_isolation import DEFAULT_ROBOT_SAFETY_PATH
from verification.paths import (
    DEFAULT_LEROBOT_DATASET,
    LIVE_SNAPSHOT_EEF_JSON,
    LIVE_SNAPSHOT_JOINTS_JSON,
    PIKA_EXPORTER,
    URDF_PATH,
    artifacts_dir,
)
from verification.stage_audits.head_calibration_audit import verify_autolife_head_camera_and_live_snapshot
from verification.stage_audits.state_dataset_audit import verify_exporter_parity, verify_lerobot_state_and_umi_ablation


def verify_stage_4_state_alignment(
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
    raw_episode_dir: Path | None = None,
    lerobot_dataset_dir: Path | None = DEFAULT_LEROBOT_DATASET,
    live_joints_json: Path | None = LIVE_SNAPSHOT_JOINTS_JSON,
    live_eef_json: Path | None = LIVE_SNAPSHOT_EEF_JSON,
    pika_exporter_path: Path = PIKA_EXPORTER,
    robot_safety_path: Path = DEFAULT_ROBOT_SAFETY_PATH,
    allow_offline_synthetic: bool = False,
) -> dict[str, Any]:
    if raw_episode_dir is not None and not raw_episode_dir.is_dir():
        raise FileNotFoundError(f"Missing raw episode: {raw_episode_dir}")
    if lerobot_dataset_dir is None and not allow_offline_synthetic:
        raise ValueError("A dataset is required unless offline synthetic testing is explicitly enabled.")
    if lerobot_dataset_dir is None:
        audit = verify_exporter_parity(pika_exporter_path, raw_episode_dir=raw_episode_dir)
    else:
        audit = verify_lerobot_state_and_umi_ablation(
            lerobot_dataset_dir, raw_episode_dir=raw_episode_dir, pika_exporter_path=pika_exporter_path
        )
    calibration = verify_autolife_head_camera_and_live_snapshot(
        urdf_path=urdf_path, reference=reference, live_joints_json=live_joints_json,
        live_eef_json=live_eef_json, robot_safety_path=robot_safety_path,
    )
    return {
        "overall_status": "PASS" if audit["status"] == calibration["status"] == "PASS" else "FAIL",
        "offline_synthetic_mode": lerobot_dataset_dir is None,
        "table_state": audit,
        "head_calibration": calibration,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF_PATH)
    parser.add_argument("--reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center")
    parser.add_argument("--live-joints", type=Path, default=LIVE_SNAPSHOT_JOINTS_JSON)
    parser.add_argument("--live-eef", type=Path, default=LIVE_SNAPSHOT_EEF_JSON)
    parser.add_argument("--pika-exporter", type=Path, default=PIKA_EXPORTER)
    parser.add_argument("--robot-safety", type=Path, default=DEFAULT_ROBOT_SAFETY_PATH)
    parser.add_argument("--raw-episode", type=Path, help="可选的首段原始数据，核对导出值")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--lerobot-dataset", type=Path, default=DEFAULT_LEROBOT_DATASET)
    inputs.add_argument("--offline-synthetic", action="store_true")
    parser.add_argument("--out-report", type=Path, default=artifacts_dir("stage_4") / "stage_4_report.json")
    args = parser.parse_args(argv)
    report = verify_stage_4_state_alignment(
        urdf_path=args.urdf, reference=args.reference, raw_episode_dir=args.raw_episode,
        lerobot_dataset_dir=None if args.offline_synthetic else args.lerobot_dataset,
        live_joints_json=args.live_joints, live_eef_json=args.live_eef,
        pika_exporter_path=args.pika_exporter, robot_safety_path=args.robot_safety,
        allow_offline_synthetic=args.offline_synthetic,
    )
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Stage 4 {report['overall_status']}  {args.out_report}")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
