"""python -m verification.mesh_audit --dataset DATASET --output NEW_REPORT_DIR"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON
from verification.mesh_audit.runner import audit_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按桌面示范与统一起手回放检查离线碰撞，保留输入数据。")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="独立的新目录")
    parser.add_argument("--init-pose-json", type=Path, default=DEFAULT_INIT_POSE_JSON)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        result = audit_dataset(args.dataset, args.output, workers=args.workers, init_pose=args.init_pose_json)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError) as exc:
        print(f"INCOMPLETE  {exc}", file=sys.stderr)
        return 2
    print(result["status"], f"碰撞 {len(result['failed_sources'])} 条，待核 {len(result['incomplete_sources'])} 条，"
          f"通过 {len(result['passed_sources'])} 条。报告 {args.output / 'audit.json'}")
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
