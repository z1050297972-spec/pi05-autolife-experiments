"""``spatial_calibration/interactive_cli.py`` 交互会话与合成基准回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterator

from embodiment_specs.pika import REFERENCE_SETBACK_M
from spatial_calibration import run_synthetic_pivot_benchmark
from spatial_calibration.interactive_cli import (
    main,
    run_interactive_session,
    run_offline_self_checks,
)


def _scripted_io(inputs: list[str]) -> tuple[Callable[[str], str], Callable[[str], None], list[str]]:
    it: Iterator[str] = iter(inputs)
    logs: list[str] = []

    def _in(prompt: str) -> str:
        logs.append(prompt)
        try:
            return next(it)
        except StopIteration as exc:
            raise EOFError from exc

    def _out(msg: str) -> None:
        logs.append(str(msg))

    return _in, _out, logs


def test_spatial_calibration_cli_non_interactive_flags() -> None:
    ok, items = run_offline_self_checks()
    assert ok is True
    assert len(items) == 2
    assert main(["--self-check", "--show-nominal"]) == 0


def test_spatial_calibration_interactive_pivot_and_axxb_flow(tmp_path: Path) -> None:
    sb_m = REFERENCE_SETBACK_M["pad_bbox_center"] - REFERENCE_SETBACK_M["distal_tip"]
    _, pos, rot = run_synthetic_pivot_benchmark(setback_m=sb_m, reference_name="pad_bbox_center")
    pose_dir = tmp_path / "pika_l_poses"
    pose_dir.mkdir(parents=True, exist_ok=True)
    from se3_math import rotmat_to_quat_xyzw

    for idx in range(len(pos)):
        q = rotmat_to_quat_xyzw(rot[idx])
        payload = {
            "x": float(pos[idx, 0]),
            "y": float(pos[idx, 1]),
            "z": float(pos[idx, 2]),
            "qx": float(q[0]),
            "qy": float(q[1]),
            "qz": float(q[2]),
            "qw": float(q[3]),
        }
        (pose_dir / f"{1000 + idx}.json").write_text(json.dumps(payload), encoding="utf-8")

    report_json = tmp_path / "pivot_out.json"
    in_fn, out_fn, logs = _scripted_io(
        [
            "1",
            "2",
            "left",
            str(pose_dir),
            "distal_tip",
            "pad_bbox_center",
            str(report_json),
            "4",
            "2",
            "5",
            "q",
        ]
    )
    assert run_interactive_session(input_fn=in_fn, output_fn=out_fn) == 0
    assert report_json.is_file()
    saved = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved["status"] == "PASS"
    assert saved["side"] == "left"
    joined = "\n".join(logs)
    assert "3D Pivot 标定结果 [PASS]" in joined
    assert "Park-Martin AX=XB 手眼旋转标定结果 [PASS]" in joined

    # Regression: capture JSON with pivot_point='pad_bbox_center' must honor metadata on Enter (setback_m == 0.0)
    # and reject conflicting explicit pivot_point='distal_tip'.
    cap_json = tmp_path / "capture_pad_bbox.json"
    _, pos_pad, rot_pad = run_synthetic_pivot_benchmark(setback_m=0.0, reference_name="pad_bbox_center")
    cap_poses = [
        {
            "t": idx * 0.02,
            "position": [float(pos_pad[idx, 0]), float(pos_pad[idx, 1]), float(pos_pad[idx, 2])],
            "quat_xyzw": [float(x) for x in rotmat_to_quat_xyzw(rot_pad[idx])],
        }
        for idx in range(len(pos_pad))
    ]
    cap_json.write_text(
        json.dumps({"side": "left", "pivot_point": "pad_bbox_center", "poses": cap_poses}),
        encoding="utf-8",
    )
    cap_out = tmp_path / "cap_report.json"
    in2, out2, logs2 = _scripted_io(
        [
            "2",
            "left",
            str(cap_json),
            "",
            "pad_bbox_center",
            str(cap_out),
            "2",
            "left",
            str(cap_json),
            "distal_tip",
            "pad_bbox_center",
            "0",
        ]
    )
    assert run_interactive_session(input_fn=in2, output_fn=out2) == 0
    saved_cap = json.loads(cap_out.read_text(encoding="utf-8"))
    assert saved_cap["pivot_point_name"] == "pad_bbox_center"
    assert saved_cap["t_pika_from_pivot_point_m"] == saved_cap["t_body_from_pivot_m"]
    assert saved_cap["t_pika_from_canonical_m"] == saved_cap["t_body_from_reference_m"]
    assert saved_cap["setback_m"] == 0.0
    assert "冲突" in "\n".join(logs2)
