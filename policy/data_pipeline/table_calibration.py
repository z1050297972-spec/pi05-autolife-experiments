"""从固定 ChArUco 板的同步头摄会话求 Pika 工位的 T_world_from_table。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, NamedTuple

import numpy as np

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from data_pipeline.umi_strip.parquet_io import read_json
from embodiment_specs import (
    HEAD_POSE_CHANNEL, PIKA_HEAD_COLOR_FRAME, PIKA_HEAD_COLOR_TOPIC, PIKA_HEAD_POSE_TOPIC, PIKA_WORLD_FRAME,
)
from policy_contract import TABLE_AXES
from se3_math import (
    as_finite_float,
    as_finite_int,
    as_finite_vec,
    invert_validated_se3,
    make_validated_se3,
    mean_se3,
    pose_to_se3_strict,
    se3_error,
    validate_se3,
)
from virtual_camera import DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH, VirtualCameraConfig, load_virtual_camera_config

_SCHEMA = "pika_table_v1"
_AXES = list(TABLE_AXES)
_MIN_VIEW_SPACING_M = 0.05
_LIMITS = {"pnp_rms_px": 2.0, "pos_err_mm": 10.0, "rot_err_deg": 2.0, "reprojection_rms_px": 8.0}


def _fingerprint(data: dict) -> str:
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _head_camera(cfg: VirtualCameraConfig):
    cam = cfg.pika_cameras["head"]
    pose = cfg.active_pika_extrinsics["head"]
    if pose.parent_frame != Path(HEAD_POSE_CHANNEL).name or pose.child_frame != "cam_h_optical":
        raise ValueError("Expected head tracker to head optical frame extrinsics")
    head_camera = pose.T_parent_from_optical
    signature = _fingerprint({
        "size": [cam.width, cam.height], "model": cam.distortion_model,
        "K": cam.K.tolist(), "D": cam.D.tolist(), "T_head_from_optical": head_camera.tolist(),
    })
    return cam, head_camera, signature


class _Observation(NamedTuple):
    sid: int
    world_camera: np.ndarray
    world_board: np.ndarray
    points: np.ndarray
    pixels: np.ndarray


def _board_pose(sample, root, board, detector, cam, head_camera) -> _Observation:
    import cv2

    sid = as_finite_int(sample["sample_id"], "sample_id", min_val=0)
    fallback = sample["timestamp_fallback"]
    if (sample["tracker_frame_id"] != PIKA_WORLD_FRAME or fallback["d405"] is not False
            or as_finite_int(fallback["tracker_count"], "tracker_count") != 0):
        raise ValueError(f"#{sid}: unexpected tracker frame or timestamp fallback")
    for key, limit in (
        ("pos_rms_mm", 2.5), ("ang_rms_deg", 0.45), ("max_pose_gap_ms", 50),
        ("pos_max_mm", 5), ("ang_max_deg", 1), ("pos_drift_mm", 4), ("ang_drift_deg", 0.8),
    ):
        as_finite_float(sample[key], f"#{sid} {key}", min_val=0, max_val=limit)
    pose = sample["d405_tracker_pose_interp"]
    world_camera = pose_to_se3_strict(pose["position_m"], pose["quaternion_xyzw"]) @ head_camera
    image = root / "d405" / f"{sid:03d}.png"
    if sample["d405_image"] != str(image.relative_to(root)) or image.resolve() != image or not image.is_file():
        raise ValueError(f"#{sid}: expected a session image: {image}")
    gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (cam.height, cam.width):
        raise ValueError(f"#{sid}: invalid raw image size")
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < 14:
        raise ValueError(f"#{sid}: need at least 14 ChArUco corners")
    points = board.getChessboardCorners()[ids.ravel()].astype(np.float64)
    pixels = corners.astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(points, pixels, cam.K, cam.D)
    if not ok:
        raise ValueError(f"#{sid}: solvePnP failed")
    camera_board = make_validated_se3(cv2.Rodrigues(rvec)[0], tvec.ravel())
    world_board = world_camera @ camera_board
    if (np.min(points @ camera_board[2, :3] + camera_board[2, 3]) <= 0
            or invert_validated_se3(camera_board)[2, 3] >= 0
            or -world_board[2, 2] < np.cos(np.deg2rad(15))):
        raise ValueError(f"#{sid}: invalid depth or table normal, check board and tracker")
    return _Observation(sid, world_camera, world_board, points, pixels)


def _rms_px(camera_board, points, pixels, cam) -> float:
    import cv2

    predicted = cv2.projectPoints(points, camera_board[:3, :3], camera_board[:3, 3], cam.K, cam.D)[0]
    return float(np.sqrt(np.mean(np.sum((predicted - pixels) ** 2, axis=-1))))


def _board_layout(data: dict) -> np.ndarray:
    spec = data["board"]
    cols = as_finite_int(spec["cols"], "cols")
    rows = as_finite_int(spec["rows"], "rows")
    if (cols, rows, spec["dict"]) != (7, 5, "DICT_5X5_100"):
        raise ValueError("Expected a 7x5 DICT_5X5_100 ChArUco board")
    square = as_finite_float(spec["square_mm"], "square_mm")
    marker = as_finite_float(spec["marker_mm"], "marker_mm")
    if not 0 < marker < square:
        raise ValueError("Expected 0 < marker_mm < square_mm")
    width = as_finite_float(data["board_width_mm"], "board_width_mm", min_val=0)
    if abs(width - cols * square) > 1:
        raise ValueError("格区实测宽度与会话格长相差超过 1 mm，请核对打印缩放")
    gap = as_finite_float(data["front_gap_mm"], "front_gap_mm", min_val=0)
    left = as_finite_float(data["center_left_mm"], "center_left_mm")
    height = as_finite_float(data["surface_mm"], "surface_mm", min_val=0)
    if data.get("origin_from_left_mm") is not None:
        as_finite_float(data["origin_from_left_mm"], "origin_from_left_mm", min_val=0)
    # 板原点在左上外角，板轴朝右、朝人、朝下。白边已实测，不再缩放。
    return make_validated_se3(
        [[0, -1, 0], [-1, 0, 0], [0, 0, -1]],
        np.array([gap + square * rows, left + square * cols / 2, height]) / 1000,
    )


def _view_groups(centers: list[np.ndarray]) -> list[list[int]]:
    # 任意两帧距离过近就必须同组，包括跨越分组边界的连拍。
    groups: list[list[int]] = []
    for i, center in enumerate(centers):
        merged = [i]
        remaining = []
        for group in groups:
            if any(np.linalg.norm(center - centers[j]) < _MIN_VIEW_SPACING_M for j in group):
                merged.extend(group)
            else:
                remaining.append(group)
        groups = [*remaining, sorted(merged)]
    if len(groups) < 4:
        raise ValueError(f"Need 4 distinct views at least 50 mm apart, found {len(groups)}")
    return sorted(groups)


def _fit_world_board(samples: list[_Observation], groups: list[list[int]], cam) -> np.ndarray:
    """各视角等权平均旋转，固定该旋转后用所有拟合角点联合求平移。"""
    import cv2

    pose = mean_se3([mean_se3([samples[i].world_board for i in group]) for group in groups])
    terms = [
        (samples[i], invert_validated_se3(samples[i].world_camera),
         1 / np.sqrt(len(group) * len(samples[i].points)))
        for group in groups for i in group
    ]
    for _ in range(10):
        residuals, jacobians = [], []
        for view, cw, weight in terms:
            cb = cw @ pose
            projected, jac = cv2.projectPoints(view.points, cb[:3, :3], cb[:3, 3], cam.K, cam.D)
            residuals.append(weight * (view.pixels - projected).ravel())
            # OpenCV 的平移导数位于相机系，未知量在世界系。
            jacobians.append(weight * jac[:, 3:6] @ cw[:3, :3])
        step, _, rank, _ = np.linalg.lstsq(np.vstack(jacobians), np.concatenate(residuals), rcond=None)
        if rank != 3:
            raise ValueError("Insufficient geometry to locate the board")
        pose[:3, 3] += step
        if np.linalg.norm(step) < 1e-9:
            return validate_se3(pose)
    raise ValueError("Table translation did not converge")


def calibrate_table(
    samples_json: Path | str, *, front_gap_mm: float, center_left_mm: float, board_width_mm: float,
    surface_mm: float = 0.0, origin_from_left_mm: float | None = None, config_path: Path | str | None = None,
) -> dict[str, Any]:
    """标尺朝人。实测格区近边到前沿距离、格区中心相对原点左偏和印刷面高度。"""
    import cv2

    path = Path(samples_json).expanduser().resolve()
    session = read_json(path)
    cfg = load_virtual_camera_config(config_path or DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH)
    cam, head_camera, camera_id = _head_camera(cfg)
    info = session["d405_camera_info"]
    topics = session["capture_meta"]["topics"]
    if (session["schema_version"] != 2 or topics["pose_topic"] != PIKA_HEAD_POSE_TOPIC
            or topics["d405_topic"] != PIKA_HEAD_COLOR_TOPIC or info["frame_id"] != PIKA_HEAD_COLOR_FRAME
            or (info["width"], info["height"]) != (cam.width, cam.height)
            or info["distortion_model"] != "plumb_bob" or cam.distortion_model != info["distortion_model"]
            or not np.allclose(as_finite_vec(info["K"], 9), cam.K.ravel(), atol=1e-4, rtol=0)
            or not np.allclose(as_finite_vec(info["D"], 5), cam.D, atol=1e-6, rtol=0)):
        raise ValueError("Expected synchronized raw head camera matching virtual_camera configuration")
    spec = session["board"]
    layout = {
        "board": spec, "board_width_mm": board_width_mm, "front_gap_mm": front_gap_mm,
        "center_left_mm": center_left_mm, "surface_mm": surface_mm, "origin_from_left_mm": origin_from_left_mm,
    }
    table_board = _board_layout(layout)
    board = cv2.aruco.CharucoBoard(
        (spec["cols"], spec["rows"]), spec["square_mm"] / 1000, spec["marker_mm"] / 1000,
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100),
    )
    detector = cv2.aruco.CharucoDetector(board)
    board_table = invert_validated_se3(table_board)
    samples: list[_Observation] = []
    window = as_finite_float(session["capture_meta"]["stationary_window_s"], "stationary_window_s",
                             min_val=0.1, max_val=0.85)
    stamp = -1.0
    for sample in session["samples"]:
        ts = as_finite_float(sample["d405_stamp_s"], "d405_stamp_s", min_val=0)
        if ts - stamp < window / 2 or (samples and sample["sample_id"] <= samples[-1].sid):
            raise ValueError("Duplicated, unsynchronized or unordered samples")
        stamp = ts
        observation = _board_pose(sample, path.parent, board, detector, cam, head_camera)
        if samples:
            # 固定板的任意两次估计相差超过两倍单帧容差，就不可能共享同一个合格桌面。
            delta = se3_error(samples[0].world_board @ board_table, observation.world_board @ board_table)
            if any(delta[k] > 2 * _LIMITS[k] for k in ("pos_err_mm", "rot_err_deg")):
                raise ValueError(
                    f"#{observation.sid}: tracker and fixed board disagree by "
                    f"{delta['pos_err_mm']:.1f} mm / {delta['rot_err_deg']:.2f} deg. "
                    "请先检查定位、板是否移动及头摄外参。"
                )
        samples.append(observation)
    centers = [sample.world_camera[:3, 3] for sample in samples]
    views = _view_groups(centers)
    # 近邻连拍只占一个视角的权重，最后一个独立视角全部留作验收。
    world_board = _fit_world_board(samples, views[:-1], cam)
    world_table = world_board @ board_table
    checks = []
    for view, group in enumerate(views):
        for i in group:
            sid, world_camera, measured, points, pixels = samples[i]
            camera_world = invert_validated_se3(world_camera)
            checks.append({
                "sample_id": sid, "view": view, "corners": len(points), "camera_m": centers[i].tolist(),
                "pnp_rms_px": _rms_px(camera_world @ measured, points, pixels, cam),
                "reprojection_rms_px": _rms_px(camera_world @ world_board, points, pixels, cam),
                **se3_error(measured @ board_table, world_table),
            })
    result = {
        "schema": _SCHEMA, "status": "PASS", "world_frame": PIKA_WORLD_FRAME, "axes": _AXES,
        "T_world_from_table": world_table.tolist(), "translation_unit": "m",
        **layout,
        "fit_method": "mean_rotation_pixel_translation_v1",
        "session": path.parent.name, "last_stamp_s": stamp, "camera_fingerprint": camera_id,
        "quality": {"views": len(views), "holdout_ids": [samples[i].sid for i in views[-1]], "samples": checks},
    }
    _check_quality(result["quality"])
    return {**result, "fingerprint": _fingerprint(result)}


def _check_quality(quality: dict) -> None:
    checks = quality["samples"]
    ordered = sorted(checks, key=lambda row: as_finite_int(row["sample_id"], "sample_id", min_val=0))
    views = _view_groups([as_finite_vec(row["camera_m"], 3) for row in ordered])
    if (len({row["sample_id"] for row in ordered}) != len(ordered)
            or as_finite_int(quality["views"]) != len(views)
            or quality["holdout_ids"] != [ordered[i]["sample_id"] for i in views[-1]]):
        raise ValueError("Invalid table calibration views or holdout")
    for view, group in enumerate(views):
        for i in group:
            row = ordered[i]
            if as_finite_int(row["view"]) != view:
                raise ValueError("Invalid table view assignment")
            as_finite_int(row["corners"], "corners", min_val=14, max_val=24)
            for key, limit in _LIMITS.items():
                as_finite_float(row[key], f"#{row['sample_id']} {key}", min_val=0, max_val=limit)


def validate_table_record(result: dict) -> None:
    if not isinstance(result, dict) or result.get("schema") != _SCHEMA or result.get("status") != "PASS":
        raise ValueError("Expected a PASS table calibration")
    if result.get("fingerprint") != _fingerprint({k: v for k, v in result.items() if k != "fingerprint"}):
        raise ValueError("Table calibration fingerprint mismatch")
    try:
        if result["world_frame"] != PIKA_WORLD_FRAME or result["axes"] != _AXES or result["translation_unit"] != "m":
            raise ValueError("Table frame mismatch")
        _board_layout(result)
        _check_quality(result["quality"])
        validate_se3(result["T_world_from_table"])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Incomplete table calibration: {exc}") from exc


def load_table_calibration(path: Path | str, *, config: VirtualCameraConfig | None = None) -> dict:
    result = read_json(Path(path).expanduser())
    validate_table_record(result)
    if result["camera_fingerprint"] != _head_camera(config or load_virtual_camera_config())[2]:
        raise ValueError("Table head camera configuration mismatch")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples_json", type=Path, help="固定标定板的 samples.json，至少 4 个不同视角")
    parser.add_argument("--board-width-mm", type=float, required=True, help="黑白格区实测宽度，不含左右白边 (mm)")
    parser.add_argument("--front-gap-mm", type=float, required=True, help="格区近边距桌前沿的实测距离 (mm)")
    parser.add_argument("--center-left-mm", type=float, required=True, help="格区中心相对前沿原点的横向偏移，左正右负 (mm)")
    parser.add_argument("--origin-from-left-mm", type=float, help="记录原点距左前角的距离 (mm)，用于工位复现")
    parser.add_argument("--surface-mm", type=float, default=0.0, help="印刷面高于裸桌面的距离 (mm)，默认忽略薄纸厚度")
    parser.add_argument("--config-path", type=Path, help="虚拟相机配置，读取其中的原始头摄内外参")
    parser.add_argument("--output", type=Path, required=True, help="新建标定 JSON，拒绝覆盖")
    args = parser.parse_args(argv)
    try:
        result = calibrate_table(
            args.samples_json, board_width_mm=args.board_width_mm, front_gap_mm=args.front_gap_mm,
            center_left_mm=args.center_left_mm,
            surface_mm=args.surface_mm, origin_from_left_mm=args.origin_from_left_mm, config_path=args.config_path,
        )
        output = args.output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)
            f.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"桌面标定未写入新结果，{exc}")
    quality = result["quality"]
    checks = quality["samples"]
    print(f"PASS  {quality['views']} 个视角，{len(checks)} 帧，独立验收帧 {quality['holdout_ids']}")
    print(f"最大原点偏差 {max(c['pos_err_mm'] for c in checks):.2f} mm，"
          f"最大姿态偏差 {max(c['rot_err_deg'] for c in checks):.2f}°")
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
