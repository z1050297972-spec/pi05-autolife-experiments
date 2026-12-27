"""固定标定板、移动头摄，验证从像素到桌面、再到逐帧双手的完整几何方向。"""

from functools import lru_cache
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from se3_math import (
    invert_validated_se3,
    make_validated_se3,
    rotmat_to_quat_xyzw,
    rpy_to_rotmat,
)
from virtual_camera import load_virtual_camera_config

WORLD_TABLE = make_validated_se3(rpy_to_rotmat(0.02, -0.03, 0.45), [0.3, -0.2, -0.08])
LAYOUT = dict(front_gap_mm=30.5, center_left_mm=25.0, surface_mm=2.0, board_width_mm=231.0)


def make_session(tmp_path: Path, *, near_boundary: bool = False) -> Path:
    cfg = load_virtual_camera_config()
    cam = cfg.pika_cameras["head"]
    camera_head = invert_validated_se3(cfg.active_pika_extrinsics["head"].T_parent_from_optical)
    data = {
        "schema_version": 2,
        "board": {"cols": 7, "rows": 5, "square_mm": 32.98, "marker_mm": 24.25, "dict": "DICT_5X5_100"},
        "d405_camera_info": {
            "width": cam.width, "height": cam.height, "distortion_model": cam.distortion_model,
            "K": cam.K.ravel().tolist(), "D": cam.D.tolist(), "frame_id": "camera_h_color_optical_frame",
        },
        "capture_meta": {"stationary_window_s": 0.5, "topics": {"pose_topic": "/pika_pose_h", "d405_topic": "/camera_h/color/image_raw"}},
        "samples": [],
    }
    board = cv2.aruco.CharucoBoard(
        (7, 5), 0.03298, 0.02425, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    )
    pattern = board.generateImage((1400, 1000))
    # 逐像素投射到已知桌平面，独立于待测的棋盘位姿求解。
    pixels = np.indices((cam.height, cam.width))[::-1].transpose(1, 2, 0).astype(np.float64)
    rays = cv2.undistortPoints(pixels.reshape(-1, 1, 2), cam.K, cam.D)
    rays = cv2.convertPointsToHomogeneous(rays).reshape(cam.height, cam.width, 3)
    (tmp_path / "d405").mkdir()
    poses = [(-0.24, 0.14), (0.25, 0.18), (0.12, -0.27), (-0.21, -0.22)]
    if near_boundary:
        poses[3:] = [(-0.24, -0.00261), (-0.24, -0.00361)]
    for i, (roll, pitch) in enumerate(poses):
        rotation = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]) @ rpy_to_rotmat(roll, pitch, 0.02)
        center = np.array([0.11295, 0.025, 0.002])
        origin = center - 0.36 * rotation[:, 2]
        world_head = WORLD_TABLE @ make_validated_se3(rotation, origin) @ camera_head
        direction = rays @ rotation.T
        xy = origin[:2] + (center[2] - origin[2]) * direction[:, :, :2] / direction[:, :, 2:3]
        uv = (np.array([0.14043, 0.19540]) - xy[:, :, ::-1]) * (200 / 0.03298) - 0.5
        image = cv2.remap(pattern, uv.astype(np.float32), None, cv2.INTER_LINEAR, borderValue=255)
        filename = f"d405/{i:03d}.png"
        assert cv2.imwrite(str(tmp_path / filename), cv2.GaussianBlur(image, (3, 3), 0.7))
        data["samples"].append({
            "sample_id": i, "index": i, "d405_image": filename, "d405_stamp_s": 1000.0 + i,
            "tracker_frame_id": "base_link", "pos_rms_mm": 0.1, "ang_rms_deg": 0.05, "max_pose_gap_ms": 13,
            "pos_max_mm": 0.3, "ang_max_deg": 0.1, "pos_drift_mm": 0.2, "ang_drift_deg": 0.05,
            "timestamp_fallback": {"d405": False, "tracker_count": 0},
            "d405_tracker_pose_interp": {
                "position_m": world_head[:3, 3].tolist(),
                "quaternion_xyzw": rotmat_to_quat_xyzw(world_head[:3, :3]).tolist(),
            },
        })
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(data))
    return path


@lru_cache(maxsize=1)
def synthetic_table_calibration() -> dict:
    from data_pipeline.table_calibration import calibrate_table

    with TemporaryDirectory() as tmp:
        return calibrate_table(make_session(Path(tmp)), **LAYOUT)


def write_synthetic_table_calibration(directory: Path) -> Path:
    path = directory / "table.json"
    path.write_text(json.dumps(synthetic_table_calibration()))
    return path


def write_synthetic_table_report(dataset: Path, deploy: dict, poses: list[np.ndarray]) -> None:
    from data_pipeline.table_poses import table_segment_summary, write_table_poses

    calibration = synthetic_table_calibration()
    segments = [
        {"export_episode_index": i, "length": len(seq), **table_segment_summary(seq)}
        for i, seq in enumerate(poses)
    ]
    write_table_poses(dataset / "meta", [
        {"length": len(seq), "table_poses": seq} for seq in poses
    ], calibration)
    report = {
        "table_calibration": calibration,
        "expected_state_format": deploy["expected_state_format"],
        "state_frame": "table",
        "autolife_deploy_meta": deploy,
        "episodes": [{"exported_segments": segments}],
    }
    (dataset / "meta/pi05_export_report.json").write_text(json.dumps(report))
