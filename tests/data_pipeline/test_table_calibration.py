"""固定标定板、移动头摄，验证从像素到桌面、再到逐帧双手的完整几何方向。"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from se3_math import (
    invert_validated_se3,
    make_validated_se3,
    rotmat_to_quat_xyzw,
    rpy_to_rotmat,
    se3_error,
)
from virtual_camera import load_virtual_camera_config

WORLD_TABLE = make_validated_se3(rpy_to_rotmat(0.02, -0.03, 0.45), [0.3, -0.2, -0.08])
LAYOUT = dict(front_gap_mm=30.5, center_left_mm=25.0, surface_mm=2.0, board_width_mm=231.0)


@pytest.fixture
def session(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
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
    if getattr(request, "param", None) == "near_boundary":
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


def test_camera_to_table_known_scene(session: Path):
    from data_pipeline.table_calibration import calibrate_table, load_table_calibration

    result = calibrate_table(session, **LAYOUT)
    error = se3_error(result["T_world_from_table"], WORLD_TABLE)
    assert error["pos_err_mm"] < 2
    assert error["rot_err_deg"] < 0.6
    assert result["quality"]["views"] == 4
    assert result["quality"]["holdout_ids"] == [3]
    assert result["status"] == "PASS"
    path = session.with_name("table.json")
    path.write_text(json.dumps(result))
    assert load_table_calibration(path) == result
    result["T_world_from_table"][2][3] += 0.2
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="fingerprint"):
        load_table_calibration(path)


@pytest.mark.parametrize("fault", ["same_view", "moved", "fallback", "intrinsics", "frame", "duplicate"])
def test_bad_session_cannot_pass(session: Path, fault: str):
    from data_pipeline.table_calibration import calibrate_table

    data = json.loads(session.read_text())
    last = data["samples"][-1]
    if fault == "same_view":
        for sample in data["samples"]:
            sample["d405_tracker_pose_interp"] = last["d405_tracker_pose_interp"]
            (session.parent / sample["d405_image"]).write_bytes((session.parent / last["d405_image"]).read_bytes())
    if fault == "moved":
        last["d405_tracker_pose_interp"]["position_m"][0] += 0.04
    if fault == "fallback":
        last["timestamp_fallback"]["d405"] = True
    if fault == "intrinsics":
        data["d405_camera_info"]["K"][0] = 410
    if fault == "frame":
        last["tracker_frame_id"] = "another_station"
    if fault == "duplicate":
        last["d405_stamp_s"] = data["samples"][0]["d405_stamp_s"]
    session.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        calibrate_table(session, **LAYOUT)


def test_cli_preserves_previous_calibration_and_requires_measured_offsets(session: Path):
    from data_pipeline.table_calibration import load_table_calibration, main

    path = session.with_name("table.json")
    args = [str(session), "--output", str(path)]
    with pytest.raises(SystemExit):
        main(args)
    assert not path.exists()
    args.extend(["--board-width-mm", "231", "--front-gap-mm", "30.5", "--center-left-mm", "25", "--surface-mm", "2",
                 "--origin-from-left-mm", "600"])
    assert main(args) == 0
    assert load_table_calibration(path)["origin_from_left_mm"] == 600
    assert se3_error(load_table_calibration(path)["T_world_from_table"], WORLD_TABLE)["pos_err_mm"] < 2
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    assert path.read_bytes() == before


def test_table_export_tracks_canonical_hands_and_preserves_model(session: Path, tmp_path: Path):
    from data_pipeline import export_dataset_to_pi05_lerobot
    from data_pipeline.table_calibration import calibrate_table
    from tests.data_pipeline.test_interactive_pipeline import _write_raw_episode

    raw = tmp_path / "raw"
    _write_raw_episode(raw / "episode0", n_frames=40, include_head=False)
    calibration = calibrate_table(session, **LAYOUT)
    path = tmp_path / "table.json"
    path.write_text(json.dumps(calibration))
    params = dict(raw_dir=raw, target_dir=tmp_path / "out", dataset_name="test", dry_run=True,
                  pika_left_offset_m=(0., 0., 0.017), pika_right_offset_m=(0., 0., -0.009))
    baseline = export_dataset_to_pi05_lerobot(**params)
    report = export_dataset_to_pi05_lerobot(**params, table_calibration=path)
    assert not params["target_dir"].exists()
    assert baseline["autolife_deploy_meta"] == report["autolife_deploy_meta"]
    assert "table_calibration" not in baseline
    assert report["table_calibration"] == calibration
    segment = report["episodes"][0]["exported_segments"][0]
    state = segment["table_start_20d"]
    assert len(state) == 20
    for side, offset, z in (("left", 0, 0.517), ("right", 10, 0.491)):
        world = np.array(calibration["T_world_from_table"]) @ [*state[offset:offset+3], 1]
        assert world[2] == pytest.approx(z, abs=1e-6)
        assert state[offset+9] == pytest.approx(0.06)
        assert segment["table_min_z_m"][side] <= state[offset+2]
    path.write_text('{"status":"FAIL"}')
    with pytest.raises(ValueError, match="PASS"):
        export_dataset_to_pi05_lerobot(**params, table_calibration=path)


def test_lerobot_table_rows_survive_strip(session: Path, tmp_path: Path, monkeypatch):
    from data_pipeline import export_dataset_to_pi05_lerobot, strip_umi_ego_dataset_to_umi
    from data_pipeline.umi_strip import read_parquet_table, sorted_chunk_parquets
    from policy_contract import STATE_20D_NAMES
    from tests.data_pipeline.test_interactive_pipeline import _write_raw_episode
    from data_pipeline.table_calibration import calibrate_table

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    raw, dst, umi = (tmp_path / name for name in ("raw", "ego", "umi"))
    for i in range(2):
        _write_raw_episode(raw / f"episode{i}", n_frames=32+i, include_head=True)
    for image in raw.glob("episode*/camera/color/*/*.png"):
        image.write_bytes((session.parent / "d405/000.png").read_bytes())
    calibration = calibrate_table(session, **LAYOUT)
    path = tmp_path / "table.json"
    path.write_text(json.dumps(calibration))
    report = export_dataset_to_pi05_lerobot(
        raw_dir=raw, target_dir=dst, dataset_name="table_test", table_calibration=path,
        pika_left_offset_m=(0.0, 0.0, 0.013), pika_right_offset_m=(0.0, 0.0, -0.007),
    )
    filename = "meta/table_poses.parquet"
    poses = read_parquet_table(dst / filename)
    assert poses.num_rows == report["total_exported_frames"] == 65
    assert poses.column_names == ["index", "episode_index", "frame_index", *STATE_20D_NAMES]
    assert poses.schema.metadata[b"table_fingerprint"].decode() == calibration["fingerprint"]
    for column in ("index", "episode_index", "frame_index"):
        expected = [v for pf in sorted_chunk_parquets(dst / "data") for v in read_parquet_table(pf)[column].to_pylist()]
        assert poses[column].to_pylist() == expected
    for side, z in (("left", 0.513), ("right", 0.493)):
        xyz = np.array([poses[f"{side}_{axis}"].to_pylist() for axis in "xyz"])
        world = np.array(calibration["T_world_from_table"]) @ np.vstack([xyz, np.ones(poses.num_rows)])
        np.testing.assert_allclose(world[2], z, atol=1e-6)
        np.testing.assert_allclose(poses[f"{side}_gripper"].to_pylist(), 0.06, atol=1e-6)
    strip_umi_ego_dataset_to_umi(dst, umi)
    assert (umi / filename).read_bytes() == (dst / filename).read_bytes()
    assert json.loads((umi / "meta/pi05_export_report.json").read_text())["table_calibration"] == calibration
    from data_pipeline import verify_stripped_umi_dataset

    import pyarrow as pa
    import pyarrow.parquet as pq

    copy = (dst / filename).read_bytes()
    shifted = poses.set_column(3, "left_x", pa.array(poses["left_x"].to_numpy() + 0.01))
    pq.write_table(shifted, dst / filename)
    with pytest.raises(ValueError, match="table_poses"):
        strip_umi_ego_dataset_to_umi(dst, tmp_path / "shifted")
    (dst / filename).write_bytes(copy)
    manifest = umi / "meta/pi05_export_report.json"
    before = manifest.read_bytes()
    bad = json.loads(before)
    del bad["episodes"][0]["exported_segments"][0]["table_min_z_m"]
    manifest.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="table_poses"):
        verify_stripped_umi_dataset(dst, umi, run_scheme_a_dry_run=False)
    manifest.write_bytes(before)
    (umi / filename).unlink()
    with pytest.raises((ValueError, AssertionError), match="table_poses"):
        verify_stripped_umi_dataset(dst, umi, run_scheme_a_dry_run=False)
    (dst / filename).unlink()
    with pytest.raises((FileNotFoundError, ValueError), match="table_poses"):
        strip_umi_ego_dataset_to_umi(dst, tmp_path / "broken")


def test_interactive_does_not_silently_fall_back_for_bad_table(tmp_path: Path):
    from data_pipeline.interactive_cli import build_arg_parser, run_interactive_session
    from tests.data_pipeline.test_interactive_pipeline import _write_raw_episode

    raw = tmp_path / "raw"
    _write_raw_episode(raw / "episode0")
    path = tmp_path / "wrong_station.json"
    path.write_text('{"status":"FAIL"}')
    opts = build_arg_parser().parse_args(["--input", str(raw), "--table-calibration", str(path)])
    out = tmp_path / "out"
    answers = iter(["1", str(out), "y", "test", "", "y", "0"])
    lines = []
    assert run_interactive_session(
        initial_input=opts.input, table_calibration=opts.table_calibration, config_path=tmp_path / "prefs.json",
        input_fn=lambda _: next(answers), output_fn=lines.append,
    ) == 0
    assert str(path) in "\n".join(lines)
    log = json.loads((out / "log.json").read_text())["records"][0]
    assert log["status"] == "failed" and "PASS" in log["error"]
    assert log["params"]["table_calibration"] == str(path)
    assert not (out / "test").exists()


def test_pivot_reports_drive_table_height_and_validate_reference(session: Path, tmp_path: Path):
    from data_pipeline import export_dataset_to_pi05_lerobot
    from data_pipeline.table_calibration import calibrate_table
    from tests.data_pipeline.test_interactive_pipeline import _write_raw_episode

    raw = tmp_path / "raw"
    _write_raw_episode(raw / "episode0", include_head=False)
    record = calibrate_table(session, **LAYOUT)
    table = tmp_path / "table.json"
    table.write_text(json.dumps(record))
    pair = (tmp_path / "l.json", tmp_path / "r.json")
    for side, path in zip(("left", "right"), pair):
        path.write_text(json.dumps({
            "status": "PASS", "reference_name": "pad_bbox_center", "side": side,
            "t_body_from_reference_m": [0, 0, 0],
        }))
    params = dict(raw_dir=raw, target_dir=tmp_path / "out", dataset_name="test", dry_run=True,
                  table_calibration=table, pika_pivot_reports=pair)
    from data_pipeline.interactive_cli import build_arg_parser

    args = build_arg_parser().parse_args(["--pika-pivot-reports", *map(str, pair)])
    assert tuple(args.pika_pivot_reports) == pair
    assert export_dataset_to_pi05_lerobot(**params)["pika_offset_calibrated"] is True
    left = json.loads(pair[0].read_text())
    left["t_body_from_reference_m"][2] = 0.012
    pair[0].write_text(json.dumps(left))
    report = export_dataset_to_pi05_lerobot(**params)
    start = report["episodes"][0]["exported_segments"][0]["table_start_20d"]
    assert (np.array(record["T_world_from_table"]) @ [*start[:3], 1])[2] == pytest.approx(0.512)
    with pytest.raises(ValueError):
        export_dataset_to_pi05_lerobot(**params, pika_left_offset_m=(0.0, 0.0, 0.012))
    for invalid in ({"status": "WARN"}, {"side": "right"}, {"side": None}, {"reference_name": "distal_tip"},
                    {"true_residual_m": [0.0, 0.0, 0.01]}):
        pair[0].write_text(json.dumps({**left, **invalid}))
        with pytest.raises(ValueError):
            export_dataset_to_pi05_lerobot(**params)
    contact_only = {**left, "pivot_point_name": "pad_bbox_center", "setback_m": 0.01}
    del contact_only["reference_name"]
    for invalid in ({"status": "FAIL", "arms": {"left": left}}, contact_only):
        pair[0].write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            export_dataset_to_pi05_lerobot(**params)


def test_inconsistent_tracker_motion_is_reported_before_requesting_more_views(session: Path):
    from data_pipeline.table_calibration import calibrate_table

    data = json.loads(session.read_text())
    data["samples"] = data["samples"][:2]
    from se3_math import quat_xyzw_to_rotmat

    first, second = (s["d405_tracker_pose_interp"] for s in data["samples"])
    second["position_m"] = first["position_m"]
    rotation = rpy_to_rotmat(0.0, 0.0, 0.24) @ quat_xyzw_to_rotmat(second["quaternion_xyzw"])
    second["quaternion_xyzw"] = rotmat_to_quat_xyzw(rotation).tolist()
    session.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="tracker.*board"):
        calibrate_table(session, **LAYOUT)


def test_session_rejects_size_mismatch_mixed_samples_and_false_quality(session: Path, tmp_path: Path):
    import hashlib
    from data_pipeline.table_calibration import calibrate_table, load_table_calibration
    from virtual_camera import DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH

    data = session.read_text()
    for fault in ("print_size", "timing", "mixed", "motion", "column_type"):
        change = json.loads(data)
        if fault == "print_size":
            change["board"].update(square_mm=34, marker_mm=25)
        if fault == "timing":
            change["samples"][1]["d405_stamp_s"] = 1000.000001
        if fault == "mixed":
            alternate = tmp_path / "other" / "d405" / "003.png"
            alternate.parent.mkdir(parents=True)
            alternate.write_bytes((tmp_path / "d405" / "003.png").read_bytes())
            change["samples"][-1]["d405_image"] = "other/d405/003.png"
        if fault == "motion":
            change["samples"][-1]["ang_drift_deg"] = 12.0
        if fault == "column_type":
            change["board"]["cols"] = 7.0
        session.write_text(json.dumps(change))
        with pytest.raises(ValueError):
            calibrate_table(session, **LAYOUT)
    session.write_text(data)
    cfg = tmp_path / "wrong.yaml"
    cfg.write_text(DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH.read_text().replace('"pika_h"', '"pika_l_e_star"'))
    with pytest.raises(ValueError):
        calibrate_table(session, **LAYOUT, config_path=cfg)
    good = calibrate_table(session, **LAYOUT)
    path = tmp_path / "bad.json"
    for fault in ("quality", "board", "front_gap_mm", "center_left_mm", "empty_holdout", "reprojection"):
        record = json.loads(json.dumps(good))
        if fault == "empty_holdout":
            record["quality"]["holdout_ids"] = []
        elif fault == "reprojection":
            record["quality"]["samples"][-1]["pnp_rms_px"] = 888
        else:
            del record[fault]
        del record["fingerprint"]
        raw = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        record["fingerprint"] = hashlib.sha256(raw).hexdigest()
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            load_table_calibration(path)


@pytest.mark.parametrize("session", ["near_boundary"], indirect=True)
def test_nearby_frames_cannot_be_split_between_fit_and_holdout(session: Path):
    from data_pipeline.table_calibration import calibrate_table

    with pytest.raises(ValueError, match="distinct views"):
        calibrate_table(session, **LAYOUT)


def test_cli_station_selection_and_preferences_stay_separate(tmp_path: Path):
    from data_pipeline.interactive_cli import run_interactive_session
    from tests.data_pipeline.test_interactive_pipeline import _write_raw_episode

    raw = tmp_path / "new"
    _write_raw_episode(raw / "episode0")
    source = tmp_path / "station.json"
    source.write_text('{"status":"PASS","must_not_overwrite":true}')
    before = source.read_bytes()
    lines = []
    answers = iter([str(raw), "0"])
    run_interactive_session(initial_input=tmp_path / "absent", table_calibration=source,
                            input_fn=lambda _: next(answers), output_fn=lines.append)
    assert "未启用" in next(line for line in lines if "[6]" in line)
    for options in ({"table_calibration": source}, {"pika_pivot_reports": (source, tmp_path / "r.json")}):
        answers = iter(["4", str(tmp_path / "out"), "y", "0"])
        code = run_interactive_session(initial_input=raw, config_path=source, **options,
                                       input_fn=lambda _: next(answers), output_fn=lines.append)
        assert source.read_bytes() == before
        assert code != 0


def test_joint_translation_minimizes_pixel_loss_without_holdout(session: Path):
    from data_pipeline.table_calibration import calibrate_table
    from se3_math import pose_to_se3_strict

    data = json.loads(session.read_text())
    data["samples"][0]["d405_tracker_pose_interp"]["position_m"][2] += 0.006
    session.write_text(json.dumps(data))
    result = calibrate_table(session, **LAYOUT)
    world_table = np.array(result["T_world_from_table"])
    cfg = load_virtual_camera_config()
    cam = cfg.pika_cameras["head"]
    board = cv2.aruco.CharucoBoard(
        (7, 5), 0.03298, 0.02425, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    )
    detector = cv2.aruco.CharucoDetector(board)
    views = []
    for sample in data["samples"][:3]:
        pose = sample["d405_tracker_pose_interp"]
        world_head = pose_to_se3_strict(pose["position_m"], pose["quaternion_xyzw"])
        wc = world_head @ cfg.active_pika_extrinsics["head"].T_parent_from_optical
        pixels, ids, _, _ = detector.detectBoard(cv2.imread(str(session.parent / sample["d405_image"]), 0))
        xy = board.getChessboardCorners()[ids.ravel()].astype(float)
        points = np.column_stack([0.19540 - xy[:, 1], 0.14043 - xy[:, 0], np.full(len(xy), 0.002)])
        views.append((invert_validated_se3(wc), points, pixels))

    def loss(shift):
        t = world_table.copy()
        t[:3, 3] += shift
        total = 0
        for cw, points, pixels in views:
            ct = cw @ t
            pred = cv2.projectPoints(points, ct[:3, :3], ct[:3, 3], cam.K, cam.D)[0]
            total += np.mean((pred - pixels) ** 2)
        return total

    assert all(loss(0) < loss(step) for step in np.vstack([np.eye(3), -np.eye(3)]) * 0.0001)
    data["samples"][-1]["d405_tracker_pose_interp"]["position_m"][0] += 0.001
    session.write_text(json.dumps(data))
    other = calibrate_table(session, **LAYOUT)
    np.testing.assert_array_equal(world_table, other["T_world_from_table"])
