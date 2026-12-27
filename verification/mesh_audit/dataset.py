"""绑定已导出的桌面系示范、实际训练向量与原始 episode 编号。"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from data_pipeline.table_poses import TABLE_POSES, check_table_poses
from data_pipeline.umi_strip import read_json, read_parquet_table
from policy_contract import (
    CANONICAL_INTER_HAND_STATE_FORMAT, STATE_20D_NAMES, encode_trajectory_step_actions_20d, unpack_state_20d,
    validate_scheme_a_deploy,
)
from relative_pose import transform_bimanual_20d_to_inter_hand
from robot_posture.config_loader import load_posture_config
from se3_math import as_finite_int, as_strict_bool
from verification.dataset_checks import (
    check_dataset_counts, is_exact_int, load_lerobot_parquet_episodes_strict, read_audit_metadata,
)
from verification.stage_audits.action_parquet_checks import check_action_manifest


def read_dataset(dataset: Path) -> tuple[dict, list[dict]]:
    meta = dataset / "meta"
    report = read_json(meta / "pi05_export_report.json")
    if not check_table_poses(meta, report):
        raise ValueError("Mesh audit requires calibrated table_poses.parquet")
    info, deploy, _, stats, _, chunk, errors = check_action_manifest(*read_audit_metadata(dataset))
    max_open_m = validate_scheme_a_deploy(deploy)
    cfg = load_posture_config()
    if (report.get("pika_pivot_reference", cfg.gripper_reference) != cfg.gripper_reference
            or report["gripper_normalization"]["max_open_m"] != max_open_m
            or max_open_m > cfg.pika_gripper.max_open_m
            or deploy != report["autolife_deploy_meta"]
            or as_strict_bool(report["pika_offset_calibrated"], "pika_offset_calibrated")
            is not deploy["pika_offset_calibrated"]):
        raise ValueError("Incompatible fingertip reference, gripper calibration or deployment metadata")
    data = load_lerobot_parquet_episodes_strict(dataset)
    eps = data["episodes"]
    errors.extend(data["schema_mismatches"])
    n = check_dataset_counts(info, stats, eps, errors)
    if (not eps or not is_exact_int(report["total_exported_frames"], n)
            or not is_exact_int(report["total_exported_episodes"], len(eps))):
        errors.append("Missing episodes or inconsistent exported counts")
    if (deploy.get("expected_state_format") != CANONICAL_INTER_HAND_STATE_FORMAT
            or deploy.get("calibration_fingerprint") != report["calibration_fingerprint"]
            or info.get("fps") != report["fps"] or info["fps"] != deploy["control_hz"]):
        errors.append("Incompatible state format, calibration or sampling rate")
    if data["action_arrow_dtypes"] != ["float"] or data["state_arrow_dtypes"] != ["float"]:
        errors.append("Expected float32 state/action columns")
    if errors:
        raise ValueError(", ".join(errors))

    table = read_parquet_table(meta / TABLE_POSES)
    frames = table["frame_index"].to_numpy()
    poses = np.column_stack([table[k].to_numpy() for k in STATE_20D_NAMES])
    segments = [(src, seg) for src in report["episodes"] for seg in src.get("exported_segments", [])]
    names = (meta / "episode_list.txt").read_text(encoding="utf-8").splitlines()
    digest = sha256()
    result = []
    for ep, (src, seg), label in zip(eps, segments, names, strict=True):
        ix, size = ep["episode_index"], ep["n_frames"]
        name = seg["source_episode"]
        start = as_finite_int(seg["ref_start"], "ref_start", min_val=0)
        end = as_finite_int(seg["ref_end"], "ref_end", min_val=start + 2)
        segment = as_finite_int(seg["segment_index"], "segment_index", min_val=0)
        if (not name or name != src["episode_name"] or end - start != size or seg["length"] != size
                or seg["export_episode_index"] != ix or label != f"{name}_seg{segment} [{start}:{end})"):
            raise ValueError(f"Inconsistent source mapping for export {ix}")
        indices = ep["global_indices"]
        if frames.dtype.kind not in "iu" or not np.array_equal(frames[indices], np.arange(size)):
            raise ValueError(f"Invalid frame indices for {name}")
        part = poses[indices]
        if not np.allclose(transform_bimanual_20d_to_inter_hand(part), ep["states"], rtol=0, atol=1e-7):
            raise ValueError(f"observation.state disagrees with table poses for {name}")
        hands = [unpack_state_20d(row, max_open_m=max_open_m) for row in part]
        actions = encode_trajectory_step_actions_20d(
            [h["left"][0] for h in hands], part[:, 9], [h["right"][0] for h in hands], part[:, 19],
            max_open_m=max_open_m,
        )
        if not np.allclose(actions, ep["actions"], rtol=0, atol=1e-7):
            raise ValueError(f"action disagrees with table poses for {name}")
        digest.update(label.encode())
        digest.update(seg["table_poses_sha256"].encode())
        for key in ("states", "actions"):
            digest.update(np.ascontiguousarray(ep[key], dtype="<f4"))
        result.append(dict(episode_index=ix, source_episode=name, segment_index=segment, ref_start=start,
                           table_states=part, actions=ep["actions"]))
    return dict(
        path=str(dataset.resolve()), total_frames=n, total_episodes=len(eps), source_hz=info["fps"],
        chunk_size=chunk, k_exec=as_finite_int(deploy["recommended_bringup_k_exec"], "k_exec",
                                              min_val=1, max_val=chunk),
        geometry_sha256=digest.hexdigest(), table_fingerprint=report["table_calibration"]["fingerprint"],
        origin_from_left_mm=report["table_calibration"].get("origin_from_left_mm"),
        calibration_fingerprint=report["calibration_fingerprint"],
        expected_state_format=deploy["expected_state_format"], max_open_m=max_open_m,
        pika_offset_calibrated=report["pika_offset_calibrated"],
    ), result
