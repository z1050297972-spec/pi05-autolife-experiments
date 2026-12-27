"""独立离线验收。原数据只读，整批报告一次性安装。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import multiprocessing
from pathlib import Path

import numpy as np

import embodiment_specs
from data_pipeline.umi_strip.parquet_io import (
    check_non_overlapping_paths, resolve_dataset_destination, staged_dataset, write_json,
)
from embodiment_specs import DEFAULT_BASE_LINK, VALID_ARM_SIDES
from robot_posture import config_loader
from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON
from se3_math import as_positive_int
from verification.mesh_audit.dataset import read_dataset
from verification.mesh_audit.replay import FixedStartReplay
from verification.mesh_audit.scene import CollisionScene
from verification.paths import EXP_ROOT


def _model_info(replay: FixedStartReplay, init_path: Path) -> dict:
    scene = replay.scene
    cfg = scene.cfg
    paths = [cfg.source_path, cfg.gripper_source_path, cfg.virtual_camera_source_path,
             cfg.autolife_kinematics.model_urdf_path, init_path]
    controller = getattr(embodiment_specs, "AUTOLIFE_CONTROLLER_REL_PATH", None)
    if controller is not None:
        paths.append(EXP_ROOT / controller)
    bounds = getattr(scene.mapper, "command_bounds_01", (0., 1.))
    return dict(
        input_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
        meshes=scene.assets, excluded_pairs=sorted(sorted(p) for p in scene.adjacent if p <= scene.assets.keys()),
        reference=cfg.gripper_reference,
        table_size_m=scene.table_size, table_origin_in_base_m=scene.table_origin,
        controller_mode=getattr(config_loader, "DEFAULT_CONTROLLER_MODE", "URDF_ONLY"),
        command_gap_m=[scene.mapper.gripper_01_to_opening_m(x) for x in bounds],
        initial_gap_m={s: scene.mapper.gripper_01_to_opening_m(replay.init["initial_gripper_01"][s])
                       for s in VALID_ARM_SIDES},
        arm_limits_rad={s: np.asarray(replay.ik.joint_limits_rad(s)).tolist() for s in VALID_ARM_SIDES},
        arm_velocity_limits_rad_s={s: replay.ik.arm_velocity_limits_rad_s(s).tolist() for s in VALID_ARM_SIDES},
        hz=replay.hz, **replay.limits,
    )


def _audit_partition(args: tuple) -> tuple[dict, list]:
    meta, episodes, init_path = args
    scene = CollisionScene()
    replay = FixedStartReplay(scene, init_path)
    model = _model_info(replay, init_path)
    results = []
    for ep in episodes:
        key = {k: ep[k] for k in ("source_episode", "episode_index", "segment_index", "ref_start")}
        trace = replay.run(ep["actions"], chunk_size=meta["chunk_size"], k_exec=meta["k_exec"])
        recorded = scene.check_recorded(ep["table_states"], origin_from_left_mm=meta["origin_from_left_mm"])
        simulated = scene.check_robot(trace.frames, replay.init)
        contacts = []
        for mode, hits in (("recorded", recorded), ("replay", simulated)):
            for hit in hits:
                step = hit["step"]
                frame = step if mode == "recorded" else float(trace.source_frames[step])
                x, y, z = hit.pop("point_world_m")
                contacts.append(dict(**key, mode=mode, **hit, frame_index=frame, ref_frame=key["ref_start"] + frame,
                                     source_s=frame / meta["source_hz"], replay_s=step / replay.hz if mode == "replay" else None,
                                     x_m=x, y_m=y, z_m=z))
        status = "PASS" if trace.faithful else "INCOMPLETE"
        if contacts:
            status = "FAIL"
        row = dict(
            **key, status=status, source_frames=len(ep["actions"]), planned_steps=len(trace.source_frames),
            replayed_steps=len(trace.frames), complete=trace.complete, clamped_steps=trace.clamped_steps,
            faithful=trace.faithful, max_ik_pos_mm=trace.max_ik_pos_mm, max_ik_rot_deg=trace.max_ik_rot_deg,
            min_joint_margin_deg=trace.min_joint_margin_deg, max_speed_ratio=trace.max_speed_ratio,
            joint_jump=trace.joint_jump,
            stop_reason=trace.stop_reason, last_replayed_frame=float(trace.source_frames[len(trace.frames)-1]),
            recorded_hit_frames=len({h["step"] for h in recorded}),
            replay_hit_steps=len({h["step"] for h in simulated}),
        )
        results.append((row, contacts))
    return model, results


def audit_dataset(dataset: Path, output: Path, *, workers: int = 1,
                  init_pose: Path = DEFAULT_INIT_POSE_JSON) -> dict:
    dataset = dataset.expanduser().resolve(strict=True)
    output = resolve_dataset_destination(output)
    check_non_overlapping_paths(dataset, output)
    with staged_dataset(output, overwrite=False) as staging:
        meta, episodes = read_dataset(dataset)
        n = min(as_positive_int(workers, "workers"), len(episodes))
        parts = [(meta, episodes[i::n], init_pose.expanduser().resolve(strict=True)) for i in range(n)]
        if n == 1:
            batches = [_audit_partition(parts[0])]
        else:
            with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn")) as pool:
                batches = list(pool.map(_audit_partition, parts))
        model = batches[0][0]
        if any(m != model for m, _ in batches):
            raise ValueError("Model inputs changed during audit")

        results = sorted((pair for _, batch in batches for pair in batch), key=lambda p: p[0]["episode_index"])
        rows = [row for row, _ in results]
        # 同一原始示范切成多段时，任一段失败会否决该来源的所有片段。
        statuses = {}
        for row in rows:
            name = row["source_episode"]
            if name not in statuses or statuses[name] == "PASS" or row["status"] == "FAIL":
                statuses[name] = row["status"]
        for row in rows:
            row["source_status"] = statuses[row["source_episode"]]
        status = "FAIL" if "FAIL" in statuses.values() else "INCOMPLETE" if "INCOMPLETE" in statuses.values() else "PASS"
        summary = dict(
            schema="mesh_audit_v1", status=status, dataset=meta, model=model,
            coordinate_frames={"recorded": "table", "replay": DEFAULT_BASE_LINK},
            sampling="recorded frames + fixed-start closed-loop substeps, discrete",
            coverage="recorded wrists and grippers; replay all non-adjacent links; finite tabletop in both",
            limitations="no tracked objects; containment requires closed outer mesh; no continuous-time guarantee",
            failed_sources=[s for s in statuses if statuses[s] == "FAIL"],
            incomplete_sources=[s for s in statuses if statuses[s] == "INCOMPLETE"],
            passed_sources=[s for s in statuses if statuses[s] == "PASS"],
            episodes=rows,
        )
        witnesses = []
        for _, contacts in results:
            for c in contacts:
                if "T_world_link" in c:
                    poses = c.pop("T_world_link")
                    witnesses.append(dict(**c, T_world_link=poses))
        write_json(staging / "witnesses.json", witnesses, indent=2, allow_nan=False)
        write_json(staging / "audit.json", summary, indent=2, allow_nan=False)
        with (staging / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (staging / "contacts.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "source_episode", "episode_index", "segment_index", "ref_start", "mode", "step",
                "frame_index", "ref_frame", "source_s", "replay_s", "group", "link_a", "link_b",
                "kind", "triangle_a", "triangle_b", "x_m", "y_m", "z_m",
            ])
            writer.writeheader()
            for _, contacts in results:
                writer.writerows(contacts)
    return summary
