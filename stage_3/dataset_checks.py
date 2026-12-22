"""Stage 3 门禁 4 & 总控：LeRobot Parquet 数据集、双清单元数据、chunk 统计量与跨端代码契约核验。"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterator

import numpy as np

from common.action import compose_step_deltas_to_chunk_anchored
from common.contract import (
    ACTION_20D_NAMES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    STATE_20D_NAMES,
)
from common.geometry import reject_booleans
from common.paths import EXP_ROOT, PIKA_EXPORTER
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23
from stage_3.encoding import (
    apply_action_20d_to_autolife_wrists,
    encode_chunk_anchored_actions_20d,
    pose9d_col_major_to_se3,
    rollout_action_chunk_on_autolife,
    unpack_bimanual_action_20d,
)
from stage_3.roundtrip_checks import (
    _load_raw_episode_aligned_poses,
    verify_base_frame_invariance,
    verify_roundtrip_and_noise_stress,
)

DEFAULT_RAW_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")
DEFAULT_LEROBOT_DATASET = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1_lerobot_pi05")
DEFAULT_STAGE_5_SAFETY = EXP_ROOT / "stage_5" / "safety_interface.py"
DEFAULT_PIKA_EXPORTER = PIKA_EXPORTER


@contextlib.contextmanager
def _load_stage5_submodule(stage_5_safety_path: Path, submodule: str) -> Iterator[tuple[Any, Path]]:
    """严格校验并按目标路径加载 stage_5 子模块（外部副本临时隔离加载并在 finally 还原 sys.modules/sys.path）。"""
    s5_path = Path(stage_5_safety_path).resolve()
    if not s5_path.is_file():
        raise FileNotFoundError(f"Stage 5 safety interface not found: {s5_path}")
    s5_pkg_dir = s5_path.parent
    expected_target = (s5_pkg_dir / f"{submodule}.py").resolve()
    if (
        s5_path.suffix != ".py"
        or s5_path.name != "safety_interface.py"
        or s5_pkg_dir.name != "stage_5"
        or not (s5_pkg_dir / "__init__.py").is_file()
        or not (s5_pkg_dir / "ros2_bridge.py").is_file()
        or not expected_target.is_file()
    ):
        raise ValueError(
            f"Invalid stage_5_safety_path {s5_path}: expected a valid 'stage_5/safety_interface.py' "
            "inside a stage_5 package directory containing '__init__.py' and 'ros2_bridge.py'."
        )

    local_s5_dir = (EXP_ROOT / "stage_5").resolve()
    if s5_pkg_dir == local_s5_dir:
        mod = importlib.import_module(f"stage_5.{submodule}")
        mod_file = Path(getattr(mod, "__file__", "") or "").resolve()
        if mod_file != expected_target:
            raise ValueError(f"Resolved stage_5.{submodule} file {mod_file} does not match {expected_target}.")
        yield mod, mod_file
        return

    pkg_root = s5_pkg_dir.parent.resolve()
    exp_root_resolved = EXP_ROOT.resolve()

    def _is_isolated_pkg(mod_name: str) -> bool:
        return (
            mod_name == "stage_5"
            or mod_name.startswith("stage_5.")
            or mod_name == "common"
            or mod_name.startswith("common.")
        )

    def _path_resolves_to(entry: str, target: Path) -> bool:
        try:
            return Path(entry or ".").resolve() == target
        except OSError:
            return False

    saved_modules = {k: v for k, v in sys.modules.items() if _is_isolated_pkg(k)}
    saved_path = list(sys.path)
    try:
        for k in list(saved_modules.keys()):
            sys.modules.pop(k, None)
        sys.path[:] = [str(pkg_root)] + [
            p
            for p in saved_path
            if not _path_resolves_to(p, exp_root_resolved) and not _path_resolves_to(p, pkg_root)
        ]
        importlib.invalidate_caches()
        mod = importlib.import_module(f"stage_5.{submodule}")
        mod_file = Path(getattr(mod, "__file__", "") or "").resolve()
        if mod_file.parent != s5_pkg_dir or mod_file != expected_target:
            raise ValueError(f"External stage_5.{submodule} resolved to {mod_file}, expected {expected_target}.")
        for dep_name in [k for k in sys.modules if _is_isolated_pkg(k)]:
            dep_mod = sys.modules[dep_name]
            dep_file = getattr(dep_mod, "__file__", None)
            if dep_file:
                resolved_dep = Path(dep_file).resolve()
                if not resolved_dep.is_relative_to(pkg_root):
                    raise ImportError(
                        f"External dependency {dep_name!r} resolved to {resolved_dep}, outside {pkg_root}."
                    )
            else:
                dep_paths = list(getattr(dep_mod, "__path__", ()) or ())
                if not dep_paths or not all(Path(p).resolve().is_relative_to(pkg_root) for p in dep_paths):
                    raise ImportError(
                        f"External dependency {dep_name!r} resolved outside {pkg_root}: {dep_paths!r}."
                    )
        yield mod, mod_file
    finally:
        for k in [k for k in sys.modules if _is_isolated_pkg(k)]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        importlib.invalidate_caches()


def _load_lerobot_parquet_episodes(dataset_dir: Path) -> list[dict[str, Any]]:
    """读取 LeRobot v3.0 20D Parquet（按 episode_index 分组返回 state/action/index）。"""
    import pyarrow.parquet as pq

    ds = Path(dataset_dir).resolve()
    pq_files = sorted((ds / "data").glob("**/*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No parquet files found under {ds / 'data'}.")

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ep_idx: list[np.ndarray] = []
    all_global_idx: list[np.ndarray] = []
    for pf in pq_files:
        tbl = pq.read_table(pf)
        all_states.append(np.vstack(tbl["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float64))
        all_actions.append(np.vstack(tbl["action"].to_numpy(zero_copy_only=False)).astype(np.float64))
        all_ep_idx.append(tbl["episode_index"].to_numpy().astype(np.int64))
        all_global_idx.append(tbl["index"].to_numpy().astype(np.int64))

    states = np.vstack(all_states)
    actions = np.vstack(all_actions)
    ep_idx = np.concatenate(all_ep_idx)
    global_idx = np.concatenate(all_global_idx)

    episodes: list[dict[str, Any]] = []
    for eid in np.unique(ep_idx):
        mask = ep_idx == eid
        episodes.append(
            {
                "episode_index": int(eid),
                "n_frames": int(np.sum(mask)),
                "states": states[mask],
                "actions": actions[mask],
                "global_indices": global_idx[mask],
            }
        )
    return episodes


def verify_lerobot_dataset_and_cross_contracts(
    dataset_dir: Path,
    *,
    reference: str = "pad_bbox_center",
    stage_5_safety_path: Path | None = DEFAULT_STAGE_5_SAFETY,
    pika_exporter_path: Path | None = DEFAULT_PIKA_EXPORTER,
) -> dict[str, Any]:
    """门禁 4：核验已导出 20D LeRobot Parquet 数据集、双清单元数据、chunk 统计量与双端代码契约一致。"""
    ds = Path(dataset_dir).resolve()
    if not ds.is_dir():
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")
    info_raw = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
    deploy_meta_raw = json.loads((ds / "meta" / "autolife_deploy_meta.json").read_text(encoding="utf-8"))
    chunk_stats_raw = json.loads((ds / "meta" / "pi05_chunk_anchored_stats.json").read_text(encoding="utf-8"))
    info = info_raw if isinstance(info_raw, dict) else {}
    deploy_meta = deploy_meta_raw if isinstance(deploy_meta_raw, dict) else {}
    chunk_stats = chunk_stats_raw if isinstance(chunk_stats_raw, dict) else {}
    stats_meta = chunk_stats.get("_meta")
    if not isinstance(stats_meta, dict):
        stats_meta = {}

    features_obj = info.get("features")
    features = features_obj if isinstance(features_obj, dict) else {}
    action_feat_obj = features.get("action")
    action_feat = action_feat_obj if isinstance(action_feat_obj, dict) else {}
    state_feat_obj = features.get("observation.state")
    state_feat = state_feat_obj if isinstance(state_feat_obj, dict) else {}

    raw_action_names = action_feat.get("names")
    schema_names = tuple(raw_action_names) if isinstance(raw_action_names, list) else ()
    action_dtype = action_feat.get("dtype")
    schema_ok = (
        schema_names == ACTION_20D_NAMES
        and action_feat.get("shape") == [20]
        and action_dtype in ("float32", "float64")
    )
    raw_state_names = state_feat.get("names")
    state_names = tuple(raw_state_names) if isinstance(raw_state_names, list) else ()
    state_dtype = state_feat.get("dtype")
    state_schema_ok = (
        state_names == STATE_20D_NAMES
        and state_feat.get("shape") == [20]
        and state_dtype in ("float32", "float64")
    )

    def _is_exact_int(val: Any, expected: int) -> bool:
        return isinstance(val, int) and not isinstance(val, bool) and val == expected

    manifest_mismatches: list[str] = []
    if not isinstance(info_raw, dict):
        manifest_mismatches.append("info.json root must be a JSON object")
    if not isinstance(deploy_meta_raw, dict):
        manifest_mismatches.append("autolife_deploy_meta.json root must be a JSON object")
    if not isinstance(chunk_stats_raw, dict):
        manifest_mismatches.append("pi05_chunk_anchored_stats.json root must be a JSON object")
    if not schema_ok:
        manifest_mismatches.append(
            f"info.json action feature schema/dtype invalid (dtype={action_dtype!r}, shape={action_feat.get('shape')!r})"
        )
    if not state_schema_ok:
        manifest_mismatches.append(
            f"info.json observation.state feature schema/dtype invalid (dtype={state_dtype!r}, shape={state_feat.get('shape')!r})"
        )
    if deploy_meta.get("action_semantics") != EXPECTED_ACTION_SEMANTICS:
        manifest_mismatches.append(
            f"autolife_deploy_meta.action_semantics={deploy_meta.get('action_semantics')!r} != {EXPECTED_ACTION_SEMANTICS!r}"
        )
    if deploy_meta.get("action_chunk_representation") != EXPECTED_ACTION_CHUNK_REPRESENTATION:
        manifest_mismatches.append(
            f"autolife_deploy_meta.action_chunk_representation={deploy_meta.get('action_chunk_representation')!r} != {EXPECTED_ACTION_CHUNK_REPRESENTATION!r}"
        )
    if deploy_meta.get("parquet_action_storage") != EXPECTED_PARQUET_ACTION_STORAGE:
        manifest_mismatches.append(
            f"autolife_deploy_meta.parquet_action_storage={deploy_meta.get('parquet_action_storage')!r} != {EXPECTED_PARQUET_ACTION_STORAGE!r}"
        )
    if deploy_meta.get("rotation_6d_order") != EXPECTED_ROTATION_6D_ORDER:
        manifest_mismatches.append(
            f"autolife_deploy_meta.rotation_6d_order={deploy_meta.get('rotation_6d_order')!r} != {EXPECTED_ROTATION_6D_ORDER!r}"
        )
    if not _is_exact_int(deploy_meta.get("action_dim"), 20):
        manifest_mismatches.append(f"autolife_deploy_meta.action_dim={deploy_meta.get('action_dim')!r} != 20")
    if not _is_exact_int(deploy_meta.get("state_dim"), 20):
        manifest_mismatches.append(f"autolife_deploy_meta.state_dim={deploy_meta.get('state_dim')!r} != 20")

    raw_deploy_cs = deploy_meta.get("chunk_size")
    if isinstance(raw_deploy_cs, int) and not isinstance(raw_deploy_cs, bool) and raw_deploy_cs >= 1:
        chunk_size = raw_deploy_cs
    else:
        manifest_mismatches.append(f"autolife_deploy_meta.chunk_size={raw_deploy_cs!r} must be a positive int")
        chunk_size = 50

    if stats_meta.get("schema") != EXPECTED_CHUNK_STATS_SCHEMA:
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.schema={stats_meta.get('schema')!r} != {EXPECTED_CHUNK_STATS_SCHEMA!r}"
        )
    if stats_meta.get("action_chunk_representation") != EXPECTED_ACTION_CHUNK_REPRESENTATION:
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.action_chunk_representation={stats_meta.get('action_chunk_representation')!r} != {EXPECTED_ACTION_CHUNK_REPRESENTATION!r}"
        )
    if stats_meta.get("rotation_6d_order") != EXPECTED_ROTATION_6D_ORDER:
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.rotation_6d_order={stats_meta.get('rotation_6d_order')!r} != {EXPECTED_ROTATION_6D_ORDER!r}"
        )
    if not _is_exact_int(stats_meta.get("action_dim"), 20):
        manifest_mismatches.append(f"pi05_chunk_anchored_stats._meta.action_dim={stats_meta.get('action_dim')!r} != 20")
    if not _is_exact_int(stats_meta.get("state_dim"), 20):
        manifest_mismatches.append(f"pi05_chunk_anchored_stats._meta.state_dim={stats_meta.get('state_dim')!r} != 20")
    if not _is_exact_int(stats_meta.get("chunk_size"), chunk_size):
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.chunk_size={stats_meta.get('chunk_size')!r} != deploy_meta.chunk_size ({chunk_size})"
        )

    episodes = _load_lerobot_parquet_episodes(ds)
    if not episodes:
        raise ValueError(f"No episodes found in Parquet dataset {ds}.")
    total_frames = sum(ep["n_frames"] for ep in episodes)
    if not _is_exact_int(info.get("total_episodes"), len(episodes)):
        manifest_mismatches.append(f"info.json total_episodes={info.get('total_episodes')!r} != {len(episodes)}")
    if not _is_exact_int(info.get("total_frames"), total_frames):
        manifest_mismatches.append(f"info.json total_frames={info.get('total_frames')!r} != {total_frames}")
    if not _is_exact_int(stats_meta.get("num_segments"), len(episodes)):
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_segments={stats_meta.get('num_segments')!r} != {len(episodes)}"
        )
    if not _is_exact_int(stats_meta.get("num_state_frames"), total_frames):
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_state_frames={stats_meta.get('num_state_frames')!r} != {total_frames}"
        )

    manifest_ok = len(manifest_mismatches) == 0
    all_composed: list[np.ndarray] = []
    ep_summaries: list[dict[str, Any]] = []
    parquet_ok = manifest_ok

    for ep in episodes:
        acts = ep["actions"]
        states = ep["states"]
        L = acts.shape[0]
        finite_ok = bool(np.all(np.isfinite(acts)) and np.all(np.isfinite(states)))
        g_l = acts[:, 9]
        g_r = acts[:, 19]
        sg_l = states[:, 9]
        sg_r = states[:, 19]
        grip_ok = bool(
            np.all((g_l >= 0.0) & (g_l <= 1.0) & (g_r >= 0.0) & (g_r <= 1.0))
            and np.all((sg_l >= 0.0) & (sg_l <= 1.0) & (sg_r >= 0.0) & (sg_r <= 1.0))
        )

        # 校验每步动作夹爪绝对目标严格等于下一帧 observation.state 夹爪（含末帧原地保持 t_next = L - 1）
        next_idx = np.minimum(np.arange(L, dtype=np.int64) + 1, L - 1)
        max_grip_state_err = float(
            max(
                np.max(np.abs(g_l - sg_l[next_idx])),
                np.max(np.abs(g_r - sg_r[next_idx])),
            )
        )
        grip_state_aligned_ok = max_grip_state_err < 1e-5

        # 校验双臂间 SE(3) 几何闭合：H_{t+1} = inv(Delta_L(t)) @ H_t @ Delta_R(t)，其中 H_t = inv(T_{ref,L}(t)) @ T_{ref,R}(t)
        # 在 umi_ego（移动头摄系 C 自动抵消）与 pure umi 两种模式下均严格成立，可直接捕获左右臂位姿列互换或错行
        T_st_l = [pose9d_col_major_to_se3(states[t, 0:9]) for t in range(L)]
        T_st_r = [pose9d_col_major_to_se3(states[t, 10:19]) for t in range(L)]
        H_series = [s23.invert_se3(T_st_l[t]) @ T_st_r[t] for t in range(L)]
        max_inter_arm_pos_m = 0.0
        max_inter_arm_rot_deg = 0.0
        for t in range(L):
            tn = int(next_idx[t])
            dT_l = pose9d_col_major_to_se3(acts[t, 0:9])
            dT_r = pose9d_col_major_to_se3(acts[t, 10:19])
            H_pred = s23.invert_se3(dT_l) @ H_series[t] @ dT_r
            err_h = s23.se3_error(H_pred, H_series[tn])
            max_inter_arm_pos_m = max(max_inter_arm_pos_m, err_h["pos_err_m"])
            max_inter_arm_rot_deg = max(max_inter_arm_rot_deg, err_h["rot_err_deg"])
        inter_arm_closure_ok = max_inter_arm_pos_m < 1e-4 and max_inter_arm_rot_deg < 1e-2

        # 校验末帧是否为单位阵 I_4（确保 repeat-last-frame 补帧等于原地保持）
        last_u = unpack_bimanual_action_20d(acts[-1])
        last_l_err = s23.se3_error(last_u["left"][0], np.eye(4))
        last_r_err = s23.se3_error(last_u["right"][0], np.eye(4))
        last_id_ok = (
            max(last_l_err["pos_err_m"], last_r_err["pos_err_m"]) < 1e-6
            and max(last_l_err["rot_err_deg"], last_r_err["rot_err_deg"]) < 1e-4
        )

        # 逐帧计算全集 chunk-anchored 动作用于独立重算统计量
        for t0 in range(L):
            idxs = [min(t0 + k, L - 1) for k in range(chunk_size)]
            all_composed.append(compose_step_deltas_to_chunk_anchored(acts[idxs]).astype(np.float32))

        # 检验 chunk-anchored 与 step-delta 逐帧积分的一致性（短轨迹自动尾部补帧，覆盖位姿+夹爪）
        t_chk = min(L // 3, max(0, L - chunk_size))
        chk_idxs = [min(t_chk + k, L - 1) for k in range(chunk_size)]
        win = acts[chk_idxs]
        comp_win = compose_step_deltas_to_chunk_anchored(win)
        ro_step = rollout_action_chunk_on_autolife(
            np.eye(4), np.eye(4), win, representation="step_delta", reference=reference
        )
        ro_chunk = rollout_action_chunk_on_autolife(
            np.eye(4), np.eye(4), comp_win, representation="chunk_anchored", reference=reference
        )
        max_sc_pos = 0.0
        max_sc_rot = 0.0
        max_sc_grip = 0.0
        for side in ("left", "right"):
            for k in range(1, len(ro_step[side]["T_B_E"])):
                e = s23.se3_error(ro_step[side]["T_B_E"][k], ro_chunk[side]["T_B_E"][k])
                max_sc_pos = max(max_sc_pos, e["pos_err_m"])
                max_sc_rot = max(max_sc_rot, e["rot_err_deg"])
            for g_s, g_c in zip(ro_step[side]["gripper_01"], ro_chunk[side]["gripper_01"]):
                max_sc_grip = max(max_sc_grip, abs(g_s - g_c))

        ep_ok = (
            finite_ok
            and grip_ok
            and grip_state_aligned_ok
            and inter_arm_closure_ok
            and last_id_ok
            and max_sc_pos < 1e-12
            and max_sc_rot < 1e-10
            and max_sc_grip < 1e-12
        )
        parquet_ok = parquet_ok and ep_ok
        ep_summaries.append(
            {
                "episode_index": ep["episode_index"],
                "n_frames": L,
                "status": "PASS" if ep_ok else "FAIL",
                "left_grip_range_01": [round(float(g_l.min()), 4), round(float(g_l.max()), 4)],
                "right_grip_range_01": [round(float(g_r.min()), 4), round(float(g_r.max()), 4)],
                "action_vs_next_state_gripper_max_err": max_grip_state_err,
                "inter_arm_closure_max_pos_err_m": max_inter_arm_pos_m,
                "inter_arm_closure_max_rot_err_deg": max_inter_arm_rot_deg,
                "final_frame_identity_pos_err_m": max(last_l_err["pos_err_m"], last_r_err["pos_err_m"]),
                "final_frame_identity_rot_err_deg": max(last_l_err["rot_err_deg"], last_r_err["rot_err_deg"]),
                "step_vs_chunk_rollout_max_pos_err_m": max_sc_pos,
                "step_vs_chunk_rollout_max_rot_err_deg": max_sc_rot,
                "step_vs_chunk_rollout_max_grip_err": max_sc_grip,
            }
        )

    # 独立核对 pi05_chunk_anchored_stats.json（显式校验形状、有限性、非布尔、样本计数与阈值，严禁 NaN 穿透或广播崩溃）
    flat_chunks = np.vstack(all_composed).astype(np.float64)
    expected_stats = {
        "min": np.min(flat_chunks, axis=0),
        "max": np.max(flat_chunks, axis=0),
        "mean": np.mean(flat_chunks, axis=0),
        "std": np.std(flat_chunks, axis=0),
        "q01": np.quantile(flat_chunks, 0.01, axis=0),
        "q99": np.quantile(flat_chunks, 0.99, axis=0),
    }
    action_stats_obj = chunk_stats.get("action")
    stat_diffs: dict[str, float | None] = {}
    stats_mismatches: list[str] = []
    if not isinstance(action_stats_obj, dict):
        stats_mismatches.append("pi05_chunk_anchored_stats.action must be a JSON object")
    else:
        raw_count = action_stats_obj.get("count")
        if not (
            isinstance(raw_count, list)
            and len(raw_count) == 1
            and _is_exact_int(raw_count[0], int(flat_chunks.shape[0]))
        ):
            stats_mismatches.append(
                f"pi05_chunk_anchored_stats.action.count={raw_count!r} != [{int(flat_chunks.shape[0])}]"
            )
        for key, ref_vec in expected_stats.items():
            raw_vec = action_stats_obj.get(key)
            if not isinstance(raw_vec, list) or len(raw_vec) != 20:
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} must be a 20-element list")
                stat_diffs[key] = None
                continue
            try:
                reject_booleans(raw_vec, f"action.{key}")
                stored_vec = np.asarray(raw_vec, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} invalid numeric values: {exc}")
                stat_diffs[key] = None
                continue
            if stored_vec.shape != (20,) or not np.all(np.isfinite(stored_vec)):
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} has invalid shape or non-finite values")
                stat_diffs[key] = None
                continue
            diff = float(np.max(np.abs(ref_vec - stored_vec)))
            if not math.isfinite(diff):
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} produced non-finite diff")
                stat_diffs[key] = None
                continue
            stat_diffs[key] = diff
            if diff >= 1e-5:
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} max abs diff {diff:.3e} >= 1e-5")

    if not _is_exact_int(stats_meta.get("num_chunk_action_samples"), int(flat_chunks.shape[0])):
        stats_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_chunk_action_samples={stats_meta.get('num_chunk_action_samples')!r} != {int(flat_chunks.shape[0])}"
        )

    stats_ok = len(stats_mismatches) == 0

    ep0_acts = episodes[0]["actions"]
    L0 = ep0_acts.shape[0]

    # 跨代码契约 1：与 pika_to_lerobot_pi05.compose_step_deltas_to_chunk_anchored 逐元素对照
    exporter_check: dict[str, Any] = {"status": "SKIPPED"}
    if pika_exporter_path is not None:
        exp_path = Path(pika_exporter_path).resolve()
        if not exp_path.is_file():
            raise FileNotFoundError(f"Pika exporter script not found: {exp_path}")
        mod_name = "_pika_exporter_chk"
        spec = importlib.util.spec_from_file_location(mod_name, str(exp_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
            t_exp = min(100, max(0, L0 - chunk_size))
            exp_idxs = [min(t_exp + k, L0 - 1) for k in range(chunk_size)]
            sample_win = ep0_acts[exp_idxs]
            ours = compose_step_deltas_to_chunk_anchored(sample_win)
            theirs = np.asarray(mod.compose_step_deltas_to_chunk_anchored(sample_win), dtype=np.float64)
        finally:
            sys.modules.pop(mod_name, None)
        max_abs = float(np.max(np.abs(ours - theirs)))
        exp_ok = max_abs < 1e-6
        exporter_check = {
            "status": "PASS" if exp_ok else "FAIL",
            "exporter_path": str(exp_path),
            "anchor_index": t_exp,
            "chunk_steps": chunk_size,
            "max_abs_diff_vs_stage3": max_abs,
        }
        parquet_ok = parquet_ok and exp_ok

    # 跨代码契约 2：与 stage_5/safety_interface.py CanonicalEStar20DAdapter 逐项比对
    safety_check: dict[str, Any] = {"status": "SKIPPED"}
    if stage_5_safety_path is not None:
        s5_path = Path(stage_5_safety_path).resolve()
        with _load_stage5_submodule(s5_path, "safety_interface") as (s5, resolved_mod_file):
            T_re_l = s23.get_autolife_canonical_transform("left", reference=reference)
            T_re_r = s23.get_autolife_canonical_transform("right", reference=reference)
            adapter = s5.CanonicalEStar20DAdapter(
                T_left_robot_from_e_star=T_re_l,
                T_right_robot_from_e_star=T_re_r,
            )
            kin = s21.load_urdf_kinematics(s23.DEFAULT_URDF)
            q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
            T_wl0 = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
            T_wr0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
            obs = s5.RobotObservation(
                ts_ns=1_000_000_000,
                left_pos=T_wl0[:3, 3].copy(),
                left_quat_xyzw=s21.rotmat_to_quat_xyzw(T_wl0[:3, :3]),
                right_pos=T_wr0[:3, 3].copy(),
                right_quat_xyzw=s21.rotmat_to_quat_xyzw(T_wr0[:3, :3]),
                left_gripper_01=0.5,
                right_gripper_01=0.5,
            )
            cfg = s5.SafetyConfig(active_arms=("left", "right"))
            # 界定锚点与探针步号（兼容短轨迹与任意有效 chunk_size），直接对比 Stage 5 纯几何解 raw_target
            t_s5 = min(120, max(0, L0 - chunk_size))
            s5_idxs = [min(t_s5 + k, L0 - 1) for k in range(chunk_size)]
            sample_chunk = compose_step_deltas_to_chunk_anchored(ep0_acts[s5_idxs])
            probe_k = min(24, chunk_size - 1)
            raw_act = sample_chunk[probe_k]
            s5_targets, s5_diags = adapter.decode_step_with_diagnostics(
                raw_act,
                anchor_obs=obs,
                current_obs=obs,
                active_arms=("left", "right"),
                config=cfg,
            )
            s3_targets = apply_action_20d_to_autolife_wrists(T_wl0, T_wr0, raw_act, reference=reference)
            max_p = 0.0
            max_r = 0.0
            max_g = 0.0
            for side in ("left", "right"):
                s5_raw_p = s5_diags[side].raw_target_pos
                s5_raw_q = s5_diags[side].raw_target_quat_xyzw
                _, _, s5_g = s5_targets[side]
                T_s5 = s23.make_se3(s21.quat_xyzw_to_rotmat(s5_raw_q), s5_raw_p)
                e = s23.se3_error(T_s5, s3_targets[side]["T_B_robot_cmd"])
                max_p = max(max_p, e["pos_err_m"])
                max_r = max(max_r, e["rot_err_deg"])
                max_g = max(max_g, abs(float(s5_g) - s3_targets[side]["gripper_01"]))
        s5_ok = max_p < 1e-12 and max_r < 1e-10 and max_g < 1e-12
        safety_check = {
            "status": "PASS" if s5_ok else "FAIL",
            "safety_interface_path": str(s5_path),
            "resolved_module_file": str(resolved_mod_file),
            "anchor_index": t_s5,
            "probe_step_index": probe_k,
            "wrist_pos_diff_m": max_p,
            "wrist_rot_diff_deg": max_r,
            "gripper_diff": max_g,
        }
        parquet_ok = parquet_ok and s5_ok

    overall_ok = parquet_ok and stats_ok and manifest_ok
    return {
        "status": "PASS" if overall_ok else "FAIL",
        "dataset_dir": str(ds),
        "action_schema_matches_20d": schema_ok,
        "manifest_contract_passed": manifest_ok,
        "manifest_mismatches": manifest_mismatches,
        "deploy_meta_action_semantics": deploy_meta.get("action_semantics"),
        "deploy_meta_chunk_representation": deploy_meta.get("action_chunk_representation"),
        "deploy_meta_parquet_storage": deploy_meta.get("parquet_action_storage"),
        "deploy_meta_rotation_6d_order": deploy_meta.get("rotation_6d_order"),
        "stats_meta_chunk_representation": stats_meta.get("action_chunk_representation"),
        "stats_meta_rotation_6d_order": stats_meta.get("rotation_6d_order"),
        "chunk_size": chunk_size,
        "num_episodes": len(episodes),
        "total_chunk_samples_verified": int(flat_chunks.shape[0]),
        "chunk_stats_max_abs_diffs": stat_diffs,
        "chunk_stats_mismatches": stats_mismatches,
        "chunk_stats_recompute_passed": stats_ok,
        "episodes": ep_summaries,
        "pika_exporter_parity": exporter_check,
        "stage5_safety_adapter_parity": safety_check,
    }


def verify_stage_3_action_alignment(
    *,
    urdf_path: Path = s23.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    raw_episode_dir: Path | None = DEFAULT_RAW_EPISODE,
    lerobot_dataset_dir: Path | None = DEFAULT_LEROBOT_DATASET,
    chunk_size: int = 50,
    allow_offline_synthetic: bool = False,
) -> dict[str, Any]:
    """执行 Stage 3 全套闭环验收（无噪声往返 + 加噪 Gram-Schmidt + 跨底座不变性 + 跨线程契约核验）。

    缺失显式传入的数据路径时直接抛 FileNotFoundError，严禁静默降级为合成数据或 SKIPPED；
    离线合成模式仅在显式传 allow_offline_synthetic=True 且对应路径为 None 时启用。
    """
    urdf_path = Path(urdf_path).resolve()
    valid_ref = s23.validate_gripper_ref(reference)

    if raw_episode_dir is not None:
        raw_path = Path(raw_episode_dir).resolve()
        if not raw_path.is_dir():
            raise FileNotFoundError(f"Raw episode directory not found: {raw_path}")
        raw = _load_raw_episode_aligned_poses(raw_path)
        T_W_El, T_W_Er, g_l, g_r = raw["T_W_El"], raw["T_W_Er"], raw["g_l_01"], raw["g_r_01"]
        traj_source = str(raw["episode_dir"])
    else:
        if not allow_offline_synthetic:
            raise ValueError(
                "raw_episode_dir is None; pass allow_offline_synthetic=True to explicitly opt into synthetic fallback."
            )
        # 合成光滑 3D 双臂轨迹（仅在显式开启离线合成单元测试时使用）
        L = 120
        ts = np.linspace(0.0, 4.0, L)
        T_W_El, T_W_Er = [], []
        g_l, g_r = [], []
        for t in ts:
            Rl = s21.rpy_to_rotmat(0.3 * math.sin(t), 0.25 * math.cos(t), 0.6 * t)
            Rr = s21.rpy_to_rotmat(-0.25 * math.cos(t), 0.3 * math.sin(t), -0.5 * t)
            T_W_El.append(s23.make_se3(Rl, [0.2 + 0.1 * math.sin(t), 0.15 + 0.08 * math.cos(t), 0.1 + 0.05 * math.sin(2 * t)]))
            T_W_Er.append(s23.make_se3(Rr, [0.2 + 0.09 * math.cos(t), -0.15 + 0.08 * math.sin(t), 0.12 + 0.04 * math.cos(2 * t)]))
            g_l.append(0.5 + 0.4 * math.sin(t))
            g_r.append(0.5 - 0.4 * math.cos(t))
        traj_source = "synthetic_bimanual_120f"

    rt_report = verify_roundtrip_and_noise_stress(T_W_El, g_l, T_W_Er, g_r, chunk_size=chunk_size)

    # 选一条真实 chunk-anchored 动作块做跨底座朝向不变性测试
    t0_inv = min(len(T_W_El) // 4, max(0, len(T_W_El) - chunk_size - 1))
    sample_chunk = encode_chunk_anchored_actions_20d(
        T_W_El, g_l, T_W_Er, g_r, start_idx=t0_inv, chunk_size=chunk_size
    )
    inv_report = verify_base_frame_invariance(sample_chunk, urdf_path=urdf_path, reference=valid_ref)

    if lerobot_dataset_dir is not None:
        ds_path = Path(lerobot_dataset_dir).resolve()
        if not ds_path.is_dir():
            raise FileNotFoundError(f"LeRobot dataset directory not found: {ds_path}")
        ds_report = verify_lerobot_dataset_and_cross_contracts(ds_path, reference=valid_ref)
    else:
        if not allow_offline_synthetic:
            raise ValueError(
                "lerobot_dataset_dir is None; pass allow_offline_synthetic=True to explicitly skip dataset verification."
            )
        ds_report = {"status": "SKIPPED", "reason": "offline_synthetic_opt_in"}

    all_ok = (
        rt_report["status"] == "PASS"
        and inv_report["status"] == "PASS"
        and (ds_report["status"] == "PASS" or (allow_offline_synthetic and ds_report["status"] == "SKIPPED"))
    )

    return {
        "stage": "3",
        "overall_status": "PASS" if all_ok else "FAIL",
        "offline_synthetic_mode": bool(allow_offline_synthetic and (raw_episode_dir is None or lerobot_dataset_dir is None)),
        "reference": valid_ref,
        "urdf_path": str(urdf_path),
        "trajectory_source": traj_source,
        "action_schema": list(ACTION_20D_NAMES),
        "roundtrip_and_noise": rt_report,
        "base_frame_invariance": inv_report,
        "lerobot_dataset_and_contracts": ds_report,
    }
