"""实验目录与验证产物路径单一真源。"""

from __future__ import annotations

from pathlib import Path

from embodiment_specs import (
    AUTOLIFE_INIT_POSE_JSON_REL_PATH,
    AUTOLIFE_URDF_REL_PATH,
)

from train import DEFAULT_PI05_BASE_SNAPSHOT as PI05_BASE_SNAPSHOT

EXP_ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)

ASSETS_DIR = EXP_ROOT / "assets"
URDF_PATH = EXP_ROOT / AUTOLIFE_URDF_REL_PATH
AUTOLIFE_310_DIR = ASSETS_DIR / "autolife_310"
ROLLOUT_INIT_POSE_JSON = EXP_ROOT / AUTOLIFE_INIT_POSE_JSON_REL_PATH
LIVE_SNAPSHOT_EEF_JSON = AUTOLIFE_310_DIR / "live_snapshot_eef.json"
LIVE_SNAPSHOT_JOINTS_JSON = AUTOLIFE_310_DIR / "live_snapshot_joints.json"

VERIFICATION_DIR = EXP_ROOT / "robot_ops" / "verification"
ARTIFACTS_ROOT = EXP_ROOT / "artifacts" / "verification"


def artifacts_dir(stage_name: str) -> Path:
    """返回 ``<EXP_ROOT>/artifacts/verification/<stage_name>``。"""
    if not isinstance(stage_name, str) or not stage_name.strip():
        raise ValueError(f"stage_name must be a non-empty string, got {stage_name!r}.")
    return ARTIFACTS_ROOT / stage_name


STAGE_1_FILTER_PLAN_JSON = artifacts_dir("stage_1") / "stage_1_episode0_filter_plan.json"

DEFAULT_RAW_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")
DEFAULT_LEROBOT_DATASET = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1_lerobot_pi05")
PIKA_EXPORTER = EXP_ROOT / "policy" / "data_pipeline" / "pi05_export" / "exporter.py"
HANDEYE_YAML = Path("/home/shawn/pika_ros/output/ego_calibration/session_20261216_044842/ego_extrinsics.yaml")

__all__ = [
    "ARTIFACTS_ROOT",
    "ASSETS_DIR",
    "AUTOLIFE_310_DIR",
    "DEFAULT_LEROBOT_DATASET",
    "DEFAULT_RAW_EPISODE",
    "EXP_ROOT",
    "HANDEYE_YAML",
    "LIVE_SNAPSHOT_EEF_JSON",
    "LIVE_SNAPSHOT_JOINTS_JSON",
    "PI05_BASE_SNAPSHOT",
    "PIKA_EXPORTER",
    "ROLLOUT_INIT_POSE_JSON",
    "STAGE_1_FILTER_PLAN_JSON",
    "URDF_PATH",
    "VERIFICATION_DIR",
    "artifacts_dir",
]
