"""实验目录路径的单一真源：根目录、静态资产、各模块产物目录与工作站外部依赖。"""

from __future__ import annotations

from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parents[1]

# --- 静态资产（输入） ---------------------------------------------------------
ASSETS_DIR = EXP_ROOT / "assets"
URDF_PATH = ASSETS_DIR / "autolife_s2_urdf" / "descriptions" / "urdfs" / "robot_v2_2.urdf"
AUTOLIFE_310_DIR = ASSETS_DIR / "autolife_310"
ROLLOUT_INIT_POSE_JSON = AUTOLIFE_310_DIR / "rollout_init_pose.json"
LIVE_SNAPSHOT_EEF_JSON = AUTOLIFE_310_DIR / "live_snapshot_eef.json"
LIVE_SNAPSHOT_JOINTS_JSON = AUTOLIFE_310_DIR / "live_snapshot_joints.json"


# --- 模块产物（输出：报告 / rrd / notebook / 配图） ---------------------------
def artifacts_dir(module: str) -> Path:
    """返回 ``<EXP_ROOT>/<module>/artifacts``。"""
    return EXP_ROOT / module / "artifacts"


STAGE_1_FILTER_PLAN_JSON = artifacts_dir("stage_1") / "stage_1_episode0_filter_plan.json"

# --- 工作站外部依赖 -----------------------------------------------------------
PIKA_EXPORTER = Path("/home/shawn/pika_studio/assets/pika_ros_scripts/data_tools/pika_to_lerobot_pi05.py")
HANDEYE_YAML = Path("/home/shawn/pika_ros/output/ego_calibration/session_20261216_044842/ego_extrinsics.yaml")
PI05_BASE_SNAPSHOT = Path(
    "/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/"
    "snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
)
