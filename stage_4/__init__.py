"""Stage 4 头摄光学系 C 20D 状态对齐、AutoLife 胸前映射、纯 UMI 消融与 2D 视觉重投影包。

模块划分（依赖自下而上，无循环依赖）：

- ``encoding``：手眼外参/内参加载、20D 状态编解码、AutoLife 额头相机 FK、胸前映射与 2D 视觉重投影
- ``kinematics_gates``：原始/合成序列加载、Gate 1 参考系不变性/胸前映射往返与 Gate 2 额头光学系/真机快照 FK
- ``reprojection_gate``：合成重投影精度、内参交叉核对、2×3 接触表拼图与 Gate 3 实拍重投影/胸前工作空间验收
- ``dataset_gate``：LeRobot Parquet 严格读取、Gate 4 双模式契约/导出器对齐与 Stage 4 全流程门禁编排
- ``viz``：100% 纯 ASCII Rerun 3D/2D 联动 ``.rrd`` 验证台与双联工程证明 SVG 绘制
- ``state_camera``：CLI 参数解析、``main()`` 入口与完整兼容符号重导出
"""

from __future__ import annotations

from stage_4.dataset_gate import (
    verify_lerobot_state_and_umi_ablation,
    verify_stage_4_state_alignment,
)
from stage_4.encoding import (
    ACTION_20D_NAMES,
    AUTOLIFE_NECK_JOINTS,
    DEFAULT_ERGONOMIC_NECK_DEG,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_STATE_FORMAT_BY_MODE,
    R_LINK_FROM_OPTICAL,
    STAGE5_DEFAULT_WS_MAX_M,
    STAGE5_DEFAULT_WS_MIN_M,
    STATE_20D_NAMES,
    StateMode,
    VALID_STATE_MODES,
    compute_autolife_head_camera_pose,
    encode_autolife_state_20d,
    encode_pika_state_20d,
    encode_robot_observation_state_20d,
    load_camera_intrinsics,
    load_ego_extrinsics_se3,
    map_camera_state_to_autolife_chest,
    project_canonical_axes_to_head_image,
    unpack_state_20d,
)
from stage_4.kinematics_gates import (
    verify_autolife_head_camera_and_live_snapshot,
    verify_frame_invariance_and_roundtrip,
)
from stage_4.reprojection_gate import verify_real_episode_reprojection_and_chest_mapping
from stage_4.viz import generate_stage_4_proof_svg, generate_stage_4_rerun

__all__ = [
    "ACTION_20D_NAMES",
    "AUTOLIFE_NECK_JOINTS",
    "DEFAULT_ERGONOMIC_NECK_DEG",
    "EXPECTED_CAMERA_FEATURE_MAP_BY_MODE",
    "EXPECTED_EMPTY_CAMERAS_BY_MODE",
    "EXPECTED_STATE_FORMAT_BY_MODE",
    "R_LINK_FROM_OPTICAL",
    "STAGE5_DEFAULT_WS_MAX_M",
    "STAGE5_DEFAULT_WS_MIN_M",
    "STATE_20D_NAMES",
    "StateMode",
    "VALID_STATE_MODES",
    "compute_autolife_head_camera_pose",
    "encode_autolife_state_20d",
    "encode_pika_state_20d",
    "encode_robot_observation_state_20d",
    "generate_stage_4_proof_svg",
    "generate_stage_4_rerun",
    "load_camera_intrinsics",
    "load_ego_extrinsics_se3",
    "map_camera_state_to_autolife_chest",
    "project_canonical_axes_to_head_image",
    "unpack_state_20d",
    "verify_autolife_head_camera_and_live_snapshot",
    "verify_frame_invariance_and_roundtrip",
    "verify_lerobot_state_and_umi_ablation",
    "verify_real_episode_reprojection_and_chest_mapping",
    "verify_stage_4_state_alignment",
]
