import numpy as np
import pytest

from robot_safety import (
    KinematicFuseMonitor,
    SafetyConfig,
    make_default_safe_observation,
)
from se3_math import rotvec_to_quat_xyzw


@pytest.mark.parametrize("channel", ["linear", "angular", "joint"])
def test_accumulated_drift_is_detected_against_oldest_feedback(channel):
    """相邻帧始终低于死区，仅与 256 帧窗口起点比较时超过阈值。"""
    monitor = KinematicFuseMonitor()
    obs = make_default_safe_observation()
    cfg = SafetyConfig(active_arms=("left", "right"), min_vel_dt_s=0.001)
    for i in range(257):
        obs.source_eef_ts_s = obs.source_joints_ts_s = 1000.0 + i * 0.001
        if channel == "linear":
            obs.left_pos[0] = 0.32 + i * (0.0004 + 0.004 / 255.5)
        elif channel == "angular":
            angle = np.deg2rad(i * (0.09 + 1.0 / 255.5))
            obs.right_quat_xyzw = (-1) ** i * rotvec_to_quat_xyzw([0.0, 0.0, angle])
        else:
            obs.right_arm_deg[6] = i * (0.09 + 1.0 / 255.5)
        reason = monitor.check(obs, cfg, last_pos={}, last_quat={}, last_step_p={}, last_step_r={})
        if i < 256:
            assert reason is None
    assert reason and ("Joint Whip" if channel == "joint" else channel) in reason
