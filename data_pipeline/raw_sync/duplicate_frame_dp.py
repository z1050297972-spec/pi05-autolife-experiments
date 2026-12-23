"""全局最优 O(N) 动态规划重复图像帧消解算法。

各对等相机匹配到的原始图像索引单调非递减，因此复用同一张原始图像的参考帧必为连续区间。
通过带权独立集 DP 在所有对等相机上联合最大化保留帧数（同帧数下最小化累计时间差），
避免贪心逐相机过滤在重叠冲突区间（如 ``[89, 90]`` 与 ``[90, 91]``）上的双重误删。
"""

from __future__ import annotations

import numpy as np


def resolve_duplicate_camera_matches(
    cam_matched_indices: dict[str, np.ndarray],
    total_cam_delta_ns: np.ndarray,
    sync_bad: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """跨全部对等相机执行 O(N) DP 消解重复图像匹配，返回 ``(dup_bad 掩码, 分相机重复计数)``。"""
    n_ref = len(sync_bad)
    valid_frames = [i for i in range(n_ref) if not sync_bad[i]]
    k_len = len(valid_frames)
    dup_bad = np.zeros(n_ref, dtype=bool)
    if k_len <= 1:
        return dup_bad, {ch: 0 for ch in cam_matched_indices}

    cam_names = list(cam_matched_indices.keys())
    run_start = {ch: 0 for ch in cam_names}
    prev_ok: list[int] = []
    dp: list[tuple[int, int]] = []  # (保留帧数, -累计相机时间差 ns)
    take_choice: list[bool] = []

    for k, frame_idx in enumerate(valid_frames):
        if k > 0:
            prev_frame = valid_frames[k - 1]
            for ch in cam_names:
                if cam_matched_indices[ch][frame_idx] != cam_matched_indices[ch][prev_frame]:
                    run_start[ch] = k
        p = min(run_start.values()) - 1
        prev_ok.append(p)

        cost = int(total_cam_delta_ns[frame_idx])
        base_cnt, base_neg_cost = dp[p] if p >= 0 else (0, 0)
        cand_take = (base_cnt + 1, base_neg_cost - cost)
        cand_skip = dp[k - 1] if k > 0 else (0, 0)

        # 严格 '>' 保证 (count, -cost) 完全相等时保留更早帧
        if cand_take > cand_skip:
            dp.append(cand_take)
            take_choice.append(True)
        else:
            dp.append(cand_skip)
            take_choice.append(False)

    kept_k = [False] * k_len
    k = k_len - 1
    while k >= 0:
        if take_choice[k]:
            kept_k[k] = True
            k = prev_ok[k]
        else:
            k -= 1

    for k, is_kept in enumerate(kept_k):
        if not is_kept:
            dup_bad[valid_frames[k]] = True

    # 将每个被剔除的重复帧归因到其原始图像已被保留帧占用的相机
    dup_counts_by_ch: dict[str, int] = {}
    for ch, m_arr in cam_matched_indices.items():
        kept_raw_ids = {int(m_arr[valid_frames[k]]) for k, is_kept in enumerate(kept_k) if is_kept}
        dup_counts_by_ch[ch] = sum(
            1
            for k, is_kept in enumerate(kept_k)
            if not is_kept and int(m_arr[valid_frames[k]]) in kept_raw_ids
        )
    return dup_bad, dup_counts_by_ch


__all__ = ["resolve_duplicate_camera_matches"]
