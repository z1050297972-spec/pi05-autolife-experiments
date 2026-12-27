"""Stage 2.1 松灵 Pika 非循环腕摄 D405 手眼 ``AX = XB`` 验收、单轴静态窗口诊断与上游不确定度汇总。

底层 Park-Martin 旋转求解与 SLERP 测地插值完全复用 ``spatial_calibration`` 与 ``se3_math``。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from embodiment_specs import R_PIKA_FROM_CANONICAL, get_pika_canonical_rotation
from se3_math import (
    R_FLU_FROM_OPTICAL_ZERO as R_CANONICAL_FROM_WRIST_OPTICAL,
    geodesic_angle_deg_unchecked,
    slerp_rotmat,
    validate_rotation_matrix,
)
from spatial_calibration import load_pose_json_se3, solve_axxb_rotation_pairs


def _select_episode_from_plan(plan: dict[str, Any], episode_dir: Path) -> dict[str, Any]:  # 从 Stage 1 筛选计划中按绝对路径精确选取目标 episode
    """按解析后的绝对路径精确匹配 Stage 1 筛选计划中的对应 episode（不做 basename 模糊回退）。"""
    episodes = plan.get("episodes")  # 读取筛选计划中的 episode 报告列表
    if not isinstance(episodes, list) or not episodes:  # 校验 episodes 字段存在且非空列表
        raise ValueError("Filter plan contains no 'episodes' entries.")  # 缺失可用 episode 记录时立即报错
    target_resolved = episode_dir.resolve()  # 解析目标 episode 目录的规范化绝对路径（消除软链与相对路径）
    # 仅按解析后绝对路径全等筛选，避免同名目录误匹配
    exact = [ep for ep in episodes if Path(ep["episode_dir"]).resolve() == target_resolved]
    if len(exact) != 1:  # 要求匹配结果必须唯一
        avail = [ep.get("episode_dir") for ep in episodes]  # 收集计划中所有可用目录以便排错
        # 抛出含目标路径与可用列表的明确异常，避免多匹配或未命中被静默忽略
        raise ValueError(
            # 格式化目标路径与计划内可用路径列表，便于定位匹配失败原因
            f"Episode {target_resolved} not uniquely matched by resolved path in filter plan; available={avail}."
        )  # 结束路径唯一性异常构造
    ep_rep = exact[0]  # 取出唯一匹配的 episode 报告字典
    seg_files = ep_rep.get("segment_matched_files")  # 读取筛选后保留分段对应的已对齐文件名列表
    if (  # 校验保留分段非空且至少包含一帧左臂 Pika 位姿
        not isinstance(seg_files, list)  # 必须为分段列表
        or not seg_files  # 不得为空列表
        or sum(len(s.get("localization/pose/pika_l", [])) for s in seg_files) == 0  # 所有分段累计左臂位姿帧数不得为零
    ):  # 结束保留分段有效性判断条件
        raise ValueError(f"Episode {target_resolved} has no retained segments in filter plan.")  # 无保留片段时无法执行后续验收
    return ep_rep  # 返回匹配的 episode 报告


def collect_upstream_uncertainty_warnings(  # 汇总上游 Stage 1 跳变与头盔手眼标定误差
    episode_dir: Path,  # 目标 episode 数据目录
    filter_plan_path: Path,  # Stage 1 筛选计划 JSON 路径
    extrinsics_yaml: Path | None = None,  # 可选的头盔手眼外参 YAML 路径
) -> dict[str, Any]:  # 返回包含跳变统计、独立性说明及外参误差的告警字典
    """显式汇总 Stage 1 保留片段内残留跳变与头盔手眼标定误差，避免下游报告掩盖上游不确定性。"""
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))  # 读取并解析 Stage 1 筛选计划 JSON
    ep_rep = _select_episode_from_plan(plan, Path(episode_dir))  # 按绝对路径唯一匹配目标 episode 报告
    kept_segments = ep_rep.get("kept_segments", [])  # 提取保留片段的起止帧区间 [start, end)
    pose_jump_breaks = ep_rep.get("pose_jump_breaks", [])  # 提取检测到的全部位姿跳变断点记录

    def _inside_kept(frame_from: int, frame_to: int) -> bool:  # 判断一次跳变是否完整落在任一保留片段内
        # 区间语义为左闭右开 [start, end)，故要求 frame_from >= start 且 frame_to < end
        return any(int(seg["start"]) <= frame_from and frame_to < int(seg["end"]) for seg in kept_segments)

    # 按定位通道统计 Stage 1 原始检测到的跳变事件总数
    raw_counts = {pr["channel"]: len(pr.get("jump_events", [])) for pr in ep_rep.get("pose_reports", [])}
    retained_residual_counts = {  # 按通道统计未被切分且仍留在保留片段内的残留跳变数
        ch: sum(  # 累加该通道符合条件的残留跳变记录
            1  # 每条命中的残留跳变计 1 次
            for b in pose_jump_breaks  # 遍历所有位姿跳变断点
            if b.get("channel") == ch  # 仅统计当前通道的断点
            and not b.get("applied_split", False)  # 排除已实际执行切分的断点
            and _inside_kept(int(b["frame_from"]), int(b["frame_to"]))  # 仅计入完整位于保留片段内的跳变
        )  # 结束单通道残留计数求和
        for ch in raw_counts  # 与原始跳变统计的通道集合保持一致
    }  # 结束保留片段残留跳变字典构造
    warnings_out: dict[str, Any] = {  # 组装上游不确定性告警输出字典
        "stage1_verdict": ep_rep.get("verdict"),  # Stage 1 质量门禁总体结论
        "stage1_verdict_reasons": list(ep_rep.get("verdict_reasons", [])),  # 拷贝判定原因列表避免引用外部可变对象
        "stage1_raw_pose_jump_counts": raw_counts,  # 各通道原始位姿跳变计数
        "stage1_retained_residual_jump_counts": retained_residual_counts,  # 各通道保留片段内残留跳变计数
        # 声明腕部 AX=XB 验证与头部跟踪器/标定文件的解耦关系，界定误差传播范围
        "note_on_pika_axxb_independence": (
            "腕部 D405 RGB-D 的 AX=XB 独立朝向验证仅使用本手腕相机与本手定位器，"
            "完全不依赖 pika_h 头盔定位器与 ego_extrinsics.yaml，不受上述头部跳变与标定误差影响；"
            "但头部 RGB 画面 2D 投影可视化会叠加这些上游误差。"
        ),  # 结束独立性说明字符串拼接
    }  # 结束基础告警字典构造
    if extrinsics_yaml is not None and Path(extrinsics_yaml).exists():  # 若提供且存在头盔手眼外参 YAML，则附加其标定误差指标
        import yaml  # 延迟导入 PyYAML，仅在需读取外参文件时加载

        ext = yaml.safe_load(Path(extrinsics_yaml).read_text(encoding="utf-8"))  # 安全解析头盔手眼标定 YAML 文件
        # 读取头盔定位器到头部彩色光心的外参重投影精度指标
        metrics = ext.get("T_tracker_to_camera_h_color_optical", {}).get("metrics", {})
        warnings_out["handeye_extrinsics_path"] = str(Path(extrinsics_yaml).resolve())  # 记录标定文件解析后的绝对路径
        warnings_out["handeye_quality_summary"] = ext.get("quality_summary")  # 记录标定质量文字摘要
        warnings_out["handeye_reproj_rmse_px"] = metrics.get("reproj_rmse_px")  # 记录全帧重投影 RMSE（像素）
        warnings_out["handeye_inlier_reproj_rmse_px"] = metrics.get("inlier_reproj_rmse_px")  # 记录内点重投影 RMSE（像素）
        warnings_out["handeye_loocv_reproj_rmse_px"] = metrics.get("loocv_reproj_rmse_px")  # 记录留一交叉验证重投影 RMSE（像素）
    return warnings_out  # 返回汇总后的上游不确定性告警字典


def _load_pose_json(path: Path) -> tuple[np.ndarray, np.ndarray]:  # 读取单帧松灵位姿 JSON 并构造位置向量与旋转矩阵
    """读取松灵单帧位姿 JSON，校验位置与旋转有限性，返回 ``(p_world[3], R_world_pika[3,3])``。"""
    pose = load_pose_json_se3(path)
    return pose[:3, 3], pose[:3, :3]


def verify_pika_wrist_handeye_axxb(  # 腕部 D405 RGB-D 与本手定位器的非循环 AX=XB 朝向验收
    episode_dir: Path,  # 目标 episode 数据目录
    filter_plan_path: Path,  # Stage 1 筛选计划 JSON 路径
    *,  # 以下验收与采样参数均强制关键字传参
    candidate_R_pika_from_canonical: np.ndarray | None = None,  # 待验证的 R_{pika <- E*} 候选矩阵，默认取模块常量
    frame_stride: int = 3,  # 段内图像抽帧步长（帧）
    max_pair_gap: int = 48,  # 配对两帧在段内的最大索引跨度（控制漂移与匹配难度）
    min_rot_deg: float = 8.0,  # 旋转对最小相对转角阈值（度），避免近静态噪声放大
    max_rot_deg: float = 50.0,  # 旋转对最大相对转角阈值（度），避免视角差过大失配
    depth_min_m: float = 0.30,  # 有效深度下限（米），过滤 D405 近场盲区与夹爪遮挡
    depth_max_m: float = 1.50,  # 有效深度上限（米），过滤远场深度噪声
    max_candidate_err_deg: float = 5.0,  # 实测解与候选矩阵允许的最大测地偏差（度）
    max_pair_residual_median_deg: float = 2.5,  # AX=XB 成对残差中位数上限（度）
    max_pair_residual_p90_deg: float = 5.0,  # AX=XB 成对残差 P90 上限（度）
    max_split_half_deg: float = 4.0,  # 奇偶/时序拆半一致性偏差上限（度）
    min_second_singular_value: float = 0.20,  # 旋转轴激励矩阵第二奇异值下限，确保非共轴退化
) -> dict[str, Any]:  # 返回包含左右臂 AX=XB 求解与判定详情的报告字典
    """非循环物理朝向验证：去畸变腕部 D405 PnP-RANSAC + 250 Hz 定位器 SLERP 对齐 + Park-Martin AX=XB。"""
    import cv2  # 延迟导入 OpenCV，避免无视觉依赖环境在模块加载时失败

    R_cand = (  # 确定待验收的候选旋转矩阵 R_{pika <- E*}
        R_PIKA_FROM_CANONICAL.copy()  # 未指定时拷贝全局常量防外部篡改
        if candidate_R_pika_from_canonical is None  # 检查调用方是否传入自定义候选矩阵
        else validate_rotation_matrix(candidate_R_pika_from_canonical)  # 传入时严格校验其为合法 SO(3) 矩阵
    )  # 结束候选旋转矩阵选择
    if frame_stride < 1 or max_pair_gap < frame_stride:  # 校验采样步长与最大帧间隔的合法关系
        raise ValueError(f"Invalid sampling params: frame_stride={frame_stride}, max_pair_gap={max_pair_gap}.")  # 防止死循环或零配对

    episode_dir = Path(episode_dir).resolve()  # 规范化 episode 目录为绝对路径
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))  # 读取 Stage 1 筛选计划
    ep_rep = _select_episode_from_plan(plan, episode_dir)  # 唯一匹配目标 episode 报告
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]  # 取出保留分段内各通道对齐文件名

    orb = cv2.ORB_create(2000)  # 创建最多提取 2000 个关键点的 ORB 特征检测与描述子提取器
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)  # 创建汉明距离双向交叉匹配器过滤单向误匹配

    arms_out: dict[str, Any] = {}  # 保存左右臂各自的 AX=XB 验收结果
    for side, pose_ch, cam_name in (  # 分别处理左、右臂对应的定位通道与腕部 D405 相机目录名
        ("left", "localization/pose/pika_l", "pikaDepthCamera_l"),  # 左臂：pika_l 与左侧腕摄
        ("right", "localization/pose/pika_r", "pikaDepthCamera_r"),  # 右臂：pika_r 与右侧腕摄
    ):  # 结束左右臂配置迭代
        # 加载当前腕部彩色相机内参矩阵 K（3×3）与畸变系数 D
        cfg = json.loads((episode_dir / "camera/color" / cam_name / "config.json").read_text(encoding="utf-8"))
        K = np.array(cfg["K"], dtype=np.float64).reshape(3, 3)  # 将内参展平数组重塑为 3×3 float64 矩阵
        D = np.array(cfg["D"], dtype=np.float64)  # 转为 float64 畸变系数向量
        d_dir = episode_dir / "camera/depth" / cam_name  # 当前腕部深度图所在目录
        d_files = sorted(f.name for f in d_dir.iterdir() if f.suffix == ".png")  # 按时间戳字符串升序收集全部 PNG 深度帧
        d_ts = np.array([float(f[:-4]) for f in d_files], dtype=np.float64)  # 去掉 .png 后缀解析深度帧时间戳（秒）

        p_dir = episode_dir / pose_ch  # 当前手腕定位器位姿 JSON 所在目录
        # 收集全部非 config.json 的单帧位姿文件并按时间戳升序排列
        p_files = sorted(f.name for f in p_dir.iterdir() if f.suffix == ".json" and f.name != "config.json")
        p_ts = np.array([float(f[:-5]) for f in p_files], dtype=np.float64)  # 去掉 .json 后缀解析位姿时间戳（秒）
        pose_cache: dict[int, np.ndarray] = {}  # 按索引缓存已读取的定位器旋转矩阵，避免重复读盘

        def _interp_pose(t_query: float) -> np.ndarray | None:  # 在查询时刻 t_query 处对 250 Hz 定位器旋转做 SLERP 插值
            pos_i = int(np.searchsorted(p_ts, t_query))  # 二分查找首个不小于 t_query 的位姿时间戳索引
            if pos_i <= 0 or pos_i >= len(p_ts):  # 拒绝超出位姿时间范围的外推请求
                return None  # 无法内插时返回 None 跳过该帧
            i0, i1 = pos_i - 1, pos_i  # 取夹住 t_query 的左右相邻位姿索引
            dt = float(p_ts[i1] - p_ts[i0])  # 计算相邻位姿样本间隔（秒）
            if dt <= 0.0 or dt > 0.020:  # 拒绝时间戳非递增或间隔 >20 ms（丢帧）的跨洞插值
                return None  # 间隙过大时放弃该帧以免引入插值误差
            for k in (i0, i1):  # 懒加载端点位姿旋转矩阵到缓存
                if k not in pose_cache:  # 仅在未命中缓存时读取磁盘 JSON
                    _, pose_cache[k] = _load_pose_json(p_dir / p_files[k])  # 只保留旋转分量 R_world_pika
            # 按时间比例在两帧旋转间做测地 SLERP 插值
            return slerp_rotmat(pose_cache[i0], pose_cache[i1], (t_query - float(p_ts[i0])) / dt)

        pairs_AB: list[tuple[np.ndarray, np.ndarray]] = []  # 收集当前臂所有通过筛选的 (R_A, R_B) 相对旋转对
        for seg in seg_files:  # 仅在同一干净保留分段内配对，严禁跨越 Stage 1 切分点
            c_names = seg[f"camera/color/{cam_name}"]  # 获取该分段内腕部彩色图像文件名列表
            cache: dict[int, tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = {}  # 缓存抽样帧的 (关键点, 描述子, 深度图, 旋转)
            for idx in range(0, len(c_names), frame_stride):  # 按步长遍历分段内彩色帧
                t_c = float(c_names[idx][:-4])  # 由文件名（去除 .jpg/.png 等 4 字符后缀）解析彩色帧时间戳（秒）
                R_wp = _interp_pose(t_c)  # 将定位器旋转 SLERP 对齐到彩色曝光时刻
                if R_wp is None:  # 无有效相邻位姿时丢弃此帧
                    continue  # 跳过至下一抽样帧
                dk = int(np.argmin(np.abs(d_ts - t_c)))  # 检索与彩色帧时间差最小的深度帧索引
                if abs(float(d_ts[dk]) - t_c) > 0.025:  # 要求彩色与深度同步偏差不超过 25 ms
                    continue  # 时间错位过大则丢弃，防止运动伪影造成 3D 点错配
                # 以灰度模式加载腕部彩色图供 ORB 特征提取
                im = cv2.imread(str(episode_dir / "camera/color" / cam_name / c_names[idx]), cv2.IMREAD_GRAYSCALE)
                dp = cv2.imread(str(d_dir / d_files[dk]), cv2.IMREAD_UNCHANGED)  # 按原始位深（mm 整数）读取深度图
                if im is None or dp is None:  # 若任一图像文件读取失败或损坏
                    continue  # 跳过该帧
                mask = np.full_like(im, 255, dtype=np.uint8)  # 初始化全图有效特征检测掩膜
                mask[int(im.shape[0] * 0.72) :, :] = 0  # 屏蔽画面底部 28% 区域，剔除随腕运动的自身夹爪指尖特征
                kp, des = orb.detectAndCompute(im, mask)  # 在静态场景掩膜区域提取 ORB 关键点与描述子
                if des is not None and len(kp) >= 30:  # 仅保留特征点数充足（>=30）的帧供 PnP 配对
                    cache[idx] = (kp, des, dp, R_wp)  # 写入段内帧缓存

            valid_idxs = sorted(cache.keys())  # 按帧序排列有效抽样索引
            for a_i, i in enumerate(valid_idxs):  # 枚举帧对起始帧 i
                kp1, des1, dp1, R1 = cache[i]  # 解包帧 i 的特征、深度图与定位器旋转
                for j in valid_idxs[a_i + 1 :]:  # 仅枚举 j > i 的后续帧避免重复配对
                    if j - i > max_pair_gap:  # 超过最大帧跨度则提前终止内层循环（已排序）
                        break  # 跳出至下一个起始帧 i
                    kp2, des2, _, R2 = cache[j]  # 解包帧 j 的特征与定位器旋转
                    R_A = R1.T @ R2  # 计算定位器坐标系下的相对旋转 R_A = R_1^T R_2
                    ang_A = geodesic_angle_deg_unchecked(np.eye(3), R_A)  # 求定位器相对旋转角（度）
                    if ang_A < min_rot_deg or ang_A > max_rot_deg:  # 过滤转角过小（低信噪比）或过大（难匹配）的帧对
                        continue  # 跳过不满足旋转激励范围的帧对
                    matches = bf.match(des1, des2)  # 对两帧 ORB 描述子执行双向交叉汉明匹配
                    uv1: list[list[float]] = []  # 收集帧 i 的有效匹配像素坐标
                    uv2: list[list[float]] = []  # 收集帧 j 的对应匹配像素坐标
                    z1s: list[float] = []  # 收集帧 i 对应像素处的有效深度（米）
                    h_d, w_d = dp1.shape[:2]  # 读取帧 i 深度图高与宽用于越界保护
                    for m in matches:  # 遍历所有初步特征匹配
                        u1, v1 = kp1[m.queryIdx].pt  # 帧 i 关键点浮点像素坐标 (u, v)
                        u2, v2 = kp2[m.trainIdx].pt  # 帧 j 关键点浮点像素坐标 (u, v)
                        iv1, iu1 = int(round(v1)), int(round(u1))  # 四舍五入为深度图整数索引 (行 v, 列 u)
                        if not (0 <= iv1 < h_d and 0 <= iu1 < w_d):  # 防止浮点取整落在深度图边界之外
                            continue  # 越界匹配直接丢弃
                        z1 = float(dp1[iv1, iu1]) * 0.001  # 将原始毫米深度换算为米
                        if depth_min_m < z1 < depth_max_m:  # 仅保留位于工作景深窗口内的三维点
                            uv1.append([u1, v1])  # 记录帧 i 像素点
                            uv2.append([u2, v2])  # 记录帧 j 像素点
                            z1s.append(z1)  # 记录帧 i 深度值（米）
                    if len(uv1) < 30:  # 有效深度匹配点数不足时难以稳定求解 PnP
                        continue  # 跳过该帧对
                    # 对帧 i 像素去畸变并归一化至相机成像平面坐标 (x/z, y/z)
                    xy1 = cv2.undistortPoints(np.asarray(uv1, dtype=np.float64).reshape(-1, 1, 2), K, D).reshape(-1, 2)
                    z1a = np.asarray(z1s, dtype=np.float64)  # 将深度列表转为 float64 一维数组
                    obj_pts1 = np.column_stack([xy1[:, 0] * z1a, xy1[:, 1] * z1a, z1a])  # 反投影为帧 i 光学系 3D 点 [X, Y, Z]（米）
                    img_pts2 = np.asarray(uv2, dtype=np.float64)  # 帧 j 的 2D 观测像素坐标数组
                    # 以 EPnP + RANSAC 稳健估计帧 i 3D 点到帧 j 像素的外参 (rvec, tvec)
                    ok, rvec, tvec, inl = cv2.solvePnPRansac(
                        obj_pts1,  # 帧 i 相机系下的 3D 场景点
                        img_pts2,  # 帧 j 对应的 2D 观测像素
                        K,  # 相机内参矩阵
                        D,  # 相机畸变系数
                        iterationsCount=200,  # RANSAC 最大迭代次数
                        reprojectionError=2.5,  # 重投影内点阈值（像素）
                        confidence=0.995,  # 期望置信度
                        flags=cv2.SOLVEPNP_EPNP,  # 采用 EPnP 求解器加速 RANSAC 假设生成
                    )  # 结束 solvePnPRansac 调用
                    if not ok or inl is None or len(inl) < 25:  # 要求求解成功且内点数至少 25 个
                        continue  # 内点不足则丢弃该帧对
                    # 仅使用 RANSAC 内点执行迭代法精化位姿估计
                    ok2, rvec, tvec = cv2.solvePnP(
                        obj_pts1[inl[:, 0]],  # 内点 3D 坐标
                        img_pts2[inl[:, 0]],  # 内点 2D 像素坐标
                        K,  # 相机内参矩阵
                        D,  # 相机畸变系数
                        rvec,  # RANSAC 估计得到的旋转向量初值
                        tvec,  # RANSAC 估计得到的平移向量初值
                        useExtrinsicGuess=True,  # 启用上述外参作为迭代初值
                        flags=cv2.SOLVEPNP_ITERATIVE,  # 使用 Levenberg-Marquardt 迭代优化
                    )  # 结束 solvePnP 精化调用
                    if not ok2:  # 精化失败时放弃该帧对
                        continue  # 跳过至下一候选帧对
                    R21, _ = cv2.Rodrigues(rvec)  # 将旋转向量转为帧 i→帧 j 坐标系旋转矩阵 R_{2<-1}
                    R_B = R21.T  # 取转置得相机运动相对旋转 R_B = R_{1<-2}，与 R_A 满足同向共轭关系
                    ang_B = geodesic_angle_deg_unchecked(np.eye(3), R_B)  # 计算相机侧相对旋转角（度）
                    if abs(ang_A - ang_B) > 1.5:  # 刚体共轭要求两角相等，剔除角差 >1.5° 的外点运动对
                        continue  # 丢弃不一致帧对
                    pairs_AB.append((R_A, R_B))  # 将通过几何一致性的旋转对加入 AX=XB 样本集

        arm_res = solve_axxb_rotation_pairs(
            pairs_AB,
            nominal_R_mount_from_optical=R_cand @ R_CANONICAL_FROM_WRIST_OPTICAL,
            max_nominal_err_deg=max_candidate_err_deg,
            max_pair_residual_median_deg=max_pair_residual_median_deg,
            max_pair_residual_p90_deg=max_pair_residual_p90_deg,
            max_split_half_deg=max_split_half_deg,
            min_second_singular_value=min_second_singular_value,
        )
        arm_res["wrist_camera"] = cam_name  # 补充对应的腕部相机目录名称
        arms_out[side] = arm_res  # 写入左/右臂验收结果

    return {  # 组装完整非循环 AX=XB 验收报告
        # 方法说明：声明零头盔跟踪器依赖及 D405 光轴与 Pika 壳体对齐的物理前提
        "method": (
            "Independent Wrist D405 Undistorted PnP-RANSAC + 250Hz SLERP Pose Alignment + "
            "Park-Martin AX=XB (zero head-tracker dependency; assumes D405 optical axes align with Pika housing)"
        ),  # 结束方法说明拼接
        "episode_dir": str(episode_dir),  # 记录目标 episode 绝对路径
        "frame_stride": frame_stride,  # 记录抽帧步长
        "candidate_R_pika_from_canonical": R_cand.tolist(),  # 以嵌套列表格式记录候选矩阵 R_{pika <- E*}
        "max_candidate_err_deg": max_candidate_err_deg,  # 记录候选偏差门限（度）
        "arms": arms_out,  # 左右臂 AX=XB 验收详情字典
    }  # 结束返回报告字典


def verify_pika_static_axes(  # 扫描单轴主导平移窗口作为 AX=XB 之外的补充运动学核查
    episode_dir: Path,  # 目标 episode 数据目录
    filter_plan_path: Path,  # Stage 1 筛选计划 JSON 路径
    *,  # 以下窗口参数强制关键字传参
    window_step: int = 15,  # 滑窗首尾帧索引间隔（共 window_step + 1 帧）
    min_disp_m: float = 0.05,  # 窗口首尾最小位移下限（米）
    max_rot_drift_deg: float = 25.0,  # 窗口内允许的最大姿态旋转漂移（度）
) -> dict[str, Any]:  # 返回包含各轴最佳纯平移窗口及竖直倾角统计的诊断报告
    """在 Stage 1 干净分段中扫描单轴主导运动窗口（作为 AX=XB 之外的补充运动学核查）。"""
    if window_step < 1:  # 窗口步长必须至少跨 1 个帧间隔
        raise ValueError(f"window_step must be >= 1, got {window_step}.")  # 非法步长立即报错
    if not (math.isfinite(min_disp_m) and min_disp_m > 0.0):  # 最小位移阈值必须有限且为正
        raise ValueError(f"min_disp_m must be finite and > 0, got {min_disp_m}.")  # 避免零位移除零或 NaN
    if not (math.isfinite(max_rot_drift_deg) and max_rot_drift_deg >= 0.0):  # 最大旋转漂移阈值必须有限且非负
        raise ValueError(f"max_rot_drift_deg must be finite and >= 0, got {max_rot_drift_deg}.")  # 拒绝负角度或 NaN

    episode_dir = Path(episode_dir).resolve()  # 解析 episode 目录绝对路径
    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))  # 读取 Stage 1 筛选计划
    ep_rep = _select_episode_from_plan(plan, episode_dir)  # 唯一匹配目标 episode 报告
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]  # 读取保留分段内已对齐文件名
    kept_ranges: list[dict[str, Any]] = ep_rep["kept_segments"]  # 读取各保留分段在原始序列中的起止帧号

    axis_specs = [  # 定义规范系 E* 的 6 个带符号坐标轴及其物理语义
        ("+X", 0, +1.0, "夹爪正前方"),  # +X 轴：前向
        ("-X", 0, -1.0, "夹爪正后方"),  # -X 轴：后向
        ("+Y", 1, +1.0, "夹爪正左方"),  # +Y 轴：左向
        ("-Y", 1, -1.0, "夹爪正右方"),  # -Y 轴：右向
        ("+Z", 2, +1.0, "夹爪正上方"),  # +Z 轴：上向
        ("-Z", 2, -1.0, "夹爪正下方"),  # -Z 轴：下向
    ]  # 结束规范系六方向规格表

    report: dict[str, Any] = {  # 初始化补充运动学核查报告框架
        # 声明本函数仅作辅助运动学诊断，非循环物理证明应使用 verify_pika_wrist_handeye_axxb
        "role": "Supplementary kinematic motion-window diagnostic (use verify_pika_wrist_handeye_axxb for non-circular proof)",
        "episode_dir": str(episode_dir),  # 目标 episode 绝对路径
        "filter_plan_path": str(Path(filter_plan_path).resolve()),  # 筛选计划文件绝对路径
        "window_step_intervals": window_step,  # 窗口首尾索引差
        "window_sample_count": window_step + 1,  # 窗口包含的采样帧总数
        "min_disp_m": min_disp_m,  # 位移下限（米）
        "max_rot_drift_deg": max_rot_drift_deg,  # 姿态漂移上限（度）
        "R_pika_from_canonical": R_PIKA_FROM_CANONICAL.tolist(),  # 规范系与 Pika 壳体系间的固定旋转矩阵
        "arms": {},  # 占位左右臂诊断结果字典
    }  # 结束报告框架初始化

    for side, ch_pose, ch_wrist_cam in (  # 依次扫描左臂与右臂
        ("left", "localization/pose/pika_l", "camera/color/pikaDepthCamera_l"),  # 左臂通道与腕摄路径
        ("right", "localization/pose/pika_r", "camera/color/pikaDepthCamera_r"),  # 右臂通道与腕摄路径
    ):  # 结束左右臂配置迭代
        R_pe = get_pika_canonical_rotation(side)  # 获取对应手臂的 R_{pika <- E*}
        best_raw: dict[str, tuple[float, dict[str, Any]] | None] = {a[0]: None for a in axis_specs}  # 按轴记录最大方向余弦窗口
        all_z_dots: list[float] = []  # 汇总全部干净帧的局部 +Z 与世界 +Z 点积（cos 倾角）

        for seg_idx, seg in enumerate(seg_files):  # 遍历每个保留分段（避免跨段滑窗）
            pose_names = seg[ch_pose]  # 当前臂位姿文件名列表
            head_names = seg.get("camera/color/pikaDepthCamera_h", [])  # 可选头部彩色图列表（用于人工复核）
            wrist_names = seg[ch_wrist_cam]  # 当前臂腕部彩色图列表
            n = len(pose_names)  # 当前分段帧数
            ps = np.empty((n, 3), dtype=np.float64)  # 预分配世界系位置数组 (n, 3)（米）
            Rs_E = np.empty((n, 3, 3), dtype=np.float64)  # 预分配规范系姿态数组 R_{world <- E*} (n, 3, 3)
            for i, fn in enumerate(pose_names):  # 逐帧读取定位器位姿并变换至规范系 E*
                p, R_raw = _load_pose_json(episode_dir / ch_pose / fn)  # 加载世界系位置与 R_{world <- pika}
                ps[i] = p  # 保存第 i 帧世界系位置
                Rs_E[i] = R_raw @ R_pe  # 右乘固定旋转得到规范系姿态 R_{world <- E*}
            all_z_dots.extend(Rs_E[:, 2, 2].tolist())  # 提取矩阵 [2,2] 元素即规范系 +Z 轴在世界 +Z 方向的投影

            for i in range(0, n - window_step):  # 在当前分段内滑动起始帧 i
                j = i + window_step  # 对应结束帧索引 j
                dp_w = ps[j] - ps[i]  # 世界系下窗口净位移向量（米）
                dist = float(np.linalg.norm(dp_w))  # 净位移欧氏模长（米）
                if dist < min_disp_m:  # 跳过位移过小的近静态窗口
                    continue  # 前往下一个窗口
                mid = (i + j) // 2  # 取窗口中点帧作为局部参考姿态
                end_to_end_drift = geodesic_angle_deg_unchecked(Rs_E[i], Rs_E[j])  # 计算首尾姿态测地漂移角（度）
                if end_to_end_drift > max_rot_drift_deg:  # 首尾旋转超出容差则跳过
                    continue  # 前往下一个窗口
                # 检查窗口内任意帧相对中点帧的最大姿态漂移，防止中间出现往复大幅旋转
                max_mid_drift = max(geodesic_angle_deg_unchecked(Rs_E[k], Rs_E[mid]) for k in range(i, j + 1))
                if max_mid_drift > max_rot_drift_deg:  # 中间峰值漂移超限则丢弃
                    continue  # 前往下一个窗口
                dp_E = Rs_E[mid].T @ dp_w  # 将净位移投影到中点帧规范系 E*（米）
                for ax_name, ax_idx, sgn, desc in axis_specs:  # 评估该窗口与六个规范轴方向的对齐余弦
                    cos_val = float(sgn * dp_E[ax_idx] / dist)  # 带符号轴向位移分量占比即 cos(夹角)
                    cur = best_raw[ax_name]  # 读取当前轴历史最佳窗口
                    if cur is None or cos_val > cur[0]:  # 若首次命中或方向更纯则更新记录
                        best_raw[ax_name] = (  # 保存 (余弦值, 详情字典) 元组
                            cos_val,  # 用于后续比较排序的方向余弦
                            {  # 记录该最佳窗口的可溯源元信息与物理指标
                                "axis": ax_name,  # 带符号坐标轴名称
                                "meaning": desc,  # 坐标轴中文物理语义
                                "segment_index": seg_idx,  # 所在保留分段序号
                                "local_start": i,  # 段内起始帧下标
                                "local_end": j,  # 段内结束帧下标
                                "ref_start": int(kept_ranges[seg_idx]["start"]) + i,  # 原始序列起始参考帧号
                                "ref_end": int(kept_ranges[seg_idx]["start"]) + j,  # 原始序列结束参考帧号
                                "distance_cm": round(dist * 100.0, 2),  # 位移模长（厘米，保留 2 位小数）
                                "disp_in_canonical_cm": [round(float(v) * 100.0, 2) for v in dp_E],  # 规范系三轴位移分量（厘米）
                                "cosine": round(cos_val, 4),  # 与目标轴的方向余弦
                                # 余弦裁剪至 [-1, 1] 后转夹角（度），规避浮点越界触发 math domain error
                                "angle_to_axis_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, cos_val)))), 2),
                                "rot_drift_deg": round(end_to_end_drift, 2),  # 首尾旋转漂移角（度）
                                "max_mid_rot_drift_deg": round(max_mid_drift, 2),  # 相对中点帧最大旋转漂移角（度）
                                "head_rgb_start": head_names[i] if head_names else None,  # 起始帧头部 RGB 文件名（若存在）
                                "head_rgb_end": head_names[j] if head_names else None,  # 结束帧头部 RGB 文件名（若存在）
                                "wrist_rgb_start": wrist_names[i],  # 起始帧腕部 RGB 文件名
                                "wrist_rgb_end": wrist_names[j],  # 结束帧腕部 RGB 文件名
                            },  # 结束窗口详情字典
                        )  # 结束最佳窗口元组更新

        z_arr = np.asarray(all_z_dots, dtype=np.float64)  # 汇集全部干净帧的竖直点积为 NumPy 数组
        z_med = float(np.median(z_arr))  # 取中位数降低偶发大幅俯仰对典型姿态的干扰
        report["arms"][side] = {  # 汇总当前臂的静态轴向诊断统计
            "pose_channel": ch_pose,  # 定位器通道名
            "total_clean_frames": int(len(z_arr)),  # 参与统计的干净帧总数
            "median_local_Z_dot_world_Z": round(z_med, 4),  # 局部 +Z 与世界 +Z 点积中位数
            # 裁剪至 [-1, 1] 后换算相对竖直方向的中位倾角（度）
            "median_tilt_from_vertical_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, z_med)))), 2),
            # 仅保留各轴的最佳窗口字典（无命中轴置为 None）
            "best_motion_windows": {ax: (entry[1] if entry is not None else None) for ax, entry in best_raw.items()},
        }  # 结束当前臂诊断结果写入

    return report  # 返回补充运动学核查报告


__all__ = [  # 显式声明本模块对外重导出与公开的符号列表
    "R_CANONICAL_FROM_WRIST_OPTICAL",  # 腕部光学系到规范系旋转常量
    "_load_pose_json",  # 单帧位姿 JSON 加载函数（供关联测试与审计复用）
    "_select_episode_from_plan",  # 筛选计划 episode 精确选择函数
    "collect_upstream_uncertainty_warnings",  # 上游不确定性汇总函数
    "slerp_rotmat",  # SO(3) 旋转矩阵 SLERP 插值函数
    "solve_axxb_rotation_pairs",  # Park-Martin AX=XB 旋转对求解器
    "verify_pika_static_axes",  # 单轴主导运动窗口诊断函数
    "verify_pika_wrist_handeye_axxb",  # 腕部 D405 非循环 AX=XB 验收主函数
]  # 结束公开符号列表
