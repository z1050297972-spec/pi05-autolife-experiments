#!/usr/bin/env python3
"""``data_pipeline.raw_sync`` 契约与边界回归单元测试套件。"""

from __future__ import annotations  # 启用延迟类型注解求值

import json  # 读写 JSON 配置、位姿与导出报告
import math  # 提供圆周率与角度弧度换算函数
from pathlib import Path  # 跨平台路径构造与文件操作

import numpy as np  # 构造时间戳、位姿与旋转矩阵数组
import pytest  # 单元测试断言、异常捕获与跳过机制

from data_pipeline import raw_sync as mod  # 导入被测原始数据同步与过滤模块


def _write_synthetic_episode(  # 构造可控异常的最小合成 Pika episode 目录
    ep_dir: Path,  # 目标 episode 根目录路径
    *,  # 以下均强制使用关键字参数
    n_frames: int = 30,  # 基准相机预期生成的帧数
    fps: float = 30.0,  # 基准相机名义采样帧率（Hz）
    cam_h_offset_ms: float = 2.0,  # 头部相机相对基准相机的时间偏移（ms）
    cam_r_offset_ms: float = 8.0,  # 右腕相机相对基准相机的时间偏移（ms）
    drop_ref_idx: int | None = None,  # 模拟丢弃的基准（左腕）相机帧索引
    drop_cam_h_idx: int | None = None,  # 模拟丢弃的头部相机帧索引
    drop_cam_r_idx: int | None = None,  # 模拟丢弃的右腕相机帧索引
    euler_wrap_hand: bool = False,  # 是否在手部位姿 yaw 上注入 ±π 欧拉角卷绕
    head_jump_raw_indices: tuple[int, ...] = (),  # 头部高频位姿注入阶跃跳变的原始索引列表
    hand_jump_raw_indices: tuple[int, ...] = (),  # 左手高频位姿注入阶跃跳变的原始索引列表
    high_lead_ms: float = 10.0,  # 高频流相对基准首帧提前开始的毫秒数
) -> None:  # 无返回值，直接向磁盘写入合成文件
    """Create a minimal synthetic Pika episode directory with controllable anomalies."""
    t0 = 1_700_000_000.0  # 固定 Unix 秒级起始时间戳以保证测试确定性
    dt = 1.0 / fps  # 基准相机帧间标称时间间隔（秒）
    # 生成排除指定丢帧索引后的左腕基准相机时间戳序列
    cam_l_ts = [t0 + i * dt for i in range(n_frames) if i != drop_ref_idx]
    # 生成带固定毫秒偏移且排除丢帧索引的头部相机时间戳序列
    cam_h_ts = [t0 + i * dt + cam_h_offset_ms / 1000.0 for i in range(n_frames) if i != drop_cam_h_idx]
    # 生成带固定毫秒偏移且排除丢帧索引的右腕相机时间戳序列
    cam_r_ts = [t0 + i * dt + cam_r_offset_ms / 1000.0 for i in range(n_frames) if i != drop_cam_r_idx]

    for ch, stamps in (  # 遍历三路 RGB 相机通道及其时间戳列表
        ("camera/color/pikaDepthCamera_h", cam_h_ts),  # 头部 RGB 相机通道
        ("camera/color/pikaDepthCamera_l", cam_l_ts),  # 左腕基准 RGB 相机通道
        ("camera/color/pikaDepthCamera_r", cam_r_ts),  # 右腕 RGB 相机通道
    ):  # 结束三路相机通道元组
        d = ep_dir / ch  # 拼接当前相机通道的目录路径
        d.mkdir(parents=True, exist_ok=True)  # 递归创建通道目录（已存在则忽略）
        for ts in stamps:  # 为该通道的每个时间戳创建占位图像文件
            (d / f"{ts:.6f}.jpg").write_bytes(b"")  # 以 6 位小数秒命名写入空 JPEG 占位文件

    n_high = n_frames * 4 + 8  # 按相机 4 倍频外加 8 帧余量生成高频采样点数
    # 生成提前 high_lead_ms 启动、步长为 dt/4 的高频时间戳序列
    high_ts = [t0 - high_lead_ms / 1000.0 + i * (dt / 4.0) for i in range(n_high)]
    for ch in ("gripper/encoder/pika_l", "gripper/encoder/pika_r"):  # 遍历左右夹爪编码器通道
        d = ep_dir / ch  # 拼接当前夹爪编码器目录路径
        d.mkdir(parents=True, exist_ok=True)  # 递归创建编码器目录
        for ts in high_ts:  # 写入每个高频时刻的夹爪 JSON 数据
            # 写入恒定开合角（0.5）与距离（0.05 m）的编码器记录
            (d / f"{ts:.6f}.json").write_text('{"angle": 0.5, "distance": 0.05}\n', encoding="utf-8")

    # 遍历头、左手、右手三路高频定位器位姿通道
    for ch in ("localization/pose/pika_h", "localization/pose/pika_l", "localization/pose/pika_r"):
        d = ep_dir / ch  # 拼接当前位姿通道目录路径
        d.mkdir(parents=True, exist_ok=True)  # 递归创建位姿目录
        for idx, ts in enumerate(high_ts):  # 按索引与时间戳写入位姿 JSON
            x = 0.001 * idx  # 基准 x 坐标按每步 1 mm 匀速递增
            yaw = 0.0  # 默认偏航角为 0 rad
            if euler_wrap_hand and ch == "localization/pose/pika_l":  # 仅在启用时为左手注入 ±π 卷绕
                angle = math.pi - 0.05 + 0.01 * (idx - n_high // 2 + 5)  # 令角度在中段平滑越过 +π
                yaw = (angle + math.pi) % (2.0 * math.pi) - math.pi  # 将角度归一化折返至 [-π, π)
            if ch == "localization/pose/pika_h":  # 检查头部通道是否需注入位置跳变
                # 越过每个指定原始索引后叠加 15 mm 阶跃（超过 5 mm 阈值）
                x += 0.015 * sum(1 for j in head_jump_raw_indices if idx > j)
            if ch == "localization/pose/pika_l":  # 检查左手通道是否需注入位置跳变
                # 越过每个指定原始索引后叠加 15 mm 阶跃（超过 5 mm 阈值）
                x += 0.015 * sum(1 for j in hand_jump_raw_indices if idx > j)
            # 组装 6DoF 位姿字典（位置单位 m，欧拉角单位 rad）
            payload = {"x": x, "y": 0.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": yaw}
            (d / f"{ts:.6f}.json").write_text(json.dumps(payload), encoding="utf-8")  # 写入 UTF-8 编码的位姿文件


def test_nearest_tie_picks_earlier() -> None:  # 验证最近邻等距时优先选择更早时间戳
    ref = np.array([5_000_000], dtype=np.int64)  # 参考时刻 5 ms（int64 纳秒）
    target = np.array([0, 10_000_000], dtype=np.int64)  # 候选时刻 0 ms 与 10 ms（左右等距）
    assert mod.nearest_indices(ref, target).tolist() == [0]  # 断言平局回退到较早的索引 0


def test_exact_cadence_40ms_boundary_at_30hz_20pct(tmp_path: Path) -> None:  # 验证 30 Hz ±20% 下 40 ms 精确边界
    min_ns, max_ns = mod.cadence_bounds_ns(30.0, 0.20)  # 计算允许的帧间间隔上下界（纳秒）
    assert max_ns == 40_000_000  # 断言最大允许间隔精确等于 40 ms
    assert min_ns == 26_666_667  # 断言最小允许间隔向上取整为 26.666667 ms

    base_ns = mod.parse_timestamp_ns("1797558300.000000")  # 解析基准起始时间（纳秒整数）
    n_frames = 90  # 构造 90 帧以满足默认最短连续段长度
    stamps = [base_ns + i * 40_000_000 for i in range(n_frames)]  # 生成精确 40 ms 等间隔时间戳
    # 遍历三路 RGB 相机目录写入等间隔占位帧
    for ch in ("camera/color/pikaDepthCamera_h", "camera/color/pikaDepthCamera_l", "camera/color/pikaDepthCamera_r"):
        d = tmp_path / ch  # 拼接相机目录路径
        d.mkdir(parents=True)  # 创建相机目录
        for ns in stamps:  # 按纳秒反推微秒精度文件名
            # 格式化为 "<秒>.<6位微秒>.jpg" 并写入空字节占位
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.jpg").write_bytes(b"")
    for ch in ("gripper/encoder/pika_l", "gripper/encoder/pika_r"):  # 遍历左右夹爪编码器目录
        d = tmp_path / ch  # 拼接编码器目录路径
        d.mkdir(parents=True)  # 创建编码器目录
        for ns in stamps:  # 写入与相机同时间戳的编码器 JSON
            # 生成带恒定角度和开合距离的编码器文件
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.json").write_text('{"angle":0.5,"distance":0.05}\n')
    # 遍历三路位姿通道目录写入静止合法位姿
    for ch in ("localization/pose/pika_h", "localization/pose/pika_l", "localization/pose/pika_r"):
        d = tmp_path / ch  # 拼接位姿目录路径
        d.mkdir(parents=True)  # 创建位姿目录
        for ns in stamps:  # 写入与相机同时间戳的位姿 JSON
            # 以微秒文件名写入恒定静止位姿
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.json").write_text(
                '{"x":0.0,"y":0.0,"z":0.5,"roll":0.0,"pitch":0.0,"yaw":0.0}\n'  # z=0.5 m 的零旋转位姿
            )  # 结束 write_text 调用

    # 按 30 Hz 与 20% 容差执行对齐与过滤
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(target_fps=30.0, max_interval_error_ratio=0.20))
    assert plan.interval_breaks == []  # 断言精确 40 ms 边界不触发断帧
    assert plan.kept_frames == 90  # 断言全部 90 帧均被保留
    assert plan.verdict == "PASS"  # 断言整体判定为 PASS


def test_exact_boundary_timestamp_precision_and_duplicate_rejection(tmp_path: Path) -> None:  # 验证纳秒边界精度与重复时间戳拦截
    ep_boundary = tmp_path / "ep_boundary"  # 边界同步精度测试用例目录
    base_ns = mod.parse_timestamp_ns("1797558300.761360")  # 解析带非零微秒的基准时间戳
    dt_ns = 33_333_333  # 近似 30 Hz 的帧间隔（ns）
    n_frames = 10  # 构造 10 帧短测试序列
    ref_stamps = [base_ns + i * dt_ns for i in range(n_frames)]  # 生成基准相机时间戳列表
    high_stamps = [base_ns + i * dt_ns + 10_000_000 for i in range(n_frames)]  # 高频流精确滞后 10 ms（恰好踩阈）
    # 为三路 RGB 相机写入基准时间戳占位图
    for ch in ("camera/color/pikaDepthCamera_h", "camera/color/pikaDepthCamera_l", "camera/color/pikaDepthCamera_r"):
        d = ep_boundary / ch  # 拼接相机目录路径
        d.mkdir(parents=True)  # 创建相机目录
        for ns in ref_stamps:  # 写入每一帧基准相机占位 JPEG
            # 格式化为秒.微秒文件名
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.jpg").write_bytes(b"")
    for ch in ("gripper/encoder/pika_l", "gripper/encoder/pika_r"):  # 为左右夹爪写入高频偏移时间戳 JSON
        d = ep_boundary / ch  # 拼接编码器目录路径
        d.mkdir(parents=True)  # 创建编码器目录
        for ns in high_stamps:  # 遍历滞后 10 ms 的时间戳
            # 写入恒定夹爪编码器数据
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.json").write_text('{"angle":0.5,"distance":0.05}\n')
    # 为三路位姿通道写入滞后 10 ms 的静止位姿 JSON
    for ch in ("localization/pose/pika_h", "localization/pose/pika_l", "localization/pose/pika_r"):
        d = ep_boundary / ch  # 拼接位姿目录路径
        d.mkdir(parents=True)  # 创建位姿目录
        for ns in high_stamps:  # 遍历滞后 10 ms 的时间戳
            # 格式化为秒.微秒 JSON 文件名
            (d / f"{ns // 1_000_000_000}.{ns % 1_000_000_000 // 1000:06d}.json").write_text(
                '{"x":0.0,"y":0.0,"z":0.5,"roll":0.0,"pitch":0.0,"yaw":0.0}\n'  # 恒定静止 6DoF 位姿
            )  # 结束 write_text 调用
    plan = mod.align_and_filter_episode(  # 在 10.0 ms 精确阈值下执行对齐过滤
        ep_boundary, mod.FilterConfig(max_highrate_sync_delta_ms=10.0, min_segment_frames=5, num_groups=2)  # 最短 5 帧并分 2 组统计
    )  # 结束 align_and_filter_episode 调用
    assert plan.sync_bad_frames == []  # 断言精确 10 ms 误差不判为同步超限
    assert plan.kept_frames == n_frames  # 断言全部 10 帧保留

    dup_dir = tmp_path / "dup_ep"  # 重复时间戳拒绝测试目录
    d = dup_dir / "camera/color/pikaDepthCamera_l"  # 左腕相机通道目录
    d.mkdir(parents=True)  # 创建目录
    (d / "1797558300.100000.jpg").write_bytes(b"")  # 写入同一时间戳的 .jpg 文件
    (d / "1797558300.100000.png").write_bytes(b"")  # 写入相同数值时间戳的 .png 文件
    with pytest.raises(ValueError, match="Duplicate numeric timestamp"):  # 断言检测到跨扩展名重复时间戳时抛错
        mod.load_raw_channel(dup_dir, "camera/color/pikaDepthCamera_l")  # 触发通道加载校验


def test_overlapping_camera_conflicts_dp_drops_only_shared_frame() -> None:  # 验证多相机冲突重叠时 DP 仅丢弃共享帧
    n = 180  # 构造 180 帧序列以便切分后检查最短 90 帧阈值
    m_h = np.arange(n, dtype=np.int64)  # 头部相机默认一对一匹配索引
    m_h[90] = 89  # 注入 (89, 90) 与头部相机目标帧 89 的重复匹配冲突
    m_r = np.arange(n, dtype=np.int64)  # 右腕相机默认一对一匹配索引
    m_r[91] = 90  # 注入 (90, 91) 与右腕相机目标帧 90 的重复匹配冲突
    costs = np.full(n, 15_000_000, dtype=np.int64)  # 初始化所有帧的冲突代价为 15 ms
    costs[90] = 10_000_000  # 降低共享帧 90 代价使 DP 最优解只需剔除它即可同时化解两处冲突
    sync_bad = np.zeros(n, dtype=bool)  # 初始无同步超限帧

    # 运行动态规划消除多相机重复匹配冲突
    dup_bad, dup_counts = mod.resolve_duplicate_camera_matches({"cam_h": m_h, "cam_r": m_r}, costs, sync_bad)
    assert np.where(dup_bad)[0].tolist() == [90]  # 断言仅剔除同时参与两个冲突对的帧 90
    assert dup_counts == {"cam_h": 1, "cam_r": 1}  # 断言两路相机各记录 1 次冲突

    ref_ns = np.arange(n, dtype=np.int64) * 33_333_333  # 生成近似 30 Hz 的连续纳秒时间轴
    kept, short = mod.build_continuous_segments(ref_ns, dup_bad, set(), min_segment_frames=90)  # 按 90 帧阈值切段
    assert [(s.start, s.end, s.length) for s in kept] == [(0, 90, 90)]  # 断言前段 [0, 90) 恰好达标保留
    assert [(s.start, s.end, s.length) for s in short] == [(91, 180, 89)]  # 断言后段 [91, 180) 因 89 帧被归为短段


def test_pure_umi_ignores_millisecond_epoch_overflow_optional_channel(tmp_path: Path) -> None:  # 验证纯 UMI 模式忽略毫秒级时间戳溢出的可选通道
    _write_synthetic_episode(tmp_path, n_frames=20)  # 写入 20 帧合法合成 episode
    opt_dir = tmp_path / "imu/9axis/helmet_imu"  # 创建纯 UMI 模式下非必需的头盔 IMU 目录
    opt_dir.mkdir(parents=True)  # 递归创建可选 IMU 目录
    (opt_dir / "1700000000000.0.json").write_text("{}\n", encoding="utf-8")  # 写入毫秒级纪元时间戳（乘 1e9 将溢出 int64）
    (opt_dir / "1700000000010.0.json").write_text("{}\n", encoding="utf-8")  # 写入第二帧毫秒级纪元时间戳

    with pytest.raises(ValueError, match="overflows int64"):  # 断言直接解析该时间戳确实触发 int64 溢出保护
        mod.parse_timestamp_ns("1700000000000.0")  # 调用纳秒时间戳解析函数

    # 纯 UMI 模式下跳过非核心可选通道，整体仍应通过
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(mode="umi", min_segment_frames=5, num_groups=4))
    assert plan.verdict == "PASS"  # 断言判定为 PASS


def test_batch_isolation_on_null_pose_json(tmp_path: Path) -> None:  # 验证批处理遇到 null 位姿 JSON 时单集故障隔离
    ep0 = tmp_path / "episode0"  # 正常 episode0 目录
    _write_synthetic_episode(ep0, n_frames=10)  # 生成 10 帧正常数据
    ep1 = tmp_path / "episode1"  # 含损坏 JSON 的 episode1 目录
    _write_synthetic_episode(ep1, n_frames=10)  # 先生成 10 帧正常数据
    first_pose = sorted((ep1 / "localization/pose/pika_l").iterdir())[0]  # 选中 episode1 左手首帧位姿文件
    first_pose.write_text("null\n", encoding="utf-8")  # 覆写为 JSON null 以触发类型错误

    out_json = tmp_path / "batch_plan.json"  # 批处理输出计划 JSON 路径
    # 通过 CLI 入口运行目录批处理并指定最短段与分组数
    rc = mod.main([str(tmp_path), "--min-segment-frames", "5", "--num-groups", "4", "--output-plan", str(out_json)])
    assert rc == 1  # 断言存在单集错误时返回退出码 1
    data = json.loads(out_json.read_text(encoding="utf-8"))  # 读取生成的批处理报告
    assert data["summary"]["processed"] == 1  # 断言正常 episode0 仍被成功处理
    assert data["summary"]["errors"] == 1  # 断言仅损坏的 episode1 计入 errors
    assert data["errors"][0]["error_type"] == "TypeError"  # 断言错误类型为 JSON null 引发的 TypeError


def test_reject_verdict_preserves_all_independent_reasons(tmp_path: Path) -> None:  # 验证 REJECT 判定完整保留全部独立拒绝原因
    _write_synthetic_episode(  # 构造同时包含丢帧、头手跳变且段长不足的合成 episode
        tmp_path,  # 合成数据输出目录
        n_frames=20,  # 仅生成 20 帧（低于后续 min_segment_frames=50）
        drop_cam_r_idx=10,  # 丢弃第 10 帧右腕相机以制造同步超限
        head_jump_raw_indices=(20,),  # 在头部原始索引 20 处注入 15 mm 跳变
        hand_jump_raw_indices=(30,),  # 在左手原始索引 30 处注入 15 mm 跳变
    )  # 结束 _write_synthetic_episode 调用
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=50, num_groups=4))  # 运行过滤并要求最短 50 帧
    assert plan.verdict == "REJECT"  # 断言整体判定为 REJECT
    joined = " ".join(plan.verdict_reasons)  # 将所有拒绝原因拼接便于子串断言
    assert "无满足最短长度" in joined  # 断言保留段长不足原因
    assert "手部定位器" in joined  # 断言保留左手定位器跳变原因
    assert "pika_h" in joined  # 断言保留头部定位器跳变原因
    assert "同步超限帧" in joined  # 断言保留相机同步超限原因


def test_sawtooth_diagnosis_uses_mapped_events_only(tmp_path: Path) -> None:  # 验证锯齿拉回诊断仅统计映射后命中相机帧的事件
    _write_synthetic_episode(  # 构造高频流提前 40 ms 启动且头部含 3 处原始跳变的 episode
        tmp_path,  # 合成数据输出目录
        n_frames=20,  # 生成 20 帧基准相机序列
        high_lead_ms=40.0,  # 令原始索引 0、1 落在基准首帧采样窗口之前
        head_jump_raw_indices=(0, 1, 30),  # 仅索引 30 处的跳变会映射到有效相机帧
    )  # 结束 _write_synthetic_episode 调用
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=5, num_groups=4))  # 执行对齐与过滤
    head_rep = next(r for r in plan.pose_reports if r.channel == "localization/pose/pika_h")  # 取出头部定位器报告
    assert len(head_rep.jump_events) == 3  # 断言原始高频检测仍记录全部 3 次跳变
    mapped_head = [b for b in plan.pose_jump_breaks if b["channel"] == "localization/pose/pika_h"]  # 筛选映射到相机帧的头部断帧
    assert len(mapped_head) == 1  # 断言仅索引 30 的跳变映射到基准帧
    joined = " ".join(plan.verdict_reasons)  # 拼接判定原因字符串
    assert "锯齿拉回" not in joined  # 断言未因未映射的原始跳变误报锯齿拉回
    assert "高频位姿突变" in joined  # 断言仍保留通用高频位姿突变提示


def test_euler_wrap_is_not_filtered_as_jump(tmp_path: Path) -> None:  # 验证 ±π 欧拉角卷绕不会被误判为位姿跳变
    _write_synthetic_episode(tmp_path, n_frames=20, euler_wrap_hand=True)  # 在左手 yaw 上注入平滑越过 ±π 的卷绕
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=5, num_groups=4))  # 运行对齐与过滤
    pika_l_rep = next(r for r in plan.pose_reports if r.channel == "localization/pose/pika_l")  # 取出左手定位器报告
    assert pika_l_rep.euler_wrap_count == 1  # 断言精确识别 1 次欧拉角卷绕
    assert len(pika_l_rep.jump_events) == 0  # 断言测地旋转角差未触发跳变误报
    assert plan.kept_frames == plan.total_ref_frames  # 断言未丢失任何基准帧
    assert plan.verdict == "PASS"  # 断言整体判定为 PASS


def test_reference_gap_and_peer_drop_split_without_stitching(tmp_path: Path) -> None:  # 验证基准断帧与从相机丢帧独立切段且不强行拼接
    # 丢弃第 15 帧基准相机与第 7 帧右腕相机，右腕正常偏移 8 ms
    _write_synthetic_episode(tmp_path, n_frames=30, cam_r_offset_ms=8.0, drop_ref_idx=15, drop_cam_r_idx=7)
    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=5, num_groups=5))  # 按最短 5 帧执行切段
    assert plan.sync_bad_frames == [7]  # 断言右腕丢帧仅标记基准帧 7 同步超限
    assert len(plan.interval_breaks) == 1  # 断言基准丢帧 15 处产生 1 个帧间隔断点
    # 断言切成三段 [0,7)、[8,15)、[15,29)（总 29 个基准帧）
    assert [(s.start, s.end, s.length) for s in plan.kept_segments] == [(0, 7, 7), (8, 15, 7), (15, 29, 14)]
    for ts_seg in plan.segment_ref_timestamps:  # 逐段检查时间戳连续性
        assert np.max(np.diff(ts_seg)) * 1000.0 < 40.0  # 断言每段内最大帧间隔均严格小于 40 ms


def test_invalid_config_fails_fast() -> None:  # 验证非法 FilterConfig 在构造期立即失败
    with pytest.raises(ValueError):  # 断言间隔误差比例达到 1.0 时抛错
        mod.FilterConfig(max_interval_error_ratio=1.0)  # 非法误差比例（会令下界非正或失去约束）
    with pytest.raises(ValueError):  # 断言纯 umi 模式指定头部基准相机时抛错
        mod.FilterConfig(mode="umi", reference_channel="camera/color/pikaDepthCamera_h")  # 禁止无头模式引用头部相机
    with pytest.raises(ValueError):  # 断言 NaN 帧率被拒绝
        mod.FilterConfig(target_fps=float("nan"))  # 非有限浮点目标帧率


def test_real_episode0_overlap_consistency_and_smoke() -> None:  # 真实 episode0 数据的回归与重叠区间一致性冒烟测试
    ep0 = Path("/home/shawn/pika_datasets/test/episode0")  # 本机真实测试数据集 episode0 路径
    if not ep0.is_dir():  # 环境中不存在真实数据集时优雅跳过
        pytest.skip("episode0 not present")  # 标记跳过而非失败
    plan = mod.align_and_filter_episode(ep0, mod.FilterConfig())  # 使用默认配置对齐真实 episode0
    assert plan.total_ref_frames == 447  # 回归断言总基准帧数仍为 447
    # 回归断言保留的三段连续区间与帧长保持稳定
    assert [(s.start, s.end, s.length) for s in plan.kept_segments] == [(1, 166, 165), (167, 297, 130), (297, 435, 138)]
    assert plan.kept_frames == 433  # 回归断言保留总帧数为 433
    assert plan.verdict == "WARN"  # 回归断言整体判定为 WARN
    pika_l_delta = next(d for d in plan.peer_delta_group_stats if d.channel == "localization/pose/pika_l")  # 取出左手时间差统计
    assert pika_l_delta.overlap_max_ms is not None and pika_l_delta.overlap_max_ms < 3.5  # 断言重叠区间内最大时差 < 3.5 ms
    assert pika_l_delta.overlap_exceed_count == 0  # 断言重叠区间内无超限帧
    assert pika_l_delta.out_of_overlap_exceed_count == 1  # 断言重叠区间外保留 1 帧预期超限


def test_exact_pose_5mm_and_2deg_boundaries_do_not_split(tmp_path: Path) -> None:  # 验证位姿 5 mm 平移与 2° 旋转精确边界不触发切段
    _write_synthetic_episode(tmp_path, n_frames=90)  # 生成 90 帧基础合成 episode
    pika_l_dir = tmp_path / "localization/pose/pika_l"  # 左手位姿目录
    files = sorted(pika_l_dir.iterdir())  # 按时间戳升序获取全部位姿文件
    mid = len(files) // 2  # 选中中点作为位置阶跃分界
    for i, f in enumerate(files):  # 覆写左手位姿文件以精确踩中边界阈值
        x = 0.250 if i < mid else 0.255  # 在中点处注入精确 5.0 mm 的 x 阶跃
        yaw = math.radians(1.0 if i < mid + 5 else 3.0)  # 在 mid+5 处注入精确 2.0° 的 yaw 阶跃
        # 写入修改后的 6DoF 位姿 JSON
        f.write_text(json.dumps({"x": x, "y": 0.0, "z": 0.5, "roll": 0.0, "pitch": 0.0, "yaw": yaw}), encoding="utf-8")

    plan = mod.align_and_filter_episode(tmp_path, mod.FilterConfig(min_segment_frames=90))  # 以最短 90 帧执行过滤
    pika_l_rep = next(r for r in plan.pose_reports if r.channel == "localization/pose/pika_l")  # 获取左手位姿报告
    assert pika_l_rep.jump_events == []  # 断言严格踩阈（<=5 mm 且 <=2°）不记录跳变
    assert plan.kept_frames == 90  # 断言全部 90 帧完整保留
    assert plan.verdict == "PASS"  # 断言判定为 PASS


def test_permission_error_isolated_for_optional_and_batch(tmp_path: Path) -> None:  # 验证权限错误在可选通道降级与批处理中的隔离
    ep0 = tmp_path / "episode0"  # 构造测试 episode0
    _write_synthetic_episode(ep0, n_frames=10)  # 写入 10 帧数据
    opt_head = ep0 / "camera/color/pikaDepthCamera_h"  # 纯 umi 模式下视为可选的头部相机目录
    opt_head.chmod(0o000)  # 剥离全部权限以模拟不可读目录
    try:  # 确保无论断言成败均恢复目录权限便于临时目录清理
        plan_umi = mod.align_and_filter_episode(ep0, mod.FilterConfig(mode="umi", min_segment_frames=5, num_groups=4))  # 运行纯 umi 模式
        assert plan_umi.verdict == "PASS"  # 断言可选头部目录不可读不阻断纯 umi 模式
        assert any("pikaDepthCamera_h" in w for w in plan_umi.optional_channel_warnings)  # 断言已记录头部相机告警
    finally:  # 恢复目录读写执行权限
        opt_head.chmod(0o755)  # 恢复为 0755

    ep1 = tmp_path / "episode1"  # 构造正常的对比 episode1
    _write_synthetic_episode(ep1, n_frames=10)  # 写入 10 帧正常数据
    core_pose = sorted((ep0 / "localization/pose/pika_l").iterdir())[0]  # 选中 episode0 核心左手首帧位姿文件
    core_pose.chmod(0o000)  # 剥离读权限以模拟核心通道权限错误
    out_json = tmp_path / "perm_batch.json"  # 批处理输出计划文件路径
    try:  # 确保结束后恢复文件权限
        # 执行批处理 CLI 验证单集权限错误被隔离
        rc = mod.main([str(tmp_path), "--min-segment-frames", "5", "--num-groups", "4", "--output-plan", str(out_json)])
    finally:  # 恢复文件权限以便 pytest 清理
        core_pose.chmod(0o644)  # 恢复为 0644
    assert rc == 1  # 断言存在失败 episode 时返回码为 1
    data = json.loads(out_json.read_text(encoding="utf-8"))  # 读取批处理 JSON 报告
    assert data["summary"]["processed"] == 1  # 断言正常 episode1 被成功处理
    assert data["summary"]["errors"] == 1  # 断言仅 episode0 计入错误
    assert data["errors"][0]["error_type"] == "PermissionError"  # 断言错误类型为 PermissionError


def test_geodesic_angle_deg_compat_alias() -> None:  # 验证 geodesic_angle_deg 兼容别名导出与数值等价
    assert "geodesic_angle_deg" in mod.__all__  # 断言别名在模块公开导出列表中
    R0 = np.eye(3, dtype=np.float64)[None, :, :]  # 构造批大小 1 的单位旋转矩阵
    R90 = mod.rpy_to_rotmats(np.array([[0.0, 0.0, math.pi / 2.0]], dtype=np.float64))  # 构造绕 Z 轴旋转 90° 的矩阵
    ang_pos = mod.geodesic_angle_deg(R0, R90)  # 以位置参数调用兼容别名
    ang_kw = mod.geodesic_angle_deg(rot_a=R0, rot_b=R90)  # 以关键字参数调用兼容别名
    ang_batch = mod.geodesic_angle_deg_batch(R0, R90)  # 调用原批量测地角函数作基准
    assert float(ang_pos[0]) == pytest.approx(90.0, abs=1e-9)  # 断言位置调用结果精确为 90°
    assert float(ang_kw[0]) == pytest.approx(90.0, abs=1e-9)  # 断言关键字调用结果精确为 90°
    assert np.allclose(ang_kw, ang_batch, atol=1e-12)  # 断言与批量实现严格一致


def test_pose_freeze_runs_and_trim_static_tail() -> None:  # 验证位姿卡死区间检测与尾部静止帧裁剪
    dp = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0], dtype=np.float64)  # 帧间平移量（mm），步 [1,5) 全零
    drot = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0], dtype=np.float64)  # 帧间旋转量（deg），步 [1,5) 全零
    runs = mod.detect_pose_freeze_runs(dp, drot, max_dp_mm=1e-3, max_drot_deg=1e-3, min_run_steps=3)  # 检测连续 >=3 步静止
    assert runs == [(1, 6)]  # 断言检测到覆盖帧索引 [1, 6) 的卡死区间

    ref_ns = np.arange(10, dtype=np.int64) * 33_333_333  # 构造 10 帧近似 30 Hz 的时间戳
    # 构造覆盖 [0, 10) 的初始连续段对象（时长 0.3 s）
    seg = mod.SegmentSlice(start=0, end=10, length=10, t_start_sec=0.0, t_end_sec=0.3, duration_s=0.3)
    motion = np.array([0.5, 0.4, 0.3, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)  # 9 个帧间运动幅值（后 5 步静止）
    trimmed = mod.trim_static_tail(ref_ns, seg, motion, min_motion_threshold=0.05, min_segment_frames=3)  # 裁剪尾部静止帧
    assert trimmed is not None  # 断言裁剪后仍满足最短 3 帧
    assert (trimmed.start, trimmed.end, trimmed.length) == (0, 5, 5)  # 断言裁剪结果精确保留 [0, 5) 共 5 帧
    # 断言全程静止且最短帧数为 3 时裁剪返回 None
    assert mod.trim_static_tail(ref_ns, seg, np.zeros(9), min_motion_threshold=0.05, min_segment_frames=3) is None


def test_umi_ego_no_head_pose_keeps_3_cameras_and_ignores_pika_h(tmp_path: Path) -> None:  # 验证 umi_ego 无头位姿保留三路相机并忽略 pika_h
    import shutil  # 局部导入目录删除工具

    # 1) Missing localization/pose/pika_h entirely still passes with all 3 RGB cameras（完全缺失头部定位目录时三路 RGB 相机仍通过）
    ep_no_head = tmp_path / "episode0"  # 无头位姿的测试 episode0 目录
    _write_synthetic_episode(ep_no_head, n_frames=20)  # 生成 20 帧完整合成数据
    shutil.rmtree(ep_no_head / "localization/pose/pika_h")  # 彻底删除头部定位目录

    # 构造禁用头部定位校验的 umi_ego 配置
    cfg_no_head = mod.FilterConfig(mode="umi_ego", require_head_pose=False, min_segment_frames=5, num_groups=4)
    assert cfg_no_head.camera_channels == mod.UMI_EGO_CAMERA_CHANNELS  # 断言仍保留全部三路 RGB 相机
    assert cfg_no_head.pose_channels == mod.UMI_POSE_CHANNELS  # 断言仅包含左右手位姿通道
    assert mod.HEAD_POSE_CHANNEL not in cfg_no_head.core_channels  # 断言头部定位移出核心必需通道

    plan_no_head = mod.align_and_filter_episode(ep_no_head, cfg_no_head)  # 对齐无头位姿 episode
    assert plan_no_head.verdict == "PASS"  # 断言判定为 PASS
    assert plan_no_head.kept_frames == 20  # 断言全部 20 帧保留
    assert set(plan_no_head.segment_matched_files[0].keys()) == set(cfg_no_head.core_channels)  # 断言匹配字典键与核心通道一致
    assert [r.channel for r in plan_no_head.pose_reports] == list(mod.UMI_POSE_CHANNELS)  # 断言报告仅含双手位姿

    # 2) Present pika_h with severe jumps + split_on_head_pose_jump=True is completely skipped（存在严重跳变的 pika_h 且开启切段标志时仍被完全跳过）
    ep_bad_head = tmp_path / "episode1"  # 头部含多处严重跳变的 episode1 目录
    _write_synthetic_episode(ep_bad_head, n_frames=20, head_jump_raw_indices=(15, 25, 35, 45))  # 注入 4 处头部跳变
    cfg_skip = mod.FilterConfig(  # 同时设置 require_head_pose=False 与 split_on_head_pose_jump=True
        mode="umi_ego", require_head_pose=False, split_on_head_pose_jump=True, min_segment_frames=5, num_groups=4  # 验证前者优先级跳过头位姿
    )  # 结束 FilterConfig 构造
    plan_skip = mod.align_and_filter_episode(ep_bad_head, cfg_skip)  # 运行对齐过滤
    assert plan_skip.verdict == "PASS"  # 断言未受头部跳变影响仍通过
    assert plan_skip.kept_frames == 20  # 断言未发生切段全部保留
    assert plan_skip.pose_jump_breaks == []  # 断言未产生任何位姿跳变断帧
    assert all(r.channel != mod.HEAD_POSE_CHANNEL for r in plan_skip.pose_reports)  # 断言未产出头部定位报告
    assert all(d.channel != mod.HEAD_POSE_CHANNEL for d in plan_skip.peer_delta_group_stats)  # 断言未统计头部时间差

    # 3) CLI --no-head-pose flag works end-to-end（命令行 --no-head-pose 参数端到端生效）
    out_json = tmp_path / "no_head_plan.json"  # CLI 输出计划 JSON 路径
    rc = mod.main(  # 调用 CLI 入口执行端到端无头模式过滤
        # 传入 umi_ego、--no-head-pose、段长与分组参数
        [str(ep_no_head), "--mode", "umi_ego", "--no-head-pose", "--min-segment-frames", "5", "--num-groups", "4", "--output-plan", str(out_json)]
    )  # 结束 main 调用
    assert rc == 0  # 断言无错误时退出码为 0
    saved = json.loads(out_json.read_text(encoding="utf-8"))  # 解析输出的计划报告 JSON
    assert saved["config"]["require_head_pose"] is False  # 断言配置已序列化 require_head_pose=False
    assert saved["summary"]["pass"] == 1  # 断言汇总统计 1 条 PASS

    # 4) Contradictory mode='umi' with require_head_pose=True fails fast（纯 umi 模式与 require_head_pose=True 互斥并立即报错）
    with pytest.raises(ValueError, match="incompatible"):  # 断言冲突配置触发含 incompatible 的 ValueError
        mod.FilterConfig(mode="umi", require_head_pose=True)  # 构造非法组合配置


def test_pika_exporter_canonical_init_e_star_20d_without_head_pose_or_handeye(tmp_path: Path) -> None:  # 验证导出器无头位姿与无手眼标定下的 20D 规范化输出
    import importlib.util  # 局部导入按文件路径动态加载模块的工具
    import shutil  # 局部导入目录删除工具
    import sys  # 局部导入模块表注册工具

    # 导入双手相对位姿 20D 状态编码函数（双手互锚与首帧锚定两种方案）
    import embodiment_specs
    import gripper_mapping
    from policy_contract import encode_pika_episode_init_anchored_states_20d, encode_pika_state_20d
    from se3_math import make_validated_se3, quat_xyzw_to_rotmat, rpy_to_rotmat
    import spatial_calibration

    # 仓库内置 data_pipeline/pi05_export/exporter.py 导出脚本绝对路径
    exporter_path = Path(__file__).resolve().parents[2] / "data_pipeline" / "pi05_export" / "exporter.py"
    assert exporter_path.is_file(), f"pi05 exporter not found: {exporter_path}"

    spec = importlib.util.spec_from_file_location("_test_pika_exporter_init", str(exporter_path))  # 创建动态模块规格
    assert spec is not None and spec.loader is not None  # 确保规格与加载器均有效
    exp_mod = importlib.util.module_from_spec(spec)  # 基于规格创建模块对象
    sys.modules["_test_pika_exporter_init"] = exp_mod  # 临时注册进 sys.modules 以支持模块内 dataclass/注解解析
    try:  # 执行模块并在结束后确保清理全局模块表
        spec.loader.exec_module(exp_mod)  # 加载导出脚本代码
    finally:  # 避免污染后续测试用例的 sys.modules
        sys.modules.pop("_test_pika_exporter_init", None)  # 移除临时注册项

    raw_dir = tmp_path / "raw_task"  # 模拟原始任务根目录
    ep0 = raw_dir / "episode0"  # 构造缺失头部定位目录的 episode0
    _write_synthetic_episode(ep0, n_frames=35)  # 写入 35 帧满足 min_segment_frames=10
    shutil.rmtree(ep0 / "localization/pose/pika_h")  # 删除头部定位目录

    ep1 = raw_dir / "episode1"  # 构造头部严重跳变的 episode1
    _write_synthetic_episode(ep1, n_frames=35, head_jump_raw_indices=(15, 25, 35, 45))  # 注入 4 处头部跳变

    # 1) Default Scheme B: auto mode + auto state_format -> umi_ego + canonical_inter_hand_e_star_20d (3 RGB cams, zero head pose/handeye)（默认方案 B 自动推导为三摄双手互锚 20D，无需头位姿与手眼标定）
    report_b = exp_mod.export_dataset_to_pi05_lerobot(  # 以 dry_run 模式运行默认方案 B 导出
        raw_dir=raw_dir,  # 原始合成任务目录
        target_dir=tmp_path / "out_scheme_b",  # 方案 B 输出目录
        dataset_name="test_scheme_b",  # 数据集名称
        mode="auto",  # 自动选择模态
        state_format="auto",  # 自动选择状态编码格式
        virtual_camera_mode="none",  # 关闭虚拟相机以纯几何对账 4 种 (mode, state_format) 标定指纹
        trim_double_click=False,  # 关闭双击裁剪避免合成静止夹爪被误裁
        min_segment_frames=10,  # 最短保留段长为 10 帧
        dry_run=True,  # 仅做规划与统计不落盘视频/parquet
    )  # 结束 export_dataset_to_pi05_lerobot 调用
    assert report_b["mode"] == "umi_ego"  # 断言自动推断为三摄 umi_ego 模式
    assert report_b["expected_state_format"] == "canonical_inter_hand_e_star_20d"  # 断言默认采用双手互锚 20D 状态格式
    assert report_b["empty_cameras"] == 0  # 断言无空占位相机
    assert report_b["head_pose_used"] is False  # 断言未使用头部定位
    assert report_b["handeye_yaml"] is None  # 断言不依赖手眼标定 YAML
    assert set(report_b["camera_feature_map"].values()) == {  # 断言三路相机完整映射到 LeRobot π0.5 标准图像特征键
        "observation.images.base_0_rgb",  # 头部主视角图像键
        "observation.images.left_wrist_0_rgb",  # 左腕视角图像键
        "observation.images.right_wrist_0_rgb",  # 右腕视角图像键
    }  # 结束相机特征集合断言
    dm_b = report_b["autolife_deploy_meta"]  # 读取写入部署元数据的字典
    assert dm_b["mode"] == "umi_ego"  # 断言部署元数据模态一致
    assert dm_b["expected_state_format"] == "canonical_inter_hand_e_star_20d"  # 断言部署元数据状态格式一致
    assert dm_b["gripper_unit"] == "m"  # 断言部署元数据夹爪单位为 1:1 物理米
    assert dm_b["empty_cameras"] == 0  # 断言部署元数据无空相机
    assert dm_b["head_pose_used"] is False  # 断言部署元数据标记未用头位姿
    assert dm_b["handeye_yaml"] is None  # 断言部署元数据标记无手眼标定
    assert report_b["total_exported_episodes"] == 2  # 断言两个合成 episode 全部通过并计入导出
    assert all(len(ep["exported_segments"]) == 1 for ep in report_b["episodes"])  # 断言每个 episode 均完整导出 1 段

    # 2) Optional Scheme A: explicit canonical_init_e_star_20d still works with 3 RGB cams and zero head pose/handeye（可选方案 A 显式首帧锚定 20D 仍支持三摄且零头位姿/无手眼标定）
    report_a = exp_mod.export_dataset_to_pi05_lerobot(  # 以 dry_run 模式运行方案 A 导出
        raw_dir=raw_dir,  # 原始合成任务目录
        target_dir=tmp_path / "out_scheme_a",  # 方案 A 输出目录
        dataset_name="test_scheme_a",  # 数据集名称
        mode="umi_ego",  # 显式三摄 umi_ego 模式
        state_format="canonical_init_e_star_20d",  # 显式首帧锚定 20D 状态格式
        virtual_camera_mode="none",  # 关闭虚拟相机对齐基础指纹空间
        trim_double_click=False,  # 关闭双击裁剪
        min_segment_frames=10,  # 最短保留段长为 10 帧
        dry_run=True,  # 仅试运行不写入数据集产物
    )  # 结束方案 A 导出调用
    assert report_a["mode"] == "umi_ego"  # 断言模态为 umi_ego
    assert report_a["expected_state_format"] == "canonical_init_e_star_20d"  # 断言状态格式为首帧锚定 20D
    assert report_a["empty_cameras"] == 0  # 断言无空相机
    assert report_a["head_pose_used"] is False  # 断言未使用头部定位
    assert report_a["handeye_yaml"] is None  # 断言未使用手眼标定文件
    dm_a = report_a["autolife_deploy_meta"]  # 获取方案 A 部署元数据
    assert dm_a["expected_state_format"] == "canonical_init_e_star_20d"  # 断言元数据状态格式匹配
    assert dm_a["head_pose_used"] is False  # 断言元数据标记未用头位姿

    # Calibration fingerprints are distinct across Scheme B (3-cam inter-hand), Scheme A (init), legacy umi_ego (c), and 2-cam umi（四类配置组合的标定指纹互不冲突）
    fp_umi = exp_mod.compute_calibration_fingerprint(  # 计算显式传入互锚格式的 2 摄 umi 标定指纹
        mode="umi", handeye_yaml=None,  # 双摄 umi 模式且无手眼标定
        pika_left_offset_m=(0.0, 0.0, 0.0), pika_right_offset_m=(0.0, 0.0, 0.0),  # 零指尖平移偏置（m）
        max_open_m=exp_mod.DEFAULT_PIKA_MAX_OPEN_M, state_format="canonical_inter_hand_e_star_20d",  # 默认夹爪最大开度与互锚格式
    )  # 结束指纹计算
    fp_umi_legacy = exp_mod.compute_calibration_fingerprint(  # 计算省略 state_format 的旧调用 2 摄 umi 指纹
        mode="umi", handeye_yaml=None,  # 双摄 umi 模式且无手眼标定
        pika_left_offset_m=(0.0, 0.0, 0.0), pika_right_offset_m=(0.0, 0.0, 0.0),  # 零指尖平移偏置（m）
        max_open_m=exp_mod.DEFAULT_PIKA_MAX_OPEN_M,  # 仅传默认最大开度以验证向后兼容
    )  # 结束旧版指纹计算
    fp_ego_c = exp_mod.compute_calibration_fingerprint(  # 计算旧版依赖头部标定系的 umi_ego 指纹
        mode="umi_ego", handeye_yaml=None,  # 三摄 umi_ego 模式
        pika_left_offset_m=(0.0, 0.0, 0.0), pika_right_offset_m=(0.0, 0.0, 0.0),  # 零指尖平移偏置（m）
        max_open_m=exp_mod.DEFAULT_PIKA_MAX_OPEN_M, state_format="canonical_c_e_star_20d",  # 旧版相机规范系格式
    )  # 结束旧版 ego 指纹计算
    assert fp_umi == fp_umi_legacy  # 断言双摄 umi 默认与显式互锚指纹向后兼容一致
    assert len({dm_b["calibration_fingerprint"], dm_a["calibration_fingerprint"], fp_umi, fp_ego_c}) == 4  # 断言四种方案指纹两两不同

    # 3) Segment state math parity for BOTH canonical_inter_hand_e_star_20d (default) and canonical_init_e_star_20d（校验两种 20D 状态编码与 relative_pose 参考实现数值一致及全局刚体不变性）
    rng = np.random.default_rng(77)  # 固定随机种子确保可复现
    L = 12  # 生成 12 帧随机双手轨迹
    # 采样 12 帧左手合法 SE(3) 位姿（旋转 ±0.6 rad，平移 ±0.5 m）
    Tl = [make_validated_se3(rpy_to_rotmat(*rng.uniform(-0.6, 0.6, size=3)), rng.uniform(-0.5, 0.5, size=3)) for _ in range(L)]
    # 采样 12 帧右手合法 SE(3) 位姿（旋转 ±0.6 rad，平移 ±0.5 m）
    Tr = [make_validated_se3(rpy_to_rotmat(*rng.uniform(-0.6, 0.6, size=3)), rng.uniform(-0.5, 0.5, size=3)) for _ in range(L)]
    gl_m = rng.uniform(0.01, 0.09, size=L).tolist()  # 随机采样左手夹爪开合距离（0.01~0.09 m）
    gr_m = rng.uniform(0.01, 0.09, size=L).tolist()  # 随机采样右手夹爪开合距离（0.01~0.09 m）
    assert not hasattr(exp_mod, "clamp_pika_gripper_m")
    assert not hasattr(exp_mod, "_load_pose_json_se3")
    assert exp_mod.clamp_gripper_m is gripper_mapping.clamp_gripper_m
    assert exp_mod.load_pose_json_se3 is spatial_calibration.load_pose_json_se3
    assert mod.HEAD_POSE_CHANNEL == embodiment_specs.HEAD_POSE_CHANNEL
    assert mod.LEFT_RAW_CHANNEL == embodiment_specs.LEFT_RAW_CHANNEL

    quat_pose_file = tmp_path / "single_pose_quat.json"
    quat_pose_file.write_text(
        json.dumps({"x": 0.1, "y": -0.2, "z": 0.3, "qx": 0.0, "qy": 0.0, "qz": math.sin(0.25), "qw": math.cos(0.25)}),
        encoding="utf-8",
    )
    T_loaded_q = exp_mod.load_pose_json_se3(quat_pose_file)
    np.testing.assert_allclose(
        T_loaded_q[:3, :3],
        quat_xyzw_to_rotmat([0.0, 0.0, math.sin(0.25), math.cos(0.25)], norm_metric="l2"),
        atol=1e-12,
    )

    gl_clamped = [exp_mod.clamp_gripper_m(d) for d in gl_m]  # 1:1 物理米钳位校验
    gr_clamped = [exp_mod.clamp_gripper_m(d) for d in gr_m]  # 1:1 物理米钳位校验
    id9 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)  # 单位 9D 位姿（零平移 + 旋转 6D 单位阵前两列）

    states_ih, actions_ih, _ = exp_mod.compute_pi05_segment_state_action(  # 用导出器计算双手互锚 20D 状态与动作
        Tl, Tr, gl_m, gr_m, mode="umi_ego", state_format="canonical_inter_hand_e_star_20d"  # 三摄互锚方案 B
    )  # 结束导出器互锚状态计算
    states_ih_rp = np.vstack([  # 逐帧调用 relative_pose 参考实现拼装期望状态矩阵
        encode_pika_state_20d(Tl[t], gl_clamped[t], Tr[t], gr_clamped[t], mode="umi") for t in range(L)  # 第 t 帧左手系下右手相对位姿编码
    ]).astype(np.float32)  # 转为 float32 与导出器精度对齐
    np.testing.assert_allclose(states_ih, states_ih_rp, atol=1e-6)  # 断言与参考实现误差 <= 1e-6
    np.testing.assert_array_equal(states_ih[:, 0:9], np.broadcast_to(id9, (L, 9)))  # 断言左手锚点 9D 恒为单位位姿

    states_exp, actions_exp, _ = exp_mod.compute_pi05_segment_state_action(  # 用导出器计算首帧锚定 20D 状态与动作
        Tl, Tr, gl_m, gr_m, mode="umi_ego", state_format="canonical_init_e_star_20d"  # 三摄首帧锚定方案 A
    )  # 结束导出器首帧锚定状态计算
    states_rp = encode_pika_episode_init_anchored_states_20d(Tl, gl_clamped, Tr, gr_clamped).astype(np.float32)  # 调用参考实现并转 float32
    np.testing.assert_allclose(states_exp, states_rp, atol=1e-6)  # 断言首帧锚定状态与参考实现误差 <= 1e-6
    np.testing.assert_array_equal(states_exp[0, 0:9], id9)  # 断言首帧左手 9D 恒为单位位姿
    np.testing.assert_array_equal(states_exp[0, 10:19], id9)  # 断言首帧右手 9D 恒为单位位姿

    # 构造任意房间全局刚体变换（偏航 -131° 加平移 [3.2, -1.9, 0.7] m）
    M_room = make_validated_se3(rpy_to_rotmat(0.0, 0.0, math.radians(-131.0)), np.array([3.2, -1.9, 0.7]))
    states_ih_shift, actions_ih_shift, _ = exp_mod.compute_pi05_segment_state_action(  # 左乘全局变换后重算方案 B 状态动作
        [M_room @ T for T in Tl], [M_room @ T for T in Tr], gl_m, gr_m,  # 整体刚体迁移后的双手轨迹
        mode="umi_ego", state_format="canonical_inter_hand_e_star_20d",  # 双手互锚格式
    )  # 结束迁移后方案 B 计算
    np.testing.assert_allclose(states_ih_shift, states_ih, atol=1e-6)  # 断言方案 B 状态对世界系刚体变换严格不变
    np.testing.assert_allclose(actions_ih_shift, actions_ih, atol=1e-6)  # 断言方案 B 动作对世界系刚体变换严格不变

    states_shift, actions_shift, _ = exp_mod.compute_pi05_segment_state_action(  # 左乘全局变换后重算方案 A 状态动作
        [M_room @ T for T in Tl], [M_room @ T for T in Tr], gl_m, gr_m,  # 整体刚体迁移后的双手轨迹
        mode="umi_ego", state_format="canonical_init_e_star_20d",  # 首帧锚定格式
    )  # 结束迁移后方案 A 计算
    np.testing.assert_allclose(states_shift, states_exp, atol=1e-6)  # 断言方案 A 状态对世界系刚体变换严格不变
    np.testing.assert_allclose(actions_shift, actions_exp, atol=1e-6)  # 断言方案 A 动作对世界系刚体变换严格不变

    # 4) Legacy explicit canonical_c_e_star_20d still requires handeye_yaml（旧版显式 canonical_c_e_star_20d 仍强制要求手眼标定文件）
    with pytest.raises(FileNotFoundError, match="ego_extrinsics.yaml"):  # 断言缺失外参 YAML 时抛 FileNotFoundError
        exp_mod.export_dataset_to_pi05_lerobot(  # 触发旧版相机规范系导出路径
            raw_dir=raw_dir,  # 原始合成任务目录
            target_dir=tmp_path / "out_legacy",  # 旧版测试输出目录
            dataset_name="test_legacy",  # 测试数据集名称
            mode="umi_ego",  # 三摄 umi_ego 模式
            state_format="canonical_c_e_star_20d",  # 旧版需要 ego_extrinsics.yaml 的格式
            dry_run=True,  # 仅试运行验证前置标定检查
        )  # 结束旧版导出调用
