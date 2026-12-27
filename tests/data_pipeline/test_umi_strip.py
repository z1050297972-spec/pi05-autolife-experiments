#!/usr/bin/env python3
"""``data_pipeline.umi_strip`` 剥离流程单元测试与负向变异回归测试。"""

from __future__ import annotations  # 启用延迟类型注解求值

import json  # 读写 JSON 元数据文件
from pathlib import Path  # 面向对象的文件系统路径操作
import sys  # 动态维护测试期 sys.path 以导入外部脚本
import tempfile  # 创建用后即毁的临时数据集目录
import unittest  # Python 标准库单元测试框架

import numpy as np  # 数值数组、随机采样与线性代数运算
import pyarrow as pa  # 构造 Arrow 表与固定长度数组列
import pyarrow.parquet as pq  # 读写 Parquet 数据与元数据文件

from data_pipeline.umi_strip import (  # 导入被测 UMI 剥离流水线公共接口
    ALL_STAT_KEYS,  # 全量统计键名（含 count）
    IDENTITY_POSE9D_F32,  # float32 单位 SE(3) 对应的 9D 位姿常量
    IDENTITY_POSE9D_F64,  # float64 单位 SE(3) 对应的 9D 位姿常量
    STAT_VALUE_KEYS,  # 数值类统计键名（不含 count）
    check_metadata_no_head_camera,  # 校验元数据字节中不含头部相机键名
    compute_chunk_anchored_stats_from_episodes,  # 从 episode 序列计算 chunk 锚定统计
    compute_exact_vector_stats,  # 精确计算向量特征的统计量
    compute_umi_calibration_fingerprint,  # 计算 UMI 模式标定指纹
    strip_umi_ego_dataset_to_umi,  # 将 umi_ego 数据集剥离为 umi 数据集
    transform_state_umi_ego_to_umi,  # 将头部系 20D 状态转换为左腕相对系 20D 状态
    verify_episode_geometric_invariants,  # 校验各 episode 的几何不变量约束
    verify_stripped_umi_dataset,  # 端到端校验剥离后的 umi 数据集一致性
)
from embodiment_specs import (
    HEAD_RAW_CHANNEL,
    LEFT_RAW_CHANNEL,
    RIGHT_RAW_CHANNEL,
)
from policy_contract import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)
from se3_math import invert_se3

# 仓库内置 pi05 导出器路径，用于校对标定指纹生成算法一致性
PIKA_EXPORTER = Path(__file__).resolve().parents[2] / "data_pipeline" / "pi05_export" / "exporter.py"


def _random_so3(rng: np.random.Generator) -> np.ndarray:  # 采样随机 3x3 SO(3) 旋转矩阵
    A = rng.normal(size=(3, 3))  # 采样独立标准正态 3x3 随机矩阵
    Q, R = np.linalg.qr(A)  # QR 分解提取正交基 Q 与上三角矩阵 R
    Q = Q * np.sign(np.diag(R))[None, :]  # 用 R 对角符号归一化列方向，消除分解符号歧义
    if np.linalg.det(Q) < 0:  # 若为反射矩阵（行列式 -1），修正为右手系旋转
        Q[:, 0] *= -1.0  # 翻转第一列符号使 det(Q) = +1
    return Q  # 返回满足 Q^T Q = I 且 det(Q) = +1 的旋转矩阵


def _random_se3(rng: np.random.Generator, scale_m: float = 0.5) -> np.ndarray:  # 采样随机 4x4 SE(3) 位姿
    T = np.eye(4, dtype=np.float64)  # 初始化 float64 单位齐次变换矩阵
    T[:3, :3] = _random_so3(rng)  # 填入左上角 3x3 随机旋转块
    T[:3, 3] = rng.uniform(-scale_m, scale_m, size=3)  # 在 [-scale_m, scale_m] 米范围内采样平移
    return T  # 返回随机 4x4 SE(3) 变换矩阵


def _pack_pose9d(T: np.ndarray) -> np.ndarray:  # 将 4x4 SE(3) 打包为 9D 位姿 [t, r0, r1]
    return np.concatenate([T[:3, 3], T[:3, 0], T[:3, 1]]).astype(np.float64)  # 按平移 3D + 旋转前两列 6D 拼接


def _make_synthetic_umi_ego_dataset(  # 构造最小可用的合成 LeRobot v3.0 umi_ego 数据集
    root: Path,  # 目标数据集根目录
    *,  # 强制后续参数使用关键字传递
    ep_lengths: tuple[int, ...] = (12, 15),  # 各 episode 的帧数列表
    chunk_size: int = 8,  # 动作块长度（帧数）
    seed: int = 123,  # 随机数种子以保证测试可复现
) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:  # 返回双臂世界系真值位姿序列 (L, R)
    rng = np.random.default_rng(seed)  # 初始化独立随机数生成器
    root.mkdir(parents=True, exist_ok=True)  # 创建数据集根目录
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)  # 创建帧级 Parquet 数据目录
    (root / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)  # 创建 episode 元数据目录
    for cam in (HEAD_CAM_KEY, LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):  # 为三路相机创建占位视频文件
        vdir = root / "videos" / cam / "chunk-000"  # 拼接当前相机 chunk-000 视频目录
        vdir.mkdir(parents=True, exist_ok=True)  # 确保视频目录存在
        (vdir / "file-000.mp4").write_bytes(f"fake-mp4-{cam}".encode("utf-8"))  # 写入可区分的假 mp4 字节

    all_states: list[np.ndarray] = []  # 汇总所有 episode 的 20D 状态数组
    all_actions: list[np.ndarray] = []  # 汇总所有 episode 的 20D 动作数组
    all_ts: list[float] = []  # 汇总逐帧时间戳（秒）
    all_fidx: list[int] = []  # 汇总 episode 内帧索引
    all_eidx: list[int] = []  # 汇总帧所属 episode 索引
    all_gidx: list[int] = []  # 汇总数据集全局帧索引
    all_tidx: list[int] = []  # 汇总帧所属任务索引

    raw_T_W_El_list: list[list[np.ndarray]] = []  # 保存各 episode 左手世界系位姿真值
    raw_T_W_Er_list: list[list[np.ndarray]] = []  # 保存各 episode 右手世界系位姿真值
    ep_meta_rows: list[dict] = []  # 保存 episodes Parquet 的元数据行
    ep_data_for_stats: list[tuple[int, np.ndarray, np.ndarray]] = []  # 保存用于计算 chunk 统计的三元组

    g_cursor = 0  # 全局帧起始游标
    for ep_i, L in enumerate(ep_lengths):  # 遍历每个待生成的 episode 及其帧数 L
        T_W_El = [_random_se3(rng, 0.3)]  # 初始化左手世界系起始位姿（0.3m 范围）
        T_W_Er = [_random_se3(rng, 0.3)]  # 初始化右手世界系起始位姿（0.3m 范围）
        T_W_C = [_random_se3(rng, 0.8)]  # 初始化头部相机世界系起始位姿（0.8m 范围）
        for _ in range(L - 1):  # 生成后续 L-1 帧的位姿序列
            dL = _random_se3(rng, 0.01)  # 采样左手小步平移增量（1cm 量级）
            dR = _random_se3(rng, 0.01)  # 采样右手小步平移增量（1cm 量级）
            dC = _random_se3(rng, 0.03)  # 采样头部相机独立随机位姿（3cm 平移范围）
            dL[:3, :3] = np.eye(3)  # 固定左手增量旋转为单位阵，构造纯平移轨迹
            dR[:3, :3] = np.eye(3)  # 固定右手增量旋转为单位阵，构造纯平移轨迹
            dC[:3, :3] = _random_so3(rng)  # 为头部相机赋予全新随机旋转，检验头位姿无关性
            T_W_El.append(T_W_El[-1] @ dL)  # 右乘累计左手世界系位姿
            T_W_Er.append(T_W_Er[-1] @ dR)  # 右乘累计右手世界系位姿
            T_W_C.append(dC)  # 直接记录本帧独立随机的头部相机位姿
        g_l = rng.uniform(0.01, 0.088, size=L).astype(np.float32)  # 采样左手夹爪 1:1 物理开度（m）
        g_r = rng.uniform(0.01, 0.088, size=L).astype(np.float32)  # 采样右手夹爪 1:1 物理开度（m）

        st_ep = np.zeros((L, 20), dtype=np.float32)  # 分配本 episode 状态缓冲 (L, 20)
        ac_ep = np.zeros((L, 20), dtype=np.float32)  # 分配本 episode 动作缓冲 (L, 20)
        for t in range(L):  # 逐帧构造头部系状态与单步相对动作
            inv_C = invert_se3(T_W_C[t])  # 求世界系到当前头部相机系的逆变换 T_{C_t W}
            st_ep[t, 0:9] = _pack_pose9d(inv_C @ T_W_El[t]).astype(np.float32)  # 写入头部系左手 9D 位姿
            st_ep[t, 9] = g_l[t]  # 写入当前帧左手夹爪开度
            st_ep[t, 10:19] = _pack_pose9d(inv_C @ T_W_Er[t]).astype(np.float32)  # 写入头部系右手 9D 位姿
            st_ep[t, 19] = g_r[t]  # 写入当前帧右手夹爪开度
            tn = min(t + 1, L - 1)  # 下一帧索引，末帧钳位到自身实现零增量收尾
            # 写入左手当前末端系下的单步相对位姿增量 T_{E_l(t) E_l(tn)}
            ac_ep[t, 0:9] = _pack_pose9d(invert_se3(T_W_El[t]) @ T_W_El[tn]).astype(np.float32)
            ac_ep[t, 9] = g_l[tn]  # 写入目标帧左手夹爪开度
            # 写入右手当前末端系下的单步相对位姿增量 T_{E_r(t) E_r(tn)}
            ac_ep[t, 10:19] = _pack_pose9d(invert_se3(T_W_Er[t]) @ T_W_Er[tn]).astype(np.float32)
            ac_ep[t, 19] = g_r[tn]  # 写入目标帧右手夹爪开度

        raw_T_W_El_list.append(T_W_El)  # 归档左手真值位姿序列
        raw_T_W_Er_list.append(T_W_Er)  # 归档右手真值位姿序列
        all_states.append(st_ep)  # 归档本 episode 状态矩阵
        all_actions.append(ac_ep)  # 归档本 episode 动作矩阵
        ep_data_for_stats.append((ep_i, st_ep, ac_ep))  # 收集给 chunk 锚定统计函数

        for t in range(L):  # 生成本 episode 各帧的时间戳与索引列
            all_ts.append(float(t / 30.0))  # 按 30 Hz 计算 episode 内相对时间戳（秒）
            all_fidx.append(t)  # 记录 episode 内帧号
            all_eidx.append(ep_i)  # 记录所属 episode 编号
            all_gidx.append(g_cursor + t)  # 记录跨 episode 全局连续帧号
            all_tidx.append(0)  # 所有合成帧均绑定任务索引 0

        st_stats = compute_exact_vector_stats(st_ep)  # 计算本 episode 20D 状态精确统计
        ac_stats = compute_exact_vector_stats(ac_ep)  # 计算本 episode 20D 动作精确统计
        row: dict = {  # 构造单条 episode 元数据行
            "episode_index": ep_i,  # episode 编号
            "tasks": ["synthetic task"],  # 绑定的任务文本列表
            "length": L,  # episode 总帧数
            "data/chunk_index": 0,  # 数据分片 chunk 编号
            "data/file_index": 0,  # 数据分片文件编号
            "dataset_from_index": g_cursor,  # 本 episode 起始全局帧索引（含）
            "dataset_to_index": g_cursor + L,  # 本 episode 结束全局帧索引（不含）
            "meta/episodes/chunk_index": 0,  # 元数据分片 chunk 编号
            "meta/episodes/file_index": 0,  # 元数据分片文件编号
        }
        for cam in (HEAD_CAM_KEY, LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):  # 填充三路相机的视频区间与占位统计
            row[f"videos/{cam}/chunk_index"] = 0  # 视频 chunk 编号
            row[f"videos/{cam}/file_index"] = 0  # 视频文件编号
            row[f"videos/{cam}/from_timestamp"] = float(g_cursor / 30.0)  # 视频起始时间戳（秒）
            row[f"videos/{cam}/to_timestamp"] = float((g_cursor + L) / 30.0)  # 视频结束时间戳（秒）
            for k in STAT_VALUE_KEYS:  # 写入各数值统计键的占位三通道值 (3, 1, 1)
                row[f"stats/{cam}/{k}"] = [[[0.5]], [[0.5]], [[0.5]]]  # 图像通道占位统计常量 0.5
            row[f"stats/{cam}/count"] = [L]  # 记录当前 episode 图像帧数
        for k in ALL_STAT_KEYS:  # 将状态与动作统计展开为扁平元数据列
            row[f"stats/observation.state/{k}"] = st_stats[k]  # 写入状态第 k 项统计量
            row[f"stats/action/{k}"] = ac_stats[k]  # 写入动作第 k 项统计量
        ep_meta_rows.append(row)  # 追加本 episode 元数据行
        g_cursor += L  # 推进全局帧游标

    states_cat = np.concatenate(all_states, axis=0)  # 沿时间维拼接全部状态矩阵
    actions_cat = np.concatenate(all_actions, axis=0)  # 沿时间维拼接全部动作矩阵

    data_tbl = pa.table(  # 构建帧级 LeRobot Parquet 表
        {
            "observation.state": pa.FixedSizeListArray.from_arrays(  # 打包固定长度 20 的 float32 状态列
                pa.array(states_cat.reshape(-1), type=pa.float32()), 20  # 展平后按每行 20 维切分
            ),
            "action": pa.FixedSizeListArray.from_arrays(  # 打包固定长度 20 的 float32 动作列
                pa.array(actions_cat.reshape(-1), type=pa.float32()), 20  # 展平后按每行 20 维切分
            ),
            "timestamp": pa.array(all_ts, type=pa.float32()),  # 帧时间戳列（float32）
            "frame_index": pa.array(all_fidx, type=pa.int64()),  # episode 内帧号列（int64）
            "episode_index": pa.array(all_eidx, type=pa.int64()),  # episode 编号列（int64）
            "index": pa.array(all_gidx, type=pa.int64()),  # 全局帧索引列（int64）
            "task_index": pa.array(all_tidx, type=pa.int64()),  # 任务编号列（int64）
        }
    )
    pq.write_table(data_tbl, root / "data/chunk-000/file-000.parquet")  # 写出帧级数据 Parquet
    # 写出 episode 级元数据 Parquet
    pq.write_table(pa.Table.from_pylist(ep_meta_rows), root / "meta/episodes/chunk-000/file-000.parquet")
    # 写出任务索引映射表 tasks.parquet
    pq.write_table(pa.table({"task_index": [0], "task": ["synthetic task"]}), root / "meta/tasks.parquet")

    info = {  # 构造 LeRobot v3.0 数据集总览 info.json
        "codebase_version": "v3.0",  # 数据集格式版本
        "fps": 30,  # 采样帧率 30 Hz
        "features": {  # 各特征 schema 声明
            # 20D 状态特征声明
            "observation.state": {"dtype": "float32", "shape": [20], "names": [f"s{i}" for i in range(20)]},
            # 20D 动作特征声明
            "action": {"dtype": "float32", "shape": [20], "names": [f"a{i}" for i in range(20)]},
            # 头部视频特征声明 (C, H, W)
            HEAD_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640], "names": ["c", "h", "w"]},
            # 左腕视频特征声明 (C, H, W)
            LEFT_WRIST_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640], "names": ["c", "h", "w"]},
            # 右腕视频特征声明 (C, H, W)
            RIGHT_WRIST_CAM_KEY: {"dtype": "video", "shape": [3, 480, 640], "names": ["c", "h", "w"]},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},  # 时间戳标量特征
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},  # 帧号标量特征
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},  # episode 编号标量特征
            "index": {"dtype": "int64", "shape": [1], "names": None},  # 全局帧号标量特征
            "task_index": {"dtype": "int64", "shape": [1], "names": None},  # 任务编号标量特征
        },
        "total_episodes": len(ep_lengths),  # episode 总数
        "total_frames": g_cursor,  # 总帧数
        "total_tasks": 1,  # 任务总数
        "chunks_size": 1000,  # 每分片目录最大 episode 数
        "robot_type": "pika_autolife_e_star_20d",  # 机器人本体类型标识
        "splits": {"train": f"0:{len(ep_lengths)}"},  # 训练集 episode 左闭右开切片
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")  # 写出 info.json

    stats = {  # 构造全局特征统计量 stats.json
        "observation.state": compute_exact_vector_stats(states_cat),  # 全量头部系状态统计
        "action": compute_exact_vector_stats(actions_cat),  # 全量单步相对动作统计
        # 头部相机全局占位统计（各通道常量 0.5，count 为总帧数）
        HEAD_CAM_KEY: {k: [[[0.5]], [[0.5]], [[0.5]]] for k in STAT_VALUE_KEYS} | {"count": [g_cursor]},
        # 左腕相机全局占位统计（各通道常量 0.5，count 为总帧数）
        LEFT_WRIST_CAM_KEY: {k: [[[0.5]], [[0.5]], [[0.5]]] for k in STAT_VALUE_KEYS} | {"count": [g_cursor]},
        # 右腕相机全局占位统计（各通道常量 0.5，count 为总帧数）
        RIGHT_WRIST_CAM_KEY: {k: [[[0.5]], [[0.5]], [[0.5]]] for k in STAT_VALUE_KEYS} | {"count": [g_cursor]},
    }
    (root / "meta/stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")  # 写出 stats.json

    # 先基于 UMI 状态生成 chunk 锚定动作统计结构
    cstats = compute_chunk_anchored_stats_from_episodes(
        [(ep_i, transform_state_umi_ego_to_umi(s), a) for ep_i, s, a in ep_data_for_stats],  # 传入转换后状态
        chunk_size=chunk_size,  # 指定动作块长度
    )
    cstats["observation.state"] = compute_exact_vector_stats(states_cat)  # 覆盖为原始头部系状态统计待剥离重算
    # 写出 pi0.5 chunk 锚定统计 JSON
    (root / "meta/pi05_chunk_anchored_stats.json").write_text(json.dumps(cstats, indent=2), encoding="utf-8")

    deploy = {  # 构造部署契约元数据 autolife_deploy_meta.json
        "schema_version": "1.0",  # 部署元数据 schema 版本
        "action_semantics": EXPECTED_ACTION_SEMANTICS,  # 写入期望动作语义
        "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,  # 写入期望动作块表示
        "parquet_action_storage": EXPECTED_PARQUET_ACTION_STORAGE,  # 写入 Parquet 存储契约
        "expected_state_format": "canonical_c_e_star_20d",  # 原始源数据集为头部系规范 20D 状态
        "mode": "umi_ego",  # 原始源数据集模式为 umi_ego（含头摄）
        "state_dim": 20,  # 状态维度 20
        "action_dim": 20,  # 动作维度 20
        "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,  # 写入 6D 旋转列序契约
        "control_hz": 30.0,  # 控制频率 30 Hz
        "chunk_size": chunk_size,  # 策略推理动作块长度
        "recommended_bringup_hz": 10.0,  # 联调推荐下发频率 10 Hz
        "recommended_bringup_k_exec": 10,  # 联调推荐每次执行步数
        "gripper_unit": "m",  # 1:1 物理米夹爪单位契约
        "gripper_max_open_m": 0.0967,  # 夹爪最大开口行程（米）
        "pika_left_offset_m": [0.0, 0.0, 0.0],  # 左爪 TCP 偏置初始为零向量（米）
        "pika_right_offset_m": [0.0, 0.0, 0.0],  # 右爪 TCP 偏置初始为零向量（米）
        "pika_offset_calibrated": False,  # 标记夹爪偏置尚未标定
        "handeye_yaml": "/tmp/fake_handeye.yaml",  # 占位手眼标定文件路径
        "camera_feature_map": {  # 原始采集通道到 LeRobot 特征键的映射
            HEAD_RAW_CHANNEL: HEAD_CAM_KEY,  # 头部相机通道映射
            LEFT_RAW_CHANNEL: LEFT_WRIST_CAM_KEY,  # 左腕相机通道映射
            RIGHT_RAW_CHANNEL: RIGHT_WRIST_CAM_KEY,  # 右腕相机通道映射
        },
        "calibration_fingerprint": "0123456789abcdef01234567",  # 占位原始标定指纹（24 位十六进制）
    }
    # 写出 autolife_deploy_meta.json
    (root / "meta/autolife_deploy_meta.json").write_text(json.dumps(deploy, indent=2), encoding="utf-8")
    return raw_T_W_El_list, raw_T_W_Er_list  # 返回双臂世界系真值位姿供端到端数值核对


class TestUmiStripPipeline(unittest.TestCase):  # UMI 剥离流水线单元测试与负向变异回归测试集
    def test_dataset_contract_rejects_non_integer_stat_counts(self) -> None:
        from data_pipeline.umi_strip.verify import _validate_scheme_a_dataset_contract

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _make_synthetic_umi_ego_dataset(root)
            path = root / "meta/pi05_chunk_anchored_stats.json"
            stats = json.loads(path.read_text(encoding="utf-8"))
            _validate_scheme_a_dataset_contract(root)
            for count in (1.5, True, "1"):
                with self.subTest(count=count):
                    stats["action"]["count"] = [count]
                    path.write_text(json.dumps(stats), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "count"):
                        _validate_scheme_a_dataset_contract(root)

    def test_exact_head_pose_cancellation_invariance(self) -> None:  # 验证头部相机位姿严格对消不变性
        rng = np.random.default_rng(7)  # 固定随机种子确保采样可复现
        N = 40  # 测试样本帧数
        ego_a = np.zeros((N, 20), dtype=np.float32)  # 第一组不同头部视角下的 20D umi_ego 状态
        ego_b = np.zeros((N, 20), dtype=np.float32)  # 第二组不同头部视角下的 20D umi_ego 状态
        expected_rel = np.zeros((N, 20), dtype=np.float32)  # 期望的左手系双臂相对 20D 状态真值
        for i in range(N):  # 逐帧生成相同双臂位姿但不同头部相机位姿的样本对
            T_l = _random_se3(rng, 0.6)  # 随机采样左手世界系位姿（0.6m 范围）
            T_r = _random_se3(rng, 0.6)  # 随机采样右手世界系位姿（0.6m 范围）
            T_head_a = _random_se3(rng, 2.0)  # 随机采样头部相机视角 A（2.0m 范围）
            T_head_b = _random_se3(rng, 2.0)  # 随机采样头部相机视角 B（2.0m 范围）
            g_l = np.float32(rng.uniform(0.0, 0.090))  # 采样左手夹爪 1:1 物理米开度
            g_r = np.float32(rng.uniform(0.0, 0.090))  # 采样右手夹爪 1:1 物理米开度

            # 视角 A：将世界系左右手位姿左乘 T_{head_a}^{-1} 投影至头部系 A
            ego_a[i, 0:9] = _pack_pose9d(invert_se3(T_head_a) @ T_l).astype(np.float32)
            ego_a[i, 9] = g_l  # 视角 A 左手夹爪值
            ego_a[i, 10:19] = _pack_pose9d(invert_se3(T_head_a) @ T_r).astype(np.float32)
            ego_a[i, 19] = g_r  # 视角 A 右手夹爪值

            # 视角 B：同一双臂位姿左乘 T_{head_b}^{-1} 投影至头部系 B
            ego_b[i, 0:9] = _pack_pose9d(invert_se3(T_head_b) @ T_l).astype(np.float32)
            ego_b[i, 9] = g_l  # 视角 B 左手夹爪值
            ego_b[i, 10:19] = _pack_pose9d(invert_se3(T_head_b) @ T_r).astype(np.float32)
            ego_b[i, 19] = g_r  # 视角 B 右手夹爪值

            expected_rel[i, 0:9] = IDENTITY_POSE9D_F32  # 转换后左手位姿恒为单位 SE(3) 9D 向量
            expected_rel[i, 9] = g_l  # 期望左手夹爪开度保持不变
            # 期望右手位姿为 T_l^{-1} T_r，头部相机位姿完全消去
            expected_rel[i, 10:19] = _pack_pose9d(invert_se3(T_l) @ T_r).astype(np.float32)
            expected_rel[i, 19] = g_r  # 期望右手夹爪开度保持不变

        umi_a = transform_state_umi_ego_to_umi(ego_a)  # 转换视角 A 状态到左手相对系
        umi_b = transform_state_umi_ego_to_umi(ego_b)  # 转换视角 B 状态到左手相对系

        # 断言转换后左手 9D 槽位精确锁死为单位位姿，且双侧夹爪原样保留
        np.testing.assert_array_equal(umi_a[:, 0:9], np.broadcast_to(IDENTITY_POSE9D_F32, (N, 9)))
        np.testing.assert_array_equal(umi_a[:, 9], ego_a[:, 9])  # 左爪无损透传断言
        np.testing.assert_array_equal(umi_a[:, 19], ego_a[:, 19])  # 右爪无损透传断言
        self.assertLess(float(np.max(np.abs(umi_a - expected_rel))), 2e-6)  # 断言数值贴合解析真值（float32 容差）
        self.assertLess(float(np.max(np.abs(umi_a - umi_b))), 2e-6)  # 断言两视角输出一致，头部运动完全对消

    def test_strip_resolves_parent_links_before_dotdot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src = base / "source"
            _make_synthetic_umi_ego_dataset(src, ep_lengths=(8,), chunk_size=4)
            (base / "chosen/child").mkdir(parents=True)
            (base / "alias").symlink_to(base / "chosen/child")
            strip_umi_ego_dataset_to_umi(src, base / "alias/../dst")
            self.assertTrue((base / "chosen/dst/meta/info.json").is_file())
            self.assertFalse((base / "dst").exists())
            self.assertFalse(list((base / "chosen").glob(".dst.staging_*")))

    def test_synthetic_end_to_end_strip_and_ground_truth_parity(self) -> None:  # 端到端剥离与真值对齐测试
        with tempfile.TemporaryDirectory() as td:  # 在隔离临时目录内构造源/目标数据集
            src = Path(td) / "src_ego"  # 合成 umi_ego 源目录路径
            dst = Path(td) / "dst_umi"  # 剥离后 umi 目标目录路径
            raw_L, raw_R = _make_synthetic_umi_ego_dataset(src, ep_lengths=(12, 15), chunk_size=8)  # 生成 2 段共 27 帧

            rep = strip_umi_ego_dataset_to_umi(src, dst, video_mode="copy")  # 默认复制视频模式执行剥离
            self.assertEqual(rep["mode"], "umi")  # 断言报告模式已切换为 umi
            self.assertEqual(rep["total_episodes"], 2)  # 断言 episode 数一致
            self.assertEqual(rep["total_frames"], 27)  # 断言总帧数 12 + 15 = 27
            self.assertEqual(rep["geometric_invariants"]["status"], "PASS")  # 断言几何不变量校验通过
            self.assertFalse((dst / "videos" / HEAD_CAM_KEY).exists())  # 断言头部相机视频目录已剔除
            # 断言左腕相机视频文件完整保留
            self.assertTrue((dst / "videos" / LEFT_WRIST_CAM_KEY / "chunk-000/file-000.mp4").is_file())
            # 断言右腕相机视频文件完整保留
            self.assertTrue((dst / "videos" / RIGHT_WRIST_CAM_KEY / "chunk-000/file-000.mp4").is_file())

            dst_tbl = pq.read_table(dst / "data/chunk-000/file-000.parquet")  # 读取剥离后帧级 Parquet
            # 解包为 (27, 20) numpy 数组便于逐帧核对
            dst_states = np.stack(dst_tbl["observation.state"].to_numpy(zero_copy_only=False))
            row_i = 0  # 全局帧行游标
            for ep_L, ep_R in zip(raw_L, raw_R):  # 遍历每个 episode 的世界系真值位姿序列
                for T_l, T_r in zip(ep_L, ep_R):  # 遍历 episode 内每一帧
                    gt_rel = _pack_pose9d(invert_se3(T_l) @ T_r).astype(np.float32)  # 计算解析相对位姿真值
                    np.testing.assert_array_equal(dst_states[row_i, 0:9], IDENTITY_POSE9D_F32)  # 左手锁死单位位姿
                    # 断言右手 9D 位姿与解析真值最大误差 < 2e-6
                    self.assertLess(float(np.max(np.abs(dst_states[row_i, 10:19] - gt_rel))), 2e-6)
                    row_i += 1  # 推进到下一全局帧

            ep_tbl = pq.read_table(dst / "meta/episodes/chunk-000/file-000.parquet")  # 读取目标 episode 元数据
            self.assertFalse(any(HEAD_CAM_KEY in n for n in ep_tbl.column_names))  # 断言不含任何头部相机列
            ep0_min = ep_tbl["stats/observation.state/min"][0].as_py()  # 提取 ep0 状态最小值向量
            ep0_std = ep_tbl["stats/observation.state/std"][0].as_py()  # 提取 ep0 状态标准差向量
            self.assertEqual(ep0_min[:9], IDENTITY_POSE9D_F64.tolist())  # 断言左手 9 维最小值精确等于单位位姿
            self.assertEqual(ep0_std[:9], [0.0] * 9)  # 断言左手 9 维标准差精确为 0

            from data_pipeline.umi_strip.verify import _validate_scheme_a_dataset_contract

            contract = _validate_scheme_a_dataset_contract(dst, expected_chunk_size=8)
            self.assertEqual(contract["mode"], "umi")
            self.assertEqual(contract["expected_state_format"], "canonical_inter_hand_e_star_20d")
            self.assertEqual(contract["expected_empty_cameras"], 1)
            self.assertEqual(contract["chunk_size"], 8)

            rep_hl = strip_umi_ego_dataset_to_umi(src, dst, video_mode="hardlink", overwrite=True)  # 覆盖重跑硬链模式
            self.assertEqual(rep_hl["video_mode"], "hardlink")  # 断言报告记录 video_mode 为 hardlink
            src_v = src / "videos" / LEFT_WRIST_CAM_KEY / "chunk-000/file-000.mp4"  # 源左腕视频路径
            dst_v = dst / "videos" / LEFT_WRIST_CAM_KEY / "chunk-000/file-000.mp4"  # 目标左腕视频路径
            self.assertEqual(src_v.stat().st_ino, dst_v.stat().st_ino)  # 通过 inode 编号确认真正硬链接

    def test_quantiles_normalizer_constant_left_identity_finite(self) -> None:  # 验证常值单位位姿下分位数归一化无 NaN
        import torch  # 延迟导入 PyTorch，避免无关测试加载重依赖
        from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature  # 导入 LeRobot 特征与归一化枚举
        # 导入 LeRobot 归一化与反归一化处理步骤
        from lerobot.processor.normalize_processor import NormalizerProcessorStep, UnnormalizerProcessorStep

        rng = np.random.default_rng(42)  # 固定随机种子
        states = np.zeros((30, 20), dtype=np.float32)  # 构造 30 帧 20D UMI 状态矩阵
        states[:, 0:9] = IDENTITY_POSE9D_F32[None, :]  # 左手 9D 恒定为单位位姿（零方差边界）
        states[:, 9] = rng.uniform(0.01, 0.088, size=30).astype(np.float32)  # 随机采样左手夹爪 1:1 物理米开度
        states[:, 10:19] = rng.uniform(-0.5, 0.5, size=(30, 9)).astype(np.float32)  # 随机采样右手相对位姿分量
        states[:, 19] = rng.uniform(0.01, 0.088, size=30).astype(np.float32)  # 随机采样右手夹爪 1:1 物理米开度

        stats_dict = compute_exact_vector_stats(states, lock_identity_left_pose=True)  # 锁定左手单位位姿精确统计
        stats_np = {k: np.asarray(v, dtype=np.float64) for k, v in stats_dict.items()}  # 转为 float64 ndarray 适配 LeRobot

        feats = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(20,))}  # 声明 20D 状态特征
        norm_map = {FeatureType.STATE: NormalizationMode.QUANTILES}  # 启用 QUANTILES 分位数归一化模式
        # 构造归一化处理器实例
        norm = NormalizerProcessorStep(features=feats, norm_map=norm_map, stats={"observation.state": stats_np})
        # 构造反归一化处理器实例
        unnorm = UnnormalizerProcessorStep(features=feats, norm_map=norm_map, stats={"observation.state": stats_np})

        t_in = torch.from_numpy(states)  # 转为 PyTorch float32 张量
        # 执行正向分位数归一化
        t_norm = norm._normalize_observation({"observation.state": t_in}, inverse=False)["observation.state"]
        self.assertTrue(bool(torch.isfinite(t_norm).all().item()))  # 断言全部输出有限（无 NaN/Inf）
        # 断言零方差左手 9 维稳定映射到 -1.0
        self.assertTrue(bool(torch.allclose(t_norm[:, 0:9], torch.full((30, 9), -1.0), atol=1e-6)))
        # 执行逆向反归一化还原原始空间
        t_rec = unnorm._normalize_observation({"observation.state": t_norm}, inverse=True)["observation.state"]
        self.assertLess(float((t_rec - t_in).abs().max().item()), 1e-5)  # 断言往返重建最大误差 < 1e-5

    def test_rejects_invalid_inputs_and_mutations(self) -> None:  # 负向测试：验证非法输入与几何篡改均被拦截
        with tempfile.TemporaryDirectory() as td:  # 创建隔离临时目录
            src = Path(td) / "src_ego"  # 源数据集路径
            dst = Path(td) / "dst_umi"  # 目标数据集路径
            _make_synthetic_umi_ego_dataset(src, ep_lengths=(8,), chunk_size=4)  # 生成单段 8 帧源数据集

            with self.assertRaises(ValueError):  # 禁止源与目标目录重合（即使 overwrite=True）
                strip_umi_ego_dataset_to_umi(src, src, overwrite=True)

            # 旧版缺失/非 'm' 的 gripper_unit 必须在 umi_strip 与 dataset_inspector 阶段立即 fail-closed
            from data_pipeline.dataset_inspector import inspect_lerobot_v3_dataset

            src_stale = Path(td) / "src_stale_01"
            _make_synthetic_umi_ego_dataset(src_stale, ep_lengths=(8,), chunk_size=4)
            stale_dm_path = src_stale / "meta/autolife_deploy_meta.json"
            stale_dm = json.loads(stale_dm_path.read_text(encoding="utf-8"))
            stale_dm.pop("gripper_unit", None)
            stale_dm_path.write_text(json.dumps(stale_dm, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "gripper_unit"):
                strip_umi_ego_dataset_to_umi(src_stale, Path(td) / "dst_stale")
            stale_summary = inspect_lerobot_v3_dataset(src_stale)
            self.assertFalse(stale_summary.can_umi_strip)
            self.assertIn("gripper_unit", stale_summary.strip_block_reason or "")

            dst.mkdir()  # 预先创建已存在的目标目录
            with self.assertRaises(FileExistsError):  # overwrite=False 时必须拒绝覆盖既有目录
                strip_umi_ego_dataset_to_umi(src, dst, overwrite=False)
            dst.rmdir()  # 删除占位目录以便后续正常剥离

            strip_umi_ego_dataset_to_umi(src, dst)  # 先正常生成一份已剥离的 umi 数据集
            with self.assertRaises(ValueError):  # 禁止对已处于 umi 模式的数据集二次剥离
                strip_umi_ego_dataset_to_umi(dst, Path(td) / "dst_umi_2")

            bad = np.zeros((2, 20), dtype=np.float32)  # 全零退化矩阵（6D 旋转向量范数为 0）
            with self.assertRaises(ValueError):  # 旋转正交化必须拒绝退化零向量
                transform_state_umi_ego_to_umi(bad)

            ep_states = np.zeros((5, 20), dtype=np.float32)  # 构造 5 帧静态单位状态序列
            ep_states[:, 0:9] = IDENTITY_POSE9D_F32  # 左手保持单位位姿
            ep_states[:, 10:19] = IDENTITY_POSE9D_F32  # 右手保持单位位姿
            ep_actions = np.zeros((5, 20), dtype=np.float32)  # 构造对应 5 帧动作序列
            ep_actions[:, 0:9] = IDENTITY_POSE9D_F32  # 左手单步单位增量
            ep_actions[:, 10:19] = IDENTITY_POSE9D_F32  # 右手单步单位增量
            ep_actions[0, 10] = 0.05  # 注入 5cm 右手动作位移篡改，破坏与静态状态序列的运动学闭合
            with self.assertRaises(AssertionError):  # 几何不变量校验必须检出该变异并抛出 AssertionError
                verify_episode_geometric_invariants([(0, ep_states, ep_actions)])

    def test_fingerprint_parity_with_pika_exporter(self) -> None:  # 校对本模块与 pi05 导出器标定指纹一致
        import importlib.util

        self.assertTrue(PIKA_EXPORTER.is_file(), f"pi05 exporter not found: {PIKA_EXPORTER}")
        spec = importlib.util.spec_from_file_location("_test_pi05_exporter_fp", str(PIKA_EXPORTER))
        assert spec is not None and spec.loader is not None
        exp = importlib.util.module_from_spec(spec)
        sys.modules["_test_pi05_exporter_fp"] = exp
        try:
            spec.loader.exec_module(exp)
            fp_exp = exp.compute_calibration_fingerprint(  # 调用导出器指纹函数（umi 模式无手眼标定）
                mode="umi",  # 指定 umi 模式
                handeye_yaml=None,  # umi 模式不依赖头部手眼标定文件
                pika_left_offset_m=(0.0, 0.0, 0.0),  # 左爪 TCP 偏置（米）
                pika_right_offset_m=(0.0, 0.0, 0.0),  # 右爪 TCP 偏置（米）
                max_open_m=0.0967,  # 夹爪最大开口行程（米）
            )
            fp_umi = compute_umi_calibration_fingerprint(  # 调用剥离模块内置指纹函数
                pika_left_offset_m=(0.0, 0.0, 0.0),  # 相同左爪偏置（米）
                pika_right_offset_m=(0.0, 0.0, 0.0),  # 相同右爪偏置（米）
                max_open_m=0.0967,  # 相同最大开口行程（米）
            )
            self.assertEqual(fp_exp, fp_umi)  # 断言两边哈希指纹逐字符完全一致
        finally:
            sys.modules.pop("_test_pi05_exporter_fp", None)

    def test_cli_module_public_reexports(self) -> None:  # 验证 strip_cli 公共重导出列表与可调用性
        from data_pipeline.umi_strip import strip_cli as cli_mod  # 延迟导入 CLI 外观模块

        expected = (  # 期望稳定暴露的 12 个公共函数名
            "rot6d_col_major_to_rotmat_batch",  # 批量列主序 6D 旋转转旋转矩阵
            "so3_geodesic_deg_batch",  # 批量 SO(3) 测地角误差（度）
            "compose_step_deltas_to_chunk_anchored",  # 单步增量合成 chunk 锚定相对动作
            "transform_state_umi_ego_to_umi",  # 头部系状态转左手相对系状态
            "compute_exact_vector_stats",  # 精确向量统计计算
            "compute_umi_calibration_fingerprint",  # UMI 标定指纹计算
            "compute_chunk_anchored_stats_from_episodes",  # 从 episode 计算 chunk 锚定统计
            "verify_episode_geometric_invariants",  # episode 几何不变量校验
            "strip_umi_ego_dataset_to_umi",  # 数据集剥离主入口
            "verify_stripped_umi_dataset",  # 剥离结果综合校验
            "build_arg_parser",  # 命令行参数解析器构建
            "main",  # CLI 主入口
        )
        for name in expected:  # 逐项检查 __all__ 声明及可调用属性
            self.assertIn(name, cli_mod.__all__)  # 断言已纳入模块公共导出清单
            self.assertTrue(callable(getattr(cli_mod, name)))  # 断言导出对象存在且可调用

    def test_pandas_metadata_sanitization_and_strict_ordering_guards(self) -> None:  # 验证 pandas 元数据净化与严格序守卫
        with tempfile.TemporaryDirectory() as td:  # 创建隔离临时目录
            src = Path(td) / "src_pandas"  # 源数据集目录
            dst = Path(td) / "dst_pandas"  # 目标数据集目录
            _make_synthetic_umi_ego_dataset(src, ep_lengths=(8, 10), chunk_size=4)  # 生成 2 段（8、10 帧）源数据

            ep_pf = src / "meta/episodes/chunk-000/file-000.parquet"  # episode 元数据 Parquet 路径
            ep_tbl = pq.read_table(ep_pf)  # 读取原始 episode 元数据表
            pd_meta = {  # 伪造含全部列（含头摄列）的 pandas schema 元数据
                "index_columns": [],  # 无额外索引列
                # 按当前表列名构造 pandas columns 描述数组
                "columns": [{"name": c, "field_name": c, "pandas_type": "object"} for c in ep_tbl.column_names],
            }
            ep_tbl_pd = ep_tbl.replace_schema_metadata(  # 将 pandas 元数据写入 Parquet schema 字节字典
                {b"pandas": json.dumps(pd_meta).encode("utf-8")}  # JSON 序列化并 UTF-8 编码
            )
            pq.write_table(ep_tbl_pd, ep_pf)  # 回写带 pandas 元数据的源 episode 表

            deploy_p = src / "meta/autolife_deploy_meta.json"  # 部署元数据 JSON 路径
            dm = json.loads(deploy_p.read_text(encoding="utf-8"))  # 读取部署元数据字典
            dm["pika_left_offset_m"] = [0.012, -0.003, 0.004]  # 设置非零左爪偏置（米）以测试指纹重算
            dm["pika_right_offset_m"] = [0.011, 0.002, -0.005]  # 设置非零右爪偏置（米）以测试指纹重算
            deploy_p.write_text(json.dumps(dm, indent=2), encoding="utf-8")  # 回写更新后的部署元数据
            info_p = src / "meta/info.json"  # 数据集总览 info.json 路径
            info = json.loads(info_p.read_text(encoding="utf-8"))  # 读取 info.json
            info["total_videos"] = 3  # 显式标注源数据集共有 3 路视频
            info_p.write_text(json.dumps(info, indent=2), encoding="utf-8")  # 回写 info.json

            strip_umi_ego_dataset_to_umi(src, dst)  # 执行剥离流程

            dst_ep_sc = pq.read_schema(dst / "meta/episodes/chunk-000/file-000.parquet")  # 仅读取目标 schema
            self.assertIn(b"pandas", dst_ep_sc.metadata)  # 断言 b"pandas" 元数据键仍被保留
            self.assertNotIn(HEAD_CAM_KEY.encode("utf-8"), dst_ep_sc.metadata[b"pandas"])  # 断言头部相机引用已净化剔除
            # 解析净化后的 pandas columns 列表
            dst_pd_cols = json.loads(dst_ep_sc.metadata[b"pandas"].decode("utf-8"))["columns"]
            self.assertEqual(len(dst_pd_cols), len(dst_ep_sc.names))  # 断言 pandas 列数与实际 Arrow 列数严格同步

            dst_info = json.loads((dst / "meta/info.json").read_text(encoding="utf-8"))  # 读取目标 info.json
            self.assertEqual(dst_info["total_videos"], 2)  # 断言视频数已从 3 减为 2（去除头摄）
            # 读取目标部署元数据校验指纹重算
            dst_dm = json.loads((dst / "meta/autolife_deploy_meta.json").read_text(encoding="utf-8"))
            exp_fp = compute_umi_calibration_fingerprint(  # 用非零双爪偏置计算期望指纹
                pika_left_offset_m=(0.012, -0.003, 0.004),  # 对应左爪偏置（米）
                pika_right_offset_m=(0.011, 0.002, -0.005),  # 对应右爪偏置（米）
                max_open_m=0.0967,  # 对应最大开口行程（米）
            )
            self.assertEqual(dst_dm["calibration_fingerprint"], exp_fp)  # 断言部署元数据指纹已准确更新

            bad_ep_tbl = pq.read_table(ep_pf)  # 变异 1：读取 episode 表准备破坏视频文件索引
            col_i = bad_ep_tbl.column_names.index(f"videos/{LEFT_WRIST_CAM_KEY}/file_index")  # 定位左腕视频索引列
            bad_ep_tbl = bad_ep_tbl.set_column(  # 将第 2 段视频 file_index 篡改为不存在的 99
                col_i, bad_ep_tbl.schema.field(col_i), pa.array([0, 99], type=pa.int64())  # 构造越界文件索引列
            )
            pq.write_table(bad_ep_tbl, ep_pf)  # 写回被污染的 episode 表
            with self.assertRaises(FileNotFoundError):  # 剥离时必须因缺失目标视频文件而失败
                strip_umi_ego_dataset_to_umi(src, Path(td) / "dst_bad_vid")

            pq.write_table(ep_tbl_pd, ep_pf)  # 恢复合法 episode 元数据表
            data_pf = src / "data/chunk-000/file-000.parquet"  # 帧级数据 Parquet 路径
            dtbl = pq.read_table(data_pf)  # 读取干净的帧级数据表
            idx_vals = dtbl["index"].to_pylist()  # 变异 2：取出全局帧索引列
            idx_vals[0], idx_vals[1] = idx_vals[1], idx_vals[0]  # 交换前两帧 index 破坏严格递增序
            g_col_i = dtbl.column_names.index("index")  # 定位 index 列下标
            dtbl_bad = dtbl.set_column(  # 替换为乱序 index 列
                g_col_i, dtbl.schema.field(g_col_i), pa.array(idx_vals, type=pa.int64())  # 保持 int64 类型不变
            )
            pq.write_table(dtbl_bad, data_pf)  # 写回乱序数据表
            with self.assertRaises(ValueError):  # 全局索引乱序必须被严格守卫拦截
                strip_umi_ego_dataset_to_umi(src, Path(td) / "dst_bad_idx")

            ep_vals = dtbl["episode_index"].to_pylist()  # 变异 3：取出 episode_index 列
            ep_vals[0] = 1  # 将第 0 帧错误归属到 episode 1，破坏连续归属关系
            ep_col_i = dtbl.column_names.index("episode_index")  # 定位 episode_index 列下标
            dtbl_bad_ep = dtbl.set_column(  # 替换为错位 episode_index 列
                ep_col_i, dtbl.schema.field(ep_col_i), pa.array(ep_vals, type=pa.int64())  # 保持 int64 类型不变
            )
            pq.write_table(dtbl_bad_ep, data_pf)  # 写回错位数据表
            with self.assertRaises(ValueError):  # episode_index 与元数据区间不符必须抛 ValueError
                strip_umi_ego_dataset_to_umi(src, Path(td) / "dst_bad_ep")

            with self.assertRaises(AssertionError):  # 变异 4：自定义元数据键含头摄名 base_0_rgb 必须被拦截
                check_metadata_no_head_camera({b"custom": b"base_0_rgb"}, "test_ctx")

            dst_pf = dst / "data/chunk-000/file-000.parquet"  # 变异 5：目标帧级数据 Parquet 路径
            dst_t = pq.read_table(dst_pf)  # 读取已剥离的目标数据表
            # 解包目标状态数组为 float32 矩阵
            dst_st = np.stack(dst_t["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
            dst_st[0, 10] = np.nan  # 在第 0 帧右手 x 平移维注入 NaN
            s_i = dst_t.column_names.index("observation.state")  # 定位 observation.state 列下标
            s_f = dst_t.schema.field(s_i)  # 保存原 Arrow 字段定义以维持固定长度列表类型
            dst_t_nan = dst_t.set_column(  # 重建含 NaN 的 observation.state 列
                s_i,  # 目标列索引
                s_f,  # 目标字段 schema
                # 展平后按原 FixedSizeList 类型重构
                pa.FixedSizeListArray.from_arrays(pa.array(dst_st.reshape(-1), type=pa.float32()), type=s_f.type),
            )
            pq.write_table(dst_t_nan, dst_pf)  # 写回含 NaN 的目标数据表
            pq.write_table(dtbl, data_pf)  # 恢复干净的源数据表以单独隔离目标 NaN 校验
            with self.assertRaises(AssertionError):  # 综合校验器必须检出目标状态 NaN 并抛 AssertionError
                verify_stripped_umi_dataset(src, dst, run_scheme_a_dry_run=False)

    def test_strip_inter_hand_virtual_camera_umi_ego_dataset(self) -> None:
        """验证 3 路 canonical_inter_hand_e_star_20d + virtual_camera 数据集可无损剥离为 2 路纯 UMI。"""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src_inter_hand_vc"
            dst = Path(td) / "dst_umi_vc"
            _make_synthetic_umi_ego_dataset(src, ep_lengths=(10, 12), chunk_size=6)

            # 将合成源转换为 canonical_inter_hand_e_star_20d + virtual_camera_enabled 形态
            data_pf = src / "data/chunk-000/file-000.parquet"
            dtbl = pq.read_table(data_pf)
            st_in = np.stack(dtbl["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
            st_ih = transform_state_umi_ego_to_umi(st_in)
            s_idx = dtbl.column_names.index("observation.state")
            s_field = dtbl.schema.field(s_idx)
            dtbl_ih = dtbl.set_column(
                s_idx,
                s_field,
                pa.FixedSizeListArray.from_arrays(pa.array(st_ih.reshape(-1), type=pa.float32()), type=s_field.type),
            )
            pq.write_table(dtbl_ih, data_pf)

            deploy_p = src / "meta/autolife_deploy_meta.json"
            dm = json.loads(deploy_p.read_text(encoding="utf-8"))
            dm["expected_state_format"] = "canonical_inter_hand_e_star_20d"
            dm["head_pose_used"] = False
            dm["empty_cameras"] = 0
            dm["handeye_yaml"] = None
            dm["virtual_camera_enabled"] = True
            dm["virtual_camera_mode"] = "legacy_close_head_leveled"
            dm["virtual_camera_summary"] = {
                "mode": "legacy_close_head_leveled",
                "head_fx_star": 410.0,
                "wrist_fx_star": 673.175,
                "head_gravity_roll_leveled": True,
            }
            deploy_p.write_text(json.dumps(dm, indent=2), encoding="utf-8")

            rep = strip_umi_ego_dataset_to_umi(src, dst, video_mode="copy")
            self.assertEqual(rep["mode"], "umi")
            self.assertEqual(rep["expected_state_format"], "canonical_inter_hand_e_star_20d")
            self.assertEqual(rep["total_frames"], 22)

            dst_dm = json.loads((dst / "meta/autolife_deploy_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(dst_dm["mode"], "umi")
            self.assertEqual(dst_dm["empty_cameras"], 1)
            self.assertFalse(dst_dm["head_pose_used"])
            self.assertTrue(dst_dm["virtual_camera_enabled"])
            self.assertEqual(dst_dm["virtual_camera_mode"], "legacy_close_head_leveled")
            self.assertIsNone(dst_dm["virtual_camera_summary"]["head_fx_star"])
            self.assertFalse(dst_dm["virtual_camera_summary"]["head_gravity_roll_leveled"])
            self.assertEqual(dst_dm["virtual_camera_summary"]["wrist_fx_star"], 673.175)

            # 标定指纹须与 pi05_export(mode="umi", virtual_camera_mode="legacy_close_head_leveled") 逐位一致
            from data_pipeline.pi05_export import compute_calibration_fingerprint

            exp_fp = compute_calibration_fingerprint(
                mode="umi",
                pika_left_offset_m=(0.0, 0.0, 0.0),
                pika_right_offset_m=(0.0, 0.0, 0.0),
                max_open_m=0.0967,
                virtual_camera_mode="legacy_close_head_leveled",
                virtual_head_fx_star=None,
            )
            self.assertEqual(dst_dm["calibration_fingerprint"], exp_fp)

            # observation.state 必须逐位无损透传
            dst_tbl = pq.read_table(dst / "data/chunk-000/file-000.parquet")
            dst_st = np.stack(dst_tbl["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
            np.testing.assert_array_equal(dst_st, st_ih)

            # 独立数据/元数据一致性校验通过（不含 LeRobotDataset 视频解码假 mp4）
            from data_pipeline.umi_strip.verify import (
                _check_data_parquets_against_source,
                _check_episode_meta_parquets,
                _check_meta_json_head_free,
            )

            _check_meta_json_head_free(dst)
            _check_episode_meta_parquets(dst)
            parity = _check_data_parquets_against_source(src, dst)
            self.assertEqual(parity.max_state_recompute_err, 0.0)
            self.assertEqual(parity.max_action_diff, 0.0)

    def test_full_export_strip_and_scheme_a_dry_run_verify_e2e(self) -> None:
        """端到端实证：raw -> pi05_export (真实视频 + 虚拟相机) -> umi_strip -> verify (含零 train 依赖的方案 A dry-run)。"""
        import math
        import cv2
        from data_pipeline.pi05_export import export_dataset_to_pi05_lerobot
        from embodiment_specs import (
            HEAD_POSE_CHANNEL,
            LEFT_GRIPPER_CHANNEL,
            LEFT_POSE_CHANNEL,
            RIGHT_GRIPPER_CHANNEL,
            RIGHT_POSE_CHANNEL,
        )

        with tempfile.TemporaryDirectory() as td:
            raw_ep = Path(td) / "raw" / "episode0"
            t0, dt, n_frames = 1_700_000_000.0, 1.0 / 30.0, 10
            base_img = np.full((480, 640, 3), 120, dtype=np.uint8)
            for ch in (HEAD_RAW_CHANNEL, LEFT_RAW_CHANNEL, RIGHT_RAW_CHANNEL):
                d = raw_ep / ch
                d.mkdir(parents=True)
                for i in range(n_frames):
                    img_i = base_img.copy()
                    img_i[0, 0, 0] = i
                    cv2.imwrite(str(d / f"{t0 + i * dt:.6f}.png"), img_i)

            high_ts = [t0 - 0.01 + i * (dt / 4.0) for i in range(n_frames * 4 + 8)]
            for ch, y0 in ((HEAD_POSE_CHANNEL, 0.0), (LEFT_POSE_CHANNEL, 0.2), (RIGHT_POSE_CHANNEL, -0.2)):
                d = raw_ep / ch
                d.mkdir(parents=True)
                for idx, ts in enumerate(high_ts):
                    (d / f"{ts:.6f}.json").write_text(
                        json.dumps(
                            {
                                "x": 0.0005 * idx,
                                "y": y0 + 0.0002 * math.sin(idx * 0.2),
                                "z": 0.5 + 0.0001 * idx,
                                "roll": 0.001 * idx,
                                "pitch": -0.0008 * idx,
                                "yaw": 0.0012 * idx,
                            }
                        ),
                        encoding="utf-8",
                    )
            for ch in (LEFT_GRIPPER_CHANNEL, RIGHT_GRIPPER_CHANNEL):
                d = raw_ep / ch
                d.mkdir(parents=True)
                for idx, ts in enumerate(high_ts):
                    (d / f"{ts:.6f}.json").write_text(
                        json.dumps({"angle": 0.5, "distance": 0.03 + 0.0005 * (idx % 20)}),
                        encoding="utf-8",
                    )
            (raw_ep / "instructions.json").write_text(
                json.dumps({"full-instructions": ["pick bottle"]}),
                encoding="utf-8",
            )

            ego_dir = Path(td) / "ego_v3"
            umi_dir = Path(td) / "umi_v3"
            export_dataset_to_pi05_lerobot(
                raw_dir=raw_ep.parent,
                target_dir=ego_dir,
                dataset_name="e2e_smoke",
                mode="umi_ego",
                chunk_size=4,
                min_segment_frames=6,
                trim_double_click=False,
                dry_run=False,
            )
            strip_umi_ego_dataset_to_umi(ego_dir, umi_dir)
            ver = verify_stripped_umi_dataset(ego_dir, umi_dir, run_scheme_a_dry_run=True)
            self.assertEqual(ver["status"], "PASS")
            self.assertEqual(ver["max_video_pixel_diff"], 0)
            self.assertIsNotNone(ver["scheme_a_dry_run"])
            self.assertEqual(ver["scheme_a_dry_run"]["status"], "PASS")
            self.assertEqual(ver["scheme_a_dry_run"]["expected_empty_cameras"], 1)
            self.assertLessEqual(ver["scheme_a_dry_run"]["unnormalize_max_abs_err"], 1e-4)


if __name__ == "__main__":  # 直接运行脚本时触发标准库 unittest 发现与执行
    unittest.main()  # 启动单元测试运行器
