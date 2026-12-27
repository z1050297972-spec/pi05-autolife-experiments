"""``pika_to_lerobot_pi05.py`` 动态加载、原始/LeRobot v3.0 episode 严格对齐加载与离线合成轨迹构造。

PyArrow 按需延迟导入，保持纯 NumPy 核心零重型顶层依赖。
"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与现代联合语法

import json  # 解析 LeRobot meta JSON 清单文件
import math  # 计算合成轨迹的三角函数与角度弧度转换
from pathlib import Path  # 统一处理跨平台路径解析与文件存在性校验
from typing import Any, Mapping, Sequence  # 类型标注：通用对象、只读映射与序列

import numpy as np  # 数值数组计算与浮点精度/有限性校验

from embodiment_specs import (
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_R_LINK_FROM_OPTICAL,
    DEFAULT_BASE_LINK,
    DEFAULT_CAMERA_LINK,
    DEFAULT_ERGONOMIC_NECK_DEG,
)
from gripper_mapping import DEFAULT_AUTOLIFE_MAX_OPEN_M, DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import (
    ACTION_20D_NAMES,
    SCHEME_A_ACTION_FIELDS,
    EXPECTED_STATE_FORMAT_BY_MODE,
    STATE_20D_NAMES,
    pack_bimanual_action_20d,
    pack_state_20d_from_se3,
)
from relative_pose import compute_local_delta_se3
import robot_kinematics
from se3_math import as_finite_int, axis_angle_to_rotmat, invert_se3, make_se3
from verification.dataset_checks import first_export_segment
from verification.external_isolation import load_pika_exporter_module
from verification.paths import DEFAULT_LEROBOT_DATASET, DEFAULT_RAW_EPISODE, PIKA_EXPORTER
from virtual_camera import load_ego_extrinsics_se3

DEFAULT_PIKA_EXPORTER = PIKA_EXPORTER
DEFAULT_CHUNK_SIZE: int = 50
DEFAULT_K_EXEC: int = 10
DATASET_NATIVE_FPS: float = 30.0
DEFAULT_PIKA_MAX_OPEN_MM: float = DEFAULT_PIKA_MAX_OPEN_M * 1000.0

# 显式声明模块对外导出的常量与加载函数
__all__ = [
    "DATASET_NATIVE_FPS",  # 导出数据集原生采集帧率常量（Hz）
    "DEFAULT_CHUNK_SIZE",  # 导出默认动作分块长度常量（帧）
    "DEFAULT_K_EXEC",  # 导出默认滚动执行步数常量（帧）
    "DEFAULT_LEROBOT_DATASET",  # 导出默认 LeRobot v3.0 数据集目录
    "DEFAULT_PIKA_EXPORTER",  # 导出默认 Pika 导出器脚本路径
    "DEFAULT_PIKA_MAX_OPEN_MM",  # 导出默认 Pika 夹爪最大开口行程（mm）
    "DEFAULT_RAW_EPISODE",  # 导出默认原始 episode 目录
    "build_synthetic_e2e_episode",  # 导出离线合成 20D 轨迹构造函数
    "load_lerobot_episode_strict",  # 导出 LeRobot v3.0 严格校验加载函数
    "load_pika_exporter_module",  # 导出动态加载 Pika 导出器函数
    "load_raw_episode_aligned_to_exporter",  # 导出对齐导出器口径的原始 episode 加载函数
]


def load_raw_episode_aligned_to_exporter(
    raw_episode_dir: Path,  # 原始 Pika episode 根目录
    *,  # 强制后续参数按关键字传递
    handeye_yaml: Path,  # 头部到相机的手眼标定外参 YAML 文件
    exporter_path: Path = DEFAULT_PIKA_EXPORTER,  # 导出器脚本路径（默认使用项目配置）
) -> dict[str, Any]:
    """按导出器完全一致的同步/裁切逻辑读取原始 episode，用于跨源身份核验与未处理 UMI+Ego 曲线。"""
    ep_dir = Path(raw_episode_dir).resolve()  # 解析原始 episode 目录绝对路径
    he_path = Path(handeye_yaml).resolve()  # 解析手眼标定 YAML 绝对路径
    if not ep_dir.is_dir():  # 检查原始 episode 目录是否存在
        raise FileNotFoundError(f"raw_episode_dir not found: {ep_dir}")  # 目录缺失时报错
    if not he_path.is_file():  # 检查手眼标定文件是否存在
        raise FileNotFoundError(f"handeye_yaml not found: {he_path}")  # 文件缺失时报错

    mod = load_pika_exporter_module(exporter_path)  # 动态载入导出器以保证对齐/裁切口径完全一致
    # 复用导出器 Stage 1 配置与双击裁切规则计算保留片段
    T_W_pika_l, T_W_pika_r, gl_m, gr_m, T_W_head = first_export_segment(
        mod, ep_dir, "umi_ego", include_head=True
    )
    T_head_C = load_ego_extrinsics_se3(he_path)  # 从 YAML 读取头部坐标系到相机的外参 T_head_C

    # 用导出器同一函数重算该片段在 umi_ego 模式下的 20D 状态与动作，用于跨源一致比对
    recomp_states, recomp_actions, _ = mod.compute_pi05_segment_state_action(
        T_W_pika_l, T_W_pika_r, gl_m, gr_m, mode="umi_ego", T_W_head=T_W_head, T_head_from_C=T_head_C  # 传入双臂/头部/夹爪/外参
    )
    # 封装原始对齐位姿、毫米夹爪行程与重算状态动作数组返回
    return {
        "n_frames": len(T_W_pika_l),  # 对齐后的片段总帧数
        "T_W_pika_left": T_W_pika_l,  # 左臂世界系位姿序列
        "T_W_pika_right": T_W_pika_r,  # 右臂世界系位姿序列
        "T_W_head": T_W_head,  # 头部世界系位姿序列
        "T_head_C": T_head_C,  # 头部-相机外参矩阵
        "raw_gripper_mm_left": np.asarray(gl_m, dtype=np.float64) * 1000.0,  # 左夹爪原始行程（m -> mm）
        "raw_gripper_mm_right": np.asarray(gr_m, dtype=np.float64) * 1000.0,  # 右夹爪原始行程（m -> mm）
        "recomputed_states_f32": np.asarray(recomp_states, dtype=np.float64),  # 重算状态（以 float64 容器承载原 float32 数值）
        "recomputed_actions_f32": np.asarray(recomp_actions, dtype=np.float64),  # 重算动作（以 float64 容器承载原 float32 数值）
    }


# 严格校验 LeRobot v3.0 元数据契约与 Parquet 索引连续性后加载指定 episode
def load_lerobot_episode_strict(
    dataset_dir: Path,  # LeRobot v3.0 数据集根目录
    *,  # 强制后续参数按关键字传递
    episode_index: int = 0,  # 要读取的目标 episode 索引（须 >= 0）
) -> dict[str, Any]:
    """严格校验 meta/info.json、meta/autolife_deploy_meta.json 与 Parquet 整数连续索引并加载指定 episode。"""
    import pyarrow as pa  # 延迟导入 PyArrow 以避免核心模块强依赖重型库
    import pyarrow.parquet as pq  # 延迟导入 Parquet 读取子模块

    ep_idx = as_finite_int(episode_index, "episode_index", min_val=0)
    ds = Path(dataset_dir).resolve()  # 解析数据集根目录绝对路径
    info_path = ds / "meta/info.json"  # LeRobot 数据集元信息清单路径
    deploy_path = ds / "meta/autolife_deploy_meta.json"  # AutoLife 部署契约元信息路径
    data_dir = ds / "data"  # Parquet 分片所在目录
    for lbl, p in (("info.json", info_path), ("autolife_deploy_meta.json", deploy_path)):  # 逐一检查必需元信息文件存在
        if not p.is_file():  # 任意清单文件缺失则失败
            raise FileNotFoundError(f"LeRobot {lbl} not found: {p}")  # 抛出缺失文件异常
    parquet_files = sorted(data_dir.rglob("*.parquet")) if data_dir.is_dir() else []  # 递归按字典序收集所有 Parquet 分片
    if not parquet_files:  # 确保至少存在一个数据分片
        raise FileNotFoundError(f"No Parquet files found under {data_dir}")  # 无 Parquet 数据时报错

    info = json.loads(info_path.read_text(encoding="utf-8"))  # 读取并解析 info.json
    deploy = json.loads(deploy_path.read_text(encoding="utf-8"))  # 读取并解析 autolife_deploy_meta.json
    if not isinstance(info, dict) or not isinstance(deploy, dict):  # 确认两份清单顶层均为 JSON 对象
        raise ValueError("LeRobot manifest files must be JSON objects.")  # 顶层非字典时拒绝继续

    mismatches: list[str] = []  # 收集所有元数据或索引契约不一致项（非阻断型报告）
    # 定义部署元数据必须匹配的 20D 动作/状态契约期望表
    expected_deploy = {
        **SCHEME_A_ACTION_FIELDS,
        "expected_state_format": EXPECTED_STATE_FORMAT_BY_MODE["umi_ego"],
        "state_dim": len(STATE_20D_NAMES),  # 状态维度（应为 20）
        "action_dim": len(ACTION_20D_NAMES),  # 动作维度（应为 20）
    }
    for k, exp in expected_deploy.items():
        actual = deploy.get(k)
        if isinstance(actual, (bool, np.bool_)) or actual != exp:
            mismatches.append(f"deploy.{k}={actual!r} != {exp!r}")

    feats = info.get("features")  # 获取 info.json 的特征 schema 映射
    if not isinstance(feats, dict):  # 校验 features 是否为字典对象
        mismatches.append("info.features missing or not dict")  # 记录 features 缺失或类型错误
    else:  # 逐项核对 observation.state 与 action 的 dtype 和形状
        for fk, expected_dim in (("observation.state", len(STATE_20D_NAMES)), ("action", len(ACTION_20D_NAMES))):  # 遍历双核心向量特征
            fobj = feats.get(fk)  # 取出单个特征描述字典
            if not isinstance(fobj, dict):  # 特征描述缺失或非对象时记录并跳过后续检查
                mismatches.append(f"info.features[{fk!r}] missing")  # 记录缺失的特征名
                continue  # 跳过该特征的 dtype/shape 校验
            if fobj.get("dtype") != "float32" or fobj.get("shape") != [expected_dim]:  # 检查是否为 float32 且形状匹配 [20]
                mismatches.append(f"info.features[{fk!r}] dtype/shape={fobj.get('dtype')}/{fobj.get('shape')}")  # 记录 dtype 或维度偏差

    tables = [pq.read_table(pf) for pf in parquet_files]  # 依次读入全部 Parquet 分片表
    tbl = tables[0] if len(tables) == 1 else pa.concat_tables(tables)  # 单片直接复用，多片按顺序拼接
    for req_col in ("episode_index", "frame_index", "index", "observation.state", "action"):  # 检查必需列名完整性
        if req_col not in tbl.column_names:  # 任一核心列缺失立即中断
            raise ValueError(f"Parquet missing required column {req_col!r}")  # 抛出缺少列错误

    for col_name in ("episode_index", "frame_index", "index"):  # 校验三列索引均为无空值的整数类型
        col = tbl[col_name]  # 取出目标 Arrow 列对象
        if not pa.types.is_integer(col.type):  # 拒绝浮点/字符串/布尔等非整数索引类型
            raise ValueError(f"Parquet column {col_name!r} must be integer, got {col.type}")  # 抛出类型错误
        if col.null_count > 0:  # 拒绝含有空值（null）的索引列
            raise ValueError(f"Parquet column {col_name!r} contains {col.null_count} nulls.")  # 抛出空值错误

    # 强制提升至 int64 再比较，彻底杜绝 uint8 255->0 回绕漏检
    ep_ids = tbl["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64)  # 转换 episode_index 为 int64 数组
    fr_ids = tbl["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64)  # 转换 frame_index 为 int64 数组
    gl_ids = tbl["index"].to_numpy(zero_copy_only=False).astype(np.int64)  # 转换全局 index 为 int64 数组
    n_total = len(ep_ids)  # 统计拼接后的总样本行数
    if n_total < 2:  # 至少需要两帧才能构成状态转移与动作校验
        raise ValueError(f"Parquet has too few rows: {n_total}")  # 行数过少时直接报错
    if not np.array_equal(gl_ids, np.arange(n_total, dtype=np.int64)):  # 校验全局 index 严格等于 0..N-1
        mismatches.append("Parquet global index column is not contiguous 0..N-1")  # 记录全局索引不连续问题

    seen_eps: list[int] = []  # 按出现顺序记录已扫描到的 episode_index
    idx_cursor = 0  # 当前 episode 段落起点游标
    while idx_cursor < n_total:  # 顺序切分每段连续相同 episode_index 的行区间
        cur_ep = int(ep_ids[idx_cursor])  # 读取当前段起始的 episode 编号
        end_cursor = idx_cursor + 1  # 初始化当前段结束游标（开区间）
        while end_cursor < n_total and int(ep_ids[end_cursor]) == cur_ep:  # 向后扩展直至 episode_index 变化
            end_cursor += 1  # 游标前移一帧
        ep_len = end_cursor - idx_cursor  # 计算当前 episode 包含的帧数
        if cur_ep in seen_eps:  # 检查是否存在交错重复出现的 episode 段落
            mismatches.append(f"Interleaved episode_index={cur_ep} detected")  # 记录交错索引异常
        elif not seen_eps and cur_ep != 0:  # 首个 episode 编号必须从 0 开始
            mismatches.append(f"First episode_index={cur_ep} != 0")  # 记录首编号非 0 异常
        elif seen_eps and cur_ep != seen_eps[-1] + 1:  # 后续 episode 编号须严格按 +1 递增
            mismatches.append(f"Out-of-order episode_index sequence: {seen_eps[-1]} -> {cur_ep}")  # 记录乱序或跳号
        if ep_len < 2:  # 每个 episode 至少应有 2 帧
            mismatches.append(f"Episode {cur_ep} has fewer than 2 frames ({ep_len})")  # 记录帧数不足异常
        seen_eps.append(cur_ep)  # 将当前 episode 登记为已出现
        if not np.array_equal(fr_ids[idx_cursor:end_cursor], np.arange(ep_len, dtype=np.int64)):  # 校验段内 frame_index 严格为 0..ep_len-1
            mismatches.append(f"Non-contiguous frame_index in episode {cur_ep}")  # 记录帧索引断层或乱序
        idx_cursor = end_cursor  # 游标跳至下一个 episode 段落起点

    for mk, actual_v in (("total_frames", n_total), ("total_episodes", len(seen_eps))):
        if mk in info:
            mv = info[mk]
            if isinstance(mv, (bool, np.bool_)) or not isinstance(mv, int) or mv != actual_v:
                mismatches.append(f"info.{mk}={mv!r} != actual {actual_v}")
        else:
            mismatches.append(f"info.{mk} missing")

    if ep_idx not in seen_eps:  # 确认请求的 episode_index 确实存在于数据集中
        raise ValueError(f"Requested episode_index={ep_idx} not present in dataset (found {seen_eps}).")  # 未找到目标 episode 时报错

    mask = ep_ids == ep_idx  # 构造目标 episode 的布尔行掩码
    global_indices = gl_ids[mask].copy()  # 切片并拷贝该 episode 对应的全局帧号
    states = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float64)[mask]  # 提取 20D 状态矩阵并升至 float64
    actions = np.asarray(tbl["action"].to_pylist(), dtype=np.float64)[mask]  # 提取 20D 动作矩阵并升至 float64
    if states.shape[0] < 2:  # 二次防御目标 episode 行数少于 2
        raise ValueError(f"Selected episode {ep_idx} has fewer than 2 frames ({states.shape[0]}).")  # 抛出帧数过少错误
    if not (np.all(np.isfinite(states)) and np.all(np.isfinite(actions))):  # 确认所有状态与动作值均无 NaN/Inf
        raise ValueError("Parquet states or actions contain NaN/Inf.")  # 检测到非法非有限值时报错
    if states.shape[1] != 20 or actions.shape[1] != 20:  # 确认末维严格满足 20D 契约
        raise ValueError(f"Unexpected state/action shapes: {states.shape}, {actions.shape}")  # 维度异常时报错

    # 返回加载并校验后的 episode 数据包与元信息字典
    return {
        "dataset_dir": str(ds),  # 规范化后的数据集路径字符串
        "episode_index": ep_idx,  # 当前加载的 episode 索引
        "n_frames": int(states.shape[0]),  # 当前 episode 帧数
        "global_indices": global_indices,  # 对应的 Parquet 全局行号数组
        "states": states,  # 20D 状态数组 (N, 20)
        "actions": actions,  # 20D 动作数组 (N, 20)
        "fps": float(info.get("fps", deploy.get("control_hz", DATASET_NATIVE_FPS))),  # 数据集帧率（依次回退 info/deploy/默认）
        "chunk_size": int(deploy.get("chunk_size", DEFAULT_CHUNK_SIZE)),  # 动作分块长度 H
        "recommended_k_exec": int(deploy.get("recommended_bringup_k_exec", DEFAULT_K_EXEC)),  # 推荐联调执行步数 k_exec
        "manifest_mismatches": mismatches,  # 收集到的元数据与索引不一致清单
        "info": info,  # 原始 info.json 字典
        "deploy_meta": deploy,  # 原始 autolife_deploy_meta.json 字典
    }


# 构造无外部数据依赖的离线合成 20D 双臂 episode 数据包
def build_synthetic_e2e_episode(
    *,
    urdf_path: Path,
    neck_deg: Sequence[float] = DEFAULT_ERGONOMIC_NECK_DEG,
    extra_joints_deg: Mapping[str, float] | None = None,
    reference: str = "pad_bbox_center",
    n_frames: int = 80,
) -> dict[str, Any]:
    """构造物理可达、零外部数据依赖的离线合成 20D 双臂轨迹（含合成未处理世界系 W 位姿）。"""
    nf = as_finite_int(n_frames, "synthetic_frames", min_val=2)
    q_cam: dict[str, float] = dict(extra_joints_deg) if extra_joints_deg else {}
    q_cam.update(zip(AUTOLIFE_NECK_JOINTS, (float(v) for v in neck_deg)))
    T_BC = robot_kinematics.compute_urdf_camera_optical_pose(
        urdf_path,
        q_cam,
        camera_link=DEFAULT_CAMERA_LINK,
        base_link=DEFAULT_BASE_LINK,
        R_link_from_optical=AUTOLIFE_R_LINK_FROM_OPTICAL,
    )
    T_CB = invert_se3(T_BC)  # 求逆得到相机光学系 C 到机器人基座 B 的变换 T_CB

    # 构造一个独立任意偏航/偏移的合成 SteamVR 世界系 W_syn，用于模拟真实未处理 Pika 世界坐标差异
    T_Wsyn_B = make_se3(
        axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(38.0)),  # 绕 Z 轴偏航 38° 的旋转
        np.array([-0.15, 0.25, -1.10], dtype=np.float64),  # 合成世界系相对基座的平移偏移（m）
    )

    T_B_El_list: list[np.ndarray] = []  # 缓存基座系下左末端位姿序列 T_B_El
    T_B_Er_list: list[np.ndarray] = []  # 缓存基座系下右末端位姿序列 T_B_Er
    T_W_pika_l: list[np.ndarray] = []  # 缓存合成世界系下左 Pika 位姿序列
    T_W_pika_r: list[np.ndarray] = []  # 缓存合成世界系下右 Pika 位姿序列
    g_l_list: list[float] = []  # 缓存左夹爪归一化开合序列 [0, 1]
    g_r_list: list[float] = []  # 缓存右夹爪归一化开合序列 [0, 1]
    # 按当前躯干/颈部高度同步平移合成桌面作业高度（直立基准 T_BC.z ≈ 1.5681 m 时与原 1.18/1.16 m 完全一致）
    z_cam_drop = float(T_BC[2, 3]) - 1.56809189
    for k in range(nf):
        t_s = float(k) / DATASET_NATIVE_FPS
        ph = 1.2 * t_s
        u = float(k) / max(1, nf - 1)
        p_l = np.array(
            [0.52 + 0.04 * math.sin(ph), 0.22 - 0.04 * math.sin(0.5 * ph), 1.18 + z_cam_drop + 0.025 * math.sin(ph)]
        )
        p_r = np.array(
            [0.48 + 0.04 * math.cos(ph), -0.22 + 0.04 * math.sin(0.5 * ph), 1.16 + z_cam_drop + 0.025 * math.sin(ph)]
        )
        R_el = axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(-10.0 + 8.0 * math.sin(ph)))  # 左手绕 Z 轴偏航摆动旋转
        R_er = axis_angle_to_rotmat(np.array([0.0, 0.0, 1.0]), math.radians(10.0 - 8.0 * math.sin(ph)))  # 右手绕 Z 轴镜像偏航摆动旋转
        T_l = make_se3(R_el, p_l)  # 组装左末端 4x4 齐次位姿 T_B_El
        T_r = make_se3(R_er, p_r)  # 组装右末端 4x4 齐次位姿 T_B_Er
        T_B_El_list.append(T_l)  # 记录基座系左末端位姿
        T_B_Er_list.append(T_r)  # 记录基座系右末端位姿
        T_W_pika_l.append(T_Wsyn_B @ T_l)  # 左乘 T_Wsyn_B 得到合成世界系左位姿
        T_W_pika_r.append(T_Wsyn_B @ T_r)  # 左乘 T_Wsyn_B 得到合成世界系右位姿
        g_l_list.append(float(DEFAULT_AUTOLIFE_MAX_OPEN_M * (0.85 - 0.25 * math.sin(math.pi * u))))  # 左夹爪平滑闭合再张开物理开距曲线（m）
        g_r_list.append(float(DEFAULT_AUTOLIFE_MAX_OPEN_M * (0.55 + 0.35 * math.sin(math.pi * u))))  # 右夹爪平滑张开再闭合物理开距曲线（m）

    states = np.empty((nf, 20), dtype=np.float64)  # 预分配 20D 状态数组 (N, 20)
    actions = np.empty((nf, 20), dtype=np.float64)  # 预分配 20D 动作数组 (N, 20)
    for k in range(nf):  # 逐帧把双臂基座位姿投影至相机系 C 并编码为 20D 状态
        states[k] = pack_state_20d_from_se3(T_CB @ T_B_El_list[k], g_l_list[k], T_CB @ T_B_Er_list[k], g_r_list[k])  # 打包第 k 帧观测状态
    for k in range(nf - 1):  # 逐帧计算第 k -> k+1 步的局部增量 SE(3) 动作
        dT_l = compute_local_delta_se3(T_B_El_list[k], T_B_El_list[k + 1])  # 左末端相对上一帧自身的局部增量
        dT_r = compute_local_delta_se3(T_B_Er_list[k], T_B_Er_list[k + 1])  # 右末端相对上一帧自身的局部增量
        actions[k] = pack_bimanual_action_20d(dT_l, g_l_list[k + 1], dT_r, g_r_list[k + 1])  # 打包局部增量及下一帧目标夹爪
    actions[-1] = pack_bimanual_action_20d(np.eye(4), g_l_list[-1], np.eye(4), g_r_list[-1])  # 末帧填充单位增量并保持终值夹爪

    # 返回与 load_lerobot_episode_strict 结构兼容的离线合成数据包
    return {
        "dataset_dir": "offline_synthetic",  # 标记为离线合成数据源
        "episode_index": 0,  # 固定合成 episode 编号为 0
        "n_frames": nf,  # 合成轨迹总帧数
        "global_indices": np.arange(nf, dtype=np.int64),  # 连续虚拟全局帧索引 0..nf-1
        "states": states,  # 合成 20D 状态数组
        "actions": actions,  # 合成 20D 动作数组
        "fps": DATASET_NATIVE_FPS,  # 沿用数据集原生帧率（30 Hz）
        "chunk_size": DEFAULT_CHUNK_SIZE,  # 默认分块长度 H
        "recommended_k_exec": DEFAULT_K_EXEC,  # 默认滚动执行步数 k_exec
        "manifest_mismatches": [],  # 合成数据无清单冲突
        "reference": reference,  # 记录夹爪末端参考点定义
        # 附带模拟的未处理世界系位姿与毫米级夹爪行程，供四曲线对照
        "raw_aligned": {
            "n_frames": nf,  # 对齐帧数
            "T_W_pika_left": T_W_pika_l,  # 合成世界系左位姿列表
            "T_W_pika_right": T_W_pika_r,  # 合成世界系右位姿列表
            "raw_gripper_mm_left": np.asarray(g_l_list, dtype=np.float64) * 1000.0,  # 左夹爪物理开距（m -> mm）
            "raw_gripper_mm_right": np.asarray(g_r_list, dtype=np.float64) * 1000.0,  # 右夹爪物理开距（m -> mm）
        },
    }
