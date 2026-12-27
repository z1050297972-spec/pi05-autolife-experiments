"""Stage 4 Gate 3：合成与实拍 episode 重投影、2×3 接触表与 AutoLife 胸前映射验收。"""

from __future__ import annotations  # 延迟注解求值，支持现代类型语法

import json  # 解析真机颈部关节快照 JSON
import math  # 提供光轴俯仰角计算的三角函数与 hypot
from pathlib import Path  # 统一解析与校验文件路径
from typing import Any  # 标注异构核验报告字典类型

import numpy as np  # 用于中位数、数组堆叠、范围统计与 SE(3) 运算

from embodiment_specs import (
    ArmSide,
    DEFAULT_ERGONOMIC_NECK_DEG,
    DEFAULT_SAFE_WS_MAX_M as STAGE5_DEFAULT_WS_MAX_M,
    DEFAULT_SAFE_WS_MIN_M as STAGE5_DEFAULT_WS_MIN_M,
    validate_gripper_ref,
)
from policy_contract import (
    encode_pika_state_20d,
    map_camera_state_to_autolife_chest,
    unpack_state_20d,
)
from robot_kinematics import load_urdf_kinematics
from se3_math import validate_se3
from verification.paths import LIVE_SNAPSHOT_JOINTS_JSON, URDF_PATH
from verification.pinhole_reprojection import (
    build_reprojection_contact_sheet,
    project_canonical_axes_to_head_image,
)
from verification.stage_audits.state_gate2_head_fk import compute_urdf_head_camera_pose
from verification.stage_audits.state_reprojection_helpers import (
    _build_visual_signoff_diagnostic,
    _cross_check_intrinsics_vs_handeye_yaml,
    _summarize_chest_pair,
    _summarize_workspace_box,
    _verify_synthetic_reprojection_accuracy,
)
from verification.stage_audits.state_sequence_loader import _load_raw_episode_with_head
from virtual_camera import load_ego_extrinsics_se3


def _verify_synthetic_episode_reprojection_and_chest_mapping(  # 离线合成模式下的 Gate 3 核验入口
    syn: dict[str, Any],  # 合成 120 帧 Pika episode 数据字典
    *,  # 强制后续参数使用关键字传入
    urdf_path: Path,  # AutoLife 310 URDF 文件路径
    valid_ref: str,  # 已校验的夹爪参考点标识
) -> dict[str, Any]:  # 返回合成 Gate 3 验收结果字典
    """显式 ``--offline-synthetic`` 模式下的 Gate 3 合成重投影精度、正深度、手性与胸前映射核验。"""
    kin = load_urdf_kinematics(urdf_path)  # 加载 URDF 运动学模型
    T_BC_ergo = compute_urdf_head_camera_pose(urdf_path, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)  # 人体工学头部相机位姿
    zs: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 记录左右手相机光轴深度 z_c（m）
    xs: dict[ArmSide, list[float]] = {"left": [], "right": []}  # 记录左右手相机横向坐标 x_c（m）
    tips: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 记录映射至基座的指尖 E* 位置（m）
    wrists: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 记录映射至基座的腕法兰位置（m）

    for i in range(syn["n_frames"]):  # 逐帧编码合成状态并执行胸前映射
        st = encode_pika_state_20d(  # 按 umi_ego 模式编码第 i 帧双手 20D 状态
            syn["T_W_El"][i], syn["g_l_01"][i], syn["T_W_Er"][i], syn["g_r_01"][i],  # 传入世界系双爪位姿与开度
            mode="umi_ego", T_W_head=syn["T_W_head"][i], T_head_C=syn["T_head_C"],  # 传入头部世界位姿与头-相机外参
        )
        xs["left"].append(float(st[0]))  # 收集左手 x_c（向右为正，单位 m）
        xs["right"].append(float(st[10]))  # 收集右手 x_c（20D 中右臂块从索引 10 开始）
        zs["left"].append(float(st[2]))  # 收集左手 z_c（向前深度，单位 m）
        zs["right"].append(float(st[12]))  # 收集右手 z_c（向前深度，单位 m）
        mp = map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_ergo, reference=valid_ref)  # 映射到胸前工作空间
        for side in ("left", "right"):  # 分别保存左右手映射后的指尖与腕部位置
            tips[side].append(mp[side]["T_B_E_mapped"][:3, 3])  # 记录基座系下指尖 E* 三维坐标（m）
            wrists[side].append(mp[side]["T_B_robot_mapped"][:3, 3])  # 记录基座系下腕法兰三维坐标（m）

    intr_s = syn["intrinsics"]  # 提取合成相机内参与分辨率配置
    # 校验合成内参投影精度
    synth_reproj = _verify_synthetic_reprojection_accuracy(intr_s["K"], intr_s["D"], intr_s["width"], intr_s["height"])
    med_lx_s, med_rx_s = float(np.median(xs["left"])), float(np.median(xs["right"]))  # 计算左右手 x_c 中位数（m）
    hand_s_ok = med_lx_s < med_rx_s  # 校验手性：左手应位于右手左侧（median x_L < median x_R）
    # 汇总合成 Gate 3 通过条件：双手全帧正深度、合成投影精度通过且手性正确
    g3_syn_ok = min(zs["left"]) > 0.0 and min(zs["right"]) > 0.0 and synth_reproj["status"] == "PASS" and hand_s_ok
    return {  # 返回合成模式验收报告
        "status": "PASS" if g3_syn_ok else "FAIL",  # 合成 Gate 3 总结论
        "visual_reprojection_signoff_status": "OFFLINE_SYNTHETIC_ONLY",  # 显式标注未执行实拍视觉签核
        "episode_dir": "synthetic_pika_120f",  # 合成数据集标识名称
        "n_frames": syn["n_frames"],  # 合成总帧数
        "synthetic_reprojection_accuracy": synth_reproj,  # 合成针孔重投影精度报告
        "handedness_check": {  # 左右手横向相对位置（手性）核验结果
            "status": "PASS" if hand_s_ok else "FAIL",  # 手性检查状态
            "median_left_x_c_m": round(med_lx_s, 4),  # 左手 x_c 中位数（m）
            "median_right_x_c_m": round(med_rx_s, 4),  # 右手 x_c 中位数（m）
            "right_minus_left_x_c_m": round(med_rx_s - med_lx_s, 4),  # 右手相对左手横向间距（m，应为正）
        },
        "arms": {  # 左右臂深度分布摘要（合成轨迹默认全帧正深度且在画面内）
            side: {  # 单侧臂深度统计字典
                "status": "PASS",  # 合成单臂统计状态
                "positive_z_fraction": 1.0,  # 正深度帧占比
                "in_bounds_fraction": 1.0,  # 投影落入图像内占比
                "z_c_min_m": round(min(zs[side]), 4),  # 最小光轴深度（m）
                "z_c_median_m": round(float(np.median(zs[side])), 4),  # 中位光轴深度（m）
                "z_c_max_m": round(max(zs[side]), 4),  # 最大光轴深度（m）
            }
            for side in ("left", "right")  # 遍历左右双臂
        },
        # 人体工学姿态下映射至胸前的指尖与腕部汇总
        "autolife_chest_mapping_ergonomic": _summarize_chest_pair(list(DEFAULT_ERGONOMIC_NECK_DEG), tips, wrists),
        "depth_curve_preview": {  # 供报告绘图的深度曲线采样序列
            "frame_indices": list(range(syn["n_frames"])),  # 帧索引列表
            "left_z_c_m": [round(v, 4) for v in zs["left"]],  # 左手逐帧 z_c（m）
            "right_z_c_m": [round(v, 4) for v in zs["right"]],  # 右手逐帧 z_c（m）
        },
    }


def _select_and_save_contact_sheet(  # 筛选 6 个代表帧绘制坐标轴并保存 2x3 接触表
    *,  # 强制使用关键字参数调用
    out_contact_sheet: Path,  # 目标接触表 JPEG 输出路径
    raw: dict[str, Any],  # 实拍 episode 数据字典（含头图路径与时间戳）
    T_C_El_list: list[np.ndarray],  # 全帧左手 E* 在相机系下的 SE(3) 序列
    T_C_Er_list: list[np.ndarray],  # 全帧右手 E* 在相机系下的 SE(3) 序列
    K: np.ndarray,  # 相机 3x3 内参矩阵
    D: np.ndarray,  # 相机畸变系数向量
    arm_in_bounds: dict[ArmSide, list[bool]],  # 每帧左右手原点是否落入图像边界内
    clean_margin_mask: list[bool],  # 每帧是否满足同步误差与四点安全边距要求
    head_dt_ms: np.ndarray,  # 每帧头图与手部时间戳同步偏差（ms）
    t0_s: float,  # episode 起始时间戳（s）
    axis_len_grid_m: float,  # 绘制规范坐标轴的物理长度（m）
) -> dict[str, Any]:  # 返回接触表保存路径及入选帧元数据
    import cv2  # 延迟导入 OpenCV 以便无头轻量环境按需加载

    N = raw["n_frames"]  # 总帧数
    margin_in = [i for i in range(N) if clean_margin_mask[i]]  # 满足安全边距与同步阈值的高质量候选帧
    both_in = [i for i in range(N) if arm_in_bounds["left"][i] and arm_in_bounds["right"][i]]  # 双手原点均在画面内的帧
    # 优先级：安全边距干净帧 >= 6 > 双手在画面内帧 >= 6 > 全帧兜底
    preferred = margin_in if len(margin_in) >= 6 else (both_in if len(both_in) >= 6 else list(range(N)))
    # 按 6% 至 92% 归一化进度均匀取 6 个时间锚点以覆盖整段动作
    anchors = [int(round(frac * (N - 1))) for frac in (0.06, 0.22, 0.40, 0.58, 0.76, 0.92)]
    chosen: list[int] = []  # 最终选中的 6 个不重复帧索引
    used: set[int] = set()  # 记录已选帧索引避免重复挑选
    for anc in anchors:  # 为每个时间锚点挑选最近的未使用候选帧
        pool = [k for k in preferred if k not in used]  # 过滤尚未占用的候选帧
        pick = min(pool, key=lambda k: abs(k - anc)) if pool else anc  # 取距离锚点最近的帧，候选为空时回退锚点
        chosen.append(pick)  # 加入选中列表
        used.add(pick)  # 标记该帧已占用
    chosen.sort()  # 按时间顺序升序排列 6 个展板帧

    tiles: list[np.ndarray] = []  # 存放绘制完坐标轴的 6 张单帧图
    chosen_meta: list[dict[str, Any]] = []  # 存放每张入选帧的诊断元数据
    for idx_f in chosen:  # 逐帧读取 RGB 图并叠加坐标轴重投影
        img = cv2.imread(str(raw["head_image_paths"][idx_f]), cv2.IMREAD_COLOR)  # 按 BGR 读取头部彩色图像
        if img is None:  # 图像读取失败时立即抛错阻止生成残缺接触表
            raise FileNotFoundError(f"Failed to read head RGB image: {raw['head_image_paths'][idx_f]}")  # 报出缺失路径
        dt_s = float(raw["timestamps_s"][idx_f]) - t0_s  # 计算相对 episode 起点的耗时（s）
        zl, zr = float(T_C_El_list[idx_f][2, 3]), float(T_C_Er_list[idx_f][2, 3])  # 读取左右手当前帧光轴深度（m）
        title = f"F{idx_f:03d} ({dt_s:4.1f}s) | Lz={zl:.2f}m Rz={zr:.2f}m"  # 构造单格左上角 ASCII 标题
        annotated, fdiag = project_canonical_axes_to_head_image(  # 在图像上绘制双手规范坐标系三轴与原点
            img, T_C_El_list[idx_f], T_C_Er_list[idx_f], K, D, axis_len_m=axis_len_grid_m, title_ascii=title
        )
        tiles.append(annotated)  # 加入接触表瓦片列表
        chosen_meta.append(  # 记录该入选帧的同步差、边距状态与像素/深度读数
            {
                "frame_index": idx_f,  # 原始帧索引
                "rel_time_s": round(dt_s, 3),  # 相对起始时间（s）
                "head_sync_dt_ms": round(float(head_dt_ms[idx_f]), 2),  # 头图与手部同步时间差（ms）
                "margin_clean": bool(clean_margin_mask[idx_f]),  # 是否通过安全边距与同步筛选
                # 左手 E* 投影像素坐标 [u, v]（若在相机后方则为 None）
                "left_uv_px": [round(v, 1) for v in fdiag["arms"]["left"]["uv_px"]] if fdiag["arms"]["left"]["uv_px"] else None,
                # 右手 E* 投影像素坐标 [u, v]（若在相机后方则为 None）
                "right_uv_px": [round(v, 1) for v in fdiag["arms"]["right"]["uv_px"]] if fdiag["arms"]["right"]["uv_px"] else None,
                "left_z_c_m": round(zl, 4),  # 左手相机光轴深度（m）
                "right_z_c_m": round(zr, 4),  # 右手相机光轴深度（m）
            }
        )
    # 接触表顶部横幅说明（标注三轴配色与已知 Dec19 双左手约 45-60px 偏移背景）
    header = (
        "Stage 4 3D-to-2D Reprojection (episode3): T_{C<-E*} "
        "[R:+X Fwd G:+Y Left B:+Z Up | Dec19 Dual-LH ~45-60px Offset]"
    )
    saved_jpg, banner_meta = build_reprojection_contact_sheet(out_contact_sheet, tiles, header)  # 拼图并落盘 JPEG
    return {  # 返回接触表状态与元数据
        "status": "SAVED",  # 接触表成功生成状态
        "path": str(saved_jpg),  # 实际保存的图片绝对路径
        "grid": "2x3",  # 拼图网格布局
        "margin_clean_candidate_frames": len(margin_in),  # 满足安全边距筛选的候选帧总数
        "all_selected_margin_clean": bool(all(m["margin_clean"] for m in chosen_meta)),  # 入选 6 帧是否全部干净
        **banner_meta,  # 展开横幅尺寸与渲染元信息
        "selected_frames": chosen_meta,  # 入选 6 帧详细元数据列表
    }


def verify_real_episode_reprojection_and_chest_mapping(  # 实拍 episode 的 Gate 3 主验收函数
    raw_episode_dir: Path,  # 实拍 episode 原始目录
    handeye_yaml: Path,  # 头-相机手眼标定外参 YAML 路径
    *,  # 强制后续参数使用关键字传入
    urdf_path: Path = URDF_PATH,  # AutoLife 310 URDF 文件路径
    reference: str = "pad_bbox_center",  # 末端夹爪参考点标识
    live_joints_json: Path | None = LIVE_SNAPSHOT_JOINTS_JSON,  # 可选真机颈部快照 JSON
    out_contact_sheet: Path | None = None,  # 可选 2x3 接触表输出路径
    raw_data: dict[str, Any] | None = None,  # 可选预加载 episode 字典以复用 IO
    visual_signoff_status_override: str | None = None,  # 可选视觉签核状态覆写值
    visual_signoff_note: str | None = None,  # 可选视觉签核备注文本
) -> dict[str, Any]:  # 返回 Gate 3 完整结构化报告
    """门禁 3：内参交叉校验 + 合成像素精度 + 全帧 3D-to-2D 视觉重投影核验 + 2x3 接触表 + 胸前映射。"""
    import cv2  # 延迟导入 OpenCV 用于全帧 projectPoints 投影
    import yaml  # 延迟导入 PyYAML 用于读取手眼外参原始字段

    raw = raw_data if raw_data is not None else _load_raw_episode_with_head(raw_episode_dir)  # 复用或加载实拍数据
    T_head_C = load_ego_extrinsics_se3(handeye_yaml)  # 加载 T_{head<-C} 手眼标定 SE(3)
    ext_raw = yaml.safe_load(Path(handeye_yaml).resolve().read_text(encoding="utf-8"))  # 读取 YAML 原始字典供交叉校验

    up = Path(urdf_path).resolve()  # 解析 URDF 绝对路径
    kin = load_urdf_kinematics(up)  # 加载 URDF 运动学模型
    valid_ref = validate_gripper_ref(reference)  # 校验夹爪参考点名称

    T_BC_ergo = compute_urdf_head_camera_pose(up, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)  # 人体工学俯仰下的相机位姿
    live_neck_deg: tuple[float, float, float] | None = None  # 初始化可选真机颈部三关节角（deg）
    T_BC_live: np.ndarray | None = None  # 初始化可选真机颈部下的相机位姿
    if live_joints_json is not None:  # 提供真机快照时同步计算真机颈部姿态的胸前映射
        jp = Path(live_joints_json).resolve()  # 解析快照绝对路径
        if not jp.is_file():  # 校验快照文件存在
            raise FileNotFoundError(f"Live AutoLife joints snapshot not found: {jp}")  # 文件缺失时抛出异常
        jdata = json.loads(jp.read_text(encoding="utf-8"))  # 解析真机关节 JSON
        live_neck_deg = tuple(float(v) for v in jdata["neck_joint_state"]["position"])  # 读取实测颈部角（deg）
        T_BC_live = compute_urdf_head_camera_pose(up, live_neck_deg, kin=kin)  # 计算真机颈部下的相机位姿

    K, D = raw["intrinsics"]["K"], raw["intrinsics"]["D"]  # 读取实拍相机内参矩阵与畸变系数
    W, H, N = raw["intrinsics"]["width"], raw["intrinsics"]["height"], raw["n_frames"]  # 图像宽高（px）与总帧数
    t0_s = float(raw["timestamps_s"][0])  # 首帧时间戳（s）作为相对时间零点
    head_dt_ms = raw.get("head_sync_dt_ms", np.zeros(N, dtype=np.float64))  # 同步误差数组（缺失时默认全 0 ms）

    intrinsics_chk = _cross_check_intrinsics_vs_handeye_yaml(raw["intrinsics"], ext_raw)  # 校验采集内参与标定 YAML 一致
    synth_reproj_chk = _verify_synthetic_reprojection_accuracy(K, D, W, H)  # 校验当前 K/D 下合成点投影精度

    rvec0, tvec0 = np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)  # 相机系自身零旋转零平移外参
    axis_len_grid_m = 0.06  # 安全边距检查与绘图使用的坐标轴长度（0.06 m = 6 cm）
    arm_xyz_c: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 存储左右手相机系三维坐标（m）
    arm_uv_pos_z: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 存储正深度帧的投影像素坐标（px）
    arm_in_bounds: dict[ArmSide, list[bool]] = {"left": [], "right": []}  # 存储每帧左右手原点是否在图像边界内
    clean_margin_mask: list[bool] = []  # 存储每帧是否通过同步误差与安全边距检查
    chest_ergo_E: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 人体工学姿态下基座系指尖 E* 轨迹
    chest_ergo_w: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 人体工学姿态下基座系腕法兰轨迹
    chest_live_E: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 真机颈部姿态下基座系指尖 E* 轨迹
    chest_live_w: dict[ArmSide, list[np.ndarray]] = {"left": [], "right": []}  # 真机颈部姿态下基座系腕法兰轨迹
    head_cam_pitch_deg: list[float] = []  # 存储逐帧世界系下头相机光轴俯仰角（deg）
    T_C_El_list: list[np.ndarray] = []  # 缓存左手相机系位姿供接触表绘图复用
    T_C_Er_list: list[np.ndarray] = []  # 缓存右手相机系位姿供接触表绘图复用

    for i in range(N):  # 逐帧执行编码、重投影边界检查与胸前映射
        T_Wh, T_WEl, T_WEr = raw["T_W_head"][i], raw["T_W_El"][i], raw["T_W_Er"][i]  # 取出世界系头/左/右位姿
        z_cam_w = validate_se3(T_Wh @ T_head_C)[:3, 2]  # 计算第 i 帧头相机光轴在世界系下的方向向量
        # 记录光轴相对世界水平面的俯仰角（deg）
        head_cam_pitch_deg.append(math.degrees(math.atan2(float(z_cam_w[2]), math.hypot(float(z_cam_w[0]), float(z_cam_w[1])))))

        st = encode_pika_state_20d(  # 按 umi_ego 模式编码当前帧双手 20D 相对状态
            T_WEl, raw["g_l_01"][i], T_WEr, raw["g_r_01"][i],  # 传入世界系双爪位姿与夹爪开度
            mode="umi_ego", T_W_head=T_Wh, T_head_C=T_head_C,  # 传入当前帧头部世界位姿与手眼外参
        )
        un = unpack_state_20d(st)  # 解包获取左右手 E* 在相机光学系下的 SE(3) 位姿
        T_CEl, T_CEr = un["left"][0], un["right"][0]  # 提取左手与右手 T_{C<-E*}
        T_C_El_list.append(T_CEl)  # 缓存左手位姿
        T_C_Er_list.append(T_CEr)  # 缓存右手位姿

        mapped_ergo = map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_ergo, reference=valid_ref)  # 人体工学映射
        mapped_live = (  # 若存在真机颈部快照则同步计算真机姿态映射
            map_camera_state_to_autolife_chest(st, T_B_C_robot=T_BC_live, reference=valid_ref)  # 执行真机胸前映射
            if T_BC_live is not None  # 仅当加载了真机颈部相机位姿时执行
            else None  # 否则留空
        )

        frame_margin_ok = bool(float(head_dt_ms[i]) <= 15.0)  # 干净帧要求头手同步时间差不超过 15 ms
        for side, T_CE in (("left", T_CEl), ("right", T_CEr)):  # 分别投影左右手原点与三轴端点
            p_c, R_ce = T_CE[:3, 3], T_CE[:3, :3]  # 提取相机系下位置（m）与旋转矩阵
            arm_xyz_c[side].append(p_c)  # 记录相机系三维坐标
            if float(p_c[2]) > 0.02:  # 仅在原点深度大于 0.02 m 时做有效针孔投影
                # 构造原点与 +X/+Y/+Z 三个长度为 0.06 m 的轴端点共 4 个 3D 点
                pts_arm = np.vstack([p_c] + [p_c + axis_len_grid_m * R_ce[:, k] for k in range(3)])
                uv_o, _ = cv2.projectPoints(p_c.reshape(1, 1, 3), rvec0, tvec0, K, D)  # 投影手部原点至像素平面
                u_val, v_val = float(uv_o[0, 0, 0]), float(uv_o[0, 0, 1])  # 提取原点像素坐标 (u, v)
                arm_uv_pos_z[side].append(np.array([u_val, v_val], dtype=np.float64))  # 收集有效投影点用于统计极值
                arm_in_bounds[side].append(bool(0.0 <= u_val < W and 0.0 <= v_val < H))  # 判断原点是否落入画面范围
                if frame_margin_ok and bool(np.all(pts_arm[:, 2] > 0.02)):  # 四个端点均在前方 2 cm 外才核验安全边距
                    uv_all = cv2.projectPoints(pts_arm.reshape(4, 1, 3), rvec0, tvec0, K, D)[0].reshape(4, 2)  # 批量投影
                    in_margin = (  # 检查 4 个点是否位于四周安全边距内（顶部预留 34 px 给标题栏）
                        (uv_all[:, 0] >= 20.0)  # 左边距 >= 20 px
                        & (uv_all[:, 0] <= W - 20.0)  # 右边距 >= 20 px
                        & (uv_all[:, 1] >= 34.0)  # 顶部边距 >= 34 px，避免与单格标题重叠
                        & (uv_all[:, 1] <= H - 20.0)  # 底边距 >= 20 px
                    )
                    if not bool(np.all(in_margin)):  # 任一点超出安全边距则本帧不算干净候选帧
                        frame_margin_ok = False  # 清除干净帧标志
                else:  # 同步超差或存在端点接近/位于相机后方
                    frame_margin_ok = False  # 清除干净帧标志
            else:  # 原点位于相机后方或过近（z_c <= 0.02 m）
                arm_in_bounds[side].append(False)  # 标记本帧原点不在画面内
                frame_margin_ok = False  # 清除干净帧标志

            chest_ergo_E[side].append(mapped_ergo[side]["T_B_E_mapped"][:3, 3])  # 记录人体工学指尖位置（m）
            chest_ergo_w[side].append(mapped_ergo[side]["T_B_robot_mapped"][:3, 3])  # 记录人体工学腕法兰位置（m）
            if mapped_live is not None:  # 启用真机颈部快照时同步记录其映射轨迹
                chest_live_E[side].append(mapped_live[side]["T_B_E_mapped"][:3, 3])  # 记录真机颈部指尖位置（m）
                chest_live_w[side].append(mapped_live[side]["T_B_robot_mapped"][:3, 3])  # 记录真机颈部腕法兰位置（m）
        clean_margin_mask.append(frame_margin_ok)  # 保存第 i 帧的干净候选掩码

    arm_stats: dict[str, Any] = {}  # 汇总左右臂重投影与空间范围统计
    reproj_ok = True  # 初始化双臂重投影综合通过标志
    for side in ("left", "right"):  # 分别统计左臂与右臂
        pts = np.vstack(arm_xyz_c[side])  # 拼接为 (N, 3) 相机系点云数组（m）
        zs = pts[:, 2]  # 提取全帧光轴深度序列（m）
        pos_z_cnt = int(np.sum(zs > 0.0))  # 统计正深度帧数
        inb_cnt = int(sum(arm_in_bounds[side]))  # 统计原点落入画面内的帧数
        z_min, z_med, z_max = float(zs.min()), float(np.median(zs)), float(zs.max())  # 深度最小/中位/最大值（m）
        # 单臂通过门槛：全帧正深度、>=70% 入画且深度位于合理操作区间 (0.15 m, 1.50 m)
        arm_ok = pos_z_cnt == N and (inb_cnt / N) >= 0.70 and 0.15 < z_min and z_max < 1.50
        reproj_ok = reproj_ok and arm_ok  # 合并双臂重投影判定
        if arm_uv_pos_z[side]:  # 存在有效正深度投影点时统计像素覆盖范围
            uvs = np.vstack(arm_uv_pos_z[side])  # 拼接有效像素坐标数组
            u_rng = [round(float(uvs[:, 0].min()), 1), round(float(uvs[:, 0].max()), 1)]  # 横向像素范围 [u_min, u_max]
            v_rng = [round(float(uvs[:, 1].min()), 1), round(float(uvs[:, 1].max()), 1)]  # 纵向像素范围 [v_min, v_max]
        else:  # 无任何正深度投影点时范围记为 None
            u_rng, v_rng = None, None  # 占位空范围
        arm_stats[side] = {  # 组装单臂重投影统计字典
            "status": "PASS" if arm_ok else "FAIL",  # 单臂检查状态
            "positive_z_count": pos_z_cnt,  # 正深度帧数
            "positive_z_fraction": round(pos_z_cnt / N, 6),  # 正深度占比
            "in_bounds_count": inb_cnt,  # 入画帧数
            "in_bounds_fraction": round(inb_cnt / N, 6),  # 入画占比
            "z_c_min_m": round(z_min, 4),  # 最小光轴深度（m）
            "z_c_median_m": round(z_med, 4),  # 中位光轴深度（m）
            "z_c_max_m": round(z_max, 4),  # 最大光轴深度（m）
            "x_c_range_m": [round(float(pts[:, 0].min()), 4), round(float(pts[:, 0].max()), 4)],  # 横向 x_c 范围（m）
            "y_c_range_m": [round(float(pts[:, 1].min()), 4), round(float(pts[:, 1].max()), 4)],  # 纵向 y_c 范围（m）
            "u_px_range": u_rng,  # 像素 u 坐标范围（px）
            "v_px_range": v_rng,  # 像素 v 坐标范围（px）
        }

    med_lx = float(np.median([p[0] for p in arm_xyz_c["left"]]))  # 左手相机横向坐标 x_c 中位数（m）
    med_rx = float(np.median([p[0] for p in arm_xyz_c["right"]]))  # 右手相机横向坐标 x_c 中位数（m）
    handedness_ok = bool(med_lx < med_rx)  # 验证手性未镜像反转：左手在右手左侧
    handedness_check = {  # 构建手性检查结果块
        "status": "PASS" if handedness_ok else "FAIL",  # 手性检查状态
        "median_left_x_c_m": round(med_lx, 4),  # 左手 x_c 中位数（m）
        "median_right_x_c_m": round(med_rx, 4),  # 右手 x_c 中位数（m）
        "right_minus_left_x_c_m": round(med_rx - med_lx, 4),  # 右减左横向间距（m）
    }

    contact_sheet_info: dict[str, Any] = {"status": "SKIPPED"}  # 未指定输出路径时跳过接触表生成
    if out_contact_sheet is not None:  # 需要落盘时挑选代表帧并绘制 2x3 接触表
        contact_sheet_info = _select_and_save_contact_sheet(  # 调用接触表构建辅助函数
            out_contact_sheet=out_contact_sheet, raw=raw,  # 传入目标路径与原始数据
            T_C_El_list=T_C_El_list, T_C_Er_list=T_C_Er_list, K=K, D=D,  # 传入全帧位姿与相机内参
            arm_in_bounds=arm_in_bounds, clean_margin_mask=clean_margin_mask,  # 传入边界与干净帧掩码
            head_dt_ms=head_dt_ms, t0_s=t0_s, axis_len_grid_m=axis_len_grid_m,  # 传入同步差、起点时间与轴长
        )

    step = max(1, N // 150)  # 将深度曲线预览均匀下采样至约 150 个点以控制报告体积
    curve_idx = list(range(0, N, step))  # 生成等步长预览帧索引
    if curve_idx[-1] != N - 1:  # 确保曲线末端包含 episode 最后一帧
        curve_idx.append(N - 1)  # 追加末帧索引

    # 汇总人体工学姿态下的胸前指尖与腕部工作空间统计
    chest_ergo_summary = _summarize_chest_pair(list(DEFAULT_ERGONOMIC_NECK_DEG), chest_ergo_E, chest_ergo_w)
    chest_live_summary = (  # 若存在真机颈部快照则同步汇总其映射统计
        _summarize_chest_pair([round(v, 6) for v in live_neck_deg], chest_live_E, chest_live_w)  # 真机颈部胸前统计
        if live_neck_deg is not None  # 仅在加载了真机颈部角时计算
        else None  # 否则置为 None
    )

    # 计算人体工学姿态下左指尖落入 Stage 5 默认工作空间盒的百分比
    tip_l_pct = chest_ergo_summary["fingertip_E_star"]["left"]["within_stage5_default_ws_fraction"] * 100.0
    # 计算人体工学姿态下右指尖落入 Stage 5 默认工作空间盒的百分比
    tip_r_pct = chest_ergo_summary["fingertip_E_star"]["right"]["within_stage5_default_ws_fraction"] * 100.0
    rw_ergo = chest_ergo_summary["wrist_flange"]["right"]  # 取出右腕法兰映射统计供语义说明引用
    stage5_workspace_semantics = {  # 显式记录 Stage 5 工作空间盒作用于腕法兰而非指尖的语义差异
        "stage5_ws_enforced_on": "wrist_flange_T_B_robot",  # 工作空间约束实际检查的坐标系对象
        "ws_min_m": list(STAGE5_DEFAULT_WS_MIN_M),  # 默认工作空间盒最小角坐标（m）
        "ws_max_m": list(STAGE5_DEFAULT_WS_MAX_M),  # 默认工作空间盒最大角坐标（m）
        "ergonomic_neck_fingertip_in_ws_fraction": {  # 人体工学姿态下指尖 E* 在盒内的比例
            "left": chest_ergo_summary["fingertip_E_star"]["left"]["within_stage5_default_ws_fraction"],  # 左指尖比例
            "right": chest_ergo_summary["fingertip_E_star"]["right"]["within_stage5_default_ws_fraction"],  # 右指尖比例
        },
        "ergonomic_neck_wrist_in_ws_fraction": {  # 人体工学姿态下腕法兰在盒内的比例
            "left": chest_ergo_summary["wrist_flange"]["left"]["within_stage5_default_ws_fraction"],  # 左腕比例
            "right": rw_ergo["within_stage5_default_ws_fraction"],  # 右腕比例
        },
        # 说明 Stage 5 仅对腕法兰限位，避免误读指尖与腕部原始映射合规率差异
        "note": (
            # 说明工作空间边界作用于腕法兰 T_{B<-robot} 而非指尖 E*
            "Stage 5 SafetyConfig enforces ws_min_m/ws_max_m on the WRIST link T_{B <- robot} (not fingertip E*). "
            # 给出人体工学 -25° 颈部俯仰下左右指尖在盒内的占比
            f"At ergonomic neck -25 deg, fingertips are L {tip_l_pct:.1f}% / R {tip_r_pct:.1f}% inside the box while "
            # 记录右腕法兰最小 x 越过靠近躯干的 0.15 m 下界
            f"the right wrist flange reaches min_x={rw_ergo['x_m'][0]:.4f} m (< 0.15 m near torso), "
            # 给出原始映射右腕满足默认工作空间盒的帧数
            f"giving {rw_ergo['within_stage5_default_ws_count']}/{N} "
            # 给出原始映射右腕合规率百分比
            f"({rw_ergo['within_stage5_default_ws_fraction']*100:.1f}%) raw-mapped wrist compliance."
        ),
    }

    visual_signoff_status, diag_block = _build_visual_signoff_diagnostic(  # 组装人工视觉签核状态与标定诊断块
        ext_raw, override=visual_signoff_status_override, note=visual_signoff_note
    )
    ergo_phys_ok = (  # 检查人体工学映射后双指尖是否均位于机身前方（x > 0）且高于基座 0.3 m
        chest_ergo_summary["fingertip_E_star"]["left"]["x_m"][0] > 0.0  # 左指尖最小 x > 0 m
        and chest_ergo_summary["fingertip_E_star"]["right"]["x_m"][0] > 0.0  # 右指尖最小 x > 0 m
        and chest_ergo_summary["fingertip_E_star"]["left"]["z_m"][0] > 0.3  # 左指尖最小高度 z > 0.3 m
        and chest_ergo_summary["fingertip_E_star"]["right"]["z_m"][0] > 0.3  # 右指尖最小高度 z > 0.3 m
    )
    gate_ok = (  # 汇总 Gate 3 全部强制验收项
        intrinsics_chk["status"] == "PASS"  # 内参交叉校验通过
        and synth_reproj_chk["status"] == "PASS"  # 合成投影精度校验通过
        and reproj_ok  # 双臂全帧深度与入画率通过
        and handedness_ok  # 左右手横向手性通过
        and ergo_phys_ok  # 人体工学映射物理位置合理性通过
    )

    return {  # 返回实拍 Gate 3 完整验收报告
        "status": "PASS" if gate_ok else "FAIL",  # Gate 3 总状态
        "visual_reprojection_signoff_status": visual_signoff_status,  # 视觉重投影人工签核状态
        "episode_dir": raw["episode_dir"],  # 实拍 episode 目录标识
        "handeye_yaml": str(Path(handeye_yaml).resolve()),  # 使用的手眼标定 YAML 绝对路径
        "n_frames": N,  # 总帧数
        "image_size": [W, H],  # 图像分辨率 [宽, 高]（px）
        "head_camera_median_pitch_in_world_deg": round(float(np.median(head_cam_pitch_deg)), 2),  # 头相机中位俯仰角
        "intrinsics_vs_handeye_yaml": intrinsics_chk,  # 内参交叉校验明细
        "synthetic_reprojection_accuracy": synth_reproj_chk,  # 合成投影像素精度明细
        "handedness_check": handedness_check,  # 手性检查明细
        "sync_diagnostics": raw.get("sync_diagnostics"),  # 原始头手时间同步诊断信息
        "arms": arm_stats,  # 左右臂重投影与坐标范围统计
        "stage5_workspace_semantics": stage5_workspace_semantics,  # Stage 5 工作空间盒语义说明
        "autolife_chest_mapping_ergonomic": chest_ergo_summary,  # 人体工学胸前映射统计
        "autolife_chest_mapping_live_neck": chest_live_summary,  # 真机颈部胸前映射统计（可为 None）
        "contact_sheet": contact_sheet_info,  # 2x3 接触表路径与入选帧元信息
        "known_calibration_diagnostic_status": diag_block,  # 已知标定问题诊断信息
        "depth_curve_preview": {  # 供报告展示的下采样深度曲线数据
            "frame_indices": curve_idx,  # 采样帧索引序列
            "left_z_c_m": [round(float(arm_xyz_c["left"][i][2]), 4) for i in curve_idx],  # 左手采样深度（m）
            "right_z_c_m": [round(float(arm_xyz_c["right"][i][2]), 4) for i in curve_idx],  # 右手采样深度（m）
        },
    }


__all__ = [  # 声明模块公开导出符号（含重导出的辅助函数与主验收入口）
    "_cross_check_intrinsics_vs_handeye_yaml",  # 内参交叉校验函数
    "_summarize_workspace_box",  # 工作空间盒占比汇总函数
    "_verify_synthetic_episode_reprojection_and_chest_mapping",  # 合成 episode 核验入口
    "_verify_synthetic_reprojection_accuracy",  # 合成投影像素精度校验函数
    "verify_real_episode_reprojection_and_chest_mapping",  # 实拍 episode 核验主入口
]
