"""Rerun 3D AutoLife 310 逐帧多时间轴、四组曲线标量与三路相机画面 `.rrd` 记录器（100% 纯 ASCII）。

Rerun / OpenCV 按需延迟导入，蓝图与静态场景注册委托 ``verification.e2e_sim.rerun_blueprint``。
"""

from __future__ import annotations  # 启用注解延迟求值，避免前向引用报错

import math  # 导入数学库用于角度转弧度计算
from pathlib import Path  # 导入跨平台路径处理类
from typing import Any, Mapping  # 导入通用类型与只读映射协议注解

import numpy as np  # 导入 NumPy 数值数组库

from embodiment_specs import (
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_NECK_JOINTS,
    ArmSide,
    VALID_ARM_SIDES,
    autolife_wrist_to_canonical,
)
from se3_math import as_finite_float, as_finite_int, as_finite_vec
from verification.ascii_json import assert_pure_ascii
from verification.e2e_sim.curve_builder import verify_quat_stream_continuity
from verification.e2e_sim.dataset_episode_loader import DATASET_NATIVE_FPS
from verification.e2e_sim.rerun_blueprint import build_blueprint, log_static_scene
from verification.e2e_sim.urdf_sim_backend import make_autolife_gripper_kinematics
from verification.e2e_sim.video_frame_decoder import decode_lerobot_camera_frames

__all__ = [  # 声明模块对外导出的公共接口列表
    "generate_stage_1_to_5_rerun",  # 端到端 `.rrd` 文件生成主入口
    "log_four_curve_scalars",  # 单帧四组对比曲线标量写入函数
    "log_video_frame",  # 单帧三路相机 JPEG 画面与 HUD 写入函数
]  # 导出列表结束


def log_four_curve_scalars(rr: Any, rec: Any, four_curves: Mapping[str, Any], task_f: int) -> None:  # 写入指定任务帧的四组对比曲线标量
    """按任务帧号记录 Tab 1-3 的 4 组对比曲线标量。"""
    fc_l = four_curves["left"]  # 提取左臂曲线字典
    fc_r = four_curves["right"]  # 提取右臂曲线字典
    fc_hl = four_curves["inter_hand_pika_xyz_m"]  # 提取 Pika 双手相对位置 H_t 序列（m）
    fc_ha = four_curves["inter_hand_autolife_xyz_m"]  # 提取 AutoLife 双手相对位置 H_t 序列（m）

    for ax_i, ax_c in enumerate(("x", "y", "z")):  # 遍历笛卡尔三轴索引 0/1/2 及标签 x/y/z
        # 记录 Tab1 原始 Pika 右手世界系 xyz 位置（m）
        rec.log(f"curves/tab1_raw_xyz/1_raw_pika_R_{ax_c}", rr.Scalars(float(fc_r["raw_pika_world_xyz_m"][task_f, ax_i])))
        # 记录 Tab1 原始 AutoLife 右手基座系 xyz 位置（m）
        rec.log(f"curves/tab1_raw_xyz/2_raw_auto_R_{ax_c}", rr.Scalars(float(fc_r["raw_autolife_base_xyz_m"][task_f, ax_i])))
        rec.log(  # 记录 Tab1 处理后 Pika 右手规范系 E* 位移增量（mm）
            f"curves/tab1_proc_estar_dp/3_proc_pika_R_d{ax_c}",  # 规范系增量曲线实体路径（按轴拆分）
            rr.Scalars(float(fc_r["proc_pika_estar_dp_mm"][task_f, ax_i])),  # 当前任务帧该轴位移标量（mm）
        )  # 结束 Pika E* 位移日志
        rec.log(  # 记录 Tab1 处理后 AutoLife 右手规范系 E* 位移增量（mm）
            f"curves/tab1_proc_estar_dp/4_proc_auto_R_d{ax_c}",  # AutoLife 规范系增量实体路径
            rr.Scalars(float(fc_r["proc_autolife_estar_dp_mm"][task_f, ax_i])),  # 当前任务帧该轴位移标量（mm）
        )  # 结束 AutoLife E* 位移日志
        # 记录 Tab3 处理后 Pika 右手在基座系 B 的 xyz 坐标（m）
        rec.log(f"curves/tab3_proc_base_xyz/3_proc_pika_R_{ax_c}", rr.Scalars(float(fc_r["proc_pika_base_xyz_m"][task_f, ax_i])))
        rec.log(  # 记录 Tab3 处理后 AutoLife 右手在基座系 B 的 xyz 坐标（m）
            f"curves/tab3_proc_base_xyz/4_proc_auto_R_{ax_c}",  # AutoLife 基座系坐标实体路径
            rr.Scalars(float(fc_r["proc_autolife_base_xyz_m"][task_f, ax_i])),  # 当前任务帧该轴位置标量（m）
        )  # 结束 AutoLife 基座系坐标日志
        rec.log(f"curves/tab3_proc_inter_hand/3_proc_pika_H_{ax_c}", rr.Scalars(float(fc_hl[task_f, ax_i])))  # 记录 Pika 双手相对位置分量（m）
        rec.log(f"curves/tab3_proc_inter_hand/4_proc_auto_H_{ax_c}", rr.Scalars(float(fc_ha[task_f, ax_i])))  # 记录 AutoLife 双手相对位置分量（m）

    rec.log("curves/tab1_raw_gripper/1_raw_pika_L_mm", rr.Scalars(float(fc_l["raw_pika_gripper_mm"][task_f])))  # 原始 Pika 左夹爪开距（mm）
    rec.log("curves/tab1_raw_gripper/1_raw_pika_R_mm", rr.Scalars(float(fc_r["raw_pika_gripper_mm"][task_f])))  # 原始 Pika 右夹爪开距（mm）
    rec.log("curves/tab1_raw_gripper/2_raw_auto_L_deg", rr.Scalars(float(fc_l["raw_autolife_motor_deg"][task_f])))  # 原始 AutoLife 左夹爪电机角（deg）
    rec.log("curves/tab1_raw_gripper/2_raw_auto_R_deg", rr.Scalars(float(fc_r["raw_autolife_motor_deg"][task_f])))  # 原始 AutoLife 右夹爪电机角（deg）

    rec.log("curves/tab1_proc_gripper/3_proc_pika_L_g01", rr.Scalars(float(fc_l["proc_pika_gripper_01"][task_f])))  # 归一化 Pika 左夹爪开合度 [0, 1]
    rec.log("curves/tab1_proc_gripper/4_proc_auto_L_g01", rr.Scalars(float(fc_l["proc_autolife_gripper_01"][task_f])))  # 归一化 AutoLife 左夹爪开合度 [0, 1]
    rec.log("curves/tab1_proc_gripper/3_proc_pika_R_g01", rr.Scalars(float(fc_r["proc_pika_gripper_01"][task_f])))  # 归一化 Pika 右夹爪开合度 [0, 1]
    rec.log("curves/tab1_proc_gripper/4_proc_auto_R_g01", rr.Scalars(float(fc_r["proc_autolife_gripper_01"][task_f])))  # 归一化 AutoLife 右夹爪开合度 [0, 1]

    rec.log("curves/tab2_raw_local_dp/1_raw_pika_R_dy", rr.Scalars(float(fc_r["raw_pika_local_dp_mm"][task_f, 1])))  # 原始 Pika 右手本地系 dY（mm）
    rec.log("curves/tab2_raw_local_dp/1_raw_pika_R_dz", rr.Scalars(float(fc_r["raw_pika_local_dp_mm"][task_f, 2])))  # 原始 Pika 右手本地系 dZ（mm）
    rec.log("curves/tab2_raw_local_dp/2_raw_auto_R_dy", rr.Scalars(float(fc_r["raw_autolife_wrist_dp_mm"][task_f, 1])))  # 原始 AutoLife 右腕系 dY（mm）
    rec.log("curves/tab2_raw_local_dp/2_raw_auto_R_dz", rr.Scalars(float(fc_r["raw_autolife_wrist_dp_mm"][task_f, 2])))  # 原始 AutoLife 右腕系 dZ（mm）

    rec.log("curves/tab2_raw_local_dr/1_raw_pika_R_dp", rr.Scalars(float(fc_r["raw_pika_local_dr_deg"][task_f, 1])))  # 原始 Pika 右手本地系 pitch 增量（deg）
    rec.log("curves/tab2_raw_local_dr/1_raw_pika_R_dy", rr.Scalars(float(fc_r["raw_pika_local_dr_deg"][task_f, 2])))  # 原始 Pika 右手本地系 yaw 增量（deg）
    rec.log("curves/tab2_raw_local_dr/2_raw_auto_R_dp", rr.Scalars(float(fc_r["raw_autolife_wrist_dr_deg"][task_f, 1])))  # 原始 AutoLife 右腕系 pitch 增量（deg）
    rec.log("curves/tab2_raw_local_dr/2_raw_auto_R_dy", rr.Scalars(float(fc_r["raw_autolife_wrist_dr_deg"][task_f, 2])))  # 原始 AutoLife 右腕系 yaw 增量（deg）

    rec.log("curves/tab2_proc_estar_dr/3_proc_pika_R_dp", rr.Scalars(float(fc_r["proc_pika_estar_dr_deg"][task_f, 1])))  # 处理后 Pika E* 右手 pitch 增量（deg）
    rec.log("curves/tab2_proc_estar_dr/3_proc_pika_R_dy", rr.Scalars(float(fc_r["proc_pika_estar_dr_deg"][task_f, 2])))  # 处理后 Pika E* 右手 yaw 增量（deg）
    rec.log("curves/tab2_proc_estar_dr/4_proc_auto_R_dp", rr.Scalars(float(fc_r["proc_autolife_estar_dr_deg"][task_f, 1])))  # 处理后 AutoLife E* 右手 pitch 增量（deg）
    rec.log("curves/tab2_proc_estar_dr/4_proc_auto_R_dy", rr.Scalars(float(fc_r["proc_autolife_estar_dr_deg"][task_f, 2])))  # 处理后 AutoLife E* 右手 yaw 增量（deg）

    for ax_i, ax_c in enumerate(("r", "p", "y")):  # 遍历基座系欧拉角 roll/pitch/yaw 分量索引
        # 记录 Tab3 左臂 Pika 在基座系 B 的 RPY 角度（deg）
        rec.log(f"curves/tab3_proc_base_rpy_l/3_pika_{ax_c}", rr.Scalars(float(fc_l["proc_pika_base_rpy_deg"][task_f, ax_i])))
        rec.log(  # 记录 Tab3 左臂 AutoLife 在基座系 B 的 RPY 角度（deg）
            f"curves/tab3_proc_base_rpy_l/4_auto_{ax_c}",  # 左臂 AutoLife RPY 实体路径
            rr.Scalars(float(fc_l["proc_autolife_base_rpy_deg"][task_f, ax_i])),  # 当前帧角度标量（deg）
        )  # 结束左臂 AutoLife RPY 日志
        # 记录 Tab3 右臂 Pika 在基座系 B 的 RPY 角度（deg）
        rec.log(f"curves/tab3_proc_base_rpy_r/3_pika_{ax_c}", rr.Scalars(float(fc_r["proc_pika_base_rpy_deg"][task_f, ax_i])))
        rec.log(  # 记录 Tab3 右臂 AutoLife 在基座系 B 的 RPY 角度（deg）
            f"curves/tab3_proc_base_rpy_r/4_auto_{ax_c}",  # 右臂 AutoLife RPY 实体路径
            rr.Scalars(float(fc_r["proc_autolife_base_rpy_deg"][task_f, ax_i])),  # 当前帧角度标量（deg）
        )  # 结束右臂 AutoLife RPY 日志


def log_video_frame(  # 绘制头部 HUD 叠加文字并记录三路相机 JPEG 压缩画面
    rr: Any,  # Rerun 模块对象
    cv2: Any,  # OpenCV 模块对象
    rec: Any,  # Rerun RecordingStream 实例
    *,  # 强制业务状态参数以关键字传递
    g_id: int,  # 当前帧在数据集中的全局帧 ID
    head_imgs: Mapping[int, np.ndarray],  # 预解码的头部相机 BGR 图像字典（按全局帧 ID 索引）
    lw_imgs: Mapping[int, np.ndarray],  # 预解码的左腕相机 BGR 图像字典
    rw_imgs: Mapping[int, np.ndarray],  # 预解码的右腕相机 BGR 图像字典
    fs: Mapping[str, Any],  # 当前仿真帧双臂状态字典
    preroll_only_mode: bool,  # 是否处于纯预热/预热中止模式
    idx_f: int,  # 当前帧在完整 frame_states 中的索引
    n_prep: int,  # 预热阶段总步数
    ds_time_s: float,  # 当前帧对应的数据集时间轴秒数（预热期为负）
    vid_task_idx: int,  # 当前视频画面对应的任务帧索引
    k_exec: int,  # 每个动作块执行步数 k（用于推算 chunk 编号）
    jq_val: int,  # 头部画面 JPEG 压缩质量 [1, 100]
    video_counts: dict[str, int],  # 各路相机实际写入帧数计数器（原地累加）
) -> None:  # 无返回值，直接写流并更新 video_counts
    """绘制纯 ASCII HUD 并记录三路相机 JPEG 画面。"""
    if g_id in head_imgs:  # 仅当头部帧已成功解码时绘制 HUD 并编码写入
        canvas = head_imgs[g_id].copy()  # 复制图像帧避免原地修改缓存图污染后续复用
        if preroll_only_mode or idx_f < n_prep:  # 预热期或预热中止模式展示 PRE-ROLL 倒计时 HUD
            hud = assert_pure_ascii(  # 校验 HUD 文本为纯 ASCII，防止 cv2.putText 显示问号
                f"PRE-ROLL {idx_f:02d}/{n_prep:02d} ({ds_time_s:+4.1f}s) -> EP0 | "  # 预热步进度与距 EP0 的负时间（s）
                f"L:{fs['left']['motor_deg']:5.1f}deg ({fs['left']['gap_cm']:.1f}cm) "  # 左夹爪电机角（deg）与指间开距（cm）
                f"R:{fs['right']['motor_deg']:5.1f}deg ({fs['right']['gap_cm']:.1f}cm)",  # 右夹爪电机角（deg）与指间开距（cm）
                "video_hud",  # 断言报错上下文标签
            )  # 结束预热 HUD 构造
        else:  # 正式任务阶段展示任务帧号、时间（s）与动作块编号 HUD
            chunk_no = max(0, (vid_task_idx - 1) // k_exec) if vid_task_idx > 0 else 0  # 第 0 帧归属 C00，其余按 k_exec 划分动作块号
            hud = assert_pure_ascii(  # 校验任务阶段 HUD 文本为纯 ASCII
                f"TASK F{vid_task_idx:03d} ({vid_task_idx / DATASET_NATIVE_FPS:4.1f}s) C{chunk_no:02d} | "  # 任务帧号、原生帧率折算时间与块号
                f"L:{fs['left']['motor_deg']:5.1f}deg ({fs['left']['gap_cm']:.1f}cm) "  # 左夹爪状态读数
                f"R:{fs['right']['motor_deg']:5.1f}deg ({fs['right']['gap_cm']:.1f}cm)",  # 右夹爪状态读数
                "video_hud",  # 断言报错上下文标签
            )  # 结束任务 HUD 构造
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (18, 22, 30), -1)  # 在画面顶部绘制 28px 高深色实心状态栏底条
        cv2.putText(canvas, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 246, 252), 1, cv2.LINE_AA)  # 以抗锯齿浅色字体叠加 HUD 文本
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, jq_val])  # 按指定质量压缩头部图像为 JPEG 字节缓冲
        if ok:  # 仅在编码成功时记录并递增计数
            rec.log("video/head_rgb", rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"))  # 写入头部相机 JPEG 流
            video_counts["head"] += 1  # 累加头部相机写入帧数

    wrist_q = max(1, min(jq_val, jq_val - 6)) if jq_val > 6 else jq_val  # 腕部低清画面质量略降 6 点以节省 `.rrd` 体积
    for cam_tag, imgs_dict, ent in (  # 遍历左右两路腕部相机字典与 Rerun 实体路径
        ("left_wrist", lw_imgs, "video/left_wrist_rgb"),  # 左腕相机配置
        ("right_wrist", rw_imgs, "video/right_wrist_rgb"),  # 右腕相机配置
    ):  # 结束腕部相机元组
        if g_id in imgs_dict:  # 该全局帧存在对应腕部画面时编码记录
            ok, buf = cv2.imencode(".jpg", imgs_dict[g_id], [cv2.IMWRITE_JPEG_QUALITY, wrist_q])  # 按 wrist_q 压缩腕部画面为 JPEG
            if ok:  # 编码成功则写入流并累加对应计数
                rec.log(ent, rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"))  # 写入腕部相机 JPEG 流
                video_counts[cam_tag] += 1  # 累加该腕部相机写入帧数


def generate_stage_1_to_5_rerun(  # 生成 AutoLife 310 端到端 3D 动画、指标、四组曲线与视频 `.rrd` 文件
    out_rrd: Path | str,  # 目标 `.rrd` 文件输出路径
    trace: Mapping[str, Any],  # Stage 1->5 闭环仿真产出的追踪数据字典
    *,  # 强制采样与视频参数使用关键字传入
    stride: int = 2,  # 帧抽样步长（>=1），首尾关键帧保留
    include_video: bool = True,  # 是否解码并内嵌三路相机视频画面
    jpeg_quality: int = 78,  # 头部相机 JPEG 编码质量 [1, 100]
) -> dict[str, Any]:  # 返回 `.rrd` 路径、抽样帧数、动画关节与文件大小（MB）等摘要
    """生成 AutoLife 310 全臂+夹爪 3D 验证台与 4 组曲线多标签页对比（100% 纯 ASCII，零告警）。"""
    import cv2  # 延迟导入 OpenCV，避免无可视化需求时引入重型原生依赖
    import rerun as rr  # 延迟导入 Rerun SDK
    import rerun.blueprint as rrb  # 延迟导入 Rerun 布局蓝图模块

    st_val = as_finite_int(stride, "stride", min_val=1)
    jq_val = as_finite_int(jpeg_quality, "jpeg_quality", min_val=1, max_val=100)
    if not isinstance(include_video, bool):
        raise TypeError(f"include_video must be bool, got {type(include_video).__name__}")

    up = Path(trace["urdf_path"]).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    nk = as_finite_vec(trace["neck_deg"], 3, "neck_deg")
    raw_extra = trace.get("extra_joints_deg")
    extra_joints_deg: dict[str, float] = {}
    if raw_extra is not None:
        if not isinstance(raw_extra, Mapping):
            raise ValueError("extra_joints_deg in trace must be a mapping.")
        allowed_body = set(AUTOLIFE_LEG_WAIST_JOINTS)
        for jname, jval in raw_extra.items():
            jn = str(jname)
            if jn not in allowed_body:
                raise ValueError(
                    f"extra_joints_deg in trace only permits revolute leg/waist joints {AUTOLIFE_LEG_WAIST_JOINTS}, got {jn!r}."
                )
            extra_joints_deg[jn] = as_finite_float(jval, f"extra_joints_deg[{jn!r}]")

    T_B_C = np.asarray(trace["head_camera_pose"], dtype=np.float64)
    ws_min = np.asarray(trace["ws_min_m"], dtype=np.float64)
    ws_max = np.asarray(trace["ws_max_m"], dtype=np.float64)
    frame_states: list[dict[str, Any]] = trace["frame_states"]
    pub_eef: list[dict[str, list[float]]] = trace["published_eef_commands"]
    arm_joint_names: dict[ArmSide, tuple[str, ...]] = trace["arm_joint_names"]
    ref_name = str(trace["reference"])
    control_hz = float(trace["control_hz"])
    k_exec = int(trace["k_exec"])
    n_prep = as_finite_int(trace.get("preroll_steps", 0), "preroll_steps", min_val=0)
    raw_preroll_aborted = trace.get("preroll_aborted", False)  # 读取预热阶段是否中止标志
    if not isinstance(raw_preroll_aborted, bool):  # 严格限定 preroll_aborted 必须为原生 bool
        raise TypeError(  # 防止 truthy 字符串或整数被误判为中止标志
            f"trace['preroll_aborted'] must be strict bool, got {type(raw_preroll_aborted).__name__}: {raw_preroll_aborted!r}"
        )  # 结束类型异常构造
    preroll_aborted_flag = raw_preroll_aborted  # 保存通过校验的预热中止布尔标志
    if len(frame_states) < 1:  # 至少需要 1 帧状态才能生成有效时间轴与 `.rrd`
        raise ValueError("frame_states must contain at least 1 frame.")  # 抛出空轨迹异常
    if not preroll_aborted_flag and n_prep >= len(frame_states):  # 非预热中止情况下必须存在至少 1 帧正式任务帧
        raise ValueError(f"preroll_steps={n_prep} must be < len(frame_states)={len(frame_states)}.")  # 抛出帧数越界异常

    global_indices = np.asarray(trace["global_indices"], dtype=np.int64)  # 读取任务帧对应的原始数据集全局帧号数组
    dataset_dir: Path | None = trace.get("dataset_dir")  # 读取可选的数据集根目录路径（用于解码视频）
    four_curves: Mapping[str, Any] = trace["four_curves"]  # 读取四组对比曲线字典
    q_cont = trace.get("quat_continuity") or verify_quat_stream_continuity(pub_eef)  # 复用或现场补算四元数连续性与翻转数

    out_path = Path(out_rrd).resolve()  # 解析目标 `.rrd` 绝对输出路径
    out_path.parent.mkdir(parents=True, exist_ok=True)  # 递归创建缺失的输出父目录

    n_states = len(frame_states)  # 统计总状态帧数（预热帧 + 任务帧）
    preroll_only_mode = preroll_aborted_flag or n_prep >= n_states  # 判断是否仅含预热阶段（中止或全部帧都在预热内）
    if preroll_only_mode:  # 纯预热模式按 stride 抽样并确保保留最后一帧
        prep_sample_idx = list(range(0, n_states, st_val))  # 等步长抽取预热帧索引
        if prep_sample_idx[-1] != n_states - 1:  # 若步长未命中末帧则显式补齐
            prep_sample_idx.append(n_states - 1)  # 追加最后一帧索引
        task_local_idx: list[int] = []  # 无正式任务帧
        sample_idx = prep_sample_idx  # 最终记录序列仅含预热帧
    else:  # 正常模式分别抽样预热段与正式任务段，并保留任务末帧
        n_task_states = n_states - n_prep  # 计算正式任务帧总数
        prep_sample_idx = list(range(0, n_prep, st_val)) if n_prep > 0 else []  # 有预热时按 stride 抽取预热帧
        task_local_idx = list(range(0, n_task_states, st_val))  # 按 stride 抽取任务局部帧索引
        if task_local_idx[-1] != n_task_states - 1:  # 确保任务段最后一帧完整记录
            task_local_idx.append(n_task_states - 1)  # 追加任务段末帧索引
        sample_idx = prep_sample_idx + [n_prep + k for k in task_local_idx]  # 拼装全局状态抽样索引序列

    has_video = bool(include_video and dataset_dir is not None and (dataset_dir / "videos").is_dir())  # 仅在允许视频且 videos 目录存在时尝试解码
    head_imgs: dict[int, np.ndarray] = {}  # 初始化头部相机帧缓存
    lw_imgs: dict[int, np.ndarray] = {}  # 初始化左腕相机帧缓存
    rw_imgs: dict[int, np.ndarray] = {}  # 初始化右腕相机帧缓存
    if has_video and dataset_dir is not None:  # 批量解码抽样帧实际用到的三路相机画面
        g_list = sorted(  # 去重并排序需要解码的数据集全局帧 ID（预热帧统一映射到第 0 任务帧）
            {int(global_indices[max(0, i - n_prep)]) for i in sample_idx if max(0, i - n_prep) < len(global_indices)}
        )  # 完成待解码全局帧列表构建
        head_imgs = decode_lerobot_camera_frames(dataset_dir, "base_0_rgb", g_list, resize_wh=(640, 480))  # 解码并缩放头部画面至 640x480
        lw_imgs = decode_lerobot_camera_frames(dataset_dir, "left_wrist_0_rgb", g_list, resize_wh=(320, 240))  # 解码并缩放左腕画面至 320x240
        rw_imgs = decode_lerobot_camera_frames(dataset_dir, "right_wrist_0_rgb", g_list, resize_wh=(320, 240))  # 解码并缩放右腕画面至 320x240
        has_video = len(head_imgs) > 0  # 若头部视频未成功解出任何帧则降级为无视频布局

    bp = build_blueprint(  # 构建多标签页 Rerun 视图蓝图（3D 场景 + 曲线 + 可选视频）
        rrb,  # Rerun 蓝图模块
        ref_name=ref_name,  # 规范系参考名（显示于视图标题）
        flips_l=int(q_cont["left"]["sign_flips"]),  # 左臂四元数符号翻转计数
        flips_r=int(q_cont["right"]["sign_flips"]),  # 右臂四元数符号翻转计数
        has_video=has_video,  # 是否挂载三路视频面板
    )  # 结束蓝图构建
    rec = rr.RecordingStream("stage_1_to_5_e2e_autolife")  # 创建命名 Rerun 记录流
    rec.save(out_path, default_blueprint=bp)  # 绑定 `.rrd` 落盘路径与默认布局蓝图

    urdf_tree = rr.urdf.UrdfTree.from_file_path(up, entity_path_prefix="autolife", frame_prefix="autolife/")
    log_static_scene(rr, rec, urdf_tree, T_B_C, ws_min, ws_max)
    gripper_kin = make_autolife_gripper_kinematics(up)

    tip_trails: dict[ArmSide, list[list[float]]] = {"left": [], "right": []}  # 累积双臂规范系 E* 指尖轨迹点（m）
    wrist_trails: dict[ArmSide, list[list[float]]] = {"left": [], "right": []}  # 累积双臂腕部原点轨迹点（m）
    video_counts = {"head": 0, "left_wrist": 0, "right_wrist": 0}  # 统计各路相机写入帧数
    urdf_joints_logged: set[str] = set()  # 记录实际写入过关节变换的 URDF 关节名集合
    fc_n = int(four_curves["n_frames"])  # 读取四组曲线总帧数用于越界保护

    for seq_i, idx_f in enumerate(sample_idx):  # 逐抽样帧推进三条时间轴并记录状态
        rec.set_time("frame", sequence=seq_i)  # 设置离散抽样帧序时间轴
        if preroll_only_mode:  # 纯预热模式使用负相对秒数指向目标 EP0 起点
            ds_time_s = -float(max(n_prep, n_states) - idx_f) / control_hz  # 按控制频率换算预热倒计时（s）
        elif idx_f < n_prep:  # 正常模式的预热段同样采用负秒数表示
            ds_time_s = -float(n_prep - idx_f) / control_hz  # 距任务起点 0 s 的剩余预热时长（s）
        else:  # 正式任务段按数据集原生 FPS 计算非负时间（s）
            ds_time_s = float(idx_f - n_prep) / DATASET_NATIVE_FPS  # 任务帧号换算为数据集秒数
        rec.set_time("dataset_time_s", duration=ds_time_s)  # 写入数据集语义时间轴（s）
        rec.set_time("sim_time_s", duration=float(idx_f) / control_hz)  # 写入单调仿真控制时间轴（s）
        fs = frame_states[idx_f]  # 取出当前抽样帧的完整双臂状态字典

        if seq_i == 0:  # 仅在首帧一次性写入非零的固定腿/腰与颈部关节变换
            for jname in sorted(extra_joints_deg):  # 按字典序遍历额外腿/腰关节保证输出确定性
                ang_deg = extra_joints_deg[jname]  # 读取关节角度（deg）
                if abs(ang_deg) > 1e-12:  # 忽略接近零的静止关节以减少冗余日志
                    rec.log(  # 计算并写入该腿/腰关节的 URDF 局部变换
                        f"autolife/anim_joints/{jname}",  # 关节动画实体路径
                        urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(ang_deg), clamp=False),  # deg 转 rad 计算变换（不二次截断）
                    )  # 结束腿/腰关节变换记录
                    urdf_joints_logged.add(jname)  # 记入已驱动关节集合
            for jname, ang_deg in zip(AUTOLIFE_NECK_JOINTS, nk):  # 遍历 3 个颈部关节及其设定角度（deg）
                if abs(float(ang_deg)) > 1e-12:  # 忽略接近零的颈部偏转角
                    rec.log(  # 计算并写入颈部关节变换
                        f"autolife/anim_joints/{jname}",  # 颈部关节动画实体路径
                        urdf_tree.get_joint_by_name(jname).compute_transform(math.radians(float(ang_deg)), clamp=False),  # deg 转 rad 计算变换
                    )  # 结束颈部关节变换记录
                    urdf_joints_logged.add(jname)  # 记入已驱动关节集合

        for side in VALID_ARM_SIDES:  # 分别处理左臂（"left"）与右臂（"right"）
            sd = fs[side]  # 读取当前手臂在本帧的运动学与夹爪状态
            for jname, qv in zip(arm_joint_names[side], np.asarray(sd["q_rad"], dtype=np.float64)):  # 遍历 7 个手臂关节及其弧度角
                rec.log(  # 写入单手臂关节的 3D URDF 变换
                    f"autolife/anim_joints/{jname}",  # 手臂关节动画实体路径
                    urdf_tree.get_joint_by_name(jname).compute_transform(float(qv), clamp=False),  # 直接使用 IK 弧度角 qv
                )  # 结束手臂关节变换记录
                urdf_joints_logged.add(jname)  # 记入已驱动关节集合

            for jname, qv in gripper_kin.expand_mimic_joints_rad(
                side, math.radians(float(sd["urdf_gripper_deg"]))
            ).items():
                rec.log(
                    f"autolife/anim_joints/{jname}",
                    urdf_tree.get_joint_by_name(jname).compute_transform(float(qv), clamp=False),
                )
                urdf_joints_logged.add(jname)

            T_w = np.asarray(sd["T_wrist"], dtype=np.float64)  # 读取腕部 4x4 位姿矩阵（基座系 B）
            T_e = autolife_wrist_to_canonical(T_w, side, reference=ref_name)  # 将腕部位姿转换至规范末端系 E*
            p_e, R_e = T_e[:3, 3], T_e[:3, :3]  # 拆出规范系 E* 原点位置（m）与 3x3 旋转矩阵
            cap_ch = side[0].upper()  # 取侧别首字母大写（"L" 或 "R"）用于坐标轴标签
            rec.log(  # 在 3D 场景绘制长度 7.5 cm 的规范系 E* 三轴箭头（红X/绿Y/蓝Z）
                f"autolife/e_star/{side}_axes",  # 规范系三轴箭头实体路径
                rr.Arrows3D(  # 构造 3D 矢量箭头图元
                    origins=[p_e.tolist()] * 3,  # 三轴共享 E* 原点坐标（m）
                    vectors=[(R_e[:, 0] * 0.075).tolist(), (R_e[:, 1] * 0.075).tolist(), (R_e[:, 2] * 0.075).tolist()],  # 各轴单位列向量缩放至 0.075 m
                    colors=[[255, 50, 50], [45, 235, 80], [50, 140, 255]],  # RGB 经典轴色：+X红、+Y绿、+Z蓝
                    labels=[  # 校验三个轴标签均为纯 ASCII
                        assert_pure_ascii(f"{cap_ch}_E*+X"),  # +X 轴标签
                        assert_pure_ascii(f"{cap_ch}_E*+Y"),  # +Y 轴标签
                        assert_pure_ascii(f"{cap_ch}_E*+Z"),  # +Z 轴标签
                    ],  # 结束标签列表
                    radii=0.003,  # 箭头杆半径 3 mm
                ),  # 结束 Arrows3D 构造
            )  # 结束规范系坐标轴日志
            tip_trails[side].append(p_e.tolist())  # 追加当前帧 E* 指尖位置（m）到历史轨迹
            wrist_trails[side].append(T_w[:3, 3].tolist())  # 追加当前帧腕部原点位置（m）到历史轨迹
            if len(tip_trails[side]) >= 2:  # 至少两个点才能构成可见折线轨迹
                rec.log(  # 记录规范系 E* 指尖累计运动轨迹
                    f"autolife/trails/{side}_fingertip_trail",  # 指尖轨迹实体路径
                    rr.LineStrips3D(  # 构造 3D 折线图元
                        strips=[tip_trails[side]],  # 传入累计指尖折线顶点列表
                        colors=[[55, 235, 110] if side == "left" else [235, 85, 235]],  # 左绿、右品红区分双臂指尖轨迹
                        radii=[0.0032],  # 折线管半径 3.2 mm
                    ),  # 结束指尖 LineStrips3D 构造
                )  # 结束指尖轨迹日志
                rec.log(  # 记录腕部原点累计运动轨迹
                    f"autolife/trails/{side}_wrist_trail",  # 腕部轨迹实体路径
                    rr.LineStrips3D(  # 构造 3D 折线图元
                        strips=[wrist_trails[side]],  # 传入累计腕部折线顶点列表
                        colors=[[40, 210, 245] if side == "left" else [255, 155, 50]],  # 左青、右橙区分双臂腕部轨迹
                        radii=[0.0020],  # 折线管半径 2.0 mm（细于指尖轨迹）
                    ),  # 结束腕部 LineStrips3D 构造
                )  # 结束腕部轨迹日志

            if idx_f == 0 or not pub_eef:  # 第 0 初始帧或无发布指令时读取当前状态四元数
                q_cmd = np.asarray(sd["quat_xyzw"], dtype=np.float64)  # 取仿真状态四元数（xyzw）
            else:  # 其余帧读取对应的已发布 ROS2 指令四元数（frame k 对应 cmd k-1）
                q_cmd = np.asarray(pub_eef[min(idx_f - 1, len(pub_eef) - 1)][f"quat_{side}_in_robot"], dtype=np.float64)
            rec.log(f"metrics/quat_{side}/qx", rr.Scalars(float(q_cmd[0])))  # 记录指令四元数 qx 分量
            rec.log(f"metrics/quat_{side}/qy", rr.Scalars(float(q_cmd[1])))  # 记录指令四元数 qy 分量
            rec.log(f"metrics/quat_{side}/qz", rr.Scalars(float(q_cmd[2])))  # 记录指令四元数 qz 分量
            rec.log(f"metrics/quat_{side}/qw", rr.Scalars(float(q_cmd[3])))  # 记录指令四元数 qw 分量
            rec.log(f"metrics/gripper_motor_deg/{side}", rr.Scalars(float(sd["motor_deg"])))  # 记录夹爪电机角度指标（deg）
            rec.log(f"metrics/ik_err_mm/{side}", rr.Scalars(float(sd["pos_err_mm"])))  # 记录 7DoF IK 位置跟踪误差（mm）

        if (not preroll_only_mode) and idx_f >= n_prep:  # 仅在进入正式任务段后写入四组对比曲线标量
            task_f = idx_f - n_prep  # 换算任务局部帧号
            if task_f < fc_n:  # 防御性边界检查避免索引越过 curves 长度
                log_four_curve_scalars(rr, rec, four_curves, task_f)  # 写入 Tab 1-3 全部对比标量

        vid_task_idx = 0 if preroll_only_mode else max(0, idx_f - n_prep)  # 预热期固定映射至第 0 任务帧画面
        if has_video and vid_task_idx < len(global_indices):  # 有可用视频且未越界时编码写入三路画面
            log_video_frame(  # 绘制头部 HUD 并记录三路相机 JPEG
                rr,  # Rerun 模块
                cv2,  # OpenCV 模块
                rec,  # Rerun 记录流
                g_id=int(global_indices[vid_task_idx]),  # 当前帧对应的原始数据集全局帧 ID
                head_imgs=head_imgs,  # 头部相机预解码字典
                lw_imgs=lw_imgs,  # 左腕相机预解码字典
                rw_imgs=rw_imgs,  # 右腕相机预解码字典
                fs=fs,  # 当前帧双臂状态（供 HUD 读取夹爪数据）
                preroll_only_mode=preroll_only_mode,  # 纯预热模式标记
                idx_f=idx_f,  # 完整轨迹帧号
                n_prep=n_prep,  # 预热总步数
                ds_time_s=ds_time_s,  # 数据集时间轴秒数
                vid_task_idx=vid_task_idx,  # 视频任务帧号
                k_exec=k_exec,  # 动作块执行步数 k
                jq_val=jq_val,  # 头部 JPEG 质量
                video_counts=video_counts,  # 原地累加各相机帧计数
            )  # 结束单帧视频日志调用

    rec.flush()  # 强制刷盘确保所有异步消息写入 `.rrd` 文件
    rec.disconnect()  # 关闭记录流并释放文件句柄
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)  # 计算输出文件体积（MiB，按 1024^2 字节换算）
    return {  # 返回本次 `.rrd` 生成结果摘要字典
        "rrd_path": str(out_path),  # 输出 `.rrd` 绝对路径字符串
        "stride": st_val,  # 实际采用的帧抽样步长
        "preroll_frames_logged": len(prep_sample_idx),  # 实际写入的预热帧数
        "task_frames_logged": len(task_local_idx),  # 实际写入的正式任务帧数
        "frames_logged": len(sample_idx),  # 写入总帧数（预热 + 任务）
        "animated_urdf_joints_count": len(urdf_joints_logged),  # 被动画驱动过的唯一 URDF 关节总数
        "animated_urdf_joints": sorted(urdf_joints_logged),  # 已驱动 URDF 关节名排序列表
        "video_frames_logged": video_counts,  # 三路相机各自写入帧数字典
        "size_mb": round(size_mb, 3),  # 文件体积（MiB，保留 3 位小数）
    }  # 结束返回摘要构造
