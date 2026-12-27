"""Stage 2.1 可视化：头摄 2D 规范三轴投影绘制与 AutoLife/Pika Rerun 3D 验证台生成。"""

from __future__ import annotations  # 启用延迟求值类型注解，兼容前向引用

import json  # 读写相机内参与过滤计划等 JSON 配置
import math  # 提供角度弧度转换与正弦函数
from pathlib import Path  # 统一处理跨平台文件系统路径
from typing import Any  # 为返回的汇总字典提供泛型值类型

import numpy as np  # 执行齐次变换、矩阵乘法与向量运算

from embodiment_specs import (
    AUTOLIFE_R_ROBOT_FROM_E_STAR as R_AUTOLIFE_FROM_CANONICAL,
    ArmSide,
    apply_canonical_delta_rotation,
    autolife_rot_to_canonical,
    pika_rot_to_canonical,
)
from robot_kinematics import load_urdf_kinematics
from se3_math import axis_angle_to_rotmat
from verification.stage_audits.handeye_pika_audit import (  # 复用手眼审计模块中的位姿与计划读取函数
    _load_pose_json,  # 解析单帧 Pika 位姿 JSON 为位置向量与旋转矩阵
    _select_episode_from_plan,  # 从过滤计划 JSON 中定位目标 episode 的记录
)


def _project_points_cv2(pts_cam: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:  # 封装相机系 3D 点到像素平面的畸变投影
    """使用针孔内参 ``K`` 与畸变系数 ``D`` 将相机系 3D 点投影到像素平面 ``(N, 2)``。"""
    import cv2  # 延迟导入 OpenCV，避免非可视化路径强依赖图形库

    pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 1, 3)  # 按 projectPoints 要求整理为 float64 的 (N, 1, 3) 形状
    img_pts, _ = cv2.projectPoints(  # 执行含畸变针孔投影，忽略雅可比输出
        pts,  # 输入点已处于相机光学坐标系下
        np.zeros(3, dtype=np.float64),  # 旋转向量置零表示无额外外参旋转
        np.zeros(3, dtype=np.float64),  # 平移向量置零表示无额外外参平移
        np.asarray(K, dtype=np.float64),  # 3×3 相机针孔内参矩阵 K（单位：像素）
        np.asarray(D, dtype=np.float64),  # 相机镜头畸变系数向量 D
    )
    return img_pts.reshape(-1, 2)  # 压缩中间维返回 (N, 2) 像素坐标数组


# 在头部相机 BGR 图像上叠加左右手 Pika 的规范 E* 三轴投影箭头
def draw_pika_canonical_axes_on_head_rgb(
    img_bgr: np.ndarray,  # 输入头部相机 BGR 彩色图像
    T_world_head: np.ndarray,  # 世界系到头部追踪器的 4×4 齐次变换矩阵
    T_head_cam: np.ndarray,  # 头部追踪器到头摄光学系的 4×4 手眼外参矩阵
    K: np.ndarray,  # 头部相机 3×3 内参矩阵 K
    D: np.ndarray,  # 头部相机畸变系数 D
    poses_world: dict[ArmSide, tuple[np.ndarray, np.ndarray]],  # 左右臂在世界系下的 (位置, 旋转) 字典
    *,
    axis_len_m: float = 0.10,  # 投影坐标轴物理长度（默认 0.10 m）
) -> np.ndarray:
    """在头部 RGB 画面上绘制左右手 Pika 规范朝向三轴（红 +X 前 / 绿 +Y 左 / 蓝 +Z 上）。"""
    import cv2  # 延迟导入 OpenCV 执行绘图

    canvas = img_bgr.copy()  # 复制原图作为画布，避免原地修改调用方图像
    T_cam_world = np.linalg.inv(T_world_head @ T_head_cam)  # 链式合成世界到相机外参并求逆得到 T_{cam <- world}
    R_cw = T_cam_world[:3, :3]  # 提取世界系到相机系的 3×3 旋转块
    t_cw = T_cam_world[:3, 3]  # 提取世界系到相机系的 3D 平移向量

    axis_colors = [  # 定义规范三轴对应的 OpenCV BGR 颜色与轴标签
        ((0, 0, 255), "+X"),  # 红色表示规范 +X 前向轴
        ((0, 220, 0), "+Y"),  # 绿色表示规范 +Y 左向轴
        ((255, 80, 0), "+Z"),  # 蓝色表示规范 +Z 上向轴
    ]
    for side, (p_w, R_wp) in poses_world.items():  # 遍历左右臂世界位姿分别投影绘制
        R_we = pika_rot_to_canonical(R_wp, side=side)  # 将 Pika 追踪器旋转转到规范夹爪系 E*
        o_c = R_cw @ p_w + t_cw  # 将夹爪原点变换到头部相机光学坐标系
        if o_c[2] <= 0.05:  # 原点深度不超过 5 cm 时跳过，防止位于相机后方或过近
            continue  # 跳过当前手臂绘制
        pts_c = np.vstack(  # 按 [原点, +X端点, +Y端点, +Z端点] 堆叠 4 个相机系 3D 点
            [
                o_c,  # 第 0 点为规范系原点
                o_c + axis_len_m * (R_cw @ R_we[:, 0]),  # +X 轴端点（前向）
                o_c + axis_len_m * (R_cw @ R_we[:, 1]),  # +Y 轴端点（左向）
                o_c + axis_len_m * (R_cw @ R_we[:, 2]),  # +Z 轴端点（上向）
            ]
        )
        if np.any(pts_c[:, 2] <= 0.02):  # 任一端点深度不超过 2 cm 时跳过，避免透视畸变翻转
            continue  # 跳过当前手臂绘制
        uv = _project_points_cv2(pts_c, K, D)  # 将 4 个 3D 点投影到图像像素坐标
        po = (int(round(uv[0, 0])), int(round(uv[0, 1])))  # 四舍五入得到原点整数像素坐标
        tag = "L" if side == "left" else "R"  # 构造左右手简写标签
        cv2.circle(canvas, po, 5, (0, 255, 255), -1)  # 用黄色实心圆（半径 5 px）标记夹爪原点
        # 在原点右上偏移 6 px 处标注 L/R 标识
        cv2.putText(canvas, tag, (po[0] + 6, po[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        for k, (bgr, ax_lbl) in enumerate(axis_colors, start=1):  # 依次绘制下标 1/2/3 对应的三个正交轴
            pe = (int(round(uv[k, 0])), int(round(uv[k, 1])))  # 四舍五入得到轴端点整数像素坐标
            cv2.arrowedLine(canvas, po, pe, bgr, 3, tipLength=0.22, line_type=cv2.LINE_AA)  # 绘制线宽 3 的抗锯齿箭头
            # 在箭头末端标注如 L+X / R+Z 的轴名
            cv2.putText(canvas, f"{tag}{ax_lbl}", pe, cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 2, cv2.LINE_AA)
    return canvas  # 返回叠加完三轴标注的 BGR 图像副本


# 生成包含 AutoLife URDF 朝向对比与三段 Pika 轨迹验证的 Rerun .rrd 文件
def generate_stage_2_1_rerun(
    urdf_path: Path,  # AutoLife S2 机器人 URDF 模型路径
    episode_dir: Path,  # Pika 数据采集 episode 根目录
    filter_plan_path: Path,  # 三段同步过滤计划 JSON 路径
    extrinsics_yaml: Path,  # 头部追踪器到头摄光学系手眼外参 YAML 路径
    out_rrd_path: Path,  # 输出 Rerun .rrd 录制文件路径
    *,
    pika_stride: int = 3,  # Pika 帧抽样步长（默认每 3 帧取 1 帧）
) -> dict[str, Any]:
    """生成 Stage 2.1 Rerun 3D 可视化文件：AutoLife URDF 朝向对比台 + 全部 3 段 Pika 三轴验证。"""
    import cv2  # 延迟导入 OpenCV 读取与编码 JPEG 图像
    import rerun as rr  # 延迟导入 Rerun 记录库
    import rerun.blueprint as rrb  # 延迟导入 Rerun 布局蓝图模块
    import yaml  # 延迟导入 PyYAML 解析外参文件

    urdf_path = Path(urdf_path).resolve()  # 规范化 URDF 为绝对路径
    episode_dir = Path(episode_dir).resolve()  # 规范化 episode 目录为绝对路径
    out_rrd_path = Path(out_rrd_path).resolve()  # 规范化输出 .rrd 为绝对路径
    out_rrd_path.parent.mkdir(parents=True, exist_ok=True)  # 递归创建输出父目录（若不存在）

    ext = yaml.safe_load(Path(extrinsics_yaml).read_text(encoding="utf-8"))  # 安全解析手眼外参 YAML 配置
    # 提取头盔追踪器到头摄彩色光学系的 4×4 刚体变换矩阵
    T_h_C = np.array(ext["T_tracker_to_camera_h_color_optical"]["matrix_4x4"], dtype=np.float64)
    # 读取头摄内参配置文件 JSON
    cfg_h = json.loads((episode_dir / "camera/color/pikaDepthCamera_h/config.json").read_text(encoding="utf-8"))
    K = np.array(cfg_h["K"], dtype=np.float64).reshape(3, 3)  # 将内参列表重塑为 3×3 矩阵
    D = np.array(cfg_h["D"], dtype=np.float64)  # 转为 float64 畸变系数数组

    plan = json.loads(Path(filter_plan_path).read_text(encoding="utf-8"))  # 读取多 episode 过滤计划
    ep_rep = _select_episode_from_plan(plan, episode_dir)  # 选中当前 episode 对应的过滤报告
    seg_files: list[dict[str, list[str]]] = ep_rep["segment_matched_files"]  # 取出各同步段对齐后的文件名列表

    timeline_items: list[tuple[int, int, dict[str, list[str]]]] = []  # 初始化待写入时间轴的 (段号, 段内帧号, 段字典) 列表
    stride = max(1, pika_stride)  # 强制抽样步长至少为 1，防止 range 步长异常
    for seg_idx, seg in enumerate(seg_files):  # 遍历过滤后的全部同步段
        n_seg = len(seg["localization/pose/pika_l"])  # 以左手位姿文件数作为当前段帧数
        for local_idx in range(0, n_seg, stride):  # 按步长抽样段内帧索引
            timeline_items.append((seg_idx, local_idx, seg))  # 追加到统一回放时间轴

    bp = rrb.Blueprint(  # 构造三视图默认 Rerun 界面布局
        rrb.Horizontal(  # 顶层左右分栏：左侧 URDF 3D 视图，右侧 Pika 2D+3D 视图
            rrb.Spatial3DView(  # 左侧 3D 视图展示 AutoLife 原始腕部系与规范 E* 系对比
                origin="autolife",  # 绑定 autolife 实体根路径
                name="1. AutoLife S2 URDF: Raw Wrist vs Canonical E* Axes",  # 视图标题
            ),
            rrb.Vertical(  # 右侧上下分栏：上 2D 头摄投影，下 3D Pika 世界系
                rrb.Spatial2DView(  # 上方 2D 视图展示叠加三轴的头摄 RGB 画面
                    origin="pika/head_rgb_with_E_axes",  # 绑定 2D 叠加图像实体路径
                    name="2. Pika Head RGB (All 3 Segs): E* Axes (R=+X Fwd, G=+Y Left, B=+Z Up)",  # 视图标题
                ),
                rrb.Spatial3DView(  # 下方 3D 视图展示 libsurvive_world 下的 Pika 规范位姿
                    origin="pika_world",  # 绑定 Pika 世界系实体根路径
                    name="3. Pika 3D Canonical E* Pose (libsurvive_world)",  # 视图标题
                ),
                row_shares=[3, 2],  # 上下视图高度比例设为 3:2
            ),
            column_shares=[3, 2],  # 左右分栏宽度比例设为 3:2
        ),
        collapse_panels=True,  # 默认折叠侧边面板以扩大主视口
    )

    rec = rr.RecordingStream("stage_2_1_orientation_verify")  # 创建 Stage 2.1 专用 Rerun 记录流
    rec.save(out_rrd_path, default_blueprint=bp)  # 绑定输出 .rrd 文件并写入默认蓝图

    tree = rr.urdf.UrdfTree.from_file_path(  # 解析 URDF 生成 Rerun 运动学树
        urdf_path,  # URDF 绝对路径
        entity_path_prefix="autolife",  # 为所有连杆实体添加 autolife 前缀
        frame_prefix="autolife/",  # 为所有坐标系名称添加 autolife/ 前缀
    )
    tree.log_urdf_to_recording(rec)  # 将静态 URDF 几何与初始关节树写入录制流
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # 声明 AutoLife 视图为右手 Z 轴向上
    rec.log("pika_world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # 声明 Pika 世界视图为右手 Z 轴向上

    for side in ("left", "right"):  # 为左右腕部静态记录原始系与规范 E* 系对比箭头
        Side = side.capitalize()  # 首字母大写以匹配 URDF 连杆命名约定
        wrist_frame = f"autolife/Link_{Side}_Wrist_Lower_to_Gripper"  # URDF 原始腕部坐标系名
        canon_frame = f"autolife/{side}_canonical_E_star_orient"  # 规范 E* 朝向对比坐标系名
        rec.log(  # 记录原始腕部三轴（暗色细箭头，轴长 0.11 m）
            f"autolife/orient_compare/{side}_wrist_raw_axes",  # 原始腕部三轴实体路径
            rr.CoordinateFrame(wrist_frame),  # 挂载在原始腕部坐标系下
            rr.TransformAxes3D(0.10),  # 显示长度为 0.10 m 的默认参考轴
            rr.Arrows3D(  # 绘制带标签的 RGB 三轴箭头
                origins=[[0, 0, 0]] * 3,  # 三支箭头均从原点出发
                vectors=[[0.11, 0, 0], [0, 0.11, 0], [0, 0, 0.11]],  # +X/+Y/+Z 方向矢量（长度 0.11 m）
                colors=[[180, 90, 90], [90, 180, 90], [90, 120, 200]],  # 采用低饱和红绿蓝区分原始腕部系
                labels=[f"{Side[0]}_wrist+X", f"{Side[0]}_wrist+Y", f"{Side[0]}_wrist+Z"],  # 各轴文本标签
                radii=0.0025,  # 箭头半径设为 2.5 mm
            ),
            static=True,  # 作为静态图层跨全部时间步常驻
        )
        rec.log(  # 记录规范 E* 三轴（高亮粗箭头，轴长 0.19 m）
            f"autolife/orient_compare/{side}_canonical_E_star",  # 规范 E* 三轴实体路径
            rr.Transform3D(  # 定义从原始腕部系到规范 E* 系的纯旋转变换
                mat3x3=R_AUTOLIFE_FROM_CANONICAL,  # 固定 3×3 朝向对齐矩阵
                parent_frame=wrist_frame,  # 父坐标系为原始腕部系
                child_frame=canon_frame,  # 子坐标系为规范 E* 系
            ),
            rr.CoordinateFrame(canon_frame),  # 绑定规范 E* 坐标系
            rr.TransformAxes3D(0.18),  # 显示长度为 0.18 m 的参考轴
            rr.Arrows3D(  # 绘制高亮 RGB 三轴箭头
                origins=[[0, 0, 0]] * 3,  # 三支箭头均从原点出发
                vectors=[[0.19, 0, 0], [0, 0.19, 0], [0, 0, 0.19]],  # +X/+Y/+Z 方向矢量（长度 0.19 m）
                colors=[[255, 30, 30], [30, 235, 60], [30, 130, 255]],  # 采用高饱和红绿蓝突出规范 E* 系
                labels=[f"{Side[0]}_E*+X(Fwd)", f"{Side[0]}_E*+Y(Left)", f"{Side[0]}_E*+Z(Up)"],  # 含语义方向的轴标签
                radii=0.005,  # 箭头半径设为 5 mm 便于与原始系区分
            ),
            static=True,  # 作为静态图层常驻
        )

    rec.log(  # 在机器人基座 Link_Zero_Point 绘制全局参考三轴
        "autolife/orient_compare/base_zero_axes",  # 基座三轴实体路径
        rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 绑定至基座零点坐标系
        rr.Arrows3D(  # 绘制长度为 0.28 m 的基座坐标轴
            origins=[[0, 0, 0]] * 3,  # 三轴起点均为基座原点
            vectors=[[0.28, 0, 0], [0, 0.28, 0], [0, 0, 0.28]],  # 基座 +X 前/+Y 左/+Z 上方向（0.28 m）
            colors=[[255, 80, 80], [80, 230, 80], [80, 150, 255]],  # 红绿蓝区分 X/Y/Z 轴
            labels=["Base+X(Fwd)", "Base+Y(Left)", "Base+Z(Up)"],  # 标注基座各轴语义方向
            radii=0.006,  # 箭头半径设为 6 mm
        ),
        static=True,  # 作为静态图层常驻
    )

    kin = load_urdf_kinematics(urdf_path)  # 加载 URDF 正运动学计算腕部世界位姿
    j_le = tree.get_joint_by_name("Joint_Left_Elbow")  # 获取左肘关节节点用于动画变换计算
    j_re = tree.get_joint_by_name("Joint_Right_Elbow")  # 获取右肘关节节点用于动画变换计算
    n_steps = len(timeline_items)  # 统计时间轴总帧数

    for step, (seg_idx, idx, seg) in enumerate(timeline_items):  # 逐帧写入动画演示与真实 Pika 验证数据
        rec.set_time("step", sequence=step)  # 设置当前离散时间轴序号

        elbow_deg = 90.0 * min(1.0, step / 29.0)  # 前 30 帧将肘角从 0° 线性展开到 90°
        rec.log("autolife/anim/left_elbow", j_le.compute_transform(math.radians(elbow_deg)))  # 更新左肘关节变换（正向角度）
        rec.log("autolife/anim/right_elbow", j_re.compute_transform(math.radians(-elbow_deg)))  # 更新右肘关节变换（对称反向角度）

        if step < 30:  # 抬肘阶段保持附加旋转角为零
            angle_rad = 0.0  # 规范系增量旋转角置零（弧度）
        else:  # 抬肘完成后执行绕规范 +Z 轴的往复偏航演示
            phase = (step - 30) / max(1, n_steps - 31)  # 归一化剩余帧进度至 [0, 1]（防零除）
            angle_rad = math.radians(45.0 * math.sin(2.0 * math.pi * phase))  # 生成 ±45° 单周期正弦偏航角（弧度）
        dR = axis_angle_to_rotmat((0.0, 0.0, 1.0), angle_rad)  # 构造绕规范 +Z 轴的 3×3 增量旋转矩阵
        for side in ("left", "right"):  # 对左右臂分别计算并记录演示目标朝向框
            Side = side.capitalize()  # 首字母大写匹配连杆名称
            wrist_link = f"Link_{Side}_Wrist_Lower_to_Gripper"  # 目标腕部连杆名
            T_B_w = kin.fk(  # 计算当前肘角下基座到腕部的正运动学矩阵
                wrist_link,  # 末端目标连杆
                {"Joint_Left_Elbow": elbow_deg, "Joint_Right_Elbow": -elbow_deg},  # 当前帧双肘关节角（度）
                base_link="Link_Zero_Point",  # 以基座零点为参考系
            )
            R_cmd_robot = apply_canonical_delta_rotation(T_B_w[:3, :3], dR, side=side)  # 对当前腕部朝向右乘规范系增量旋转
            R_cmd_E = autolife_rot_to_canonical(R_cmd_robot, side=side)  # 再换算回规范 E* 朝向用于可视化显示
            demo_pos = T_B_w[:3, 3] + np.array([0.30, 0.0, 0.0])  # 在腕部前方 +X 偏移 30 cm 处悬浮放置演示坐标系
            demo_frame = f"autolife/demo_rot_z_{side}_E"  # 演示目标坐标系名称
            rec.log(  # 将旋转演示目标框写入 Rerun
                f"autolife/demo_rot_z/{side}_target_E",  # 演示实体路径
                rr.Transform3D(  # 相对于基座零点的 3D 位姿变换
                    translation=demo_pos,  # 平移位置为偏移后的悬浮点
                    mat3x3=R_cmd_E,  # 旋转矩阵为规范 E* 目标朝向
                    parent_frame="autolife/Link_Zero_Point",  # 父坐标系为机器人基座零点
                    child_frame=demo_frame,  # 子坐标系为演示目标系
                ),
                rr.CoordinateFrame(demo_frame),  # 声明子坐标系标识
                rr.TransformAxes3D(0.12),  # 绘制 0.12 m 长的三轴箭头
            )

        # 读取当前帧头部追踪器在世界系下的位姿 (p_h, R_h)
        p_h, R_h = _load_pose_json(episode_dir / "localization/pose/pika_h" / seg["localization/pose/pika_h"][idx])
        # 读取当前帧左手 Pika 在世界系下的位姿 (p_l, R_l)
        p_l, R_l = _load_pose_json(episode_dir / "localization/pose/pika_l" / seg["localization/pose/pika_l"][idx])
        # 读取当前帧右手 Pika 在世界系下的位姿 (p_r, R_r)
        p_r, R_r = _load_pose_json(episode_dir / "localization/pose/pika_r" / seg["localization/pose/pika_r"][idx])
        T_wh = np.eye(4, dtype=np.float64)  # 初始化头部追踪器 4×4 齐次位姿为单位阵
        T_wh[:3, :3] = R_h  # 写入头部追踪器旋转块
        T_wh[:3, 3] = p_h  # 写入头部追踪器平移向量

        # 拼接当前帧头摄 RGB 图像绝对路径
        head_img_path = episode_dir / "camera/color/pikaDepthCamera_h" / seg["camera/color/pikaDepthCamera_h"][idx]
        img_bgr = cv2.imread(str(head_img_path), cv2.IMREAD_COLOR)  # 以 BGR 三通道格式读取头摄图像
        if img_bgr is not None:  # 仅在图像成功解码时叠加三轴并记录
            overlay_bgr = draw_pika_canonical_axes_on_head_rgb(  # 在头摄图像上投影左右手规范 E* 三轴
                img_bgr,  # 原始头摄 BGR 图像
                T_wh,  # 世界系到头部追踪器变换
                T_h_C,  # 头部追踪器到头摄光学系手眼外参
                K,  # 头摄内参矩阵
                D,  # 头摄畸变系数
                {"left": (p_l, R_l), "right": (p_r, R_r)},  # 左右手追踪器世界位姿
            )
            cv2.putText(  # 在左上角叠加段号、帧索引与轴色说明水印
                overlay_bgr,  # 目标绘制图像
                f"seg{seg_idx}[{idx}] | E* axes (R=+X fwd, G=+Y left, B=+Z up)",  # 标注文本内容
                (10, 24),  # 左上角文字基线像素坐标
                cv2.FONT_HERSHEY_SIMPLEX,  # 无衬线常规字体
                0.55,  # 字体缩放系数
                (255, 255, 255),  # 白色文字颜色（BGR）
                2,  # 线宽 2 px
                cv2.LINE_AA,  # 开启抗锯齿渲染
            )
            # 以 JPEG 质量 88 压缩叠加图以控制 .rrd 体积
            ok_enc, jpg_buf = cv2.imencode(".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_enc:  # 编码成功则写入 2D 视图实体
                rec.log("pika/head_rgb_with_E_axes", rr.EncodedImage(contents=jpg_buf.tobytes(), media_type="image/jpeg"))

        rec.log(  # 在 3D 世界视图记录左手 Pika 规范 E* 位姿
            "pika_world/pika_l_E_star",  # 左手实体路径
            rr.Transform3D(translation=p_l, mat3x3=pika_rot_to_canonical(R_l, "left")),  # 应用左手规范朝向矩阵
            rr.TransformAxes3D(0.12),  # 绘制 0.12 m 三轴
        )
        rec.log(  # 在 3D 世界视图记录右手 Pika 规范 E* 位姿
            "pika_world/pika_r_E_star",  # 右手实体路径
            rr.Transform3D(translation=p_r, mat3x3=pika_rot_to_canonical(R_r, "right")),  # 应用右手规范朝向矩阵
            rr.TransformAxes3D(0.12),  # 绘制 0.12 m 三轴
        )
        rec.log(  # 在 3D 世界视图记录头摄光学系位姿
            "pika_world/pika_h_cam",  # 头摄实体路径
            rr.Transform3D(translation=(T_wh @ T_h_C)[:3, 3], mat3x3=(T_wh @ T_h_C)[:3, :3]),  # 合成世界到头摄光学系位姿
            rr.TransformAxes3D(0.08),  # 绘制 0.08 m 三轴以区分于手部坐标轴
        )

    rec.flush()  # 强制刷盘确保全部记录写入 .rrd 文件
    rec.disconnect()  # 关闭记录流并释放文件句柄
    return {  # 返回可视化产物元数据摘要
        "rrd_path": str(out_rrd_path),  # 输出 .rrd 文件绝对路径字符串
        "rrd_size_mb": round(out_rrd_path.stat().st_size / (1024.0 * 1024.0), 2),  # 文件体积（MiB，保留 2 位小数）
        "frames_logged": n_steps,  # 实际写入时间轴的帧数
        "segments_included": len(seg_files),  # 纳入可视化的同步段总数
    }


__all__ = [  # 显式导出模块公开 API
    "draw_pika_canonical_axes_on_head_rgb",  # 2D 头摄三轴投影绘制函数
    "generate_stage_2_1_rerun",  # Rerun 验证台生成函数
]
