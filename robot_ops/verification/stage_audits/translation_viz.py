"""Stage 2.2 Rerun 3D 可视化：AutoLife 四连杆夹爪开合动画、刚体杠杆臂与 Pika Pivot 收敛演示。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合类型

import math  # 计算余弦插值与角度转弧度
from pathlib import Path  # 规范化输出 RRD 与 URDF 文件路径
from typing import Any  # 通用类型标注

import numpy as np  # 数组转换、张量乘法与范数计算

from embodiment_specs import (
    AUTOLIFE_GRIPPER_MIMICS,
    AUTOLIFE_R_ROBOT_FROM_E_STAR as R_AUTOLIFE_FROM_CANONICAL,
)
from robot_kinematics import load_urdf_kinematics, read_binary_stl_triangles
from verification.paths import URDF_PATH
from verification.stage_audits.translation_audit import eval_autolife_gripper_at_angle


def _log_axes_3d(  # 在 Rerun 中记录一组右手三维坐标轴箭头（红X/绿Y/蓝Z）
    rec: Any,  # Rerun RecordingStream 实例
    entity_path: str,  # 目标实体路径
    origin: np.ndarray,  # 坐标轴原点 (3,)（m）
    R: np.ndarray,  # 3x3 旋转矩阵，列向量为局部 X/Y/Z 方向
    *,  # 强制后续样式参数使用关键字传参
    length: float = 0.055,  # 箭头长度（m）
    radius: float = 0.0025,  # 箭头圆柱半径（m）
    dimmed: bool = False,  # 是否使用弱化配色（用于区分驱动原始系）
) -> None:  # 无返回值，直接写入记录流
    import rerun as rr  # 延迟导入 Rerun 避免无 GUI/可视化依赖时阻塞

    colors = (  # 根据 dimmed 标志切换弱化或高亮 RGB 配色
        [[180, 90, 90], [90, 170, 90], [90, 120, 190]]  # 弱化红/绿/蓝配色
        if dimmed  # 判定是否为原始弱化坐标系
        else [[255, 50, 50], [40, 230, 80], [50, 140, 255]]  # 高亮红/绿/蓝配色
    )  # 结束配色选择
    rec.log(  # 向 Rerun 发送 3 根轴箭头图元
        entity_path,  # 写入目标实体路径
        rr.Arrows3D(  # 构造 3D 箭头组件
            origins=np.repeat(origin[None, :], 3, axis=0).astype(np.float32),  # 三根箭头共用同一原点（float32）
            vectors=(R.T * length).astype(np.float32),  # 转置使三行分别对应 X/Y/Z 列向量并缩放至 length
            colors=np.asarray(colors, dtype=np.uint8),  # 转换 RGB 颜色为 uint8
            radii=np.full(3, radius, dtype=np.float32),  # 统一箭头半径（m）
        ),  # 结束 Arrows3D 构造
    )  # 结束 rec.log 调用


def generate_stage_2_2_rerun(  # 生成 Stage 2.2 的交互式 Rerun 3D 验证文件（.rrd）
    out_rrd: Path,  # 输出 .rrd 文件路径
    autolife_report: dict[str, Any],  # AutoLife 平移偏移标定报告字典
    *,  # 强制后续参数使用关键字传参
    urdf_path: Path = URDF_PATH,  # AutoLife S2 URDF 模型路径
    pivot_positions: np.ndarray | None = None,  # 可选：Pivot 序列驱动位置数组 (N, 3)（m）
    pivot_rotations: np.ndarray | None = None,  # 可选：Pivot 序列旋转矩阵数组 (N, 3, 3)
    pivot_result: dict[str, Any] | None = None,  # 可选：Pivot 求解结果字典
) -> dict[str, Any]:  # 返回 .rrd 路径、体积（MB）与记录帧数
    """生成 Stage 2.2 Rerun 3D 交互验证台（AutoLife 四连杆开合 + 杠杆臂矢量 + Pika Pivot 收敛演示）。"""
    import rerun as rr  # 延迟导入 Rerun 主库
    import rerun.blueprint as rrb  # 延迟导入 Rerun 布局蓝图库

    out_rrd = Path(out_rrd).resolve()  # 解析输出 RRD 绝对路径
    out_rrd.parent.mkdir(parents=True, exist_ok=True)  # 确保输出父目录存在
    urdf_path = Path(urdf_path).resolve()  # 解析 URDF 绝对路径
    R_re = R_AUTOLIFE_FROM_CANONICAL  # 读取规范系 E* 到腕系的固定旋转矩阵

    bp = rrb.Blueprint(  # 构建三面板交互布局蓝图
        rrb.Horizontal(  # 顶层左右分栏：左侧 AutoLife 3D，右侧 Pivot+曲线
            rrb.Spatial3DView(  # 左侧 AutoLife URDF 与杠杆臂 3D 视图
                origin="autolife",  # 绑定 autolife 实体树根
                name="1. AutoLife S2 URDF: Wrist Origin -> Closed Pad Center E* (0-90 mm)",  # 面板标题
            ),  # 结束左侧 3D 视图
            rrb.Vertical(  # 右侧上下分栏：上方 Pivot 演示，下方曲线
                rrb.Spatial3DView(  # 右上 Pika Pivot 收敛 3D 视图
                    origin="pika_pivot_demo",  # 绑定 pika_pivot_demo 实体树根
                    name="2. Pika Pivot Calibration Demo: Driver Origin (Orange) -> Tip (Green)",  # 面板标题
                ),  # 结束右上 3D 视图
                rrb.TimeSeriesView(  # 右下四连杆开距与前向回缩曲线图
                    origin="curves",  # 绑定 curves 标量时间序列
                    name="3. AutoLife 4-Bar Gap & Forward Retraction Curves (mm)",  # 面板标题
                ),  # 结束右下曲线视图
                row_shares=[3, 2],  # 上下高度比例 3:2
            ),  # 结束右侧垂直布局
            column_shares=[3, 2],  # 左右宽度比例 3:2
        ),  # 结束水平布局
        collapse_panels=True,  # 默认折叠侧栏留出更大可视区域
    )  # 结束蓝图定义

    rec = rr.RecordingStream("stage_2_2_translation_verify")  # 创建 Rerun 录制流
    rec.save(out_rrd, default_blueprint=bp)  # 绑定输出 .rrd 文件并附带默认布局蓝图

    tree = rr.urdf.UrdfTree.from_file_path(  # 从文件解析 URDF 运动学树与网格
        urdf_path,  # 输入 URDF 文件路径
        entity_path_prefix="autolife",  # 将 URDF 挂载到 autolife 命名空间
        frame_prefix="autolife/",  # 为所有连杆坐标系添加 autolife/ 前缀
    )  # 结束 URDF 树加载
    tree.log_urdf_to_recording(rec)  # 静态写入 URDF 模型网格与层级变换
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # 设置 AutoLife 视图为右手 Z 向上
    rec.log("pika_pivot_demo", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # 设置 Pivot 视图为右手 Z 向上

    for side in ("left", "right"):  # 静态绘制左右臂腕系、杠杆臂矢量、E* 坐标轴与远端指尖
        cap = side.capitalize()  # 首字母大写以匹配 URDF 命名（Left/Right）
        wrist_frame = f"autolife/Link_{cap}_Wrist_Lower_to_Gripper"  # 腕部末端连杆坐标系名
        e_pad_frame = f"autolife/{side}_canonical_E_pad"  # 指垫中心规范坐标系名
        t_pad = np.asarray(autolife_report["arms"][side]["references"]["pad_bbox_center"]["t_wrist_from_tool_m"])
        t_tip = np.asarray(autolife_report["arms"][side]["references"]["distal_tip"]["t_wrist_from_tool_m"])

        rec.log(  # 绘制弱化配色的原始腕系三轴（轴长 6 cm）
            f"autolife/stage22/{side}_wrist_raw_axes",  # 原始腕轴实体路径
            rr.CoordinateFrame(wrist_frame),  # 锚定在腕连杆坐标系
            rr.Arrows3D(  # 创建三轴箭头
                origins=[[0, 0, 0]] * 3,  # 原点位于腕原点
                vectors=[[0.06, 0, 0], [0, 0.06, 0], [0, 0, 0.06]],  # X/Y/Z 轴各长 0.06 m
                colors=[[170, 90, 90], [90, 160, 90], [90, 120, 185]],  # 弱化红/绿/蓝颜色
                labels=[f"{cap[0]}_w+X", f"{cap[0]}_w+Y", f"{cap[0]}_w+Z"],  # 标注 L/R 腕系正方向
                radii=0.002,  # 箭头半径 2 mm
            ),  # 结束 Arrows3D
            static=True,  # 静态记录不随时间轴变化
        )  # 结束原始腕轴日志
        rec.log(  # 绘制从腕原点指向 E* 指垫中心的黄色杠杆臂矢量
            f"autolife/stage22/{side}_lever_arm_t",  # 杠杆臂矢量实体路径
            rr.CoordinateFrame(wrist_frame),  # 锚定在腕连杆坐标系
            rr.Arrows3D(  # 创建单根杠杆臂箭头
                origins=[[0.0, 0.0, 0.0]],  # 起点为腕原点
                vectors=[t_pad.tolist()],  # 矢量指向闭合指垫中心 E*（m）
                colors=[[255, 220, 40]],  # 亮黄色高亮杠杆臂
                labels=[f"{cap[0]}_t_wrist->E*"],  # 标注杠杆臂语义
                radii=0.0032,  # 箭头半径 3.2 mm
            ),  # 结束 Arrows3D
            static=True,  # 静态图元
        )  # 结束杠杆臂日志
        rec.log(  # 发布 E* 规范系变换并绘制高亮三轴（轴长 8.5 cm）
            f"autolife/stage22/{side}_canonical_E_pad",  # E* 坐标系实体路径
            rr.Transform3D(  # 声明 wrist -> E* 刚体变换
                translation=t_pad,  # 平移至指垫中心（m）
                mat3x3=R_re,  # 应用规范系到腕系旋转矩阵
                parent_frame=wrist_frame,  # 父坐标系为腕连杆
                child_frame=e_pad_frame,  # 子坐标系为规范 E* 系
            ),  # 结束 Transform3D
            rr.CoordinateFrame(e_pad_frame),  # 绑定到刚声明的 E* 子坐标系
            rr.Arrows3D(  # 绘制规范 E* 高亮三轴
                origins=[[0, 0, 0]] * 3,  # 原点为 E*
                vectors=[[0.085, 0, 0], [0, 0.085, 0], [0, 0, 0.085]],  # X/Y/Z 各长 0.085 m
                colors=[[255, 40, 40], [35, 235, 70], [40, 135, 255]],  # 高亮红/绿/蓝三色
                labels=[f"{cap[0]}_E*+X", f"{cap[0]}_E*+Y", f"{cap[0]}_E*+Z"],  # 标注规范轴标签
                radii=0.0035,  # 箭头半径 3.5 mm
            ),  # 结束 Arrows3D
            static=True,  # 静态记录
        )  # 结束 E* 坐标系日志
        rec.log(  # 绘制远端指尖 E*_tip 青色参考点
            f"autolife/stage22/{side}_distal_tip_E_tip",  # 远端指尖点实体路径
            rr.CoordinateFrame(wrist_frame),  # 锚定在腕连杆坐标系
            rr.Points3D([t_tip.tolist()], colors=[[40, 240, 255]], radii=0.0045, labels=[f"{cap[0]}_E*_tip"]),  # 半径 4.5 mm 青色标记点
            static=True,  # 静态记录
        )  # 结束指尖点日志

    p_raw_vis: np.ndarray | None = None  # 初始化相对于枢轴中心的驱动原点轨迹
    p_cal_vis: np.ndarray | None = None  # 初始化相对于枢轴中心的标定指尖轨迹
    if pivot_positions is not None and pivot_rotations is not None and pivot_result is not None:
        t_piv = np.asarray(pivot_result["t_body_from_pivot_m"], dtype=np.float64)
        c_piv = np.asarray(pivot_result["p_pivot_world_m"], dtype=np.float64)
        p_raw_vis = pivot_positions - c_piv[None, :]  # 平移使固定枢轴点位于演示视图原点
        p_cal_vis = pivot_positions + np.einsum("nij,j->ni", pivot_rotations, t_piv) - c_piv[None, :]  # 补偿 R_i @ t_piv 得到收敛后指尖点云
        inl_vis = np.linalg.norm(p_cal_vis, axis=1) <= 0.015  # 筛选距离枢轴原点 15 mm 以内的内点用于清晰展示
        rec.log(  # 绘制橙色未补偿驱动原点轨迹点云
            "pika_pivot_demo/raw_driver_origin_cloud",  # 驱动原点点云路径
            rr.Points3D(p_raw_vis[inl_vis].astype(np.float32), colors=[[255, 140, 40]], radii=0.0012),  # 橙色球半径 1.2 mm
            static=True,  # 静态点云
        )  # 结束驱动点云日志
        rec.log(  # 绘制绿色标定后指尖收敛点云
            "pika_pivot_demo/calibrated_fingertip_cloud",  # 标定指尖点云路径
            rr.Points3D(p_cal_vis[inl_vis].astype(np.float32), colors=[[40, 240, 120]], radii=0.0016),  # 绿色球半径 1.6 mm
            static=True,  # 静态点云
        )  # 结束指尖点云日志
        rec.log(  # 在演示原点绘制黄色固定枢轴针
            "pika_pivot_demo/pivot_pin",  # 枢轴针实体路径
            rr.Points3D([[0.0, 0.0, 0.0]], colors=[[255, 255, 60]], radii=0.0028, labels=["Fixed Pivot Pin"]),  # 黄色针尖半径 2.8 mm
            static=True,  # 静态标记
        )  # 结束枢轴针日志

    j_le = tree.get_joint_by_name("Joint_Left_Elbow")
    j_re = tree.get_joint_by_name("Joint_Right_Elbow")
    g_joints = {
        side: [(tree.get_joint_by_name(f"Joint_{side.capitalize()}_Gripper{sfx}"), mult) for sfx, mult in AUTOLIFE_GRIPPER_MIMICS]
        for side in ("left", "right")
    }

    kin = load_urdf_kinematics(urdf_path)
    mesh_dir = urdf_path.parent.parent / "meshes/robot_v2_2"
    r_left_tris = read_binary_stl_triangles(mesh_dir / "Link_Right_Gripper_Left_Finger.STL")
    r_right_tris = read_binary_stl_triangles(mesh_dir / "Link_Right_Gripper_Right_Finger.STL")
    x_closed_mm = float(
        autolife_report["arms"]["right"]["references"]["pad_bbox_center"]["t_in_tool_dirs_m"][0] * 1000.0
    )

    q_closed_l = autolife_report["arms"]["left"]["closed_state"]["q_deg"]
    q_open_l = autolife_report["arms"]["left"]["open_max_state"]["q_deg"]
    q_closed_r = autolife_report["arms"]["right"]["closed_state"]["q_deg"]
    q_open_r = autolife_report["arms"]["right"]["open_max_state"]["q_deg"]

    n_steps = 90  # 录制一个完整开→合→开周期共 90 帧动画
    for step in range(n_steps):  # 逐帧推进 Rerun 时间轴并记录姿态与标量曲线
        rec.set_time("step", sequence=step)  # 设置当前整数帧序号时间轴
        rec.log("autolife/anim/left_elbow", j_le.compute_transform(math.radians(90.0)))  # 将左肘固定弯曲至 +90° 便于观察夹爪
        rec.log("autolife/anim/right_elbow", j_re.compute_transform(math.radians(-90.0)))  # 将右肘固定弯曲至 -90° 便于观察夹爪

        u = 0.5 * (1.0 - math.cos(2.0 * math.pi * step / (n_steps - 1)))  # 余弦缓入缓出系数：0 -> 1 -> 0
        ql_deg = q_closed_l + u * (q_open_l - q_closed_l)  # 插值得到当前帧左夹爪电机角（deg）
        qr_deg = q_closed_r + u * (q_open_r - q_closed_r)  # 插值得到当前帧右夹爪电机角（deg）
        for side, q_deg in (("left", ql_deg), ("right", qr_deg)):  # 更新左右臂全部夹爪模仿关节变换
            q_rad = math.radians(q_deg)  # 将电机角由 deg 转换为 rad
            for idx_j, (j_obj, mult) in enumerate(g_joints[side]):  # 逐连杆按传动倍率计算关节变换
                rec.log(f"autolife/anim/{side}_gripper_{idx_j}", j_obj.compute_transform(mult * q_rad))  # 写入连杆局部位姿

        cur = eval_autolife_gripper_at_angle(kin, "right", qr_deg, r_left_tris, r_right_tris)
        rec.log("curves/gap_mm", rr.Scalars(cur["gap_m"] * 1000.0))
        rec.log(
            "curves/x_retraction_mm",
            rr.Scalars(float(cur["pad_bbox_center_tool_m"][0] * 1000.0) - x_closed_mm),
        )

        if p_raw_vis is not None and p_cal_vis is not None and pivot_rotations is not None:  # 存在 Pivot 序列时同步播放旋转收敛动画
            k = (step * len(p_raw_vis)) // n_steps  # 将动画帧号均匀映射到 Pivot 样本下标
            _log_axes_3d(  # 绘制弱化的驱动原始动态坐标系（轴长 2.5 cm）
                rec,  # 目标记录流
                "pika_pivot_demo/moving_driver_frame",  # 动态驱动系实体路径
                p_raw_vis[k],  # 当前样本驱动原点相对枢轴坐标（m）
                pivot_rotations[k],  # 当前样本驱动旋转矩阵
                length=0.025,  # 轴长 25 mm
                radius=0.001,  # 半径 1 mm
                dimmed=True,  # 使用弱化配色以突出标定后坐标系
            )  # 结束驱动坐标系绘制
            _log_axes_3d(  # 绘制高亮的标定后指尖动态坐标系（轴长 3.2 cm）
                rec,  # 目标记录流
                "pika_pivot_demo/calibrated_fingertip_frame",  # 动态指尖系实体路径
                p_cal_vis[k],  # 当前样本指尖相对枢轴坐标（m）
                pivot_rotations[k],  # 当前样本旋转矩阵
                length=0.032,  # 轴长 32 mm
                radius=0.0014,  # 半径 1.4 mm
            )  # 结束指尖坐标系绘制
            rec.log(  # 绘制连接驱动原点到指尖的黄色残差杠杆臂箭头
                "pika_pivot_demo/residual_lever_arm",  # 残差杠杆臂实体路径
                rr.Arrows3D(  # 创建单箭头组件
                    origins=p_raw_vis[k][None, :].astype(np.float32),  # 起点为驱动原始原点
                    vectors=(p_cal_vis[k] - p_raw_vis[k])[None, :].astype(np.float32),  # 向量为标定补偿偏移 R_k @ t_piv（m）
                    colors=[[255, 220, 40]],  # 亮黄色高亮杠杆臂
                    radii=[0.0012],  # 箭头半径 1.2 mm
                ),  # 结束 Arrows3D
            )  # 结束残差杠杆臂日志

    rec.flush()  # 刷新缓冲区确保所有帧落盘
    rec.disconnect()  # 关闭录制流并释放文件句柄
    size_mb = out_rrd.stat().st_size / (1024.0 * 1024.0)  # 计算输出 .rrd 文件体积（MiB）
    return {  # 返回可视化产物摘要字典
        "rrd_path": str(out_rrd),  # RRD 绝对路径字符串
        "rrd_size_mb": round(size_mb, 2),  # 文件大小保留 2 位小数（MB）
        "frames_logged": n_steps,  # 写入动画总帧数
    }  # 结束返回字典


__all__ = [  # 显式导出 Stage 2.2 Rerun 生成入口
    "generate_stage_2_2_rerun",  # Rerun 3D 验证文件生成函数
]  # 结束 __all__ 导出列表
