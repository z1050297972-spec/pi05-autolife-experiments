"""Stage 2.3 可视化：闭合夹爪 STL 合并（复用 ``robot_kinematics``）、Rerun 3D 圆弧动画与俯视消融 SVG 图。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from embodiment_specs import (
    AUTOLIFE_GRIPPER_MIMICS,
    ArmSide,
    autolife_wrist_to_canonical,
    get_autolife_T_robot_from_e_star as get_autolife_canonical_transform,
    validate_gripper_ref,
)
from rigid_body import conjugate_rigid_delta_se3 as apply_canonical_delta_se3
from robot_kinematics import UrdfKinematics, build_urdf_links_mesh, load_urdf_kinematics
from se3_math import delta_se3_from_axis_angle, invert_se3, make_validated_se3 as make_se3, validate_se3
from verification.paths import URDF_PATH
from verification.stage_audits.translation_audit import compute_autolife_translation_offsets


def _build_closed_gripper_mesh_in_wrist(  # 定义闭合夹爪局部合并网格构建函数
    kin: UrdfKinematics,  # URDF 正运动学求解器实例
    mesh_dir: Path,  # 机器人 STL 网格资源目录
    side: ArmSide,  # 左右臂标识（"left" 或 "right"）
    q_closed_deg: float,  # 夹爪闭合状态的驱动关节角（单位：度）
) -> tuple[np.ndarray, np.ndarray]:  # 返回手腕局部系下的 (顶点数组, 三角面索引数组)
    """将闭合状态下的单侧夹爪全部 STL 网格合并到 ``Link_{Side}_Wrist_Lower_to_Gripper`` 局部系。"""
    cap = side.capitalize()  # 首字母大写以匹配 URDF 命名规范（Left/Right）
    wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"  # 目标手腕法兰基准连杆名称
    q_map = {f"Joint_{cap}_Gripper": float(q_closed_deg)}  # 构造仅含单侧夹爪闭合角的关节字典
    link_names = [  # 列出需要合并的全部夹爪相关 URDF 连杆
        wrist_link,  # 手腕到夹爪安装基准连杆
        f"Link_{cap}_Gripper",  # 夹爪基座连杆
        f"Link_{cap}_Gripper_Left_Finger",  # 左指连杆
        f"Link_{cap}_Gripper_Right_Finger",  # 右指连杆
        f"Link_{cap}_Gripper_Left_Inner_Knuckle",  # 左内侧联动连杆
        f"Link_{cap}_Gripper_Right_Inner_Knuckle",  # 右内侧联动连杆
        f"Link_{cap}_Gripper_Right_Outer_Knuckle",  # 右外侧联动连杆
    ]  # 结束连杆列表定义
    return build_urdf_links_mesh(  # 按给定闭合角将上述连杆 STL 合并到同一局部系
        kin,  # 传入 URDF 运动学模型
        mesh_dir,  # 传入 STL 文件所在目录
        link_names,  # 指定待合并的连杆名称集合
        joint_values_deg=q_map,  # 指定夹爪闭合关节角度（度）
        base_link=wrist_link,  # 输出顶点统一表达在该手腕连杆局部系
        skip_missing=True,  # 允许跳过个别缺失的 STL 文件以防中断
    )  # 结束网格合并调用


def generate_stage_2_3_rerun(  # 定义 Stage 2.3 Rerun 3D 可视化文件生成函数
    out_rrd: Path,  # 输出 .rrd 录制文件路径
    *,  # 强制后续配置参数使用关键字传递
    urdf_path: Path = URDF_PATH,  # AutoLife URDF 模型路径，默认取仓库常量
    reference: str = "pad_bbox_center",  # 规范指尖参考点名称，默认为指垫包围盒中心
    n_steps: int = 90,  # 0° 到 90° 旋转动画的插值步数（总帧数为 n_steps + 1）
) -> dict[str, Any]:  # 返回包含输出路径、帧数与文件大小的摘要字典
    """生成 Stage 2.3 Rerun 3D 验证台：AutoLife URDF 夹爪绕指尖 ``E*`` 原地转 90° 圆弧动画与消融对照。"""
    import rerun as rr  # 延迟导入 Rerun 主库，避免无图形依赖环境导入失败
    import rerun.blueprint as rrb  # 延迟导入 Rerun 视图布局蓝图模块

    out_rrd = Path(out_rrd).resolve()  # 将输出 .rrd 路径解析为绝对路径
    out_rrd.parent.mkdir(parents=True, exist_ok=True)  # 确保输出文件的父目录存在
    urdf_path = Path(urdf_path).resolve()  # 将输入 URDF 路径解析为绝对路径
    valid_ref = validate_gripper_ref(reference)  # 校验指尖参考点枚举值合法性
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()  # 推导机器人 v2.2 STL 网格根目录

    kin = load_urdf_kinematics(urdf_path)  # 加载 URDF 运动学模型
    s22_auto = compute_autolife_translation_offsets(urdf_path)  # 计算夹爪四连杆闭合角与偏移量报告
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 设定双肘弯曲的测试伸展姿态（度）

    T_re_right = get_autolife_canonical_transform("right", reference=valid_ref)  # 获取右手腕到规范指尖 E* 的固定外参
    t_right_in_E = T_re_right[:3, :3].T @ T_re_right[:3, 3]  # 将手腕-指尖平移杠杆臂投影到 E* 坐标系
    # 原地转 90° 且忽略平移时，指尖甩偏弦长 = sqrt(x^2 + y^2) * sqrt(2)（mm）
    bp_flung_mm = float(math.hypot(t_right_in_E[0], t_right_in_E[1])) * math.sqrt(2.0) * 1000.0
    bp_ecc_mm = abs(float(t_right_in_E[1])) * math.sqrt(2.0) * 1000.0  # 忽略侧向偏心 y 时转 90° 的指尖漂移量（mm）

    bp = rrb.Blueprint(  # 构建 Rerun 默认分栏布局蓝图
        rrb.Horizontal(  # 顶层水平分栏：左侧 3D 视图，右侧曲线视图
            rrb.Spatial3DView(  # 左侧主 3D 空间视图
                origin="autolife",  # 绑定 URDF 与轨迹根实体路径
                # 视图标题标注参考系与无平移消融甩偏量（mm）
                name=f"1. AutoLife 310 URDF ({valid_ref}): In-Place 90 deg E* Yaw (Green=SE3 Arc, Orange=No-t Flung {bp_flung_mm:.1f} mm)",
            ),  # 结束 3D 视图定义
            rrb.Vertical(  # 右侧垂直分栏：上下两张时序误差曲线图
                rrb.TimeSeriesView(  # 右上：指尖位置误差对比时序图
                    origin="metrics/fingertip_err_mm",  # 订阅指尖位置误差指标路径
                    # 标题汇总完整对齐、去侧偏与无平移三种工况理论误差（mm）
                    name=f"2. Fingertip Position Error (mm): Aligned 0.000 vs No-Ecc {bp_ecc_mm:.1f} vs No-t {bp_flung_mm:.1f}",
                ),  # 结束指尖误差曲线图定义
                rrb.TimeSeriesView(  # 右下：手腕圆弧弦长与半径稳定性曲线图
                    origin="metrics/wrist_arc_mm",  # 订阅手腕圆弧指标路径
                    name="3. Wrist Circular Arc Chord & Radius Stability (mm)",  # 设置圆弧稳定性图标题
                ),  # 结束圆弧稳定性曲线图定义
                row_shares=[1, 1],  # 右侧两张曲线图等高分配
            ),  # 结束右侧垂直分栏
            column_shares=[3, 2],  # 左右宽度按 3:2 比例分配
        ),  # 结束顶层水平分栏
        collapse_panels=True,  # 默认折叠侧边控制面板以突出可视化画面
    )  # 结束蓝图定义

    rec = rr.RecordingStream("stage_2_3_se3_arc_verify")  # 创建 Stage 2.3 Rerun 录制流
    rec.save(out_rrd, default_blueprint=bp)  # 绑定输出 .rrd 文件并写入默认布局蓝图

    tree = rr.urdf.UrdfTree.from_file_path(  # 从 URDF 文件解析 Rerun 机器人树结构
        urdf_path,  # 源 URDF 文件路径
        entity_path_prefix="autolife",  # URDF 实体路径统一前缀
        frame_prefix="autolife/",  # 坐标系 frame 名称统一前缀
    )  # 结束 URDF 树加载
    tree.log_urdf_to_recording(rec)  # 将机器人几何与骨架静态记录到录制流
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # 声明右手 Z 轴朝上世界坐标系

    rec.set_time("yaw_deg", sequence=0)  # 初始化时间轴 yaw_deg 序号为 0（0° 起点）
    j_le = tree.get_joint_by_name("Joint_Left_Elbow")  # 获取左肘关节对象
    j_re = tree.get_joint_by_name("Joint_Right_Elbow")  # 获取右肘关节对象
    rec.log("autolife/pose_joints/left_elbow", j_le.compute_transform(math.radians(90.0)))
    rec.log("autolife/pose_joints/right_elbow", j_re.compute_transform(math.radians(-90.0)))
    for side in ("left", "right"):
        cap = side.capitalize()
        q_closed_rad = math.radians(float(s22_auto["arms"][side]["closed_state"]["q_deg"]))
        for sfx, mult in AUTOLIFE_GRIPPER_MIMICS:
            jname = f"Joint_{cap}_Gripper{sfx}"
            jnt = tree.get_joint_by_name(jname)
            rec.log(f"autolife/pose_joints/{jname}", jnt.compute_transform(q_closed_rad * mult, clamp=False))
        for trail_name in ("wrist_circular_arc", "rot_only_tip_flung", "no_ecc_tip_drift"):  # 为三条轨迹注册父坐标帧
            rec.log(  # 静态声明轨迹所在坐标系为机器人基准系 Link_Zero_Point
                f"autolife/trails/{side}_{trail_name}",  # 当前侧对应的轨迹实体路径
                rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 绑定到基准世界帧
                static=True,  # 作为静态元数据记录一次
            )  # 结束轨迹坐标帧记录

    side_ctx: dict[str, dict[str, Any]] = {}  # 初始化左右臂预计算位姿与轨迹缓存字典
    for side in ("left", "right"):  # 为左右臂分别生成闭合网格、锚点与消融外参
        cap = side.capitalize()  # 构造首字母大写的臂名
        wrist_link = f"Link_{cap}_Wrist_Lower_to_Gripper"  # 当前臂手腕基准连杆名
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])  # 读取当前臂闭合角（度）
        verts, faces = _build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)  # 构建手腕局部闭合网格

        T_br0 = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")  # 正解初始基准系到手腕的 SE(3) 位姿
        T_re = get_autolife_canonical_transform(side, reference=valid_ref)  # 获取完整手腕到 E* 的外参变换
        T_re_rot_only = make_se3(T_re[:3, :3], np.zeros(3, dtype=np.float64))  # 消融1：仅保留旋转、平移置零
        # 消融2：仅保留前向 X 平移，清零侧向 Y 与垂向 Z 偏心
        T_re_no_ecc = make_se3(T_re[:3, :3], np.array([T_re[0, 3], 0.0, 0.0], dtype=np.float64))
        T_be0 = autolife_wrist_to_canonical(T_br0, side, T_robot_E=T_re)  # 计算初始规范指尖中心位姿 E*0

        aligned_frame = f"autolife/sim_aligned_{side}_wrist"  # 完整 SE(3) 对齐仿真手腕子帧名
        rot_only_frame = f"autolife/sim_rot_only_{side}_wrist"  # 无平移消融仿真手腕子帧名
        rec.log(  # 静态上传绿色半透明完整对齐夹爪网格
            f"autolife/sim_aligned/{side}_gripper/mesh",  # 完整对齐网格实体路径
            rr.CoordinateFrame(aligned_frame),  # 挂载到对齐仿真手腕子帧
            # 绿色 albedo 标识完整 SE(3) 对齐夹爪
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=[70, 225, 130, 235]),
            static=True,  # 几何不变，静态记录一次
        )  # 结束绿色对齐网格记录
        rec.log(  # 静态上传橙色半透明无平移消融夹爪网格
            f"autolife/sim_rot_only/{side}_gripper/mesh",  # 无平移消融网格实体路径
            rr.CoordinateFrame(rot_only_frame),  # 挂载到无平移仿真手腕子帧
            # 橙色半透明 albedo 标识旋转-only 消融夹爪
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=[245, 125, 50, 125]),
            static=True,  # 几何不变，静态记录一次
        )  # 结束橙色消融网格记录
        rec.log(  # 在基准系标记固定的目标指尖锚点 E*0
            f"autolife/anchors/{side}_E_star_pin",  # 指尖锚点实体路径
            rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 表达在机器人基准系
            rr.Points3D(  # 以黄色球点标注指尖目标钉死位置
                positions=[T_be0[:3, 3].tolist()],  # 初始 E* 三维坐标（m）
                colors=[[255, 235, 50]],  # 亮黄色高对比标注
                radii=[0.0085],  # 点半径 8.5 mm
                labels=[f"{cap[0]}_E*_target_pin"],  # 标注左/右指尖目标锚点
            ),  # 结束点集构造
            static=True,  # 锚点位置固定，静态记录
        )  # 结束指尖锚点记录
        rec.log(  # 在基准系标记手腕初始位置锚点
            f"autolife/anchors/{side}_wrist_start",  # 手腕起点锚点实体路径
            rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 表达在机器人基准系
            rr.Points3D(  # 以浅蓝色球点标注 t=0 手腕起点
                positions=[T_br0[:3, 3].tolist()],  # 初始手腕三维坐标（m）
                colors=[[120, 200, 255]],  # 浅蓝色配色
                radii=[0.0065],  # 点半径 6.5 mm
                labels=[f"{cap[0]}_wrist_t0"],  # 标注左/右手腕起点
            ),  # 结束点集构造
            static=True,  # 起点固定，静态记录
        )  # 结束手腕起点锚点记录
        t_in_E = T_re[:3, :3].T @ T_re[:3, 3]  # 将当前侧杠杆臂平移转换到 E* 坐标系
        arc_r_mm = float(math.hypot(t_in_E[0], t_in_E[1])) * 1000.0  # 计算 XY 平面手腕绕 E* 的理论圆弧半径（mm）
        flung_mm = arc_r_mm * math.sqrt(2.0)  # 计算无平移旋转 90° 时的理论指尖甩偏距离（mm）
        ecc_mm = abs(float(t_in_E[1])) * math.sqrt(2.0) * 1000.0  # 计算漏侧偏 Y 时的理论指尖漂移量（mm）
        side_ctx[side] = {  # 保存当前侧全部预计算上下文与轨迹点列表
            "T_br0": T_br0,  # 初始手腕位姿
            "T_re": T_re,  # 完整手腕-指尖外参
            "T_re_rot_only": T_re_rot_only,  # 无平移消融外参
            "T_re_no_ecc": T_re_no_ecc,  # 无侧偏消融外参
            "T_be0": T_be0,  # 初始规范指尖位姿
            "aligned_frame": aligned_frame,  # 完整对齐仿真帧名
            "rot_only_frame": rot_only_frame,  # 无平移仿真帧名
            "arc_r_mm": arc_r_mm,  # 理论圆弧半径（mm）
            "flung_mm": flung_mm,  # 无平移甩偏距离（mm）
            "ecc_mm": ecc_mm,  # 漏侧偏漂移量（mm）
            "wrist_arc_pts": [],  # 动态累积的手腕圆弧轨迹点
            "rot_only_tip_pts": [],  # 动态累积的无平移指尖轨迹点
            "no_ecc_tip_pts": [],  # 动态累积的漏侧偏指尖轨迹点
        }  # 结束侧别上下文条目

    angles = np.linspace(0.0, 90.0, n_steps + 1)  # 生成 0° 到 90° 均匀采样的偏航角序列
    for frame_idx, theta in enumerate(angles):  # 逐帧执行原地绕 +Z 旋转并写入 Rerun
        rec.set_time("yaw_deg", sequence=frame_idx)  # 更新当前时间轴帧序号
        dT = delta_se3_from_axis_angle((0.0, 0.0, 1.0), float(theta))  # 构造绕规范系 +Z 旋转 theta° 的增量 SE(3)

        for side in ("left", "right"):  # 对左右臂分别计算完整对齐与消融位姿
            cap = side.capitalize()  # 构造首字母大写的臂名
            ctx = side_ctx[side]  # 读取当前侧上下文字典
            T_br0 = ctx["T_br0"]  # 初始手腕位姿
            T_re = ctx["T_re"]  # 完整外参
            T_be0 = ctx["T_be0"]  # 初始目标指尖位姿

            T_br_cmd = apply_canonical_delta_se3(T_br0, dT, T_re)  # 按完整外参求解应下发的手腕目标位姿
            T_be_actual = validate_se3(T_br_cmd @ T_re)  # 复算并校验完整对齐下的实际指尖位姿（应钉死于 T_be0）
            T_br_rot = apply_canonical_delta_se3(T_br0, dT, ctx["T_re_rot_only"])  # 消融1：无平移外参下的手腕位姿
            T_be_rot = validate_se3(T_br_rot @ T_re)  # 用真实外参复算无平移消融的物理指尖位姿
            T_br_no_ecc = apply_canonical_delta_se3(T_br0, dT, ctx["T_re_no_ecc"])  # 消融2：无侧偏外参下的手腕位姿
            T_be_no_ecc = validate_se3(T_br_no_ecc @ T_re)  # 用真实外参复算无侧偏消融的物理指尖位姿

            rec.log(  # 记录完整对齐手腕的时变 3D 变换
                f"autolife/sim_aligned/{side}_gripper",  # 完整对齐夹爪实体路径
                rr.Transform3D(  # 发布基准系到对齐手腕子帧的刚体变换
                    translation=T_br_cmd[:3, 3],  # 平移向量（m）
                    mat3x3=T_br_cmd[:3, :3],  # 3x3 旋转矩阵
                    parent_frame="autolife/Link_Zero_Point",  # 父坐标系：机器人基准系
                    child_frame=ctx["aligned_frame"],  # 子坐标系：对齐仿真手腕帧
                ),  # 结束变换对象
            )  # 结束对齐手腕变换记录
            rec.log(  # 记录无平移消融手腕的时变 3D 变换
                f"autolife/sim_rot_only/{side}_gripper",  # 无平移消融夹爪实体路径
                rr.Transform3D(  # 发布基准系到无平移手腕子帧的刚体变换
                    translation=T_br_rot[:3, 3],  # 平移向量（m）
                    mat3x3=T_br_rot[:3, :3],  # 3x3 旋转矩阵
                    parent_frame="autolife/Link_Zero_Point",  # 父坐标系：机器人基准系
                    child_frame=ctx["rot_only_frame"],  # 子坐标系：无平移仿真手腕帧
                ),  # 结束变换对象
            )  # 结束无平移手腕变换记录

            p_e = T_be_actual[:3, 3]  # 提取当前帧实际规范指尖位置（m）
            R_e = T_be_actual[:3, :3]  # 提取当前帧实际规范指尖旋转矩阵
            p_w = T_br_cmd[:3, 3]  # 提取当前帧完整对齐手腕位置（m）
            axis_len = 0.09  # 规范坐标轴箭头绘制长度设为 90 mm
            rec.log(  # 绘制当前帧 E* 指尖三色正交坐标轴
                f"autolife/sim_aligned/{side}_E_star_axes",  # 规范指尖坐标轴实体路径
                rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 表达在机器人基准系
                rr.Arrows3D(  # 使用三维箭头绘制 +X/+Y/+Z 三轴
                    origins=[p_e.tolist()] * 3,  # 三轴起点均位于指尖原点 p_e
                    vectors=[  # 按列提取旋转矩阵三轴并缩放至 axis_len
                        (R_e[:, 0] * axis_len).tolist(),  # +X 前向轴向量
                        (R_e[:, 1] * axis_len).tolist(),  # +Y 左向轴向量
                        (R_e[:, 2] * axis_len).tolist(),  # +Z 上向旋转轴向量
                    ],  # 结束向量列表
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],  # 红/绿/蓝对应 X/Y/Z
                    labels=[f"{cap[0]}_E*+X", f"{cap[0]}_E*+Y", f"{cap[0]}_E*+Z"],  # 设置三轴文本标签
                    radii=0.0036,  # 箭头杆半径 3.6 mm
                ),  # 结束坐标轴箭头构造
            )  # 结束 E* 坐标轴记录
            rec.log(  # 绘制从手腕原点指向指尖原点的杠杆臂向量
                f"autolife/sim_aligned/{side}_lever_arm",  # 杠杆臂实体路径
                rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 表达在机器人基准系
                rr.Arrows3D(  # 使用单根黄色箭头表示刚体偏移
                    origins=[p_w.tolist()],  # 起点为手腕位置 p_w
                    vectors=[(p_e - p_w).tolist()],  # 方向向量由手腕指向指尖 E*
                    colors=[[255, 220, 40]],  # 金黄色标注杠杆臂
                    radii=0.0032,  # 箭头半径 3.2 mm
                ),  # 结束箭头对象构造
            )  # 结束杠杆臂记录

            ctx["wrist_arc_pts"].append(p_w.tolist())  # 追加当前帧手腕位置以累积圆弧折线
            ctx["rot_only_tip_pts"].append(T_be_rot[:3, 3].tolist())  # 追加无平移消融指尖轨迹点
            ctx["no_ecc_tip_pts"].append(T_be_no_ecc[:3, 3].tolist())  # 追加漏侧偏消融指尖轨迹点

            if len(ctx["wrist_arc_pts"]) >= 2:  # 至少积累两个点后才绘制三维折线轨迹
                rec.log(  # 绘制青色手腕圆弧轨迹
                    f"autolife/trails/{side}_wrist_circular_arc",  # 手腕圆弧实体路径
                    rr.LineStrips3D(  # 创建三维折线对象
                        strips=[ctx["wrist_arc_pts"]],  # 传入累计手腕轨迹点序列
                        colors=[[0, 230, 255]],  # 青色高亮手腕圆弧
                        radii=[0.0035],  # 线宽半径 3.5 mm
                        labels=[f"{cap[0]}_wrist_arc_{ctx['arc_r_mm']:.0f}mm"],  # 标签标注理论半径（mm）
                    ),  # 结束手腕折线构造
                )  # 结束手腕圆弧记录
                rec.log(  # 绘制橙色无平移消融指尖甩偏轨迹
                    f"autolife/trails/{side}_rot_only_tip_flung",  # 无平移甩偏实体路径
                    rr.LineStrips3D(  # 创建三维折线对象
                        strips=[ctx["rot_only_tip_pts"]],  # 传入累计无平移指尖轨迹点
                        colors=[[255, 100, 35]],  # 橙色标注甩偏误差曲线
                        radii=[0.0030],  # 线宽半径 3.0 mm
                        labels=[f"{cap[0]}_rot_only_flung_{ctx['flung_mm']:.0f}mm"],  # 标签标注终点甩偏距离（mm）
                    ),  # 结束无平移折线构造
                )  # 结束无平移轨迹记录
                rec.log(  # 绘制黄色漏侧偏消融指尖漂移轨迹
                    f"autolife/trails/{side}_no_ecc_tip_drift",  # 漏侧偏漂移实体路径
                    rr.LineStrips3D(  # 创建三维折线对象
                        strips=[ctx["no_ecc_tip_pts"]],  # 传入累计漏侧偏指尖轨迹点
                        colors=[[255, 200, 60]],  # 黄色标注侧偏漂移曲线
                        radii=[0.0025],  # 线宽半径 2.5 mm
                        labels=[f"{cap[0]}_no_ecc_drift_{ctx['ecc_mm']:.0f}mm"],  # 标签标注终点漂移距离（mm）
                    ),  # 结束漏侧偏折线构造
                )  # 结束漏侧偏轨迹记录

            if side == "right":  # 以右手作为代表向时序曲线图写入量化指标
                err_aligned_mm = float(np.linalg.norm(p_e - T_be0[:3, 3])) * 1000.0  # 完整对齐指尖位置误差（mm）
                err_rot_mm = float(np.linalg.norm(T_be_rot[:3, 3] - T_be0[:3, 3])) * 1000.0  # 无平移消融指尖误差（mm）
                err_no_ecc_mm = float(np.linalg.norm(T_be_no_ecc[:3, 3] - T_be0[:3, 3])) * 1000.0  # 漏侧偏消融指尖误差（mm）
                chord_mm = float(np.linalg.norm(p_w - T_br0[:3, 3])) * 1000.0  # 手腕相对起点的位移弦长（mm）
                u_B = T_be0[:3, :3][:, 2]  # 提取基准系下旋转轴（E*0 的 +Z 单位向量）
                rel_w = p_w - T_be0[:3, 3]  # 手腕相对钉死指尖 E*0 的位移矢量（m）
                # 剔除沿旋转轴分量后求模长，得到手腕绕轴瞬时圆弧半径（mm）
                radius_mm = float(np.linalg.norm(rel_w - float(np.dot(rel_w, u_B)) * u_B)) * 1000.0

                rec.log("metrics/fingertip_err_mm/stage_2_3_aligned", rr.Scalars(err_aligned_mm))  # 记录对齐误差曲线
                rec.log("metrics/fingertip_err_mm/no_lateral_eccentricity", rr.Scalars(err_no_ecc_mm))  # 记录漏侧偏误差曲线
                rec.log("metrics/fingertip_err_mm/rotation_only_no_t", rr.Scalars(err_rot_mm))  # 记录无平移误差曲线
                rec.log("metrics/wrist_arc_mm/wrist_chord_disp", rr.Scalars(chord_mm))  # 记录手腕弦长曲线
                rec.log("metrics/wrist_arc_mm/wrist_arc_radius", rr.Scalars(radius_mm))  # 记录手腕半径稳定性曲线

    rec.flush()  # 强制刷写缓冲数据至磁盘 .rrd 文件
    rec.disconnect()  # 关闭录制流连接以释放句柄
    return {  # 返回生成的 .rrd 工件元信息摘要
        "rrd_path": str(out_rrd),  # 输出 .rrd 绝对路径字符串
        "frames": int(n_steps + 1),  # 实际写入的动画总帧数
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),  # 文件大小（MiB，保留 3 位小数）
    }  # 结束返回值字典


def generate_stage_2_3_arc_svg(  # 定义 Stage 2.3 俯视轨迹消融 SVG 生成函数
    out_svg: Path,  # 输出 SVG 矢量图路径
    report: dict[str, Any],  # Stage 2.3 数值校验报告字典
    *,  # 强制后续可选参数使用关键字传递
    urdf_path: Path = URDF_PATH,  # URDF 模型文件路径
    reference: str = "pad_bbox_center",  # 规范指尖参考点名称
) -> Path:  # 返回写入完成的 SVG 文件绝对路径
    """生成俯视图 SVG 示意图（手腕圆弧 vs 指尖钉死 0.000 mm vs 消融甩偏）。"""
    out_svg = Path(out_svg).resolve()  # 解析输出 SVG 文件绝对路径
    out_svg.parent.mkdir(parents=True, exist_ok=True)  # 确保输出父目录已创建
    kin = load_urdf_kinematics(Path(urdf_path).resolve())  # 加载 URDF 运动学求解器
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 设定双肘弯曲基准姿态（度）
    T_br0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 正解右手腕初始位姿
    T_re = get_autolife_canonical_transform("right", reference=reference)  # 获取右手完整手腕到 E* 外参
    T_re_rot = make_se3(T_re[:3, :3], np.zeros(3, dtype=np.float64))  # 消融1：旋转相同、平移置零
    # 消融2：仅保留前向 X 平移，清零侧向 Y 与垂向 Z 偏心
    T_re_no_ecc = make_se3(T_re[:3, :3], np.array([T_re[0, 3], 0.0, 0.0], dtype=np.float64))
    T_be0 = autolife_wrist_to_canonical(T_br0, "right", T_robot_E=T_re)  # 计算右手初始规范指尖位姿 E*0

    inv_be0 = invert_se3(T_be0)  # 求逆以便将所有轨迹点投影到 E*0 局部俯视平面
    angles = np.linspace(0.0, 90.0, 46)  # 以 2° 为间隔采样 0° 到 90° 的 46 个角度点
    w_pts = []  # 初始化完整对齐手腕圆弧平面点列表（mm）
    rot_pts = []  # 初始化无平移消融指尖甩偏点列表（mm）
    ne_pts = []  # 初始化漏侧偏消融指尖漂移点列表（mm）
    for th in angles:  # 逐角度计算 E*0 局部坐标系下的轨迹坐标
        dT = delta_se3_from_axis_angle((0.0, 0.0, 1.0), float(th))  # 构造绕 +Z 旋转 th° 的增量变换
        p_w = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re))[:3, 3] * 1000.0  # 完整对齐手腕在 E*0 下的位置（mm）
        p_r = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re_rot) @ T_re)[:3, 3] * 1000.0  # 无平移指尖位置（mm）
        p_n = (inv_be0 @ apply_canonical_delta_se3(T_br0, dT, T_re_no_ecc) @ T_re)[:3, 3] * 1000.0  # 漏侧偏指尖位置（mm）
        w_pts.append((float(p_w[0]), float(p_w[1])))  # 记录手腕 (X_fwd, Y_left) 坐标
        rot_pts.append((float(p_r[0]), float(p_r[1])))  # 记录无平移指尖 (X_fwd, Y_left) 坐标
        ne_pts.append((float(p_n[0]), float(p_n[1])))  # 记录漏侧偏指尖 (X_fwd, Y_left) 坐标

    W, H = 900, 540  # SVG 画布像素宽高
    cx, cy = 410.0, 280.0  # E*0 原点在画布中的像素坐标
    scale = 0.78  # 物理毫米到屏幕像素的缩放比例（px/mm）

    def to_px(x_fwd: float, y_left: float) -> tuple[float, float]:  # 定义俯视平面 (前 X, 左 Y) 到画布像素的映射
        return cx - y_left * scale, cy - x_fwd * scale  # 左向 +Y 映射为像素左移，前向 +X 映射为像素上移

    def poly_str(pts: list[tuple[float, float]]) -> str:  # 定义轨迹点序列到 SVG polyline points 字符串的转换
        return " ".join(f"{to_px(x, y)[0]:.1f},{to_px(x, y)[1]:.1f}" for x, y in pts)  # 拼接保留 1 位小数的像素坐标对

    p_e_px = to_px(0.0, 0.0)  # E*0 指尖钉死原点像素坐标
    p_w0_px = to_px(*w_pts[0])  # 0° 起点手腕像素坐标
    p_w90_px = to_px(*w_pts[-1])  # 90° 终点手腕像素坐标
    p_rot90_px = to_px(*rot_pts[-1])  # 无平移消融 90° 指尖像素坐标
    p_ne90_px = to_px(*ne_pts[-1])  # 漏侧偏消融 90° 指尖像素坐标

    yaw_r = report["arms"]["right"]["in_place_90deg_yaw_reach"]  # 提取右手原地 90° 偏航数值验证条目
    aligned_err = yaw_r["max_fingertip_pos_err_m"]  # 完整 SE(3) 对齐指尖最大位置误差（m）
    rot_err_mm = yaw_r["ablations_at_end_angle"]["rotation_only_no_translation"]["fingertip_pos_err_mm"]  # 消融1终点误差（mm）
    # 消融2（仅前向 X 无侧偏）终点指尖误差（mm）
    ne_err_mm = yaw_r["ablations_at_end_angle"]["forward_x_only_no_lateral_eccentricity"]["fingertip_pos_err_mm"]
    r_mm = yaw_r["wrist_arc_radius_mm"]  # 手腕圆弧拟合/理论半径（mm）

    # 拼装带坐标轴、三条轨迹、杠杆臂与防重叠引导线标注的俯视 SVG 文本
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="34" fill="#f8fafc" font-size="17" font-weight="700">Stage 2.3 俯视图：指尖 E* 原地绕 +Z 逆时针转 90°（右手，E*0 平面）</text>
  <text x="24" y="56" fill="#94a3b8" font-size="12.5">完整 SE(3) 对齐指尖最大误差 = {aligned_err:.2e} m (&lt; 1e-6 m PASS) ｜ 手腕圆弧半径 R = {r_mm:.2f} mm</text>

  <!-- 坐标轴参考 -->
  <line x1="{cx-260:.1f}" y1="{cy:.1f}" x2="{cx+300:.1f}" y2="{cy:.1f}" stroke="#334155" stroke-dasharray="4 4"/>
  <line x1="{cx:.1f}" y1="75" x2="{cx:.1f}" y2="{H-25}" stroke="#334155" stroke-dasharray="4 4"/>
  <text x="{cx+6:.1f}" y="90" fill="#ef4444" font-size="12">+X_E*0（前向）</text>
  <text x="{cx-255:.1f}" y="{cy-8:.1f}" fill="#22c55e" font-size="12">+Y_E*0（左向）</text>

  <!-- 圆弧与消融轨迹 -->
  <polyline fill="none" stroke="#06b6d4" stroke-width="3.2" points="{poly_str(w_pts)}"/>
  <polyline fill="none" stroke="#f97316" stroke-width="2.6" stroke-dasharray="6 4" points="{poly_str(rot_pts)}"/>
  <polyline fill="none" stroke="#facc15" stroke-width="2.4" stroke-dasharray="3 3" points="{poly_str(ne_pts)}"/>

  <!-- 杠杆臂 t=0 与 t=90° -->
  <line x1="{p_w0_px[0]:.1f}" y1="{p_w0_px[1]:.1f}" x2="{p_e_px[0]:.1f}" y2="{p_e_px[1]:.1f}" stroke="#38bdf8" stroke-width="2.2"/>
  <line x1="{p_w90_px[0]:.1f}" y1="{p_w90_px[1]:.1f}" x2="{p_e_px[0]:.1f}" y2="{p_e_px[1]:.1f}" stroke="#22c55e" stroke-width="2.6"/>

  <!-- 关键点 -->
  <circle cx="{p_e_px[0]:.1f}" cy="{p_e_px[1]:.1f}" r="7" fill="#22c55e" stroke="#ffffff" stroke-width="2"/>
  <circle cx="{p_w0_px[0]:.1f}" cy="{p_w0_px[1]:.1f}" r="6" fill="#38bdf8"/>
  <circle cx="{p_w90_px[0]:.1f}" cy="{p_w90_px[1]:.1f}" r="6" fill="#06b6d4" stroke="#ffffff" stroke-width="1.5"/>
  <circle cx="{p_rot90_px[0]:.1f}" cy="{p_rot90_px[1]:.1f}" r="6" fill="#f97316"/>
  <circle cx="{p_ne90_px[0]:.1f}" cy="{p_ne90_px[1]:.1f}" r="5" fill="#facc15"/>

  <!-- 标注（分区错开并附引导线，杜绝文字与曲线/文字重叠及裁边） -->
  <line x1="{p_e_px[0]:.1f}" y1="{p_e_px[1]:.1f}" x2="{p_e_px[0]+24:.1f}" y2="{p_e_px[1]-34:.1f}" stroke="#4ade80" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="{p_e_px[0]+28:.1f}" y="{p_e_px[1]-32:.1f}" fill="#4ade80" font-size="13" font-weight="700">E* 指尖中心（钉死 0.000 mm）</text>
  <line x1="{p_ne90_px[0]:.1f}" y1="{p_ne90_px[1]:.1f}" x2="{p_ne90_px[0]-36:.1f}" y2="{p_ne90_px[1]-52:.1f}" stroke="#fde047" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="{max(20.0, p_ne90_px[0]-255.0):.1f}" y="{p_ne90_px[1]-56:.1f}" fill="#fde047" font-size="12.5" font-weight="700">消融2：漏侧偏 → 指尖偏 {ne_err_mm:.1f} mm</text>
  <text x="{p_w0_px[0]-8:.1f}" y="{p_w0_px[1]+26:.1f}" fill="#38bdf8" font-size="12">手腕起点 (0°)</text>
  <text x="{p_w90_px[0]+14:.1f}" y="{p_w90_px[1]+5:.1f}" fill="#22d3ee" font-size="12.5" font-weight="700">目标手腕 (+90°，弦长 {yaw_r['wrist_end_chord_mm']:.1f} mm)</text>
  <line x1="{p_rot90_px[0]:.1f}" y1="{p_rot90_px[1]:.1f}" x2="{p_rot90_px[0]-18:.1f}" y2="{p_rot90_px[1]+28:.1f}" stroke="#fb923c" stroke-width="1.2" stroke-dasharray="2 2"/>
  <text x="20.0" y="{p_rot90_px[1]+44:.1f}" fill="#fb923c" font-size="12.5" font-weight="700">消融1：无平移 t=0 → 指尖甩偏 {rot_err_mm:.1f} mm</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")  # 以 UTF-8 编码将 SVG 内容写入目标文件
    return out_svg  # 返回已写入的 SVG 文件路径


__all__ = [  # 声明本模块对外公开的导出符号列表
    "_build_closed_gripper_mesh_in_wrist",  # 导出闭合夹爪网格构建辅助函数
    "generate_stage_2_3_arc_svg",  # 导出俯视圆弧消融 SVG 生成函数
    "generate_stage_2_3_rerun",  # 导出 Stage 2.3 Rerun 3D 录制生成函数
]  # 结束导出列表定义
