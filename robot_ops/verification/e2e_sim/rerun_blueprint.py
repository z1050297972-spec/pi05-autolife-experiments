"""Rerun 3D AutoLife 310 验证台蓝图布局、时间序列样式表与静态场景注册（100% 纯 ASCII）。"""

from __future__ import annotations  # 启用延迟类型注解求值

from typing import Any  # 导入通用动态类型注解

import numpy as np  # 导入数值数组库用于位姿矩阵与边界提取

from embodiment_specs import VALID_ARM_SIDES
from verification.ascii_json import assert_pure_ascii

__all__ = [  # 模块对外导出的公共符号列表
    "SERIES_SPECS",  # 导出时间序列曲线样式定义表
    "build_blueprint",  # 导出 Rerun 界面蓝图构建函数
    "log_static_scene",  # 导出静态 URDF 与辅助参考场景记录函数
]  # 结束 __all__ 定义

# 静态时间序列样式（100% 纯 ASCII，四组曲线配色清晰区分 Raw vs Processed）
SERIES_SPECS: tuple[tuple[str, str, list[int], float], ...] = (  # 每项格式：(实体路径, 图例名, RGB 颜色, 线宽)
    # Tab 1A: Raw World/Base XYZ (Right arm X/Y/Z as representative)（Tab 1A：原始世界系/基座系 XYZ，以右臂为代表）
    ("curves/tab1_raw_xyz/1_raw_pika_R_x", "1_raw_pika_R_X_W", [255, 110, 110], 1.8),  # 原始 Pika 右臂世界系 X（m，红）
    ("curves/tab1_raw_xyz/1_raw_pika_R_y", "1_raw_pika_R_Y_W", [255, 175, 90], 1.8),  # 原始 Pika 右臂世界系 Y（m，橙）
    ("curves/tab1_raw_xyz/1_raw_pika_R_z", "1_raw_pika_R_Z_W", [255, 225, 100], 1.8),  # 原始 Pika 右臂世界系 Z（m，黄）
    ("curves/tab1_raw_xyz/2_raw_auto_R_x", "2_raw_auto_R_X_B", [85, 175, 255], 1.8),  # 原始 AutoLife 右臂基座系 X（m，蓝）
    ("curves/tab1_raw_xyz/2_raw_auto_R_y", "2_raw_auto_R_Y_B", [120, 230, 255], 1.8),  # 原始 AutoLife 右臂基座系 Y（m，浅青）
    ("curves/tab1_raw_xyz/2_raw_auto_R_z", "2_raw_auto_R_Z_B", [185, 140, 255], 1.8),  # 原始 AutoLife 右臂基座系 Z（m，紫）
    # Tab 1B / 2B: Processed Stage 2-3 E* Translation Step (mm)（Tab 1B/2B：Stage 2-3 规范 E* 平移步进增量，mm）
    ("curves/tab1_proc_estar_dp/3_proc_pika_R_dx", "3_proc_pika_R_dX", [255, 100, 100], 2.6),  # 处理后 Pika 右臂 E* 平移 dX（粗红）
    ("curves/tab1_proc_estar_dp/3_proc_pika_R_dy", "3_proc_pika_R_dY", [70, 230, 110], 2.6),  # 处理后 Pika 右臂 E* 平移 dY（粗绿）
    ("curves/tab1_proc_estar_dp/3_proc_pika_R_dz", "3_proc_pika_R_dZ", [80, 160, 255], 2.6),  # 处理后 Pika 右臂 E* 平移 dZ（粗蓝）
    ("curves/tab1_proc_estar_dp/4_proc_auto_R_dx", "4_proc_auto_R_dX", [255, 220, 70], 1.4),  # 处理后 AutoLife 右臂 E* 平移 dX（细黄，叠压比对）
    ("curves/tab1_proc_estar_dp/4_proc_auto_R_dy", "4_proc_auto_R_dY", [235, 115, 255], 1.4),  # 处理后 AutoLife 右臂 E* 平移 dY（细品红）
    ("curves/tab1_proc_estar_dp/4_proc_auto_R_dz", "4_proc_auto_R_dZ", [90, 245, 245], 1.4),  # 处理后 AutoLife 右臂 E* 平移 dZ（细青）
    # Tab 1C: Raw Gripper (Pika mm vs AutoLife Motor deg)（Tab 1C：原始夹爪读数，Pika 毫米 vs AutoLife 电机角度）
    ("curves/tab1_raw_gripper/1_raw_pika_L_mm", "1_raw_pika_L_mm", [255, 150, 80], 2.0),  # 原始 Pika 左夹爪开度（mm，橙）
    ("curves/tab1_raw_gripper/1_raw_pika_R_mm", "1_raw_pika_R_mm", [255, 95, 95], 2.0),  # 原始 Pika 右夹爪开度（mm，红）
    ("curves/tab1_raw_gripper/2_raw_auto_L_deg", "2_raw_auto_L_deg", [80, 200, 255], 2.0),  # 原始 AutoLife 左夹爪电机角（deg，蓝）
    ("curves/tab1_raw_gripper/2_raw_auto_R_deg", "2_raw_auto_R_deg", [190, 120, 255], 2.0),  # 原始 AutoLife 右夹爪电机角（deg，紫）
    # Tab 1D: Processed Gripper [0..1]（Tab 1D：归一化处理后的夹爪开合度 [0, 1]）
    ("curves/tab1_proc_gripper/3_proc_pika_L_g01", "3_proc_pika_L_g01", [55, 235, 110], 2.8),  # 处理后 Pika 左夹爪归一化开度（粗绿）
    ("curves/tab1_proc_gripper/4_proc_auto_L_g01", "4_proc_auto_L_g01", [255, 225, 70], 1.4),  # 处理后 AutoLife 左夹爪归一化开度（细黄）
    ("curves/tab1_proc_gripper/3_proc_pika_R_g01", "3_proc_pika_R_g01", [235, 85, 235], 2.8),  # 处理后 Pika 右夹爪归一化开度（粗品红）
    ("curves/tab1_proc_gripper/4_proc_auto_R_g01", "4_proc_auto_R_g01", [80, 240, 250], 1.4),  # 处理后 AutoLife 右夹爪归一化开度（细青）
    # Tab 2A: Raw Local Trans Step (mm)（Tab 2A：未对齐腕部系的原始局部平移步进，mm）
    ("curves/tab2_raw_local_dp/1_raw_pika_R_dy", "1_raw_pika_R_dY", [70, 230, 110], 2.0),  # 原始 Pika 右腕局部 dY（mm，绿）
    ("curves/tab2_raw_local_dp/1_raw_pika_R_dz", "1_raw_pika_R_dZ", [80, 160, 255], 2.0),  # 原始 Pika 右腕局部 dZ（mm，蓝）
    ("curves/tab2_raw_local_dp/2_raw_auto_R_dy", "2_raw_auto_R_dY", [255, 140, 60], 2.0),  # 原始 AutoLife 右腕局部 dY（mm，橙）
    ("curves/tab2_raw_local_dp/2_raw_auto_R_dz", "2_raw_auto_R_dZ", [245, 90, 210], 2.0),  # 原始 AutoLife 右腕局部 dZ（mm，品红）
    # Tab 2C: Raw Local Rot Step (deg)（Tab 2C：未对齐腕部系的原始局部旋转步进，deg，用于展示轴互换）
    ("curves/tab2_raw_local_dr/1_raw_pika_R_dp", "1_raw_pika_R_dPitch", [70, 230, 110], 2.0),  # 原始 Pika 右腕局部 Pitch 增量（deg，绿）
    ("curves/tab2_raw_local_dr/1_raw_pika_R_dy", "1_raw_pika_R_dYaw", [80, 160, 255], 2.0),  # 原始 Pika 右腕局部 Yaw 增量（deg，蓝）
    ("curves/tab2_raw_local_dr/2_raw_auto_R_dp", "2_raw_auto_R_dPitch", [255, 140, 60], 2.0),  # 原始 AutoLife 右腕局部 Pitch 增量（deg，橙）
    ("curves/tab2_raw_local_dr/2_raw_auto_R_dy", "2_raw_auto_R_dYaw", [245, 90, 210], 2.0),  # 原始 AutoLife 右腕局部 Yaw 增量（deg，品红）
    # Tab 2D: Processed E* Rot Step (deg)（Tab 2D：规范 E* 对齐后的局部旋转步进，deg）
    ("curves/tab2_proc_estar_dr/3_proc_pika_R_dp", "3_proc_pika_R_dPitch", [70, 230, 110], 2.6),  # 处理后 Pika 右臂 E* Pitch 增量（粗绿）
    ("curves/tab2_proc_estar_dr/3_proc_pika_R_dy", "3_proc_pika_R_dYaw", [80, 160, 255], 2.6),  # 处理后 Pika 右臂 E* Yaw 增量（粗蓝）
    ("curves/tab2_proc_estar_dr/4_proc_auto_R_dp", "4_proc_auto_R_dPitch", [255, 220, 70], 1.4),  # 处理后 AutoLife 右臂 E* Pitch 增量（细黄）
    ("curves/tab2_proc_estar_dr/4_proc_auto_R_dy", "4_proc_auto_R_dYaw", [90, 245, 245], 1.4),  # 处理后 AutoLife 右臂 E* Yaw 增量（细青）
    # Tab 3A: Stage 4 Base B XYZ (m)（Tab 3A：Stage 4 基座系 B 下的右臂 XYZ 位置，m）
    ("curves/tab3_proc_base_xyz/3_proc_pika_R_x", "3_proc_pika_R_xB", [255, 95, 95], 2.6),  # Pika 右臂基座系 X 坐标（粗红）
    ("curves/tab3_proc_base_xyz/3_proc_pika_R_y", "3_proc_pika_R_yB", [70, 230, 110], 2.6),  # Pika 右臂基座系 Y 坐标（粗绿）
    ("curves/tab3_proc_base_xyz/3_proc_pika_R_z", "3_proc_pika_R_zB", [80, 160, 255], 2.6),  # Pika 右臂基座系 Z 坐标（粗蓝）
    ("curves/tab3_proc_base_xyz/4_proc_auto_R_x", "4_proc_auto_R_xB", [255, 220, 70], 1.4),  # AutoLife 右臂基座系 X 坐标（细黄）
    ("curves/tab3_proc_base_xyz/4_proc_auto_R_y", "4_proc_auto_R_yB", [235, 115, 255], 1.4),  # AutoLife 右臂基座系 Y 坐标（细品红）
    ("curves/tab3_proc_base_xyz/4_proc_auto_R_z", "4_proc_auto_R_zB", [90, 245, 245], 1.4),  # AutoLife 右臂基座系 Z 坐标（细青）
    # Tab 3B: Stage 4 Inter-Hand H_t XYZ (m)（Tab 3B：Stage 4 双手相对变换 H_t 的平移分量，m）
    ("curves/tab3_proc_inter_hand/3_proc_pika_H_x", "3_proc_pika_Hx", [255, 95, 95], 2.6),  # Pika 双手相对平移 Hx（粗红）
    ("curves/tab3_proc_inter_hand/3_proc_pika_H_y", "3_proc_pika_Hy", [70, 230, 110], 2.6),  # Pika 双手相对平移 Hy（粗绿）
    ("curves/tab3_proc_inter_hand/3_proc_pika_H_z", "3_proc_pika_Hz", [80, 160, 255], 2.6),  # Pika 双手相对平移 Hz（粗蓝）
    ("curves/tab3_proc_inter_hand/4_proc_auto_H_x", "4_proc_auto_Hx", [255, 220, 70], 1.4),  # AutoLife 双手相对平移 Hx（细黄）
    ("curves/tab3_proc_inter_hand/4_proc_auto_H_y", "4_proc_auto_Hy", [235, 115, 255], 1.4),  # AutoLife 双手相对平移 Hy（细品红）
    ("curves/tab3_proc_inter_hand/4_proc_auto_H_z", "4_proc_auto_Hz", [90, 245, 245], 1.4),  # AutoLife 双手相对平移 Hz（细青）
    # Tab 3C & 3D: Stage 4 Base B RPY (deg)（Tab 3C/3D：Stage 4 基座系 B 下左右臂欧拉角 RPY，deg）
    ("curves/tab3_proc_base_rpy_l/3_pika_r", "3_pika_L_Roll", [255, 95, 95], 2.6),  # Pika 左臂基座系 Roll 角（粗红）
    ("curves/tab3_proc_base_rpy_l/3_pika_p", "3_pika_L_Pitch", [70, 230, 110], 2.6),  # Pika 左臂基座系 Pitch 角（粗绿）
    ("curves/tab3_proc_base_rpy_l/3_pika_y", "3_pika_L_Yaw", [80, 160, 255], 2.6),  # Pika 左臂基座系 Yaw 角（粗蓝）
    ("curves/tab3_proc_base_rpy_l/4_auto_r", "4_auto_L_Roll", [255, 220, 70], 1.4),  # AutoLife 左臂基座系 Roll 角（细黄）
    ("curves/tab3_proc_base_rpy_l/4_auto_p", "4_auto_L_Pitch", [235, 115, 255], 1.4),  # AutoLife 左臂基座系 Pitch 角（细品红）
    ("curves/tab3_proc_base_rpy_l/4_auto_y", "4_auto_L_Yaw", [90, 245, 245], 1.4),  # AutoLife 左臂基座系 Yaw 角（细青）
    ("curves/tab3_proc_base_rpy_r/3_pika_r", "3_pika_R_Roll", [255, 95, 95], 2.6),  # Pika 右臂基座系 Roll 角（粗红）
    ("curves/tab3_proc_base_rpy_r/3_pika_p", "3_pika_R_Pitch", [70, 230, 110], 2.6),  # Pika 右臂基座系 Pitch 角（粗绿）
    ("curves/tab3_proc_base_rpy_r/3_pika_y", "3_pika_R_Yaw", [80, 160, 255], 2.6),  # Pika 右臂基座系 Yaw 角（粗蓝）
    ("curves/tab3_proc_base_rpy_r/4_auto_r", "4_auto_R_Roll", [255, 220, 70], 1.4),  # AutoLife 右臂基座系 Roll 角（细黄）
    ("curves/tab3_proc_base_rpy_r/4_auto_p", "4_auto_R_Pitch", [235, 115, 255], 1.4),  # AutoLife 右臂基座系 Pitch 角（细品红）
    ("curves/tab3_proc_base_rpy_r/4_auto_y", "4_auto_R_Yaw", [90, 245, 245], 1.4),  # AutoLife 右臂基座系 Yaw 角（细青）
    # Tab 4: Stage 5 ROS2 Quaternions, Gripper Motor & IK Err（Tab 4：Stage 5 ROS2 四元数连续性、夹爪电机角与 IK 误差）
    ("metrics/quat_left/qx", "L_qx", [245, 85, 85], 2.0),  # 左臂发布四元数分量 qx（红）
    ("metrics/quat_left/qy", "L_qy", [70, 225, 110], 2.0),  # 左臂发布四元数分量 qy（绿）
    ("metrics/quat_left/qz", "L_qz", [75, 155, 255], 2.0),  # 左臂发布四元数分量 qz（蓝）
    ("metrics/quat_left/qw", "L_qw", [245, 210, 70], 2.0),  # 左臂发布四元数实部 qw（黄）
    ("metrics/quat_right/qx", "R_qx", [245, 85, 85], 2.0),  # 右臂发布四元数分量 qx（红）
    ("metrics/quat_right/qy", "R_qy", [70, 225, 110], 2.0),  # 右臂发布四元数分量 qy（绿）
    ("metrics/quat_right/qz", "R_qz", [75, 155, 255], 2.0),  # 右臂发布四元数分量 qz（蓝）
    ("metrics/quat_right/qw", "R_qw", [245, 210, 70], 2.0),  # 右臂发布四元数实部 qw（黄）
    ("metrics/gripper_motor_deg/left", "L_motor_deg", [55, 235, 110], 2.0),  # 左夹爪电机指令角（0=张开，360=闭合 deg）
    ("metrics/gripper_motor_deg/right", "R_motor_deg", [235, 85, 235], 2.0),  # 右夹爪电机指令角（0=张开，360=闭合 deg）
    ("metrics/ik_err_mm/left", "L_ik_pos_err_mm", [55, 235, 110], 2.0),  # 左臂 7 自由度 IK 位置跟踪误差（mm）
    ("metrics/ik_err_mm/right", "R_ik_pos_err_mm", [235, 85, 235], 2.0),  # 右臂 7 自由度 IK 位置跟踪误差（mm）
)  # 结束 SERIES_SPECS 样式表


def build_blueprint(rrb: Any, *, ref_name: str, flips_l: int, flips_r: int, has_video: bool) -> Any:  # 构建 Rerun 多视图闭环验证布局蓝图
    """构建 100% 纯 ASCII 的 Rerun 3D + 相机 + 4-Tab 曲线布局。"""
    t_3d = assert_pure_ascii(f"AutoLife 310 3D URDF (Stage 2-5 Closed-Loop, {ref_name})", "t_3d")  # 校验 3D 主视图标题为纯 ASCII
    t_head = assert_pure_ascii("Head RGB (base_0_rgb)", "t_head")  # 校验头部相机视图标题为纯 ASCII
    t_lw = assert_pure_ascii("Left Wrist RGB", "t_lw")  # 校验左腕相机视图标题为纯 ASCII
    t_rw = assert_pure_ascii("Right Wrist RGB", "t_rw")  # 校验右腕相机视图标题为纯 ASCII

    tab1 = rrb.Vertical(  # Tab 1：原始曲线与处理后曲线的 2x2 总览页
        rrb.Horizontal(  # 第一行：原始 XYZ 与处理后 E* 平移增量
            rrb.TimeSeriesView(  # 1A 子图：未处理的双源世界系/基座系 XYZ
                origin="curves/tab1_raw_xyz",  # 绑定原始 XYZ 曲线实体路径
                name=assert_pure_ascii("1A. RAW XYZ [Unprocessed: Pika W vs AutoLife B] (m)"),  # 纯 ASCII 子图标题
            ),  # 结束 1A 视图
            rrb.TimeSeriesView(  # 1B 子图：Stage 2-3 E* 局部平移步进
                origin="curves/tab1_proc_estar_dp",  # 绑定 E* 平移步进曲线路径
                name=assert_pure_ascii("1B. PROCESSED Stage 2-3 E* Step [Pika vs AutoLife] (mm)"),  # 纯 ASCII 子图标题
            ),  # 结束 1B 视图
        ),  # 结束第一行
        rrb.Horizontal(  # 第二行：原始夹爪量纲与归一化夹爪对比
            rrb.TimeSeriesView(  # 1C 子图：原始夹爪 mm vs 电机角 deg
                origin="curves/tab1_raw_gripper",  # 绑定原始夹爪曲线路径
                name=assert_pure_ascii("1C. RAW Gripper [Pika mm vs AutoLife Motor deg]"),  # 纯 ASCII 子图标题
            ),  # 结束 1C 视图
            rrb.TimeSeriesView(  # 1D 子图：归一化后夹爪开合度 [0, 1]
                origin="curves/tab1_proc_gripper",  # 绑定归一化夹爪曲线路径
                name=assert_pure_ascii("1D. PROCESSED Gripper [Pika g01 vs AutoLife g01]"),  # 纯 ASCII 子图标题
            ),  # 结束 1D 视图
        ),  # 结束第二行
        name=assert_pure_ascii("1. 4-Curve Overview (Raw vs Processed)"),  # 设置 Tab 1 标签名
    )  # 结束 Tab 1 布局
    tab2 = rrb.Vertical(  # Tab 2：Stage 2 腕部系对齐到规范 E* 系的证据页
        rrb.Horizontal(  # 第一行：平移步进对齐前后对比
            rrb.TimeSeriesView(  # 2A 子图：原始局部腕部系平移步进
                origin="curves/tab2_raw_local_dp",  # 绑定原始局部平移路径
                name=assert_pure_ascii("2A. RAW Local Trans Step [Pika vs AutoLife Wrist] (mm)"),  # 纯 ASCII 子图标题
            ),  # 结束 2A 视图
            rrb.TimeSeriesView(  # 2B 子图：对齐到 E* 后的平移步进（复用 1B 实体）
                origin="curves/tab1_proc_estar_dp",  # 复用处理后 E* 平移曲线路径
                name=assert_pure_ascii("2B. PROCESSED E* Trans Step [Pika vs AutoLife] (mm)"),  # 纯 ASCII 子图标题
            ),  # 结束 2B 视图
        ),  # 结束第一行
        rrb.Horizontal(  # 第二行：旋转步进对齐前后对比
            rrb.TimeSeriesView(  # 2C 子图：未旋转对齐前的轴互换增量
                origin="curves/tab2_raw_local_dr",  # 绑定原始局部旋转路径
                name=assert_pure_ascii("2C. RAW Local Rot Step [Rx(+90) Swapped] (deg)"),  # 纯 ASCII 子图标题
            ),  # 结束 2C 视图
            rrb.TimeSeriesView(  # 2D 子图：对齐到 E* 后的旋转增量
                origin="curves/tab2_proc_estar_dr",  # 绑定处理后 E* 旋转路径
                name=assert_pure_ascii("2D. PROCESSED E* Rot Step [Aligned] (deg)"),  # 纯 ASCII 子图标题
            ),  # 结束 2D 视图
        ),  # 结束第二行
        name=assert_pure_ascii("2. Stage 2 Proof (Raw Wrist vs E*)"),  # 设置 Tab 2 标签名
    )  # 结束 Tab 2 布局
    tab3 = rrb.Vertical(  # Tab 3：Stage 4 基座系 B 与双手相对位姿 H_t 一致性证据页
        rrb.Horizontal(  # 第一行：基座系位置与双手相对平移
            rrb.TimeSeriesView(  # 3A 子图：基座系 B 下末端 XYZ 对比
                origin="curves/tab3_proc_base_xyz",  # 绑定基座系 XYZ 曲线路径
                name=assert_pure_ascii("3A. PROCESSED Stage 4 Base B XYZ [Target vs FK] (m)"),  # 纯 ASCII 子图标题
            ),  # 结束 3A 视图
            rrb.TimeSeriesView(  # 3B 子图：双手相对变换 H_t 平移对比
                origin="curves/tab3_proc_inter_hand",  # 绑定双手相对平移曲线路径
                name=assert_pure_ascii("3B. PROCESSED Stage 4 Inter-Hand H_t [Pika vs AutoLife] (m)"),  # 纯 ASCII 子图标题
            ),  # 结束 3B 视图
        ),  # 结束第一行
        rrb.Horizontal(  # 第二行：左右臂基座系姿态 RPY 对比
            rrb.TimeSeriesView(  # 3C 子图：左臂在基座系 B 下的 RPY（deg）
                origin="curves/tab3_proc_base_rpy_l",  # 绑定左臂 RPY 曲线路径
                name=assert_pure_ascii("3C. PROCESSED Stage 4 Left RPY in B [Target vs FK] (deg)"),  # 纯 ASCII 子图标题
            ),  # 结束 3C 视图
            rrb.TimeSeriesView(  # 3D 子图：右臂在基座系 B 下的 RPY（deg）
                origin="curves/tab3_proc_base_rpy_r",  # 绑定右臂 RPY 曲线路径
                name=assert_pure_ascii("3D. PROCESSED Stage 4 Right RPY in B [Target vs FK] (deg)"),  # 纯 ASCII 子图标题
            ),  # 结束 3D 视图
        ),  # 结束第二行
        name=assert_pure_ascii("3. Stage 4 Proof (Base B & Inter-Hand)"),  # 设置 Tab 3 标签名
    )  # 结束 Tab 3 布局
    tab4 = rrb.Vertical(  # Tab 4：Stage 5 下发四元数连续性、夹爪与 IK 误差页
        rrb.Horizontal(  # 第一行：左右臂 ROS2 发布四元数分量
            rrb.TimeSeriesView(  # 4A 子图：左臂四元数曲线并在标题中展示翻转次数
                origin="metrics/quat_left",  # 绑定左臂四元数路径
                name=assert_pure_ascii(f"4A. Stage 5 ROS2 Quat Left (flips={flips_l})"),  # 标题嵌入左臂翻转计数
            ),  # 结束 4A 视图
            rrb.TimeSeriesView(  # 4B 子图：右臂四元数曲线并在标题中展示翻转次数
                origin="metrics/quat_right",  # 绑定右臂四元数路径
                name=assert_pure_ascii(f"4B. Stage 5 ROS2 Quat Right (flips={flips_r})"),  # 标题嵌入右臂翻转计数
            ),  # 结束 4B 视图
        ),  # 结束第一行
        rrb.Horizontal(  # 第二行：夹爪电机指令与逆解跟踪误差
            rrb.TimeSeriesView(  # 4C 子图：夹爪电机指令角度（deg）
                origin="metrics/gripper_motor_deg",  # 绑定夹爪电机角路径
                name=assert_pure_ascii("4C. Stage 5 Gripper Motor [0=Open, 360=Closed deg]"),  # 纯 ASCII 子图标题
            ),  # 结束 4C 视图
            rrb.TimeSeriesView(  # 4D 子图：7 自由度 URDF IK 位置误差（mm）
                origin="metrics/ik_err_mm",  # 绑定 IK 误差曲线路径
                name=assert_pure_ascii("4D. 7-DOF URDF IK Tracking Error (mm)"),  # 纯 ASCII 子图标题
            ),  # 结束 4D 视图
        ),  # 结束第二行
        name=assert_pure_ascii("4. Stage 5 Proof (ROS2 Quats & IK)"),  # 设置 Tab 4 标签名
    )  # 结束 Tab 4 布局

    right_rows: list[Any] = []  # 右侧纵向分栏面板列表（可选视频行 + 曲线 Tabs）
    if has_video:  # 存在相机图像流时在顶部添加 2D 视频面板
        right_rows.append(  # 追加顶部视频水平布局行
            rrb.Horizontal(  # 左侧头部主视图，右侧上下堆叠双腕视图
                rrb.Spatial2DView(origin="video/head_rgb", name=t_head),  # 头部 RGB 相机画面
                rrb.Vertical(  # 双腕 RGB 垂直分栏
                    rrb.Spatial2DView(origin="video/left_wrist_rgb", name=t_lw),  # 左腕 RGB 相机画面
                    rrb.Spatial2DView(origin="video/right_wrist_rgb", name=t_rw),  # 右腕 RGB 相机画面
                ),  # 结束双腕垂直分栏
                column_shares=[3, 2],  # 头部与双腕列宽比例 3:2
            )  # 结束视频水平布局
        )  # 结束视频行追加
    right_rows.append(rrb.Tabs(tab1, tab2, tab3, tab4))  # 追加四个证据 Tab 面板

    return rrb.Blueprint(  # 组装完整 Rerun 蓝图对象
        rrb.Horizontal(  # 左右双主栏：左 3D 机器人，右视频与曲线
            rrb.Spatial3DView(origin="autolife", name=t_3d),  # 左侧 AutoLife 3D URDF 场景视图
            rrb.Vertical(*right_rows, row_shares=[3, 5] if has_video else [1]),  # 有视频按 3:5 分配行高，无视频占满
            column_shares=[5, 6],  # 3D 视图与右侧面板列宽比例 5:6
        ),  # 结束主水平分栏
        collapse_panels=True,  # 默认折叠侧边工具栏留出更大可视区域
    )  # 结束 Blueprint 返回


def log_static_scene(  # 向 Rerun 记录静态 URDF、曲线样式与安全包围盒
    rr: Any,  # rerun SDK 模块引用
    rec: Any,  # Rerun RecordingStream 记录流对象
    urdf_tree: Any,  # 已加载的 URDF 可视化树对象
    T_B_C: np.ndarray,  # 机器人基座系到头部相机光学系的 4x4 外参矩阵
    ws_min: np.ndarray,  # Stage 5 安全工作空间最小边界 [x, y, z]（m）
    ws_max: np.ndarray,  # Stage 5 安全工作空间最大边界 [x, y, z]（m）
) -> None:  # 无返回值，直接写入静态记录
    """记录静态 URDF、序列样式、前额相机光学系 C_robot 与 Stage 5 安全工作空间线框。"""
    urdf_tree.log_urdf_to_recording(rec)  # 将机器人 URDF 网格与层级写入录制流
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # 声明 3D 根系为右手 Z 轴向上坐标系

    for path_s, name_s, rgb, width in SERIES_SPECS:  # 遍历样式表注册每条曲线的静态颜色、图例与线宽
        rec.log(  # 写入单条时序曲线静态样式
            path_s,  # 时序实体路径
            rr.SeriesLines(colors=[rgb], names=[assert_pure_ascii(name_s, path_s)], widths=[width]),  # 配置配色、纯 ASCII 名称与线宽
            static=True,  # 标记为静态元数据跨所有时间帧生效
        )  # 结束单条样式日志

    p_cam, R_cam = T_B_C[:3, 3], T_B_C[:3, :3]  # 提取相机原点平移（m）与 3x3 旋转矩阵
    rec.log(  # 在 3D 场景绘制前额相机光学系 C_robot 三轴箭头
        "autolife/head_camera/C_robot_axes",  # 相机坐标轴实体路径
        rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 绑定到机器人零点基座坐标系
        rr.Arrows3D(  # 绘制长度为 0.12 m 的 RGB 三轴箭头
            origins=[p_cam.tolist()] * 3,  # 三条箭头共享相机光心原点
            vectors=[(R_cam[:, 0] * 0.12).tolist(), (R_cam[:, 1] * 0.12).tolist(), (R_cam[:, 2] * 0.12).tolist()],  # X/Y/Z 单位轴缩放至 0.12 m
            colors=[[255, 60, 60], [50, 230, 90], [60, 150, 255]],  # 红=X、绿=Y、蓝=Z
            labels=[assert_pure_ascii("C_+X_Right"), assert_pure_ascii("C_+Y_Down"), assert_pure_ascii("C_+Z_Fwd")],  # 光学系方向标注（纯 ASCII）
            radii=0.0035,  # 箭头圆柱半径（m）
        ),  # 结束 Arrows3D 定义
        static=True,  # 静态显示不随帧变化
    )  # 结束相机坐标轴日志
    x0, y0, z0 = [float(v) for v in ws_min]  # 解包工作空间最小角点坐标（m）
    x1, y1, z1 = [float(v) for v in ws_max]  # 解包工作空间最大角点坐标（m）
    bc = [  # 枚举轴对齐包围盒的 8 个顶点坐标
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],  # 底面四个角点（z=z0）
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],  # 顶面四个角点（z=z1）
    ]  # 结束顶点列表
    box_strips = [  # 构造包围盒 12 条棱的折线列表
        [bc[0], bc[1], bc[2], bc[3], bc[0]],  # 底面闭合矩形框
        [bc[4], bc[5], bc[6], bc[7], bc[4]],  # 顶面闭合矩形框
        [bc[0], bc[4]], [bc[1], bc[5]], [bc[2], bc[6]], [bc[3], bc[7]],  # 四条竖直立柱棱边
    ]  # 结束折线列表
    rec.log(  # 绘制 Stage 5 安全工作空间黄色线框
        "autolife/stage5_safety_box",  # 安全包围盒实体路径
        rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 绑定到机器人基座零点坐标系
        rr.LineStrips3D(strips=box_strips, colors=[[230, 200, 70]] * len(box_strips), radii=[0.0018] * len(box_strips)),  # 统一黄色、线半径 1.8 mm
        static=True,  # 静态显示工作空间边界
    )  # 结束安全包围盒日志

    for side in VALID_ARM_SIDES:  # 遍历左右双臂注册动态坐标轴与轨迹的参考坐标系
        rec.log(f"autolife/e_star/{side}_axes", rr.CoordinateFrame("autolife/Link_Zero_Point"), static=True)  # 绑定 E* 坐标轴到基座零点系
        for tname in ("fingertip_trail", "wrist_trail"):  # 为指尖与腕部两条历史轨迹绑定参考系
            rec.log(f"autolife/trails/{side}_{tname}", rr.CoordinateFrame("autolife/Link_Zero_Point"), static=True)  # 静态绑定轨迹实体到基座零点系
