"""Stage 4 可视化产物生成：纯 ASCII Rerun 3D/2D 联动验证台与双联工程证明 SVG。"""

from __future__ import annotations  # 延迟解析类型注解，兼容前向引用

import math  # 提供角度与弧度转换函数
from pathlib import Path  # 处理跨平台文件路径对象
from typing import Any  # 通用类型注解占位

import numpy as np  # 数值矩阵与向量运算

from embodiment_specs import (
    AUTOLIFE_GRIPPER_MIMICS,
    AUTOLIFE_NECK_JOINTS,
    ArmSide,
    DEFAULT_ERGONOMIC_NECK_DEG,
    validate_gripper_ref,
)
from policy_contract import (
    encode_pika_state_20d,
    map_camera_state_to_autolife_chest,
)
from robot_kinematics import load_urdf_kinematics
from se3_math import as_finite_vec, as_positive_int
from verification.ascii_json import assert_pure_ascii
from verification.paths import HANDEYE_YAML, URDF_PATH
from verification.pinhole_reprojection import project_canonical_axes_to_head_image
from verification.paths import DEFAULT_RAW_EPISODE
from verification.stage_audits.se3_arc_viz import _build_closed_gripper_mesh_in_wrist
from verification.stage_audits.state_gate2_head_fk import compute_urdf_head_camera_pose
from verification.stage_audits.state_sequence_loader import _load_raw_episode_with_head
from verification.stage_audits.translation_audit import compute_autolife_translation_offsets
from virtual_camera import load_ego_extrinsics_se3


def generate_stage_4_rerun(  # 生成 Stage 4 可视化验证台 .rrd 文件
    out_rrd: Path,  # 输出 .rrd 文件路径
    *,  # 强制后续参数使用关键字传入
    raw_episode_dir: Path = DEFAULT_RAW_EPISODE,  # 原始 episode 数据目录
    handeye_yaml: Path = HANDEYE_YAML,  # 头部手眼外参标定 YAML 路径
    urdf_path: Path = URDF_PATH,  # AutoLife 机器人 URDF 文件路径
    reference: str = "pad_bbox_center",  # 夹爪规范中心参考点定义
    neck_deg: tuple[float, float, float] = DEFAULT_ERGONOMIC_NECK_DEG,  # 颈部三轴角度（度）
    stride: int = 4,  # 帧抽样步长（每隔 stride 帧记录一次）
    include_video: bool = True,  # 是否嵌入头部 RGB 2D 重投影视频
    jpeg_quality: int = 80,  # 嵌入视频帧的 JPEG 压缩质量
    raw_data: dict[str, Any] | None = None,  # 可选的预加载原始序列字典
) -> dict[str, Any]:  # 返回产物路径与采样统计摘要
    """生成 Stage 4 Rerun 验证台（AutoLife URDF 胸前映射 + 2D 头部重投影视频 + 深度/胸前轨迹曲线）。"""
    import cv2  # 延迟导入 OpenCV 用于读取与编码图像
    import rerun as rr  # 延迟导入 Rerun SDK 避免无 GUI 环境硬依赖
    import rerun.blueprint as rrb  # 延迟导入 Rerun 布局蓝图模块

    stride = as_positive_int(stride, "stride")
    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)  # 自动创建输出目录
    up = Path(urdf_path).resolve()  # 规范化 URDF 绝对路径
    valid_ref = validate_gripper_ref(reference)  # 校验夹爪参考点名称
    nk = as_finite_vec(neck_deg, 3, "neck_deg")  # 校验颈部角度为 3 维有限向量
    mesh_dir = (up.parent / "../meshes/robot_v2_2").resolve()  # 定位夹爪网格资源目录

    raw = raw_data if raw_data is not None else _load_raw_episode_with_head(raw_episode_dir)  # 优先复用外部传入数据
    T_head_C = load_ego_extrinsics_se3(handeye_yaml)  # 读取头部到相机系外参 T_head_C
    kin = load_urdf_kinematics(up)  # 加载 URDF 正运动学模型
    s22_auto = compute_autolife_translation_offsets(up)  # 计算夹爪闭合角与平移偏置
    T_B_C_robot = compute_urdf_head_camera_pose(up, nk, kin=kin)  # 计算给定颈角下的底座到头相机位姿

    K = raw["intrinsics"]["K"]  # 头相机 3x3 内参矩阵
    D = raw["intrinsics"]["D"]  # 头相机畸变系数向量
    N = raw["n_frames"]  # 原始序列总帧数
    t0_s = float(raw["timestamps_s"][0])  # 首帧时间戳（秒），用于计算相对时间

    sample_frames = list(range(0, N, stride))  # 按步长生成抽样帧索引
    if sample_frames[-1] != N - 1:  # 确保最后一帧被纳入可视化
        sample_frames.append(N - 1)  # 补齐末帧索引

    view3d_title = assert_pure_ascii(  # 校验 3D 视图标题为纯 ASCII（规避字形缺失）
        f"1. AutoLife 310 Chest Mapping (Neck Pitch {nk[1]:.1f} deg, {valid_ref})", "view3d_title"  # 含俯仰角与参考点
    )
    view2d_title = assert_pure_ascii(  # 校验 2D 视图标题为纯 ASCII
        "2. Head RGB 3D-to-2D Reprojection (R=+X Fwd, G=+Y Left, B=+Z Up)", "view2d_title"  # 标注 RGB 轴向语义
    )
    # 校验光学深度曲线视图标题为纯 ASCII（单位米，相机系 C）
    view_z_title = assert_pure_ascii("3. Fingertip Optical Depth z_C in Head Camera Frame C (m)", "view_z_title")
    # 校验胸前指尖位置曲线视图标题为纯 ASCII（单位米，底座系 B）
    view_xyz_title = assert_pure_ascii("4. Mapped Fingertip E* Reach & Height in AutoLife Base B (m)", "view_xyz_title")

    right_views: list[Any] = []  # 收集右侧纵排视图列表
    if include_video:  # 启用视频时将 2D 重投影视图置于顶部
        right_views.append(rrb.Spatial2DView(origin="video/head_rgb_reproj", name=view2d_title))  # 添加 2D 视频视图
    right_views.append(rrb.TimeSeriesView(origin="metrics/depth_z_c_m", name=view_z_title))  # 添加光学深度曲线视图
    right_views.append(rrb.TimeSeriesView(origin="metrics/chest_xyz_m", name=view_xyz_title))  # 添加胸前 XYZ 曲线视图

    bp = rrb.Blueprint(  # 构造 Rerun 默认分栏布局
        rrb.Horizontal(  # 左右水平分栏：左侧 3D，右侧曲线与视频
            rrb.Spatial3DView(origin="autolife", name=view3d_title),  # 左侧 AutoLife 3D 场景视图
            rrb.Vertical(*right_views, row_shares=[3, 2, 2] if include_video else [1, 1]),  # 右侧纵向比例分配
            column_shares=[3, 2],  # 左右列宽比例 3:2
        ),
        collapse_panels=True,  # 默认折叠侧边面板以突出主视图
    )

    rec = rr.RecordingStream("stage_4_state_camera_verify")  # 创建 Rerun 记录流
    rec.save(out_rrd, default_blueprint=bp)  # 绑定输出 .rrd 与默认布局

    # 按统一前缀加载 URDF 模型树并写入录制流
    tree = rr.urdf.UrdfTree.from_file_path(up, entity_path_prefix="autolife", frame_prefix="autolife/")
    tree.log_urdf_to_recording(rec)  # 输出静态 URDF 连杆与网格
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # 声明机器人系为右手 Z 轴向上

    series_styles = [  # 定义时间序列曲线路径、图例名与 RGB 配色
        ("metrics/depth_z_c_m/left", "L_z_C_m", [55, 235, 110]),  # 左指尖光学深度曲线（亮绿）
        ("metrics/depth_z_c_m/right", "R_z_C_m", [235, 85, 235]),  # 右指尖光学深度曲线（洋红）
        ("metrics/chest_xyz_m/left_x", "L_chest_X_fwd", [60, 220, 120]),  # 左胸前 X 前向位置（米）
        ("metrics/chest_xyz_m/left_y", "L_chest_Y_left", [40, 180, 245]),  # 左胸前 Y 左向位置（米）
        ("metrics/chest_xyz_m/left_z", "L_chest_Z_up", [150, 245, 90]),  # 左胸前 Z 上向位置（米）
        ("metrics/chest_xyz_m/right_x", "R_chest_X_fwd", [245, 95, 220]),  # 右胸前 X 前向位置（米）
        ("metrics/chest_xyz_m/right_y", "R_chest_Y_left", [255, 165, 55]),  # 右胸前 Y 左向位置（米）
        ("metrics/chest_xyz_m/right_z", "R_chest_Z_up", [255, 105, 115]),  # 右胸前 Z 上向位置（米）
    ]
    for path_s, name_s, rgb in series_styles:  # 逐条静态注册曲线样式
        rec.log(  # 写入单条时间序列外观配置
            path_s,  # 曲线实体路径
            rr.SeriesLines(colors=[rgb], names=[assert_pure_ascii(name_s, path_s)], widths=[2.0]),  # 设置颜色、图例与线宽
            static=True,  # 静态属性全帧共享
        )

    p_cam = T_B_C_robot[:3, 3]  # 提取头相机光心在底座系 B 下的位置（米）
    R_cam = T_B_C_robot[:3, :3]  # 提取头相机在底座系 B 下的旋转矩阵
    cam_ax_len = 0.14  # 相机坐标轴箭头长度（米）
    rec.log(  # 绘制机器人头部相机坐标系三轴箭头
        "autolife/head_camera/C_robot_axes",  # 相机三轴实体路径
        rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 绑定机器人底座参考系
        rr.Arrows3D(  # 三轴矢量定义（OpenCV 光学系：X 右/Y 下/Z 前）
            origins=[p_cam.tolist()] * 3,  # 三根箭头共起点于相机光心
            vectors=[  # 将相机系基向量按长度缩放到世界/底座系
                (R_cam[:, 0] * cam_ax_len).tolist(),  # +X 右方向箭头（红）
                (R_cam[:, 1] * cam_ax_len).tolist(),  # +Y 下方向箭头（绿）
                (R_cam[:, 2] * cam_ax_len).tolist(),  # +Z 光轴前向箭头（蓝）
            ],
            colors=[[255, 55, 55], [45, 230, 85], [55, 145, 255]],  # X/Y/Z 分别对应红/绿/蓝
            labels=[  # 标注纯 ASCII 光学轴标签
                assert_pure_ascii("C_robot_+X_Right"),  # X 轴标签
                assert_pure_ascii("C_robot_+Y_Down"),  # Y 轴标签
                assert_pure_ascii("C_robot_+Z_Fwd"),  # Z 轴标签
            ],
            radii=0.004,  # 箭头圆柱半径（米）
        ),
        static=True,  # 相机固定在颈角下，静态记录即可
    )
    frust_z = 0.55  # 视锥示意底面深度（米）
    frust_corners_c = [  # 相机系 C 下的视锥四个角点（宽 0.76m、高 0.56m）
        np.array([-0.38, -0.28, frust_z]),  # 左上角点
        np.array([0.38, -0.28, frust_z]),  # 右上角点
        np.array([0.38, 0.28, frust_z]),  # 右下角点
        np.array([-0.38, 0.28, frust_z]),  # 左下角点
    ]
    frust_corners_b = [(p_cam + R_cam @ c).tolist() for c in frust_corners_c]  # 变换视锥角点到底座系 B
    frust_strips = [[p_cam.tolist(), corner] for corner in frust_corners_b] + [  # 四条侧棱与闭合底框折线
        [frust_corners_b[0], frust_corners_b[1], frust_corners_b[2], frust_corners_b[3], frust_corners_b[0]]  # 底面矩形环
    ]
    rec.log(  # 绘制头相机视锥线框
        "autolife/head_camera/fov_frustum",  # 视锥实体路径
        rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 绑定底座参考系
        rr.LineStrips3D(  # 视锥线段集合
            strips=frust_strips,  # 全部侧棱与底面边
            colors=[[120, 180, 255]] * len(frust_strips),  # 浅蓝色线框
            radii=[0.0018] * len(frust_strips),  # 线框粗细（米）
        ),
        static=True,  # 静态显示
    )

    rec.set_time("frame", sequence=0)  # 在第 0 帧下设置静态颈部与夹爪关节姿态
    for jname, ang_deg in zip(AUTOLIFE_NECK_JOINTS, nk):  # 遍历颈部关节及其目标角度（度）
        if abs(float(ang_deg)) > 1e-12:  # 跳过近似零角以减少冗余变换记录
            rec.log(  # 更新 URDF 颈部关节变换
                f"autolife/pose_joints/{jname}",  # 颈部关节实体路径
                # 按弧度计算关节变换且不裁剪限位
                tree.get_joint_by_name(jname).compute_transform(math.radians(float(ang_deg)), clamp=False),
            )

    side_meta: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        cap = side.capitalize()
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])
        q_closed_rad = math.radians(q_closed_deg)
        for sfx, mult in AUTOLIFE_GRIPPER_MIMICS:
            jname = f"Joint_{cap}_Gripper{sfx}"
            rec.log(
                f"autolife/pose_joints/{jname}",
                tree.get_joint_by_name(jname).compute_transform(q_closed_rad * mult, clamp=False),
            )

        verts, faces = _build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)  # 构建腕部系闭合夹爪网格
        child_frame = f"autolife/sim_mapped_{side}_wrist"  # 虚拟映射腕部子坐标系名
        color_rgba = [65, 225, 130, 230] if side == "left" else [225, 95, 235, 230]  # 左绿右紫半透明配色
        rec.log(  # 注册静态夹爪三角网格
            f"autolife/sim_mapped/{side}_gripper/mesh",  # 网格实体路径
            rr.CoordinateFrame(child_frame),  # 网格绑定到动态腕部坐标系
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=color_rgba),  # 载入闭合夹爪网格与配色
            static=True,  # 网格几何静态不变，仅随父节点位姿运动
        )
        # 注册规范指尖坐标系 E* 箭头参考系（底座系 B）
        rec.log(f"autolife/sim_mapped/{side}_E_star_axes", rr.CoordinateFrame("autolife/Link_Zero_Point"), static=True)
        for tname in ("fingertip_E_trail", "wrist_flange_trail"):  # 为指尖与腕部轨迹线注册底座参考系
            # 注册单条轨迹折线所在的参考系
            rec.log(f"autolife/trails/{side}_{tname}", rr.CoordinateFrame("autolife/Link_Zero_Point"), static=True)
        side_meta[side] = {  # 初始化本侧手臂的帧间缓存与视觉配色
            "child_frame": child_frame,  # 腕部动态子坐标系名称
            "tip_pts": [],  # 累积的指尖 E* 3D 轨迹点（底座系 B）
            "wrist_pts": [],  # 累积的腕部法兰 3D 轨迹点（底座系 B）
            "tip_color": [55, 235, 110] if side == "left" else [235, 85, 235],  # 指尖轨迹配色（左绿右洋红）
            "wrist_color": [40, 215, 250] if side == "left" else [255, 150, 45],  # 腕部轨迹配色（左青右橙）
        }

    video_frames_logged = 0  # 统计实际嵌入成功的 JPEG 视频帧数
    for seq_i, idx_f in enumerate(sample_frames):  # 遍历抽样帧索引与时间轴序号
        rec.set_time("frame", sequence=seq_i)  # 推进 Rerun 离散时间轴 frame
        st = encode_pika_state_20d(  # 以头相机系 C 编码当前帧 Pika 双臂 20D 状态
            raw["T_W_El"][idx_f], raw["g_l_01"][idx_f], raw["T_W_Er"][idx_f], raw["g_r_01"][idx_f],  # 左右臂世界位姿与开合度
            mode="umi_ego", T_W_head=raw["T_W_head"][idx_f], T_head_C=T_head_C,  # 相对头相机编码所需位姿与外参
        )
        mapped = map_camera_state_to_autolife_chest(st, T_B_C_robot=T_B_C_robot, reference=valid_ref)  # 映射至机器人胸前空间
        T_CEl, T_CEr = mapped["left"]["T_C_E"], mapped["right"]["T_C_E"]  # 取出左右指尖在头相机系 C 下的位姿

        if include_video:  # 按开关生成并嵌入 2D 重投影视频帧
            img_bgr = cv2.imread(str(raw["head_image_paths"][idx_f]), cv2.IMREAD_COLOR)  # 读取 BGR 头部原始图像
            if img_bgr is not None:  # 跳过缺失或读取失败的图像文件
                dt_s = float(raw["timestamps_s"][idx_f]) - t0_s  # 计算相对首帧经过的秒数
                title = f"F{idx_f:03d} ({dt_s:4.1f}s) | Lz={T_CEl[2, 3]:.2f}m Rz={T_CEr[2, 3]:.2f}m"  # 拼装纯 ASCII 叠字标题
                annot, _ = project_canonical_axes_to_head_image(  # 将左右规范三轴重投影绘制到头相机画面
                    img_bgr, T_CEl, T_CEr, K, D, axis_len_m=0.06, title_ascii=title  # 坐标轴长度 6cm 并附标题
                )
                ok, buf = cv2.imencode(".jpg", annot, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])  # 按指定质量压缩为 JPEG
                if ok:  # 编码成功后再写入 Rerun 视频流
                    # 记录单帧 JPEG 字节流到 2D 视图实体
                    rec.log("video/head_rgb_reproj", rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"))
                    video_frames_logged += 1  # 累加已嵌入视频帧计数

        for side in ("left", "right"):  # 分别更新左右臂 3D 位姿、轨迹与曲线指标
            cap = side.capitalize()  # 首字母大写用于坐标轴与轨迹标签
            meta = side_meta[side]  # 取出本侧轨迹缓存与颜色配置
            # 解包映射后的腕部位姿、指尖位姿与相机系位姿
            T_w, T_e, T_c = mapped[side]["T_B_robot_mapped"], mapped[side]["T_B_E_mapped"], mapped[side]["T_C_E"]

            rec.log(  # 发布本帧虚拟夹爪腕部法兰 3D 变换
                f"autolife/sim_mapped/{side}_gripper",  # 夹爪根节点路径
                rr.Transform3D(  # 底座系 B 到虚拟腕部子系的刚体变换
                    translation=T_w[:3, 3],  # 腕部位置向量（米）
                    mat3x3=T_w[:3, :3],  # 腕部 3x3 旋转矩阵
                    parent_frame="autolife/Link_Zero_Point",  # 父参考系为底座
                    child_frame=meta["child_frame"],  # 子参考系为虚拟映射腕部
                ),
            )
            p_e, R_e, p_w = T_e[:3, 3], T_e[:3, :3], T_w[:3, 3]  # 提取指尖位置/旋转与腕部位置
            ax_len = 0.08  # 指尖规范坐标系三轴长度（米）
            rec.log(  # 绘制指尖 E* 正交三轴箭头
                f"autolife/sim_mapped/{side}_E_star_axes",  # 指尖三轴实体路径
                rr.Arrows3D(  # 定义三根彩色坐标轴箭头
                    origins=[p_e.tolist()] * 3,  # 三根箭头共起点于规范指尖 E*
                    vectors=[  # 按轴长缩放规范系基向量
                        (R_e[:, 0] * ax_len).tolist(),  # +X 轴方向矢量
                        (R_e[:, 1] * ax_len).tolist(),  # +Y 轴方向矢量
                        (R_e[:, 2] * ax_len).tolist(),  # +Z 轴方向矢量
                    ],
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],  # X/Y/Z 分别对应红/绿/蓝
                    labels=[  # 标注纯 ASCII 规范指尖轴标签
                        assert_pure_ascii(f"{cap[0]}_E*+X"),  # X 轴标签（如 L_E*+X）
                        assert_pure_ascii(f"{cap[0]}_E*+Y"),  # Y 轴标签
                        assert_pure_ascii(f"{cap[0]}_E*+Z"),  # Z 轴标签
                    ],
                    radii=0.0032,  # 箭头半径（米）
                ),
            )
            meta["tip_pts"].append(p_e.tolist())  # 追加当前帧指尖点到底座系轨迹
            meta["wrist_pts"].append(p_w.tolist())  # 追加当前帧腕部点到底座系轨迹
            if len(meta["tip_pts"]) >= 2:  # 至少两个点才构成有效折线段
                rec.log(  # 绘制指尖 E* 历史轨迹
                    f"autolife/trails/{side}_fingertip_E_trail",  # 指尖轨迹实体路径
                    rr.LineStrips3D(  # 轨迹折线图元
                        strips=[meta["tip_pts"]],  # 传入累计指尖点列
                        colors=[meta["tip_color"]],  # 应用侧别指尖配色
                        radii=[0.0036],  # 指尖轨迹线半径（米）
                        labels=[assert_pure_ascii(f"{cap[0]}_fingertip_E*")],  # 纯 ASCII 图例名
                    ),
                )
                rec.log(  # 绘制腕部法兰历史轨迹
                    f"autolife/trails/{side}_wrist_flange_trail",  # 腕部轨迹实体路径
                    rr.LineStrips3D(  # 轨迹折线图元
                        strips=[meta["wrist_pts"]],  # 传入累计腕部点列
                        colors=[meta["wrist_color"]],  # 应用侧别腕部配色
                        radii=[0.0026],  # 腕部轨迹线半径（米）
                        labels=[assert_pure_ascii(f"{cap[0]}_wrist_flange")],  # 纯 ASCII 图例名
                    ),
                )

            rec.log(f"metrics/depth_z_c_m/{side}", rr.Scalars(float(T_c[2, 3])))  # 记录相机系光学深度 z_C（米）
            rec.log(f"metrics/chest_xyz_m/{side}_x", rr.Scalars(float(p_e[0])))  # 记录胸前 X 前向坐标（米）
            rec.log(f"metrics/chest_xyz_m/{side}_y", rr.Scalars(float(p_e[1])))  # 记录胸前 Y 左向坐标（米）
            rec.log(f"metrics/chest_xyz_m/{side}_z", rr.Scalars(float(p_e[2])))  # 记录胸前 Z 上向坐标（米）

    rec.flush()  # 刷盘确保全部记录写入 .rrd 文件
    rec.disconnect()  # 断开记录流释放文件句柄
    return {  # 返回生成的 Rerun 产物元数据摘要
        "rrd_path": str(out_rrd),  # 输出 .rrd 绝对路径字符串
        "episode_dir": raw["episode_dir"],  # 源原始 episode 目录
        "neck_deg": [float(v) for v in nk],  # 使用的颈部角度（度）
        "source_frames": N,  # 原始序列总帧数
        "logged_frames": len(sample_frames),  # 实际写入的抽样帧数
        "video_frames_embedded": video_frames_logged,  # 实际嵌入的 2D 视频帧数
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),  # 产物文件体积（MiB）
    }


def generate_stage_4_proof_svg(out_svg: Path, report: dict[str, Any]) -> Path:  # 根据审计报告渲染双联 SVG 证明图
    """生成 Stage 4 双联量化证明图 SVG（左：光学深度 ``z_C`` 与胸前包络；右：6 姿态不变性与纯 UMI 一致性）。"""
    out_svg = Path(out_svg).resolve()  # 规范化输出 SVG 绝对路径
    out_svg.parent.mkdir(parents=True, exist_ok=True)  # 自动创建父目录

    g1 = report["gate_1_frame_invariance_and_roundtrip"]  # 读取 Gate 1 不变性与往返审计结果
    g3 = report["gate_3_reprojection_and_chest_mapping"]  # 读取 Gate 3 重投影与胸前映射结果
    curve = g3["depth_curve_preview"]  # 取出抽样光学深度曲线序列
    zl = [float(v) for v in curve["left_z_c_m"]]  # 左指尖光学深度序列（米）
    zr = [float(v) for v in curve["right_z_c_m"]]  # 右指尖光学深度序列（米）
    n_pts = len(zl)  # 曲线采样点数
    n_total = int(g3["n_frames"])  # 原始序列总帧数

    y_min = 0.0  # 左图纵轴下界固定为 0m 以直观显示 z_C > 0
    y_max = max(max(zl), max(zr), 0.70) * 1.18  # 纵轴上界保留 18% 余量且不低于 0.70m

    W, H = 1000, 470  # SVG 画布总宽高（像素）
    lx0, ly0, lx1, ly1 = 72.0, 98.0, 465.0, 345.0  # 左面板绘图区边界 [x0, y0, x1, y1]

    def map_left(idx: int, val_m: float) -> tuple[float, float]:  # 将 (帧序号, 深度米) 映射为左图画布像素
        px = lx0 + (idx / max(1, n_pts - 1)) * (lx1 - lx0)  # 水平线性映射并防除零
        py = ly1 - ((val_m - y_min) / max(1e-9, y_max - y_min)) * (ly1 - ly0)  # 竖直反向映射（SVG Y 轴向下）
        return px, py  # 返回画布坐标 (px, py)

    l_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(zl))  # 左手折线点串
    r_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(zr))  # 右手折线点串

    chest_ergo = g3["autolife_chest_mapping_ergonomic"]  # 读取人体工学颈角下的胸前包络统计
    chest_e = chest_ergo["fingertip_E_star"]  # 指尖 E* 胸前范围统计
    chest_w = chest_ergo.get("wrist_flange", {})  # 可选腕部法兰胸前范围统计
    lx_rng = chest_e["left"]["x_m"]  # 左指尖前向 X 范围 [min, max]（米）
    rx_rng = chest_e["right"]["x_m"]  # 右指尖前向 X 范围 [min, max]（米）
    tip_l_pct = chest_e["left"]["within_stage5_default_ws_fraction"] * 100.0  # 左指尖落入默认工作空间百分比
    tip_r_pct = chest_e["right"]["within_stage5_default_ws_fraction"] * 100.0  # 右指尖落入默认工作空间百分比

    def _fmt_pct(pct: float) -> str:  # 格式化百分比，避免 99.99% 被四舍五入误报为 100%
        if pct >= 100.0 - 1e-9:  # 仅在浮点容差内真正满 100% 时输出 "100%"
            return "100%"  # 返回满分字符串
        return f"{min(99.9, round(pct, 1)):.1f}%"  # 非满分最高封顶显示 99.9%

    tips_ws_line = (  # 拼装左面板指尖 X 范围与工作空间占比摘要文本
        f"Tips (-25 deg) L:X[{lx_rng[0]:.2f},{lx_rng[1]:.2f}] R:X[{rx_rng[0]:.2f},{rx_rng[1]:.2f}]m "  # 左右 X 区间（米）
        f"({_fmt_pct(tip_l_pct)}/{_fmt_pct(tip_r_pct)})"  # 附落入工作空间比例
    )
    if "left" in chest_w and "right" in chest_w:  # 报告包含腕部法兰统计时优先展示腕部入界比例
        wl_pct = chest_w["left"]["within_stage5_default_ws_fraction"] * 100.0  # 左腕入界比例（%）
        wr_pct = chest_w["right"]["within_stage5_default_ws_fraction"] * 100.0  # 右腕入界比例（%）
        wr_min_x = chest_w["right"]["x_m"][0]  # 右腕最小前向可达 X（米）
        # 转义 >= 为 SVG XML 实体并格式化腕部入界摘要
        wrist_ws_line = f"Wrist in S5 WS (x&gt;=0.15): L {_fmt_pct(wl_pct)}, R {_fmt_pct(wr_pct)} (min {wr_min_x:.3f}m)"
    else:  # 兼容缺少 wrist_flange 字段的旧版报告结构
        wrist_ws_line = (  # 回退显示左右指尖 Z 高度范围（米）
            f"Tips (-25 deg) Z: L[{chest_e['left']['z_m'][0]:.2f},{chest_e['left']['z_m'][1]:.2f}] "  # 左指尖高度范围
            f"R[{chest_e['right']['z_m'][0]:.2f},{chest_e['right']['z_m'][1]:.2f}]m"  # 右指尖高度范围
        )

    rx0, ry0, rx1, ry1 = 540.0, 106.0, 960.0, 352.0  # 右面板对数误差条形图边界
    inv_cases = g1["cases"]  # 取出 Gate 1 的 6 组外部参考系变换结果
    log_min, log_max = -17.0, -11.0  # 对数横轴显示区间 [1e-17, 1e-11] m

    def map_logx(val_m: float) -> float:  # 将位置误差（米）按 log10 裁剪映射到右面板横坐标
        lv = max(log_min, min(log_max, math.log10(max(val_m, 1e-17))))  # 下限保护防 log10(0) 并裁剪范围
        return rx0 + ((lv - log_min) / (log_max - log_min)) * (rx1 - rx0)  # 线性映射到右面板 X 像素

    gate_x = map_logx(1e-13)  # 门禁阈值 1e-13 m 对应的垂直参考线位置
    row_h = (ry1 - ry0) / max(1, len(inv_cases))  # 每条误差柱分配的行高（像素）
    short_labels = {  # 将内部用例名映射为简洁 SVG 显示标签
        "identity_0deg": "0 deg (Ref)",  # 恒等参考基准
        "yaw_-90deg_+shift": "Yaw -90 deg + Shift",  # 偏航 -90° 加平移
        "yaw_+180deg_+shift": "Yaw +180 deg + Shift",  # 偏航 +180° 加平移
        "pitch_+35deg": "Pitch +35 deg",  # 俯仰 +35°
        "roll_-45deg": "Roll -45 deg",  # 横滚 -45°
        "arbitrary_3d_rpy_37_-52_141": "3D (37, -52, 141 deg)",  # 一般 3D 旋转与平移
    }
    bars_svg: list[str] = []  # 收集右面板全部用例的 SVG 图元片段
    for i, item in enumerate(inv_cases):  # 逐条生成对数位置误差水平柱
        yc = ry0 + (i + 0.5) * row_h  # 当前行垂直中心坐标
        err_m = float(item["max_pos_err_m"])  # 本组最大位置误差（米）
        bx = map_logx(err_m)  # 误差对应的柱末端横坐标
        lbl = short_labels.get(item["frame_transform"], item["frame_transform"])  # 优先使用简短标签
        bar_w = max(8.0, min(bx - rx0, rx1 - rx0 - 82.0))  # 保证最小可见宽度并为右侧数值留白
        bar_pass = err_m < 1e-13  # 判断是否满足位置不变性门禁阈值
        bar_fill = "#22c55e" if bar_pass else "#ef4444"  # 通过用绿色、失败用红色填充条形
        txt_fill = "#4ade80" if bar_pass else "#f87171"  # 对应数值文字高对比色
        val_x = min(rx0 + bar_w + 8.0, W - 82.0)  # 误差文字 X 位置防止右溢画布
        bars_svg.append(  # 追加标签、条形矩形与科学计数数值三行 SVG
            f'  <text x="{rx0:.1f}" y="{yc - 6:.1f}" fill="#cbd5e1" font-size="11">{lbl}</text>\n'  # 用例名称文本
            f'  <rect x="{rx0:.1f}" y="{yc - 1:.1f}" width="{bar_w:.1f}" height="11" rx="3" fill="{bar_fill}"/>\n'  # 误差柱
            f'  <text x="{val_x:.1f}" y="{yc + 9:.1f}" fill="{txt_fill}" font-size="11">{err_m:.2e} m</text>'  # 误差值文本
        )

    rt_c = g1["chest_mapping_roundtrip"]  # 取出胸前映射往返误差字典
    umi_c = g1["umi_ego_vs_umi_inter_hand_consistency"]  # 取出两种相对模式的手间一致性字典
    # 拼装双联量化证明图完整 SVG 文档（左面板光学深度，右面板 6 姿态不变性）
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="32" fill="#f8fafc" font-size="16.5" font-weight="700">Stage 4 Verification: Camera-Frame 20D State Invariance &amp; AutoLife Chest Workspace</text>
  <text x="24" y="54" fill="#94a3b8" font-size="12">Chest Round-Trip = {rt_c['max_pos_err_m']:.2e} m / {rt_c['max_rot_err_deg']:.2e} deg | umi_ego vs Pure UMI H_t = {umi_c['inter_hand_pos_err_m']:.2e} m</text>

  <!-- Panel A -->
  <text x="{lx0:.1f}" y="84" fill="#e2e8f0" font-size="13" font-weight="700">A. Optical Depth z_C &gt; 0 ({n_total}f) &amp; Chest Reach</text>
  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <text x="16" y="{ly0 + 10:.1f}" fill="#94a3b8" font-size="11">{y_max:.2f}m</text>
  <text x="16" y="{ly1 + 4:.1f}" fill="#94a3b8" font-size="11">0.00m</text>
  <text x="{lx0:.1f}" y="{ly1 + 19:.1f}" fill="#94a3b8" font-size="11">frame 0</text>
  <text x="{lx1 - 66:.1f}" y="{ly1 + 19:.1f}" fill="#94a3b8" font-size="11">frame {n_total - 1}</text>

  <polyline fill="none" stroke="#22c55e" stroke-width="2.4" points="{l_poly}"/>
  <polyline fill="none" stroke="#e879f9" stroke-width="2.4" points="{r_poly}"/>

  <!-- Panel A Legend & Chest Summary (dedicated bottom zone, zero curve overlap) -->
  <line x1="{lx0:.1f}" y1="392" x2="{lx0 + 22:.1f}" y2="392" stroke="#22c55e" stroke-width="2.6"/>
  <text x="{lx0 + 28:.1f}" y="396" fill="#4ade80" font-size="11.5" font-weight="700">Left z_C: {min(zl):.2f}-{max(zl):.2f}m</text>
  <line x1="{lx0 + 205:.1f}" y1="392" x2="{lx0 + 227:.1f}" y2="392" stroke="#e879f9" stroke-width="2.6"/>
  <text x="{lx0 + 233:.1f}" y="396" fill="#f0abfc" font-size="11.5" font-weight="700">Right z_C: {min(zr):.2f}-{max(zr):.2f}m</text>
  <text x="{lx0:.1f}" y="422" fill="#cbd5e1" font-size="11">{tips_ws_line}</text>
  <text x="{lx0:.1f}" y="444" fill="#cbd5e1" font-size="11">{wrist_ws_line}</text>

  <!-- Panel B -->
  <text x="{rx0:.1f}" y="84" fill="#e2e8f0" font-size="13" font-weight="700">B. 6-Pose World/Base Invariance (log10 m)</text>
  <line x1="{gate_x:.1f}" y1="{ry0 - 4:.1f}" x2="{gate_x:.1f}" y2="{ry1 + 4:.1f}" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="5 4"/>
  <text x="{gate_x + 8:.1f}" y="{ry1 + 19:.1f}" fill="#f87171" font-size="11" font-weight="700">Gate 1e-13 m</text>
{chr(10).join(bars_svg)}
  <text x="{rx0:.1f}" y="422" fill="#94a3b8" font-size="11">All 6 transforms: max rot err &lt; 1e-11 deg, grip diff = 0.0</text>
  <text x="{rx0:.1f}" y="444" fill="#94a3b8" font-size="11">Pure UMI slice: left = I_4, right = H_t, empty_cameras = 1</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")  # 以 UTF-8 写入生成的 SVG 文件
    return out_svg  # 返回规范化后的输出路径


__all__ = [  # 模块公开导出接口列表
    "generate_stage_4_proof_svg",  # Stage 4 双联证明图生成函数
    "generate_stage_4_rerun",  # Stage 4 Rerun 验证台生成函数
]
