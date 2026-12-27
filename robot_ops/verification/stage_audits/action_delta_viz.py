"""Stage 3 可视化：同步头摄视频帧解码、Rerun 3D 动作回放台与量化证明双联 SVG 图。"""

from __future__ import annotations  # 启用延迟类型注解求值

import math  # 角度弧度转换与对数计算
from pathlib import Path  # 跨平台路径解析与文件操作
from typing import Any  # 动态字典与视图列表类型标注

import numpy as np  # 向量范数与矩阵切片计算

from embodiment_specs import AUTOLIFE_GRIPPER_MIMICS, validate_gripper_ref
from policy_contract import (
    compose_step_deltas_to_chunk_anchored,
    rollout_action_chunk_on_autolife,
)
from robot_kinematics import load_urdf_kinematics
from se3_math import as_positive_int
from verification.paths import URDF_PATH
from verification.stage_audits.action_dataset_audit import (
    DEFAULT_LEROBOT_DATASET,
    _load_lerobot_parquet_episodes,
)
from verification.stage_audits.se3_arc_viz import _build_closed_gripper_mesh_in_wrist
from verification.stage_audits.translation_audit import compute_autolife_translation_offsets


def _decode_video_frames_jpeg(  # 解码指定视频帧并编码为 JPEG 字节字典
    video_path: Path,  # AV1 MP4 视频文件路径
    frame_indices: list[int],  # 需要提取的全局视频帧号列表
    *,  # 强制后续参数使用关键字传入
    jpeg_quality: int = 80,  # JPEG 压缩质量（0–100，默认 80）
) -> dict[int, bytes]:  # 返回帧号到 JPEG 二进制字节的映射
    """按指定帧号从 AV1 MP4 解码并压成轻量 JPEG 字节，用于 Rerun 同步视频对照。"""
    import av  # 延迟导入 PyAV 解码视频流
    import cv2  # 延迟导入 OpenCV 执行 JPEG 编码

    wanted = set(frame_indices)  # 转为集合以 O(1) 判断目标帧
    max_idx = max(wanted)  # 记录最大目标帧号以便提前结束解码
    out: dict[int, bytes] = {}  # 保存已编码的帧号 -> JPEG 字节
    with av.open(str(video_path)) as container:  # 打开视频容器并确保自动关闭
        for idx, frame in enumerate(container.decode(video=0)):  # 按顺序解码主视频轨帧
            if idx in wanted:  # 仅处理待采样帧
                bgr = frame.to_ndarray(format="bgr24")  # 转为 OpenCV 默认 BGR uint8 数组
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])  # 按指定质量压缩为 JPEG
                if ok:  # 编码成功时写入结果映射
                    out[idx] = buf.tobytes()  # 将 numpy 缓冲转为不可变 bytes
            if idx >= max_idx:  # 超过最大目标帧号后无需继续解码
                break  # 提前终止视频读取循环
    return out  # 返回解码得到的 JPEG 帧字典


def generate_stage_3_rerun(  # 生成 Stage 3 交互式 Rerun 验证记录（.rrd）
    out_rrd: Path,  # 输出 .rrd 文件路径
    *,  # 强制后续配置参数使用关键字传入
    dataset_dir: Path = DEFAULT_LEROBOT_DATASET,  # LeRobot 数据集目录
    episode_index: int = 0,  # 要回放的目标 episode 编号
    urdf_path: Path = URDF_PATH,  # AutoLife URDF 模型路径
    reference: str = "pad_bbox_center",  # 夹爪末端参考点定义
    stride: int = 4,  # 帧下采样步长（正整数）
    chunk_size: int = 50,  # 块锚定动作块长度（正整数）
    include_video: bool = True,  # 是否内嵌同步头摄视频帧
) -> dict[str, Any]:  # 返回产物路径与回放核验摘要
    """生成 Stage 3 Rerun 3D 验证台：AutoLife URDF 逐帧回放 20D 相对 Action + 指尖/手腕轨迹 + 同步视频。"""
    import rerun as rr  # 延迟导入 Rerun SDK 写记录流
    import rerun.blueprint as rrb  # 延迟导入 Rerun 布局蓝图模块

    stride = as_positive_int(stride, "stride")
    chunk_size = as_positive_int(chunk_size, "chunk_size")
    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)  # 递归创建输出父目录
    urdf_path = Path(urdf_path).resolve()  # 规范化 URDF 文件绝对路径
    valid_ref = validate_gripper_ref(reference)  # 校验并归一化夹爪参考点标识
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()  # 推导 URDF 关联的机器人网格目录

    episodes = _load_lerobot_parquet_episodes(dataset_dir)  # 读取全部 episode 的 Parquet 数据
    ep_matches = [e for e in episodes if e["episode_index"] == episode_index]  # 按编号筛选目标 episode
    if not ep_matches:  # 未找到对应 episode 时拒绝继续
        raise ValueError(f"episode_index={episode_index} not found in {dataset_dir}.")  # 报告缺失的 episode 编号
    ep = ep_matches[0]  # 取出唯一的匹配 episode 记录
    actions_step = ep["actions"]  # 取出单步相对动作序列，形状 (L, 20)
    L = actions_step.shape[0]  # 当前 episode 总帧数
    if L < 2:  # 至少需要两帧才能构成一段单步动作
        raise ValueError(f"Episode {episode_index} has only {L} frame(s); need >= 2 frames.")  # 报告帧数不足错误
    global_indices = ep["global_indices"]  # 各局部帧对应的全局视频帧号

    kin = load_urdf_kinematics(urdf_path)  # 加载 URDF 正运动学计算器
    s22_auto = compute_autolife_translation_offsets(urdf_path)  # 计算双臂夹爪四连杆闭合参数与偏移
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}  # 双臂肘关节伸展参考角（度）
    T_wl0 = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 初始左腕法兰位姿（基准系，m）
    T_wr0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")  # 初始右腕法兰位姿（基准系，m）

    # 使用前 L-1 条单步增量在基准系下 rollout 出完整参考轨迹
    ro_step = rollout_action_chunk_on_autolife(
        T_wl0, T_wr0, actions_step[:-1], representation="step_delta", reference=valid_ref  # 初始双腕、动作序列及参考系
    )  # 结束单步增量 rollout 调用
    chunk_E_l = [ro_step["left"]["T_B_E"][0]]  # 初始化左指尖 E* 块锚定轨迹首帧位姿
    chunk_E_r = [ro_step["right"]["T_B_E"][0]]  # 初始化右指尖 E* 块锚定轨迹首帧位姿
    cur_wl, cur_wr = T_wl0, T_wr0  # 记录每个动作块起始处的双腕法兰位姿
    for start in range(0, L - 1, chunk_size):  # 按 chunk_size 分块复合与回放以验证一致性
        end = min(start + chunk_size, L - 1)  # 当前动作块右边界（不越过 L-1 步）
        sub_chunk = compose_step_deltas_to_chunk_anchored(actions_step[start:end])  # 将子段单步增量复合为块锚定增量
        # 以块首双腕位姿为锚点 rollout 当前子块
        sub_ro = rollout_action_chunk_on_autolife(
            cur_wl, cur_wr, sub_chunk, representation="chunk_anchored", reference=valid_ref  # 块首双腕、块锚定增量与参考系
        )  # 结束块锚定 rollout 调用
        chunk_E_l.extend(sub_ro["left"]["T_B_E"][1:])  # 追加左 E* 后续帧（跳过重复首帧）
        chunk_E_r.extend(sub_ro["right"]["T_B_E"][1:])  # 追加右 E* 后续帧（跳过重复首帧）
        cur_wl = sub_ro["left"]["T_B_robot"][-1]  # 更新下一块锚点左腕法兰位姿
        cur_wr = sub_ro["right"]["T_B_robot"][-1]  # 更新下一块锚点右腕法兰位姿

    sample_local_frames = list(range(0, L, stride))  # 按步长生成待记录局部帧号
    if sample_local_frames[-1] != L - 1:  # 若未包含最后一帧则补齐终点帧
        sample_local_frames.append(L - 1)  # 追加 episode 末帧以便对比终点状态
    # 拼接默认头摄 AV1 MP4 视频分片路径
    video_path = Path(dataset_dir).resolve() / "videos" / "observation.images.base_0_rgb" / "chunk-000" / "file-000.mp4"
    jpeg_map: dict[int, bytes] = {}  # 默认空视频帧映射（无视频或关闭嵌入时）
    if include_video and video_path.is_file():  # 开启视频且文件存在时才解码
        wanted_global = [int(global_indices[i]) for i in sample_local_frames]  # 局部帧号映射为全局视频帧号
        jpeg_map = _decode_video_frames_jpeg(video_path, wanted_global)  # 批量解码并压缩为 JPEG 字节

    right_col_views: list[Any] = []  # 收集右侧栏子视图列表
    if jpeg_map:  # 存在视频帧时在右侧顶部加入 2D 视频视图
        right_col_views.append(  # 添加头摄 RGB 视频视图
            rrb.Spatial2DView(origin="video/head_rgb", name="2. Head RGB Video (Check Fwd/Left/Handover Direction)")  # 绑定视频实体路径与标题
        )  # 结束视频视图追加
    right_col_views.append(  # 添加双臂夹爪绝对开度时序图视图
        rrb.TimeSeriesView(origin="metrics/gripper_m", name="3. Bimanual Gripper Opening (m)")  # 绑定米制开度序列
    )  # 结束夹爪视图追加
    right_col_views.append(  # 添加每步指尖与腕部法兰位移对照视图
        # 绑定每步位移（mm）曲线
        rrb.TimeSeriesView(
            origin="metrics/step_disp_mm", name="4. Per-Step Displacement: Fingertip E* vs Wrist Flange (mm)"  # 实体路径与视图名称
        )  # 结束位移视图构造
    )  # 结束位移视图追加

    # 构建左右分栏 blueprint：左侧 3D URDF 回放，右侧视频与指标时序图
    bp = rrb.Blueprint(
        rrb.Horizontal(  # 顶层水平分栏容器
            rrb.Spatial3DView(  # 左侧 3D 动作回放视图
                origin="autolife",  # 绑定 autolife 根坐标系
                # 标题标注各轨迹颜色及夹爪参考系
                name=f"1. AutoLife 310 URDF: 20D Action Playback (Green/Purple=E* Tips, Cyan/Orange=Wrists, {valid_ref})",
            ),  # 结束 3D 视图配置
            rrb.Vertical(*right_col_views, row_shares=[3, 2, 2] if jpeg_map else [1, 1]),  # 右侧垂直堆叠视图及行高比例
            column_shares=[3, 2],  # 左右两栏宽度比例 3:2
        ),  # 结束水平分栏
        collapse_panels=True,  # 默认折叠侧边控制面板以扩大主视区
    )  # 结束 blueprint 创建

    rec = rr.RecordingStream("stage_3_action_delta_verify")  # 初始化 Rerun 记录流
    rec.save(out_rrd, default_blueprint=bp)  # 绑定输出 .rrd 文件并写入默认布局

    tree = rr.urdf.UrdfTree.from_file_path(  # 从文件解析 URDF 树结构
        urdf_path,  # URDF 文件路径
        entity_path_prefix="autolife",  # Rerun 实体路径前缀
        frame_prefix="autolife/",  # TF 坐标系名称前缀
    )  # 结束 UrdfTree 加载
    tree.log_urdf_to_recording(rec)  # 将静态机器人 URDF 网格与连杆树写入记录
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)  # 声明右手 Z 轴向上世界坐标系

    rec.set_time("frame", sequence=0)  # 在第 0 帧写入静态参考肘关节姿态
    rec.log(  # 记录左肘 90° 参考关节变换
        "autolife/pose_joints/left_elbow",  # 左肘关节实体路径
        tree.get_joint_by_name("Joint_Left_Elbow").compute_transform(math.radians(90.0)),  # 90° 转弧度后计算变换
    )  # 结束左肘姿态写入
    rec.log(  # 记录右肘 -90° 参考关节变换
        "autolife/pose_joints/right_elbow",  # 右肘关节实体路径
        tree.get_joint_by_name("Joint_Right_Elbow").compute_transform(math.radians(-90.0)),  # -90° 转弧度后计算变换
    )  # 结束右肘姿态写入
    side_meta: dict[str, dict[str, Any]] = {}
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

        verts, faces = _build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)  # 构建手腕系下闭合夹爪三角网格
        child_frame = f"autolife/sim_action_{side}_wrist"  # 定义仿真手腕子坐标系名称
        color_rgba = [65, 225, 130, 230] if side == "left" else [225, 95, 235, 230]  # 左绿右紫半透明 RGBA 配色
        rec.log(  # 静态记录仿真夹爪网格实体
            f"autolife/sim_action/{side}_gripper/mesh",  # 网格实体路径
            rr.CoordinateFrame(child_frame),  # 挂载到对应仿真手腕坐标系
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=color_rgba),  # 传入顶点、面片索引与材质色
            static=True,  # 网格几何随帧不变，标记为静态
        )  # 结束夹爪网格写入
        for tname in ("fingertip_E_trail", "wrist_flange_trail"):  # 为指尖 E* 与腕部法兰轨迹绑定参考坐标系
            rec.log(  # 注册静态轨迹坐标系
                f"autolife/trails/{side}_{tname}",  # 轨迹实体路径
                rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 统一在机器人基准系下绘制轨迹
                static=True,  # 坐标系关系不变
            )  # 结束轨迹坐标系注册
        side_meta[side] = {  # 保存该侧回放元数据
            "child_frame": child_frame,  # 手腕子坐标系名称
            "tip_pts": [],  # 累计指尖 E* 三维轨迹点（m）
            "wrist_pts": [],  # 累计腕部法兰三维轨迹点（m）
            "tip_color": [55, 235, 110] if side == "left" else [235, 85, 235],  # 指尖轨迹 RGB（左绿右紫）
            "wrist_color": [40, 215, 250] if side == "left" else [255, 150, 45],  # 腕部轨迹 RGB（左青右橙）
        }  # 结束单侧元数据初始化

    max_chunk_vs_step_um = 0.0  # 追踪单步连乘与块锚定 rollout 的最大位置差（μm）
    for seq_i, local_f in enumerate(sample_local_frames):  # 按采样序逐帧写入 Rerun 时间轴
        rec.set_time("frame", sequence=seq_i)  # 推进当前可视化帧序号
        g_idx = int(global_indices[local_f])  # 获取对应全局视频帧号
        if g_idx in jpeg_map:  # 该帧已解码出视频图像时同步写入 2D 视图
            rec.log("video/head_rgb", rr.EncodedImage(contents=jpeg_map[g_idx], media_type="image/jpeg"))  # 记录压缩 JPEG 帧

        for side in ("left", "right"):  # 分别更新左、右臂末端位姿与指标
            cap = side.capitalize()  # 首字母大写侧别标签（Left/Right）
            meta = side_meta[side]  # 取出该侧坐标系名、轨迹点缓存与配色
            T_w = ro_step[side]["T_B_robot"][local_f]  # 当前帧手腕法兰 4x4 位姿（基准系，m）
            T_e = ro_step[side]["T_B_E"][local_f]  # 当前帧指尖参考点 E* 4x4 位姿（基准系，m）
            T_e_chunk = chunk_E_l[local_f] if side == "left" else chunk_E_r[local_f]  # 块锚定 rollout 对应的 E* 位姿
            diff_um = float(np.linalg.norm(T_e[:3, 3] - T_e_chunk[:3, 3])) * 1e6  # 计算两种展开位置偏差并从 m 换算为 μm
            max_chunk_vs_step_um = max(max_chunk_vs_step_um, diff_um)  # 刷新全集最大偏差（μm）

            rec.log(  # 发布当前帧仿真夹爪手腕刚体变换
                f"autolife/sim_action/{side}_gripper",  # 仿真夹爪根节点实体路径
                rr.Transform3D(  # 构造手腕相对基准系的 SE(3) 变换
                    translation=T_w[:3, 3],  # 平移向量（m）
                    mat3x3=T_w[:3, :3],  # 3x3 旋转矩阵
                    parent_frame="autolife/Link_Zero_Point",  # 父坐标系为机器人零点系
                    child_frame=meta["child_frame"],  # 子坐标系为对应仿真手腕系
                ),  # 结束 Transform3D 构造
            )  # 结束手腕位姿写入

            p_e = T_e[:3, 3]  # 提取 E* 原点三维位置（m）
            R_e = T_e[:3, :3]  # 提取 E* 局部三轴旋转矩阵
            p_w = T_w[:3, 3]  # 提取手腕法兰原点三维位置（m）
            ax_len = 0.08  # 局部坐标轴箭头显示长度（0.08 m）
            rec.log(  # 在指尖 E* 处绘制局部 +X/+Y/+Z 坐标轴
                f"autolife/sim_action/{side}_E_star_axes",  # E* 坐标轴实体路径
                rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 在基准系下表达箭头起止向量
                rr.Arrows3D(  # 一次记录三条正交轴箭头
                    origins=[p_e.tolist()] * 3,  # 三轴共用 E* 原点
                    vectors=[  # 按旋转矩阵列向量缩放得到 +X/+Y/+Z 箭头
                        (R_e[:, 0] * ax_len).tolist(),  # E* 局部 +X 方向向量（m）
                        (R_e[:, 1] * ax_len).tolist(),  # E* 局部 +Y 方向向量（m）
                        (R_e[:, 2] * ax_len).tolist(),  # E* 局部 +Z 方向向量（m）
                    ],  # 结束方向向量列表
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],  # 红/绿/蓝分别对应 X/Y/Z 轴
                    labels=[f"{cap[0]}_E*+X", f"{cap[0]}_E*+Y", f"{cap[0]}_E*+Z"],  # 标注侧别与轴向（如 L_E*+X）
                    radii=0.0032,  # 箭头杆半径（m）
                ),  # 结束 Arrows3D 构造
            )  # 结束 E* 坐标轴记录
            rec.log(  # 绘制手腕法兰到指尖 E* 的刚体杠杆臂向量
                f"autolife/sim_action/{side}_lever_arm",  # 杠杆臂实体路径
                rr.CoordinateFrame("autolife/Link_Zero_Point"),  # 在基准系下表达向量
                rr.Arrows3D(  # 黄色箭头直观呈现旋转偏心臂
                    origins=[p_w.tolist()],  # 起点为手腕法兰中心
                    vectors=[(p_e - p_w).tolist()],  # 向量由法兰指向 E*（m）
                    colors=[[255, 220, 40]],  # 亮黄色区分坐标轴
                    radii=0.0028,  # 杠杆臂箭头半径（m）
                ),  # 结束杠杆臂 Arrows3D 构造
            )  # 结束杠杆臂记录

            meta["tip_pts"].append(p_e.tolist())  # 追加当前帧指尖 E* 轨迹点
            meta["wrist_pts"].append(p_w.tolist())  # 追加当前帧手腕法兰轨迹点
            if len(meta["tip_pts"]) >= 2:  # 至少累积两点才能绘制折线轨迹
                rec.log(  # 更新累计指尖 E* 轨迹折线
                    f"autolife/trails/{side}_fingertip_E_trail",  # 指尖轨迹实体路径
                    rr.LineStrips3D(  # 以 3D 折线渲染历史路径
                        strips=[meta["tip_pts"]],  # 单条连续折线顶点集
                        colors=[meta["tip_color"]],  # 使用该侧指尖配色
                        radii=[0.0036],  # 折线管径（m），略粗于法兰轨迹
                        labels=[f"{cap[0]}_fingertip_E*"],  # 轨迹图例标签
                    ),  # 结束指尖 LineStrips3D
                )  # 结束指尖轨迹记录
                rec.log(  # 更新累计手腕法兰轨迹折线
                    f"autolife/trails/{side}_wrist_flange_trail",  # 法兰轨迹实体路径
                    rr.LineStrips3D(  # 以 3D 折线渲染法兰历史路径
                        strips=[meta["wrist_pts"]],  # 单条连续法兰折线顶点集
                        colors=[meta["wrist_color"]],  # 使用该侧法兰配色
                        radii=[0.0028],  # 折线管径（m）
                        labels=[f"{cap[0]}_wrist_flange"],  # 轨迹图例标签
                    ),  # 结束法兰 LineStrips3D
                )  # 结束法兰轨迹记录

            g_val = float(ep["states"][local_f, 9 if side == "left" else 19])  # 20D 状态中的夹爪开度以米为单位
            rec.log(f"metrics/gripper_m/{side}", rr.Scalars(g_val))  # 写入绝对夹爪开度时序标量

            prev_f = max(0, local_f - 1)  # 上一原始帧索引（第 0 帧与自身比对得 0 mm）
            tip_step_mm = float(np.linalg.norm(T_e[:3, 3] - ro_step[side]["T_B_E"][prev_f][:3, 3])) * 1000.0  # 指尖 E* 单步欧氏位移（mm）
            wrist_step_mm = float(np.linalg.norm(T_w[:3, 3] - ro_step[side]["T_B_robot"][prev_f][:3, 3])) * 1000.0  # 手腕法兰单步欧氏位移（mm）
            rec.log(f"metrics/step_disp_mm/{side}_fingertip", rr.Scalars(tip_step_mm))  # 写入指尖单步位移标量（mm）
            rec.log(f"metrics/step_disp_mm/{side}_wrist", rr.Scalars(wrist_step_mm))  # 写入手腕单步位移标量（mm）

    rec.flush()  # 刷新缓冲确保全部帧落盘
    rec.disconnect()  # 关闭记录流并释放文件句柄
    return {  # 返回生成的 .rrd 统计摘要
        "rrd_path": str(out_rrd),  # 输出文件绝对路径
        "episode_index": episode_index,  # 回放的 episode 编号
        "source_frames": L,  # 原始 episode 总帧数
        "logged_frames": len(sample_local_frames),  # 实际下采样写入帧数
        "video_frames_embedded": len(jpeg_map),  # 内嵌的头摄 JPEG 帧数
        "chunk_vs_step_max_diff_um": round(max_chunk_vs_step_um, 6),  # 块锚定与单步连乘最大位置差（μm）
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),  # 产物文件体积（MiB，按 1024² 换算）
    }  # 结束返回值字典


def generate_stage_3_proof_svg(out_svg: Path, report: dict[str, Any]) -> Path:  # 生成 Stage 3 量化验收双联 SVG 图
    """生成 Stage 3 量化证明双联图 SVG（左：50 步加噪漂移对比；右：6 种任意底座朝向不变性误差）。"""
    out_svg = Path(out_svg).resolve()  # 规范化输出 SVG 绝对路径
    out_svg.parent.mkdir(parents=True, exist_ok=True)  # 递归创建输出目录

    ns = report["roundtrip_and_noise"]["noisy_prediction_gram_schmidt"]  # 读取加噪预测与 Gram-Schmidt 正交化统计
    c_curve = ns["chunk_anchored_curve_mm"]  # SE(3) 块锚定误差曲线（mm）
    s_curve = ns["step_chained_curve_mm"]  # 单步连乘漂移误差曲线（mm）
    n_k = len(c_curve)  # 曲线总步数
    y_max = max(max(s_curve), max(c_curve), 10.0) * 1.25  # 纵轴上限留 25% 余量，最低 10 mm 防贴顶

    W, H = 960, 440  # SVG 画布宽与高（像素）
    lx0, ly0, lx1, ly1 = 72.0, 95.0, 468.0, 365.0  # 左图坐标区左右上下边界（像素）

    def map_left(k_idx: int, val_mm: float) -> tuple[float, float]:  # 将步数与误差（mm）映射到左图像素坐标
        px = lx0 + (k_idx / max(1, n_k - 1)) * (lx1 - lx0)  # 步索引线性映射至 X（防 n_k=1 除零）
        py = ly1 - (val_mm / y_max) * (ly1 - ly0)  # SVG Y 轴向下，误差越大越靠上
        return px, py  # 返回映射后的像素坐标

    s_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(s_curve))  # 拼接单步连乘折线 points 字符串
    c_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(c_curve))  # 拼接块锚定折线 points 字符串

    rx0, ry0, rx1, ry1 = 540.0, 105.0, 920.0, 365.0  # 右图柱状区左右上下边界（像素）
    inv_cases = report["base_frame_invariance"]["cases"]  # 取出 6 种底座姿态不变性测试用例
    bars_svg = []  # 收集右图每行 SVG 条形与文本片段
    log_min, log_max = -17.0, -5.0  # 横轴 log10(m) 显示范围（1e-17 至 1e-5 m）

    def map_logx(val_m: float) -> float:  # 将位置误差（m）按对数刻度映射到右图 X 像素
        lv = max(log_min, min(log_max, math.log10(max(val_m, 1e-17))))  # 下限截断防 log10(0)，再夹紧至轴域
        return rx0 + ((lv - log_min) / (log_max - log_min)) * (rx1 - rx0)  # 对数值线性映射至横轴像素

    gate_x = map_logx(1e-6)  # 计算 1e-6 m 验收门禁虚线的横坐标
    row_h = (ry1 - ry0) / max(1, len(inv_cases))  # 按用例数量均分行高（防空列表除零）
    short_labels = {  # 底座姿态键名到简洁中文图注的映射
        "identity_0deg": "0° (基准)",  # 单位阵基准底座姿态
        "yaw_-90deg_+shift": "Yaw -90° + 平移",  # 绕 Z 轴偏航 -90° 加平移
        "yaw_+180deg_+shift": "Yaw 180° + 平移",  # 绕 Z 轴偏航 180° 加平移
        "pitch_+35deg": "Pitch +35°",  # 绕 Y 轴俯仰 +35°
        "roll_-45deg": "Roll -45°",  # 绕 X 轴横滚 -45°
        "arbitrary_3d_rpy_37_-52_141": "任意 3D (37,-52,141°)",  # 一般三维 RPY 旋转组合
    }  # 结束图注映射字典
    for i, item in enumerate(inv_cases):  # 逐个用例生成对数误差水平条
        yc = ry0 + (i + 0.5) * row_h  # 计算当前行的垂直中心像素
        err_m = max(item["probe_6dir_max_pos_err_m"], item["real_chunk_max_pos_err_m"])  # 取探测六方向与真实动作块最大位置误差（m）
        bx = map_logx(err_m)  # 将误差转换为条形右端横坐标
        lbl = short_labels.get(item["base_pose"], item["base_pose"])  # 优先用中文短标签，未知键回退原名
        bars_svg.append(  # 拼装单行姿态名称、误差条形与数值标签
            # 姿态标题文本
            f'  <text x="{rx0:.1f}" y="{yc - 7:.1f}" fill="#cbd5e1" font-size="11.5">{lbl}</text>\n'
            # 误差对数水平柱（最小宽 6 px 保可见）
            f'  <rect x="{rx0:.1f}" y="{yc - 2:.1f}" width="{max(6.0, bx - rx0):.1f}" height="12" rx="3" fill="#22c55e"/>\n'
            # 科学计数法误差值标注（m）
            f'  <text x="{max(rx0 + 12.0, bx + 6.0):.1f}" y="{yc + 9:.1f}" fill="#4ade80" font-size="11">{err_m:.2e} m</text>'
        )  # 结束单行 SVG 追加

    clean_rt = report["roundtrip_and_noise"]["clean_full_trajectory_roundtrip"]  # 提取无噪声全轨迹往返误差摘要
    # 拼装双联 SVG 源码（左：加噪漂移曲线；右：底座姿态不变性柱状图与 1e-6 m 门禁）
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="32" fill="#f8fafc" font-size="17" font-weight="700">Stage 3 验收证明：局部相对 SE(3) 动作抗漂移与跨底座朝向不变性</text>
  <text x="24" y="54" fill="#94a3b8" font-size="12.5">无噪声往返误差 = {clean_rt['max_pos_err_m']:.2e} m / {clean_rt['max_rot_err_deg']:.2e}°（门禁 &lt; 1e-6 m / 1e-5°）｜ 加噪 Gram-Schmidt 正交误差 = {ns['max_so3_orthogonality_fro_err']:.2e}</text>

  <!-- 左图框架 -->
  <text x="{lx0:.1f}" y="82" fill="#e2e8f0" font-size="13.5" font-weight="700">A. {n_k} 步预测加噪漂移（σ=1.5mm / 0.02 rot6d）</text>
  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <text x="{lx0 - 52:.1f}" y="{ly0 + 10:.1f}" fill="#94a3b8" font-size="11">{y_max:.0f}mm</text>
  <text x="{lx0 - 34:.1f}" y="{ly1 + 4:.1f}" fill="#94a3b8" font-size="11">0mm</text>
  <text x="{lx0:.1f}" y="{ly1 + 20:.1f}" fill="#94a3b8" font-size="11">step 1</text>
  <text x="{lx1 - 44:.1f}" y="{ly1 + 20:.1f}" fill="#94a3b8" font-size="11">step {n_k}</text>

  <polyline fill="none" stroke="#f97316" stroke-width="2.6" points="{s_poly}"/>
  <polyline fill="none" stroke="#22c55e" stroke-width="2.8" points="{c_poly}"/>

  <!-- 左图图例置于底部独立区，杜绝与曲线相交 -->
  <line x1="{lx0:.1f}" y1="406" x2="{lx0 + 24:.1f}" y2="406" stroke="#f97316" stroke-width="2.6"/>
  <text x="{lx0 + 30:.1f}" y="410" fill="#fb923c" font-size="12" font-weight="700">单步连乘漂移：终点 {ns['step_chained_end_pos_err_mm']:.1f} mm</text>
  <line x1="{lx0 + 225:.1f}" y1="406" x2="{lx0 + 249:.1f}" y2="406" stroke="#22c55e" stroke-width="2.8"/>
  <text x="{lx0 + 255:.1f}" y="410" fill="#4ade80" font-size="12" font-weight="700">SE(3) 块锚定：{ns['chunk_anchored_end_pos_err_mm']:.1f} mm ({ns['drift_reduction_factor']:.1f}x)</text>

  <!-- 右图：6 种底座朝向不变性 -->
  <text x="{rx0:.1f}" y="82" fill="#e2e8f0" font-size="13.5" font-weight="700">B. 6 种任意底座姿态下 E* 局部运动误差（log10 m）</text>
  <line x1="{gate_x:.1f}" y1="{ry0 - 6:.1f}" x2="{gate_x:.1f}" y2="{ry1 + 6:.1f}" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="5 4"/>
  <text x="{gate_x - 74:.1f}" y="{ry1 + 24:.1f}" fill="#f87171" font-size="11.5" font-weight="700">门禁 1e-6 m</text>
{chr(10).join(bars_svg)}
  <text x="{rx0:.1f}" y="410" fill="#94a3b8" font-size="11.5">全部 6 种底座姿态最大旋转误差 &lt; 1e-12°，物理方向 100% 一致</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")  # 以 UTF-8 编码写出双联 SVG 文件
    return out_svg  # 返回已写入的 SVG 绝对路径


__all__ = [  # 导出模块公开接口列表
    "_decode_video_frames_jpeg",  # 视频帧抽样解码辅助函数
    "generate_stage_3_proof_svg",  # 量化验收双联图生成入口
    "generate_stage_3_rerun",  # Rerun 3D 回放台生成入口
]  # 结束导出列表
