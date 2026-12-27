"""三路纯 RGB 统一虚拟相机层单元测试。"""

from __future__ import annotations  # 启用延迟求值类型注解以支持前向引用

from dataclasses import replace  # 导入数据类字段替换工具以构造测试变体配置
import json  # 用于验证 rig.summary_dict() 的 JSON 序列化能力
from pathlib import Path  # 用于临时 YAML 配置路径类型与文件读写

import cv2  # 用于调用 OpenCV 投影与迭代去畸变作为数值参考
import numpy as np  # 用于矩阵变换、网格采样与图像数组运算
import pytest  # 用于参数化测试、浮点近似比较与异常断言
import yaml  # 用于解析与写出覆盖后的 YAML 配置文件

from virtual_camera import (
    CAMERA_SLOTS,
    DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH,
    EMBODIMENT_PROFILES,
    build_virtual_camera_rig,
    build_virtual_camera_view,
    load_virtual_camera_config,
    rotmat_to_optical_angles_deg,
)
from se3_math import invert_se3  # 导入 SE(3) 刚体变换矩阵求逆函数

_R_HEAD_LINK_FROM_FLU = np.diag([1.0, -1.0, -1.0]).astype(np.float64)  # FLU 到 head_link 的旋转矩阵（Y/Z 轴翻转 180°）


def _cv_project(points_dev: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:  # 用 OpenCV 将设备系 3D 点投影到畸变像素坐标
    pts = np.asarray(points_dev, dtype=np.float64).reshape(-1, 1, 3)  # 规整为 cv2.projectPoints 所需的 (N, 1, 3) 浮点数组
    d_vec = np.zeros(5, dtype=np.float64) if D.size == 0 else np.asarray(D, dtype=np.float64)  # 空畸变向量时退化为 5 维零向量
    uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, d_vec)  # 零外参下按内参 K 与畸变 D 执行针孔投影
    return uv.reshape(-1, 2)  # 返回二维像素坐标数组 (N, 2)


def _render_working_plane_discs(  # 定义独立物理渲染器参数列表
    width: int,  # 渲染图像宽度（像素）
    height: int,  # 渲染图像高度（像素）
    K: np.ndarray,  # 物理相机内参矩阵 (3, 3)
    D: np.ndarray,  # 物理相机畸变系数向量
    T_e_from_dev: np.ndarray,  # 设备光学系到末端参考系 E* 的变换
    T_e_from_c_star: np.ndarray,  # 虚拟相机系 c* 到末端参考系 E* 的变换
    plane_normal_c: np.ndarray,  # 工作平面在 c* 系下的单位法向量
    working_depth_m: float,  # 工作平面沿法向的距离（米）
    disc_centers_e: np.ndarray,  # E* 系下各彩色圆盘中心坐标 (M, 3)
    disc_colors_rgb: list[tuple[float, float, float]],  # 各圆盘对应的 RGB 颜色值列表
    radius_m: float = 0.010,  # 圆盘物理半径（米），默认 10 mm
    edge_soft_m: float = 0.0005,  # 圆盘边缘抗锯齿过渡半宽（米），默认 0.5 mm
) -> np.ndarray:
    """独立物理渲染器：仅用设备 (K, D) 与 T_{E* <- dev} 将原始像素反投到工作平面绘制彩色圆盘。"""
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))  # 生成整幅像素坐标网格
    uv = np.stack([u, v], axis=-1).reshape(-1, 1, 2)  # 展平为 (H*W, 1, 2) 供迭代去畸变使用
    d_vec = np.zeros(5, dtype=np.float64) if D.size == 0 else np.asarray(D, dtype=np.float64)  # 空畸变系数替换为 5 维零向量
    # 调用 OpenCV 迭代法将原始畸变像素反投到归一化平面坐标 (x_n, y_n)
    norm_xy = cv2.undistortPointsIter(
        uv,  # 待反投的畸变像素坐标
        K,  # 物理相机内参矩阵
        d_vec,  # 物理相机畸变系数
        None,  # 不施加额外矫正旋转矩阵 R
        None,  # 不指定新投影矩阵 P，输出归一化坐标
        (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 60, 1e-12),  # 最多 60 次迭代或残差小于 1e-12 时收敛
    ).reshape(-1, 2)
    rays_dev = np.concatenate([norm_xy, np.ones((norm_xy.shape[0], 1), dtype=np.float64)], axis=1)  # 补齐 z=1 得到设备系视线方向向量

    T_c_from_dev = invert_se3(T_e_from_c_star) @ T_e_from_dev  # 计算物理设备光学系到虚拟相机系 c* 的刚体变换
    rays_c = rays_dev @ T_c_from_dev[:3, :3].T  # 将视线方向向量旋转到 c* 系
    orig_c = T_c_from_dev[:3, 3]  # 物理相机光心在 c* 系下的位置（米）
    num = working_depth_m - float(np.dot(plane_normal_c, orig_c))  # 射线求交分子：平面有符号距离减去光心法向投影
    den = rays_c @ plane_normal_c  # 射线求交分母：视线方向在平面法向上的分量
    lam = num / den  # 求解每条射线到工作平面的参数长度 lambda
    pts_c = orig_c + rays_c * lam[:, None]  # 计算交点在 c* 系下的 3D 坐标
    pts_e = pts_c @ T_e_from_c_star[:3, :3].T + T_e_from_c_star[:3, 3]  # 将交点变换到共享末端参考系 E*

    img = np.zeros((height * width, 3), dtype=np.float64)  # 初始化展平的浮点 RGB 画布
    for center, color in zip(disc_centers_e, disc_colors_rgb, strict=True):  # 逐个绘制圆盘并严格检查中心与颜色数量一致
        dist = np.linalg.norm(pts_e - center[None, :], axis=1)  # 计算每个像素交点到当前圆盘中心的欧氏距离（米）
        alpha = np.clip((radius_m + edge_soft_m - dist) / (2.0 * edge_soft_m), 0.0, 1.0)  # 在边缘软过渡带内线性计算透明度权重
        alpha = np.where(lam > 0.0, alpha, 0.0)  # 仅保留相机前向（lambda > 0）的有效交点
        for ch in range(3):  # 遍历 R/G/B 三个通道
            img[:, ch] = np.maximum(img[:, ch], alpha * color[ch])  # 使用逐通道最大值叠加避免重叠圆盘颜色饱和失真
    return np.clip(np.rint(img), 0, 255).astype(np.uint8).reshape(height, width, 3)  # 四舍五入截断到 uint8 并还原为 (H, W, 3)


def _detect_disc_centroid(img_rgb: np.ndarray, target_rgb: tuple[float, float, float]) -> np.ndarray:  # 计算指定颜色圆盘的加权像素质心
    img = img_rgb.astype(np.float64)  # 转为 float64 避免通道做差时 uint8 下溢
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]  # 拆分 R、G、B 三个颜色通道
    if target_rgb == (255.0, 0.0, 0.0):  # 纯红圆盘响应
        score = r - np.maximum(g, b)  # 红色相对绿/蓝的最大优势作为前景置信度
    elif target_rgb == (0.0, 255.0, 0.0):  # 纯绿圆盘响应
        score = g - np.maximum(r, b)  # 绿色相对红/蓝的最大优势作为前景置信度
    elif target_rgb == (0.0, 0.0, 255.0):  # 纯蓝圆盘响应
        score = b - np.maximum(r, g)  # 蓝色相对红/绿的最大优势作为前景置信度
    else:  # 其余情况对应黄色圆盘（R 与 G 均高、B 低）
        score = np.minimum(r, g) - b  # 取红绿较小值减蓝色突出黄色前景
    mask = np.clip(score, 0.0, None)  # 将负响应裁零得到非负权重图
    total = float(np.sum(mask))  # 累加前景总权重用于质心归一化
    assert total > 500.0, f"Disc signal too weak: sum={total}"  # 确保检测到的圆盘像素信号足够强
    ys, xs = np.indices(mask.shape, dtype=np.float64)  # 生成像素行/列坐标网格
    return np.array([float(np.sum(xs * mask) / total), float(np.sum(ys * mask) / total)], dtype=np.float64)  # 返回亚像素质心 [u, v]


# 参数化覆盖零畸变、4 参数、5 参数与 8 参数有理 Brown-Conrady 畸变模型
@pytest.mark.parametrize(
    "D",  # 测试参数名：物理相机畸变系数数组
    [
        np.array([], dtype=np.float64),  # 空畸变数组（无畸变）
        np.array([-0.08, 0.04, 0.001, -0.002], dtype=np.float64),  # 4 参数 (k1, k2, p1, p2)
        np.array([0.15476, -0.08926, 0.00050, 0.00037, -0.51792], dtype=np.float64),  # 5 参数（含 k3）
        np.array([-0.12, 0.09, 0.0004, -0.0003, -0.03, 0.05, -0.02, 0.01], dtype=np.float64),  # 8 参数有理模型（含 k4~k6）
    ],
)
def test_analytical_brown_conrady_matches_cv2_project_points(D: np.ndarray) -> None:  # 验证解析前向畸变映射与 OpenCV 投影一致
    cfg = load_virtual_camera_config()  # 加载默认具身配置
    base_cam = cfg.autolife_cameras["left_wrist"]  # 读取真机左腕相机基础内参
    cam = replace(base_cam, D=D, apply_undistort=True)  # 替换畸变参数并强制开启去畸变
    mod_cfg = replace(cfg, autolife_cameras={**cfg.autolife_cameras, "left_wrist": cam})  # 注入修改后的左腕相机配置
    view = build_virtual_camera_view(mod_cfg, "autolife_real", "left_wrist")  # 构建真机左腕虚拟相机视图

    us, vs = np.meshgrid(np.linspace(60.0, 580.0, 7), np.linspace(60.0, 420.0, 5))  # 在虚拟画幅内部均匀采样 7x5 测试像素
    uv_virt = np.stack([us.ravel(), vs.ravel()], axis=-1)  # 展平为 (35, 2) 虚拟像素坐标
    uv_lut = view.virtual_uv_to_raw_uv(uv_virt)  # 用被测解析映射计算原始畸变像素坐标

    hom = np.concatenate([uv_virt, np.ones((uv_virt.shape[0], 1))], axis=1)  # 构造虚拟像素齐次坐标 [u, v, 1]
    x_star = hom @ np.linalg.inv(view.K_star).T  # 反投影到虚拟相机 c* 归一化射线
    pts_dev = x_star @ view.M_dev_from_c_star.T  # 经平面诱导单应矩阵映射到物理设备光学系
    uv_cv = _cv_project(pts_dev, cam.K, D)  # 用 OpenCV 计算参考畸变像素坐标

    max_err = float(np.max(np.linalg.norm(uv_lut - uv_cv, axis=1)))  # 统计最大像素欧氏误差
    assert max_err < 1e-6  # 断言解析映射与 OpenCV 差异小于 1e-6 像素

    int_idx_u = np.round(us.ravel()).astype(int)  # 将采样 u 坐标取整作为查找表列索引
    int_idx_v = np.round(vs.ravel()).astype(int)  # 将采样 v 坐标取整作为查找表行索引
    uv_map = np.stack([view.map_x[int_idx_v, int_idx_u], view.map_y[int_idx_v, int_idx_u]], axis=-1)  # 读取 float32 查找表映射结果
    uv_f64 = view.virtual_uv_to_raw_uv(np.stack([int_idx_u.astype(float), int_idx_v.astype(float)], axis=-1))  # 计算同一点的 float64 解析结果
    assert float(np.max(np.abs(uv_map - uv_f64))) < 2e-4  # 断言 float32 LUT 相对 float64 的量化误差小于 2e-4 像素


# 参数化覆盖左右双腕相机槽位
@pytest.mark.parametrize("slot", ("left_wrist", "right_wrist"))
# 参数化覆盖正对与倾斜两种工作平面法向
@pytest.mark.parametrize("plane_normal", ([0.0, 0.0, 1.0], [0.15, -0.10, 1.0]))
def test_pika_and_autolife_real_wrist_exact_plane_alignment(slot: str, plane_normal: list[float]) -> None:  # 验证 Pika 与真机腕部在工作平面上像素严格对齐
    cfg = load_virtual_camera_config()  # 加载默认具身配置
    n_arr = np.asarray(plane_normal, dtype=np.float64)  # 将法向列表转为 float64 数组
    n_unit = n_arr / np.linalg.norm(n_arr)  # 归一化为单位平面法向量
    vc = replace(cfg.virtual_camera_layer, plane_normal_in_c_star=n_unit)  # 覆盖虚拟相机层工作平面法向
    cfg = replace(cfg, virtual_camera_layer=vc)  # 更新总配置中的虚拟相机层参数

    v_pika = build_virtual_camera_view(cfg, "pika", slot)  # type: ignore[arg-type]  # 构建 Pika 腕部虚拟视图
    v_real = build_virtual_camera_view(cfg, "autolife_real", slot)  # type: ignore[arg-type]  # 构建 AutoLife 真机腕部虚拟视图

    np.testing.assert_allclose(v_pika.K_star, v_real.K_star, atol=0.0)  # 断言两端共享完全相同的虚拟内参 K*
    assert v_pika.T_e_star_from_c_star is not None and v_real.T_e_star_from_c_star is not None  # 腕部视图必须定义 E*<-c* 外参
    np.testing.assert_allclose(v_pika.T_e_star_from_c_star, v_real.T_e_star_from_c_star, atol=0.0)  # 断言两端共享完全相同的规范掌心相机位姿

    # 在工作平面 n*^T X_c* = d_work* 上采样 3D 点并表达于 E*
    d_work = vc.wrist_working_depth_m  # 获取腕部工作平面深度 d_work*（米）
    xs, ys = np.meshgrid(np.linspace(-0.045, 0.045, 5), np.linspace(-0.035, 0.035, 5))  # 在 c* 平面上采样 5x5 网格的 x、y 坐标（米）
    z_c = (d_work - n_unit[0] * xs.ravel() - n_unit[1] * ys.ravel()) / n_unit[2]  # 由平面方程反解对应 z 坐标（米）
    pts_c = np.stack([xs.ravel(), ys.ravel(), z_c], axis=-1)  # 组合为 c* 系下的 3D 点云 (25, 3)
    T_e_c = v_pika.T_e_star_from_c_star  # 取出共享的 T_{E* <- c*}
    pts_e = pts_c @ T_e_c[:3, :3].T + T_e_c[:3, 3]  # 变换为末端参考系 E* 下的 3D 点

    uv_pika = v_pika.project_from_e_star(pts_e)  # 从 E* 投影到 Pika 虚拟图像
    uv_real = v_real.project_from_e_star(pts_e)  # 从 E* 投影到真机虚拟图像
    assert float(np.max(np.linalg.norm(uv_pika - uv_real, axis=1))) < 1e-12  # 断言两端虚拟像素重合度达机器精度

    side = "left" if slot == "left_wrist" else "right"  # 将相机槽位映射为运动学侧别字符串
    T_e_dev_pika = cfg.active_pika_extrinsics[slot].T_parent_from_optical  # type: ignore[index]  # 取 Pika 设备光学系相对 E* 的外参
    T_w_e = cfg.T_wrist_from_e_star(side, cfg.gripper_reference)  # 计算真机 E* 到腕部连杆的变换
    T_e_dev_real = invert_se3(T_w_e) @ cfg.active_autolife_real_extrinsics[slot].T_parent_from_optical  # type: ignore[index]  # 换算真机设备光学系相对 E* 的外参

    # 分别验证 Pika 与真机经虚拟像素 LUT 反查的原始像素与物理相机投影一致
    for view, T_e_dev, cam in (
        (v_pika, T_e_dev_pika, cfg.pika_cameras[slot]),  # type: ignore[index]  # Pika 视图、外参与物理内参组合
        (v_real, T_e_dev_real, cfg.autolife_cameras[slot]),  # type: ignore[index]  # 真机视图、外参与物理内参组合
    ):
        T_dev_e = invert_se3(T_e_dev)  # 求逆得到 E* 到物理设备光学系的变换
        pts_dev = pts_e @ T_dev_e[:3, :3].T + T_dev_e[:3, 3]  # 将工作平面点变换到物理相机光学系
        raw_cv = _cv_project(pts_dev, cam.K, cam.effective_D)  # 用 OpenCV 投影得到真实畸变像素坐标
        raw_lut = view.virtual_uv_to_raw_uv(uv_pika)  # 由统一虚拟像素反查对应的原始图像像素
        assert float(np.max(np.linalg.norm(raw_lut - raw_cv, axis=1))) < 1e-5  # 断言 LUT 反查与真实投影误差小于 1e-5 像素


# 参数化验证左右双腕端到端合成 RGB 渲染与重映射质心对齐
@pytest.mark.parametrize("slot", ("left_wrist", "right_wrist"))
def test_end_to_end_synthetic_rgb_remap_centroid_alignment(slot: str) -> None:  # 验证渲染图像经 remap 后彩色圆盘质心对齐
    cfg = load_virtual_camera_config()  # 加载默认具身配置
    vc = cfg.virtual_camera_layer  # 取出虚拟相机层配置对象
    v_pika = build_virtual_camera_view(cfg, "pika", slot)  # type: ignore[arg-type]  # 构建 Pika 腕部虚拟视图
    v_real = build_virtual_camera_view(cfg, "autolife_real", slot)  # type: ignore[arg-type]  # 构建真机腕部虚拟视图

    side = "left" if slot == "left_wrist" else "right"  # 将槽位名称转换为左/右侧别
    T_e_c = v_pika.T_e_star_from_c_star  # 取得规范掌心相机到末端 E* 的外参
    assert T_e_c is not None  # 确保腕部视图包含有效的 T_{E* <- c*}
    T_e_dev_pika = cfg.active_pika_extrinsics[slot].T_parent_from_optical  # type: ignore[index]  # 读取 Pika 设备相对 E* 外参
    T_w_e = cfg.T_wrist_from_e_star(side, cfg.gripper_reference)  # 计算真机腕部连杆相对 E* 的变换
    T_e_dev_real = invert_se3(T_w_e) @ cfg.active_autolife_real_extrinsics[slot].T_parent_from_optical  # type: ignore[index]  # 换算真机设备光学系相对 E* 的外参

    d = vc.wrist_working_depth_m  # 腕部工作平面深度（米）
    # 在 c* 系工作平面上布置四个象限的圆盘中心坐标（米）
    centers_c = np.array(
        [
            [-0.030, -0.020, d],  # 左上象限圆盘中心（米）
            [0.030, -0.020, d],  # 右上象限圆盘中心（米）
            [-0.030, 0.020, d],  # 左下象限圆盘中心（米）
            [0.030, 0.020, d],  # 右下象限圆盘中心（米）
        ],
        dtype=np.float64,  # 使用双精度浮点表示 3D 坐标
    )
    centers_e = centers_c @ T_e_c[:3, :3].T + T_e_c[:3, 3]  # 将四个圆盘中心变换到共享末端系 E*
    # 定义四个圆盘对应的可区分 RGB 颜色
    colors = [
        (255.0, 0.0, 0.0),  # 红色圆盘
        (0.0, 255.0, 0.0),  # 绿色圆盘
        (0.0, 0.0, 255.0),  # 蓝色圆盘
        (255.0, 255.0, 0.0),  # 黄色圆盘
    ]

    pika_cam = cfg.pika_cameras[slot]  # type: ignore[index]  # 读取 Pika 物理相机内参与畸变参数
    real_cam = cfg.autolife_cameras[slot]  # type: ignore[index]  # 读取真机物理相机内参与畸变参数
    # 用独立物理渲染器生成 Pika 原始畸变 RGB 图像
    raw_pika = _render_working_plane_discs(
        pika_cam.width, pika_cam.height, pika_cam.K, pika_cam.effective_D,  # Pika 图像尺寸与标定内参/畸变
        T_e_dev_pika, T_e_c, vc.plane_normal_in_c_star, d, centers_e, colors,  # Pika 外参、工作平面与圆盘几何
    )
    # 用独立物理渲染器生成真机原始畸变 RGB 图像
    raw_real = _render_working_plane_discs(
        real_cam.width, real_cam.height, real_cam.K, real_cam.effective_D,  # 真机图像尺寸与标定内参/畸变
        T_e_dev_real, T_e_c, vc.plane_normal_in_c_star, d, centers_e, colors,  # 真机外参、工作平面与圆盘几何
    )

    remapped_pika = v_pika.remap(raw_pika)  # 将 Pika 原始图像重映射到统一虚拟相机视角
    remapped_real = v_real.remap(raw_real)  # 将真机原始图像重映射到统一虚拟相机视角
    assert remapped_pika.shape == (vc.height, vc.width, 3)  # 校验 Pika 输出画幅尺寸与通道数
    assert remapped_real.shape == (vc.height, vc.width, 3)  # 校验真机输出画幅尺寸与通道数

    expected_uv = v_pika.project_from_e_star(centers_e)  # 计算圆盘中心在虚拟相机下的理论投影像素
    for idx, color in enumerate(colors):  # 逐色比较检测质心与理论像素位置
        c_pika = _detect_disc_centroid(remapped_pika, color)  # 检测 Pika 重映射图中该色圆盘质心
        c_real = _detect_disc_centroid(remapped_real, color)  # 检测真机重映射图中该色圆盘质心
        assert float(np.linalg.norm(c_pika - c_real)) < 0.35  # 断言双端质心互差小于 0.35 像素
        assert float(np.linalg.norm(c_pika - expected_uv[idx])) < 0.35  # 断言 Pika 质心与理论值误差小于 0.35 像素
        assert float(np.linalg.norm(c_real - expected_uv[idx])) < 0.35  # 断言真机质心与理论值误差小于 0.35 像素


# 参数化覆盖全部具身配置档
@pytest.mark.parametrize("profile", EMBODIMENT_PROFILES)
# 参数化覆盖头部外壳对齐与仅内参矫正两种模式
@pytest.mark.parametrize("rectify_mode", ("shell_aligned", "intrinsics_only"))
def test_head_depth_invariance_and_shell_alignment(profile: str, rectify_mode: str) -> None:  # 验证头部相机深度无关性与外壳俯仰对齐
    cfg = load_virtual_camera_config()  # 加载默认具身配置
    vc = replace(cfg.virtual_camera_layer, head_rectify_mode=rectify_mode)  # 设置待测头部矫正模式
    cfg = replace(cfg, virtual_camera_layer=vc)  # 写回配置副本
    view = build_virtual_camera_view(cfg, profile, "head")  # type: ignore[arg-type]  # 构建头部虚拟相机视图

    assert view.T_e_star_from_c_star is None  # 头部相机不挂接末端 E*，该字段必须为空
    np.testing.assert_allclose(view.t_dev_from_c_star_m, np.zeros(3), atol=0.0)  # 头部虚拟相机必须与物理光心共点（零平移）
    if profile == "pika" or rectify_mode == "intrinsics_only":  # Pika 基准或仅内参矫正时不旋转光轴
        np.testing.assert_allclose(view.R_dev_from_c_star, np.eye(3), atol=1e-12)  # 断言相对旋转为单位阵
    else:  # AutoLife shell_aligned 模式需对齐名义外壳俯仰角且无偏航/滚转
        el, yaw, roll = rotmat_to_optical_angles_deg(_R_HEAD_LINK_FROM_FLU.T @ view.T_parent_from_c_star[:3, :3])  # 将 c* 姿态换算到 FLU 并分解欧拉角（度）
        assert abs(el - vc.nominal_head_elevation_in_shell_deg) < 1e-9  # 断言俯仰角对齐配置名义值
        assert abs(yaw) < 1e-9  # 断言偏航角归零
        assert abs(roll) < 1e-9  # 断言滚转角归零

    if profile == "pika":  # Pika 配置档读取头部物理相机与外参
        cam = cfg.pika_cameras["head"]  # Pika 头部相机内参
        T_p_dev = cfg.active_pika_extrinsics["head"].T_parent_from_optical  # Pika 头部外参
        assert view.in_bounds_ratio == pytest.approx(1.0)  # Pika 头部自身作为基准，有效覆盖率应为 100%
    elif profile == "autolife_real":  # AutoLife 真机配置档分支
        cam = cfg.autolife_cameras["head"]  # AutoLife 头部相机内参
        T_p_dev = cfg.active_autolife_real_extrinsics["head"].T_parent_from_optical  # 真机头部外参
    else:  # AutoLife URDF 模型配置档分支
        cam = cfg.autolife_cameras["head"]  # AutoLife 头部相机内参
        T_p_dev = cfg.active_autolife_model_extrinsics["head"].T_parent_from_optical  # URDF 模型头部外参

    us, vs = np.meshgrid(np.linspace(80.0, 560.0, 5), np.linspace(60.0, 420.0, 5))  # 在头部虚拟画幅内采样 5x5 像素网格
    uv_virt = np.stack([us.ravel(), vs.ravel()], axis=-1)  # 展平为 (25, 2) 虚拟像素坐标
    uv_lut = view.virtual_uv_to_raw_uv(uv_virt)  # 查询虚拟像素对应的原始图像像素
    rays_c = np.concatenate([uv_virt, np.ones((uv_virt.shape[0], 1))], axis=1) @ np.linalg.inv(view.K_star).T  # 反投影生成 c* 系单位深度射线
    T_dev_p = invert_se3(T_p_dev)  # 求逆得到父连杆到物理相机光学系的变换

    for depth in (0.2, 0.35, 0.6, 1.0, 1.5):  # 遍历 0.2m~1.5m 多个深度验证纯旋转无关性
        pts_c = rays_c * depth  # 沿每条视线按当前深度生成 3D 点（米）
        uv_proj_c = view.project_from_c_star(pts_c)  # 将 c* 点重新投影回虚拟图像
        assert float(np.max(np.linalg.norm(uv_proj_c - uv_virt, axis=1))) < 1e-10  # 断言投影自洽误差小于 1e-10 像素
        pts_p = pts_c @ view.T_parent_from_c_star[:3, :3].T + view.T_parent_from_c_star[:3, 3]  # 变换到父连杆坐标系
        pts_dev = pts_p @ T_dev_p[:3, :3].T + T_dev_p[:3, 3]  # 再变换到物理相机光学系
        uv_cv = _cv_project(pts_dev, cam.K, cam.effective_D)  # 用 OpenCV 计算真实畸变像素坐标
        assert float(np.max(np.linalg.norm(uv_lut - uv_cv, axis=1))) < 1e-6  # 断言任意深度下 LUT 均精确匹配物理投影


def test_dynamic_config_overrides_and_profile_separation(tmp_path: Path) -> None:  # 验证动态配置覆盖生效及真机/模型配置档隔离
    cfg = load_virtual_camera_config()  # 加载默认具身配置
    rig_pika = build_virtual_camera_rig(cfg, profile="pika")  # 构建 Pika 默认三路 rig
    rig_real = build_virtual_camera_rig(cfg, profile="autolife_real")  # 构建 AutoLife 真机默认三路 rig
    rig_model = build_virtual_camera_rig(cfg, profile="autolife_model")  # 构建 AutoLife 模型默认三路 rig

    # 1) 真机与 URDF 模型严格分离
    assert not np.allclose(  # 断言真机与模型的头部虚拟相机外参不同
        rig_real.views["head"].T_parent_from_c_star, rig_model.views["head"].T_parent_from_c_star
    )
    assert not np.allclose(rig_real.views["left_wrist"].map_x, rig_model.views["left_wrist"].map_x)  # 断言真机与模型的左腕 remap 查找表不同
    # 更改 model preset 不得影响 autolife_real
    cfg_swapped_model = replace(cfg, autolife_model_extrinsic_preset="live_ba")  # 仅切换 URDF 模型外参预设
    rig_real_after = build_virtual_camera_rig(cfg_swapped_model, profile="autolife_real")  # 重新构建真机 rig
    np.testing.assert_array_equal(rig_real.views["left_wrist"].map_x, rig_real_after.views["left_wrist"].map_x)  # 断言真机左腕查找表按位不变

    # 2) 修改工作深度
    cfg_d = replace(cfg, virtual_camera_layer=replace(cfg.virtual_camera_layer, wrist_working_depth_m=0.28))  # 将工作平面深度改为 0.28m
    v_d = build_virtual_camera_view(cfg_d, "pika", "left_wrist")  # 重建 Pika 左腕视图
    assert not np.allclose(v_d.M_dev_from_c_star, rig_pika.views["left_wrist"].M_dev_from_c_star)  # 平面单应矩阵必须随深度变化
    assert not np.allclose(v_d.map_x, rig_pika.views["left_wrist"].map_x)  # 像素查找表必须随深度变化

    # 3) 修改规范掌心相机原点
    # 将规范掌心相机原点沿 E* 平移以验证腕部几何联动
    cfg_palm = replace(
        cfg,  # 基于默认配置
        virtual_camera_layer=replace(  # 仅替换虚拟相机层配置
            cfg.virtual_camera_layer,  # 其余层参数保持默认
            canonical_palm_camera_in_e_star_m=np.array([-0.095, 0.005, -0.004], dtype=np.float64),  # 指定新的掌心相机原点（米）
        ),
    )
    v_palm = build_virtual_camera_view(cfg_palm, "autolife_real", "right_wrist")  # 重建真机右腕视图
    assert not np.allclose(v_palm.map_x, rig_real.views["right_wrist"].map_x)  # 查找表应随掌心原点改变
    assert not np.allclose(v_palm.T_e_star_from_c_star, rig_real.views["right_wrist"].T_e_star_from_c_star)  # 规范外参应同步更新

    # 4) 显式焦距与光心策略
    # 分别为头部与腕部指定 explicit 策略及自定义 fx/fy/cx/cy
    cfg_exp = replace(
        cfg,  # 基于默认配置
        virtual_camera_layer=replace(  # 覆盖虚拟相机层内参策略
            cfg.virtual_camera_layer,  # 保留其余字段
            head_focal_policy="explicit",  # 头部改用显式内参策略
            head_explicit_fx=510.0,  # 头部显式水平焦距（像素）
            head_explicit_fy=515.0,  # 头部显式垂直焦距（像素）
            head_explicit_cx=310.0,  # 头部显式主点 x 坐标（像素）
            head_explicit_cy=235.0,  # 头部显式主点 y 坐标（像素）
            wrist_focal_policy="explicit",  # 腕部改用显式内参策略
            wrist_explicit_fx=580.0,  # 腕部显式水平焦距（像素）
            wrist_explicit_fy=585.0,  # 腕部显式垂直焦距（像素）
            wrist_explicit_cx=322.0,  # 腕部显式主点 x 坐标（像素）
            wrist_explicit_cy=238.0,  # 腕部显式主点 y 坐标（像素）
        ),
    )
    rig_exp = build_virtual_camera_rig(cfg_exp, profile="pika")  # 构建显式内参下的 Pika rig
    assert rig_exp.views["head"].K_star[0, 0] == pytest.approx(510.0)  # 断言头部 fx 生效
    assert rig_exp.views["head"].K_star[1, 1] == pytest.approx(515.0)  # 断言头部 fy 生效
    assert rig_exp.views["head"].K_star[0, 2] == pytest.approx(310.0)  # 断言头部 cx 生效
    assert rig_exp.views["left_wrist"].K_star[0, 0] == pytest.approx(580.0)  # 断言左腕 fx 生效
    assert rig_exp.views["right_wrist"].K_star[1, 2] == pytest.approx(238.0)  # 断言右腕 cy 生效

    # 5) 关闭去畸变
    raw_cam = replace(cfg.pika_cameras["left_wrist"], apply_undistort=False)  # 关闭 Pika 左腕去畸变开关
    cfg_nound = replace(cfg, pika_cameras={**cfg.pika_cameras, "left_wrist": raw_cam})  # 注入修改后的相机配置
    v_nound = build_virtual_camera_view(cfg_nound, "pika", "left_wrist")  # 重建未去畸变的左腕视图
    assert not np.allclose(v_nound.map_x, rig_pika.views["left_wrist"].map_x)  # 断言查找表与去畸变版本不同

    # 6) 切换 Pika 外参预设（通过临时 YAML 端到端验证 config_path 加载）
    raw_yaml = yaml.safe_load(DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH.read_text(encoding="utf-8"))  # 读取默认 YAML 配置字典
    raw_yaml["active_presets"]["pika_extrinsic_preset"] = "stage21_axxb"  # 切换 Pika 外参预设为 stage21_axxb
    tmp_yaml = tmp_path / "override.yaml"  # 在 pytest 临时目录中构造覆写文件路径
    tmp_yaml.write_text(yaml.safe_dump(raw_yaml), encoding="utf-8")  # 写出修改后的临时 YAML 文件
    rig_s21 = build_virtual_camera_rig(profile="pika", config_path=tmp_yaml)  # 经 config_path 入口重新加载构建
    assert not np.allclose(rig_s21.views["left_wrist"].t_dev_from_c_star_m, rig_pika.views["left_wrist"].t_dev_from_c_star_m)  # 断言设备光心相对平移改变
    assert not np.allclose(rig_s21.views["left_wrist"].map_x, rig_pika.views["left_wrist"].map_x)  # 断言左腕查找表随外参预设更新


def test_remap_all_grayscale_summary_and_errors() -> None:  # 验证批量重映射、灰度图支持、摘要序列化及异常路径
    rig = build_virtual_camera_rig(profile="pika")  # 构建默认 Pika 三路 rig
    # 为每个槽位构造与原始分辨率匹配的常数 RGB 图像
    frames = {
        slot: np.full((view.src_intrinsics.height, view.src_intrinsics.width, 3), 128, dtype=np.uint8)  # 填充灰度值 128 的三通道图像
        for slot, view in rig.views.items()  # 遍历三路虚拟相机视图
    }
    out = rig.remap_all(frames)  # 一次性重映射全部三路图像
    assert set(out.keys()) == set(CAMERA_SLOTS)  # 断言输出键集与标准槽位完全一致
    for slot in CAMERA_SLOTS:  # 逐槽位检查输出画幅
        assert out[slot].shape == (rig.views[slot].height, rig.views[slot].width, 3)  # 断言输出分辨率与虚拟视图一致

    gray = np.full((480, 640), 77, dtype=np.uint8)  # 构造单通道灰度常数测试图
    gray_out = rig.views["head"].remap(gray)  # 通过头部视图重映射灰度图
    assert gray_out.shape == (480, 640)  # 断言灰度图输出保持二维形状
    assert int(gray_out[240, 320]) == 77  # 断言中心像素值保持 77 不变

    # summary_dict 可 JSON 序列化
    encoded = json.dumps(rig.summary_dict())  # 将 rig 摘要字典序列化为 JSON 字符串
    assert '"profile": "pika"' in encoded  # 断言 JSON 内容包含正确的配置档标识

    # 边界与异常检查
    with pytest.raises(ValueError):  # 缺少腕部图像槽位时应抛出 ValueError
        rig.remap_all({"head": frames["head"]})  # 仅传入 head 单路图像
    with pytest.raises(ValueError):  # 头部视图不支持从末端 E* 投影
        rig.views["head"].project_from_e_star(np.array([0.2, 0.0, 0.0]))  # 调用头部未定义的 E* 投影接口
    with pytest.raises(ValueError):  # 输入图像尺寸不匹配时应抛出 ValueError
        rig.views["head"].remap(np.zeros((100, 100, 3), dtype=np.uint8))  # 传入错误尺寸的 RGB 图像触发校验
    with pytest.raises(ValueError):  # 未知配置档名称应抛出 ValueError
        build_virtual_camera_rig(profile="unknown")  # type: ignore[arg-type]  # 传入非法 profile 字符串

    # 背面射线 -> map_x/map_y == -1, virtual_uv_to_raw_uv == NaN
    cfg = load_virtual_camera_config()  # 重新加载默认具身配置
    # 构造仅 3 项畸变系数的非法相机配置以验证参数校验
    behind_cam = replace(
        cfg.pika_cameras["left_wrist"],  # 基于 Pika 左腕相机内参
        apply_undistort=True,  # 开启去畸变以触发畸变向量长度检查
        D=np.array([0.0, 0.0, 0.0], dtype=np.float64),  # 非法的 3 元素畸变向量（仅支持 0/4/5/8 等标准长度）
    )
    with pytest.raises(ValueError):  # 期望构建时拒绝非法畸变参数
        # 注入非法相机配置并尝试构建左腕视图
        build_virtual_camera_view(
            replace(cfg, pika_cameras={**cfg.pika_cameras, "left_wrist": behind_cam}),  # 替换 Pika 左腕相机为非法配置
            "pika",  # 指定 Pika 配置档
            "left_wrist",  # 指定左腕槽位
        )
    # 通过将规范掌心放到物理镜头后方足够远处制造 Z_dev <= 0
    behind_cfg = replace(
        cfg,  # 基于默认配置
        virtual_camera_layer=replace(  # 调整虚拟相机层以使部分射线落于物理相机背面
            cfg.virtual_camera_layer,  # 保留其余层参数
            canonical_palm_camera_in_e_star_m=np.array([-0.15, 0.0, 0.0], dtype=np.float64),  # 将掌心虚拟相机沿 X 负向后移至 -0.15m
            plane_normal_in_c_star=np.array([1.0, 0.0, 0.0], dtype=np.float64),  # 设为垂直 X 轴的极端倾斜平面法向
        ),
    )
    behind_view = build_virtual_camera_view(behind_cfg, "pika", "left_wrist")  # 构建含背面射线的左腕虚拟视图
    assert np.any(behind_view.map_x == -1.0)  # 断言存在无效像素的 map_x 被标记为 -1.0
    assert np.any(behind_view.map_y == -1.0)  # 断言存在无效像素的 map_y 被标记为 -1.0
    invalid_uv = behind_view.virtual_uv_to_raw_uv(np.array([10.0, 240.0]))  # 查询落入背面区域的左侧边缘像素
    assert np.all(np.isnan(invalid_uv))  # 断言背面射线的浮点查询返回 NaN


# 参数化覆盖 5 参数与 8 参数有理逆 Brown-Conrady 畸变模型
@pytest.mark.parametrize(
    "D",  # 测试参数名：逆畸变多项式系数向量
    [
        np.array([-0.08, 0.05, 0.0012, -0.0008, -0.02], dtype=np.float64),  # 5 参数逆畸变系数（k1, k2, p1, p2, k3）
        np.array([-0.10, 0.06, 0.0005, -0.0004, -0.015, 0.03, -0.01, 0.005], dtype=np.float64),  # 8 参数有理逆畸变系数（含 k4~k6）
    ],
)
def test_inverse_brown_conrady_and_unknown_model(D: np.ndarray) -> None:  # 验证逆畸变模型可逆性及未知模型报错
    cfg = load_virtual_camera_config()  # 加载默认具身配置
    # 将头部相机切换为 inverse_brown_conrady 模型
    inv_cam = replace(
        cfg.autolife_cameras["head"],  # 基于真机头部相机内参
        distortion_model="inverse_brown_conrady",  # 指定逆向 Brown-Conrady 畸变模型
        D=D,  # 注入当前参数化畸变系数
        apply_undistort=True,  # 开启去畸变映射
    )
    mod_cfg = replace(cfg, autolife_cameras={**cfg.autolife_cameras, "head": inv_cam})  # 替换头部相机配置
    view = build_virtual_camera_view(mod_cfg, "autolife_real", "head")  # 构建真机头部虚拟视图

    us, vs = np.meshgrid(np.linspace(80.0, 560.0, 6), np.linspace(60.0, 420.0, 5))  # 在虚拟画幅内部采样 6x5 网格
    uv_virt = np.stack([us.ravel(), vs.ravel()], axis=-1)  # 展平为 (30, 2) 虚拟像素坐标
    uv_raw = view.virtual_uv_to_raw_uv(uv_virt)  # 经逆畸变模型求解对应原始畸变像素
    assert np.all(np.isfinite(uv_raw))  # 断言全部有效像素映射均为有限值

    # 验证逆畸变输出 (x_d, y_d) 经前向 Brown-Conrady 多项式映射后严格还原至无畸变射线 (x_n, y_n)
    xd = (uv_raw[:, 0] - inv_cam.cx) / inv_cam.fx  # 将原始 u 坐标归一化为畸变横坐标 x_d
    yd = (uv_raw[:, 1] - inv_cam.cy) / inv_cam.fy  # 将原始 v 坐标归一化为畸变纵坐标 y_d
    c = np.zeros(8, dtype=np.float64)  # 预分配 8 参数有理畸变系数缓冲
    c[: D.size] = D  # 将 5 参或 8 参系数拷贝到前部（不足项补零）
    k1, k2, p1, p2, k3, k4, k5, k6 = c  # 解包径向与切向畸变系数
    r2 = xd * xd + yd * yd  # 计算归一化畸变半径平方 r^2
    rad = (1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1.0 + k4 * r2 + k5 * r2**2 + k6 * r2**3)  # 计算有理径向缩放因子
    xn_rec = xd * rad + 2.0 * p1 * xd * yd + p2 * (r2 + 2.0 * xd * xd)  # 由前向多项式还原无畸变 x_n
    yn_rec = yd * rad + p1 * (r2 + 2.0 * yd * yd) + 2.0 * p2 * xd * yd  # 由前向多项式还原无畸变 y_n

    hom = np.concatenate([uv_virt, np.ones((uv_virt.shape[0], 1))], axis=1)  # 构造虚拟像素齐次坐标
    x_dev = (hom @ np.linalg.inv(view.K_star).T) @ view.M_dev_from_c_star.T  # 经 K*^-1 与单应矩阵得到设备系 3D 射线
    xn_exp = x_dev[:, 0] / x_dev[:, 2]  # 透视除法得到期望归一化 x_n
    yn_exp = x_dev[:, 1] / x_dev[:, 2]  # 透视除法得到期望归一化 y_n
    assert float(np.max(np.abs(xn_rec - xn_exp))) < 1e-10  # 断言 x_n 还原误差小于 1e-10
    assert float(np.max(np.abs(yn_rec - yn_exp))) < 1e-10  # 断言 y_n 还原误差小于 1e-10

    bad_cam = replace(cfg.autolife_cameras["head"], distortion_model="fisheye_kannala_brandt")  # 构造不支持的鱼眼畸变模型名称
    with pytest.raises(ValueError, match="Unsupported distortion_model"):  # 期望抛出带模型不支持信息的 ValueError
        # 注入未知畸变模型并触发构建校验
        build_virtual_camera_view(
            replace(cfg, autolife_cameras={**cfg.autolife_cameras, "head": bad_cam}),  # 替换头部相机为未知模型
            "autolife_real",  # 指定真机配置档
            "head",  # 指定头部槽位
        )


# 参数化测试缩小、放大与方形三种目标输出分辨率
@pytest.mark.parametrize("target_wh", [(320, 240), (1280, 960), (224, 224)])
def test_match_autolife_resolution_scaling(target_wh: tuple[int, int]) -> None:  # 验证 match_autolife 内参策略随目标分辨率正确缩放
    cfg = load_virtual_camera_config()  # 加载默认具身配置
    w, h = target_wh  # 解包目标虚拟画幅宽高（像素）
    scaled_cfg = replace(cfg, virtual_camera_layer=replace(cfg.virtual_camera_layer, width=w, height=h))  # 覆盖虚拟相机层输出分辨率
    rig_pika = build_virtual_camera_rig(scaled_cfg, profile="pika")  # 构建缩放分辨率后的 Pika 三路 rig

    al_h = cfg.autolife_cameras["head"]  # 获取 AutoLife 头部参考相机内参
    expected_f_head = min(al_h.fx, al_h.fy) * max(w / al_h.width, h / al_h.height)  # 按 cover 缩放因子计算期望头部等焦距
    assert rig_pika.views["head"].K_star[0, 0] == pytest.approx(expected_f_head)  # 断言头部虚拟焦距与公式一致
    assert rig_pika.views["head"].in_bounds_ratio == pytest.approx(1.0)  # 断言头部虚拟视图全部像素落在源图内

    al_l, al_r = cfg.autolife_cameras["left_wrist"], cfg.autolife_cameras["right_wrist"]  # 获取 AutoLife 左右双腕参考内参
    # 取左右腕按各自 cover 比例缩放后的 fx/fy 四项平均值作为共享腕部焦距
    expected_f_wrist = 0.25 * (
        (al_l.fx + al_l.fy) * max(w / al_l.width, h / al_l.height)  # 左腕缩放后的焦距和
        + (al_r.fx + al_r.fy) * max(w / al_r.width, h / al_r.height)  # 右腕缩放后的焦距和
    )
    assert rig_pika.views["left_wrist"].K_star[0, 0] == pytest.approx(expected_f_wrist)  # 断言左腕虚拟焦距匹配均值公式
    assert rig_pika.views["right_wrist"].K_star[0, 0] == pytest.approx(expected_f_wrist)  # 断言右腕虚拟焦距与左腕共享一致
    assert rig_pika.views["left_wrist"].in_bounds_ratio == pytest.approx(1.0)  # 断言缩放后左腕视图边界覆盖率为 100%


def test_replace_bypasses_guarded_by_builder_and_no_float32_overflow() -> None:  # 验证构建器兜底校验及近零深度防 float32 溢出
    cfg = load_virtual_camera_config()  # 加载默认具身配置

    # dataclasses.replace 绕过 config_loader 时，build_virtual_camera_view 仍校验深度与归一化法向
    for bad_depth in (0.0, -0.1, float("nan"), float("inf")):  # 遍历零、负数、NaN 与无穷大等非法工作深度
        bad_cfg = replace(cfg, virtual_camera_layer=replace(cfg.virtual_camera_layer, wrist_working_depth_m=bad_depth))  # 用 replace 绕过加载器注入非法深度
        with pytest.raises(ValueError, match="wrist_working_depth_m"):  # 期望构建器拒绝非法工作深度
            build_virtual_camera_view(bad_cfg, "pika", "left_wrist")  # 触发深度合法性校验

    # 构造零向量平面法向配置
    zero_n_cfg = replace(
        cfg, virtual_camera_layer=replace(cfg.virtual_camera_layer, plane_normal_in_c_star=np.zeros(3))  # 注入全零法向量
    )
    with pytest.raises(ValueError, match="non-zero"):  # 期望构建器拒绝零法向量
        build_virtual_camera_view(zero_n_cfg, "pika", "left_wrist")  # 触发法向非零校验

    # 构造未归一化但方向一致的法向量 [0, 0, 5]
    unnorm_cfg = replace(
        cfg, virtual_camera_layer=replace(cfg.virtual_camera_layer, plane_normal_in_c_star=np.array([0.0, 0.0, 5.0]))  # 放大 5 倍的 Z 轴法向量
    )
    base_view = build_virtual_camera_view(cfg, "pika", "left_wrist")  # 构建默认单位法向基准视图
    unnorm_view = build_virtual_camera_view(unnorm_cfg, "pika", "left_wrist")  # 构建未归一化法向视图
    np.testing.assert_allclose(unnorm_view.M_dev_from_c_star, base_view.M_dev_from_c_star, atol=1e-15)  # 断言内部自动归一化后单应矩阵完全一致

    # z_dev -> 1e-6 且 k3 非零时，无 float32 溢出告警，且越界值置为 -1.0 / NaN
    edge_cfg = replace(
        cfg,  # 基于默认配置
        virtual_camera_layer=replace(  # 调整虚拟相机层以制造掠射/近零 z_dev 边界
            cfg.virtual_camera_layer,  # 保留其余层参数
            canonical_palm_camera_in_e_star_m=np.array([-0.15, 0.0, 0.0], dtype=np.float64),  # 后移掌心相机原点至 -0.15m
            plane_normal_in_c_star=np.array([1.0, 0.0, 0.0], dtype=np.float64),  # 极端倾斜平面法向以产生 z_dev ≈ 0 过渡带
        ),
    )
    edge_view = build_virtual_camera_view(edge_cfg, "autolife_real", "left_wrist")  # 构建带近零深度边界的真机左腕视图
    assert np.all(np.isfinite(edge_view.map_x))  # 断言 float32 map_x 不含 NaN 或 Inf
    assert np.all(np.isfinite(edge_view.map_y))  # 断言 float32 map_y 不含 NaN 或 Inf
    assert np.any(edge_view.map_x == -1.0)  # 断言越界像素被安全置为 OpenCV 无效哨兵 -1.0
    # 极端 z_dev 刚大于 1e-6 的单点测试
    extreme_u = edge_view.virtual_uv_to_raw_uv(np.array([0.0, 240.0]))  # 查询最左侧中行边界像素
    assert np.all(np.isnan(extreme_u)) or np.all(np.abs(extreme_u) <= 1e7)  # 断言结果为 NaN 或被限幅在安全数值范围内

    # 构造精确 z_dev = 2e-6 的场景验证大 k3 不产生 +-inf 或 RuntimeWarning
    tiny_z_cfg = replace(
        cfg,  # 基于默认配置
        autolife_cameras={  # 覆盖真机相机字典
            **cfg.autolife_cameras,  # 保留其余槽位相机参数
            # 为左腕注入超大 k3=-50 以放大高阶 r^6 项溢出风险
            "left_wrist": replace(
                cfg.autolife_cameras["left_wrist"],  # 基于真机左腕原内参
                D=np.array([0.1, 0.2, 0.0, 0.0, -50.0], dtype=np.float64),  # 设置强畸变系数 k3=-50
                apply_undistort=True,  # 开启畸变多项式计算
            ),
        },
        virtual_camera_layer=replace(  # 同时构造极端倾斜平面触发极小 z_dev
            cfg.virtual_camera_layer,  # 保留其余层参数
            canonical_palm_camera_in_e_star_m=np.array([-0.15, 0.0, 0.0], dtype=np.float64),  # 掌心原点后移至 -0.15m
            plane_normal_in_c_star=np.array([1.0, 0.0, 0.0], dtype=np.float64),  # 平面法向指向 +X 制造接近零深度的射线
        ),
    )
    tiny_view = build_virtual_camera_view(tiny_z_cfg, "autolife_real", "left_wrist")  # 构建强 k3 + 极小 z_dev 测试视图
    assert np.all(np.isfinite(tiny_view.map_x))  # 断言 map_x 全为有限 float32 值
    assert np.all(np.isfinite(tiny_view.map_y))  # 断言 map_y 全为有限 float32 值
    assert np.all(np.abs(tiny_view.map_x) <= 1e7)  # 断言 map_x 绝对值不超过 1e7 防止溢出
    assert np.all(np.abs(tiny_view.map_y) <= 1e7)  # 断言 map_y 绝对值不超过 1e7 防止溢出


def test_pika_gravity_leveled_head_remapper_algebra_and_horizon_leveling() -> None:
    from se3_math import make_se3
    from virtual_camera import PikaGravityLeveledHeadRemapper, optical_angles_to_rotmat

    cfg = load_virtual_camera_config()
    T_h_from_ch = cfg.active_pika_extrinsics["head"].T_parent_from_optical

    for el, yaw, roll in [(-39.5, -131.0, -15.6), (-29.0, 42.0, 12.3), (-48.0, 175.0, -6.5)]:
        R_w_ch = optical_angles_to_rotmat(el, yaw, roll)
        R_w_cstar = optical_angles_to_rotmat(el, yaw, 0.0)
        R_rel_full = R_w_ch.T @ R_w_cstar
        rad = np.deg2rad(-roll)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        R_rel_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        np.testing.assert_allclose(R_rel_full, R_rel_z, atol=1e-12)

    remapper = PikaGravityLeveledHeadRemapper(cfg, head_fx_star=410.0, roll_bin_deg=0.05)
    target_roll = -15.0
    R_w_ch_tilted = optical_angles_to_rotmat(-40.0, -120.0, target_roll)
    T_w_ch_tilted = make_se3(R_w_ch_tilted, [0.2, 0.5, 0.45])
    T_w_h_tilted = T_w_ch_tilted @ invert_se3(T_h_from_ch)

    # Render a true horizontal line y_c* = +40 px in level C* into raw distorted tilted Pika head camera
    cam_h = cfg.pika_cameras["head"]
    u_grid, v_grid = np.meshgrid(np.arange(cam_h.width, dtype=np.float64), np.arange(cam_h.height, dtype=np.float64))
    uv = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 1, 2)
    norm_xy = cv2.undistortPointsIter(
        uv, cam_h.K, cam_h.effective_D, None, None, (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 60, 1e-12)
    ).reshape(-1, 2)
    rays_dev = np.concatenate([norm_xy, np.ones((norm_xy.shape[0], 1), dtype=np.float64)], axis=1)
    R_cstar_from_dev = optical_angles_to_rotmat(-40.0, -120.0, 0.0).T @ R_w_ch_tilted
    rays_cstar = rays_dev @ R_cstar_from_dev.T
    v_cstar = (410.0 * (rays_cstar[:, 1] / rays_cstar[:, 2]) + 240.0).reshape(cam_h.height, cam_h.width)
    raw_img = np.where(v_cstar >= 280.0, 220, 30).astype(np.uint8)
    raw_bgr = np.repeat(raw_img[:, :, None], 3, axis=2)

    rect_bgr, extracted_roll, ib = remapper.remap(raw_bgr, T_w_h_tilted)
    assert abs(extracted_roll - target_roll) < 1e-6
    assert ib > 0.93
    # Transition row across x in [80, 560] must be flat at v = 280.0 within 1 pixel
    mid_cols = rect_bgr[:, 80:560, 0].astype(np.float64)
    edge_rows = np.argmax(mid_cols > 125.0, axis=0)
    assert float(np.max(np.abs(edge_rows - 280.0))) <= 1.0
    # Cache hit check
    _rect2, _, _ = remapper.remap(raw_bgr, T_w_h_tilted)
    assert len(remapper._lut_cache) == 1


def test_default_config_loading_and_embodiment_specs_single_source(tmp_path: Path) -> None:
    import copy
    from embodiment_specs import VALID_ARM_SIDES, VALID_GRIPPER_REFS, get_autolife_T_robot_from_e_star
    from se3_math import make_validated_se3, rpy_to_rotmat
    from virtual_camera import has_virtual_camera_sections, parse_virtual_camera_config_mapping

    raw_yaml = yaml.safe_load(DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH.read_text(encoding="utf-8"))
    assert "canonical_fingertip_in_wrist" not in raw_yaml["autolife"]
    assert has_virtual_camera_sections(raw_yaml) is True
    assert has_virtual_camera_sections({"active_presets": {}, "pika": {}}) is False

    cfg = load_virtual_camera_config()
    assert cfg.canonical_fingertip_in_wrist is None

    # 支持 str 路径、config/ 目录路径及等价 JSON 文件加载
    cfg_from_str = load_virtual_camera_config(str(DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH))
    cfg_from_dir = load_virtual_camera_config(DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH.parent)
    json_cfg_path = tmp_path / "virtual_camera.json"
    json_cfg_path.write_text(json.dumps(raw_yaml), encoding="utf-8")
    cfg_from_json = load_virtual_camera_config(json_cfg_path)
    for alt_cfg in (cfg_from_str, cfg_from_dir, cfg_from_json):
        assert alt_cfg.canonical_fingertip_in_wrist is None
        np.testing.assert_array_equal(
            alt_cfg.T_wrist_from_e_star("left"),
            cfg.T_wrist_from_e_star("left"),
        )

    # 默认委托 embodiment_specs 真源
    for side in VALID_ARM_SIDES:
        np.testing.assert_array_equal(
            cfg.T_wrist_from_e_star(side),
            get_autolife_T_robot_from_e_star(side, reference=cfg.gripper_reference),
        )
        for ref in VALID_GRIPPER_REFS:
            np.testing.assert_array_equal(
                cfg.T_wrist_from_e_star(side, ref),
                get_autolife_T_robot_from_e_star(side, reference=ref),
            )

    with pytest.raises(ValueError):
        cfg.T_wrist_from_e_star("middle")
    with pytest.raises(ValueError):
        cfg.T_wrist_from_e_star("left", "invalid_ref")

    # 显式传入 canonical_fingertip_in_wrist 自定义覆盖时走覆盖配置并联动虚拟视图
    custom_raw = copy.deepcopy(raw_yaml)
    custom_t_l = [0.215, 0.004, -0.025]
    custom_t_r = [0.215, -0.004, -0.025]
    custom_raw["autolife"]["canonical_fingertip_in_wrist"] = {
        "r_wrist_from_e_star_rpy_deg": [90.0, 0.0, 0.0],
        "translations_m": {
            "pad_bbox_center": {
                "left": custom_t_l,
                "right": custom_t_r,
            }
        },
    }
    cfg_custom = parse_virtual_camera_config_mapping(custom_raw, source_path=DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH)
    assert cfg_custom.canonical_fingertip_in_wrist is not None
    expected_T_l = make_validated_se3(rpy_to_rotmat(np.deg2rad(90.0), 0.0, 0.0), custom_t_l)
    np.testing.assert_allclose(cfg_custom.T_wrist_from_e_star("left"), expected_T_l, atol=1e-12)
    with pytest.raises(ValueError):
        cfg_custom.T_wrist_from_e_star("left", "distal_tip")

    v_default = build_virtual_camera_view(cfg, "autolife_real", "left_wrist")
    v_custom = build_virtual_camera_view(cfg_custom, "autolife_real", "left_wrist")
    assert not np.allclose(v_custom.T_parent_from_c_star, v_default.T_parent_from_c_star)
    assert not np.allclose(v_custom.map_x, v_default.map_x)

    # 严格校验器拒收布尔伪装、非正整数与非法参考点枚举
    for mutator in (
        lambda d: d["active_presets"].__setitem__("gripper_reference", "bad_ref"),
        lambda d: d["pika"]["cameras"]["head"].__setitem__("width", True),
        lambda d: d["pika"]["cameras"]["head"].__setitem__("width", 0),
        lambda d: d["pika"]["cameras"]["head"].__setitem__("apply_undistort", 1),
        lambda d: d["pika"]["cameras"]["head"].__setitem__("D", [True, 0.0, 0.0, 0.0, 0.0]),
        lambda d: d["autolife"].__setitem__("canonical_fingertip_in_wrist", "not_a_mapping"),
    ):
        bad_raw = copy.deepcopy(raw_yaml)
        mutator(bad_raw)
        with pytest.raises(ValueError):
            parse_virtual_camera_config_mapping(bad_raw, source_path=DEFAULT_VIRTUAL_CAMERA_CONFIG_PATH)


def test_optical_frames_reexport_identity() -> None:
    import se3_math
    import se3_math.optical_frames as sm_opt
    import virtual_camera as vc
    import virtual_camera.optical_frames as vc_opt

    assert vc.R_FLU_FROM_OPTICAL_ZERO is sm_opt.R_FLU_FROM_OPTICAL_ZERO
    assert vc.optical_angles_to_rotmat is sm_opt.optical_angles_to_rotmat
    assert vc.rotmat_to_optical_angles_deg is sm_opt.rotmat_to_optical_angles_deg
    assert vc_opt.R_FLU_FROM_OPTICAL_ZERO is se3_math.R_FLU_FROM_OPTICAL_ZERO

    R = vc.optical_angles_to_rotmat(-22.5, 15.0, -7.25)
    el, yaw, roll = vc.rotmat_to_optical_angles_deg(R)
    assert (el, yaw, roll) == pytest.approx((-22.5, 15.0, -7.25), abs=1e-9)


def test_load_ego_extrinsics_se3_and_camera_intrinsics(tmp_path: Path) -> None:
    from se3_math import make_validated_se3, rotmat_to_quat_xyzw, rpy_to_rotmat, validate_se3
    from virtual_camera import load_camera_intrinsics, load_ego_extrinsics_se3

    R_expected = rpy_to_rotmat(np.deg2rad(12.0), np.deg2rad(-25.0), np.deg2rad(35.0))
    t_expected = np.array([-0.1015, -0.0160, 0.0176], dtype=np.float64)
    T_expected = make_validated_se3(R_expected, t_expected)
    q_scaled = (2.5 * rotmat_to_quat_xyzw(R_expected)).tolist()

    valid_yaml = tmp_path / "ego_extrinsics.yaml"
    valid_yaml.write_text(
        yaml.safe_dump(
            {
                "T_tracker_to_camera_h_color_optical": {
                    "matrix_4x4": T_expected.tolist(),
                    "translation_xyz_m": t_expected.tolist(),
                    "quaternion_xyzw": q_scaled,
                },
                "T_custom": {"matrix_4x4": np.eye(4).tolist()},
            }
        ),
        encoding="utf-8",
    )
    T_loaded = load_ego_extrinsics_se3(valid_yaml)
    validate_se3(T_loaded)
    np.testing.assert_allclose(T_loaded, T_expected, atol=1e-12)
    np.testing.assert_allclose(load_ego_extrinsics_se3(valid_yaml, key="T_custom"), np.eye(4), atol=1e-12)

    with pytest.raises(FileNotFoundError):
        load_ego_extrinsics_se3(tmp_path / "missing_extrinsics.yaml")

    bad_extrinsics_cases = [
        "not_a_mapping\n",
        "wrong_key: {}\n",
        "T_tracker_to_camera_h_color_optical:\n  translation_xyz_m: [0.0, 0.0, 0.0]\n",
        (
            "T_tracker_to_camera_h_color_optical:\n"
            "  matrix_4x4:\n"
            "    - [-1.0, 0.0, 0.0, 0.0]\n"
            "    - [0.0, 1.0, 0.0, 0.0]\n"
            "    - [0.0, 0.0, 1.0, 0.0]\n"
            "    - [0.0, 0.0, 0.0, 1.0]\n"
        ),
        (
            "T_tracker_to_camera_h_color_optical:\n"
            "  matrix_4x4:\n"
            "    - [true, 0.0, 0.0, 0.0]\n"
            "    - [0.0, 1.0, 0.0, 0.0]\n"
            "    - [0.0, 0.0, 1.0, 0.0]\n"
            "    - [0.0, 0.0, 0.0, 1.0]\n"
        ),
        yaml.safe_dump(
            {
                "T_tracker_to_camera_h_color_optical": {
                    "matrix_4x4": T_expected.tolist(),
                    "translation_xyz_m": (t_expected + np.array([5e-4, 0.0, 0.0])).tolist(),
                }
            }
        ),
        yaml.safe_dump(
            {
                "T_tracker_to_camera_h_color_optical": {
                    "matrix_4x4": T_expected.tolist(),
                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                }
            }
        ),
        yaml.safe_dump(
            {
                "T_tracker_to_camera_h_color_optical": {
                    "matrix_4x4": np.eye(4).tolist(),
                    "quaternion_xyzw": [False, False, False, True],
                }
            }
        ),
        yaml.safe_dump(
            {
                "T_tracker_to_camera_h_color_optical": {
                    "matrix_4x4": np.eye(4).tolist(),
                    "quaternion_xyzw": [5e-13, 5e-13, 0.0, 0.0],
                }
            }
        ),
    ]
    for idx, content in enumerate(bad_extrinsics_cases):
        bad_path = tmp_path / f"bad_ext_{idx}.yaml"
        bad_path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_ego_extrinsics_se3(bad_path)

    # load_camera_intrinsics: 支持扁平 9 元素与 3x3 K，返回独立拷贝
    K_mat = [[393.5, 0.0, 317.4], [0.0, 392.5, 239.7], [0.0, 0.0, 1.0]]
    D_vec = [-0.05, 0.05, -0.001, 0.0006, -0.017]
    cam_flat = tmp_path / "cam_flat.json"
    cam_flat.write_text(
        json.dumps({"K": [v for row in K_mat for v in row], "D": D_vec, "width": 640, "height": 480}),
        encoding="utf-8",
    )
    cam_3x3 = tmp_path / "cam_3x3.json"
    cam_3x3.write_text(
        json.dumps(
            {"K": K_mat, "D": D_vec, "width": 640, "height": 480, "distortion_model": None}
        ),
        encoding="utf-8",
    )
    intr_flat = load_camera_intrinsics(cam_flat)
    intr_3x3 = load_camera_intrinsics(cam_3x3)
    np.testing.assert_allclose(intr_flat["K"], np.asarray(K_mat), atol=0.0)
    np.testing.assert_allclose(intr_3x3["K"], np.asarray(K_mat), atol=0.0)
    np.testing.assert_allclose(intr_flat["D"], np.asarray(D_vec), atol=0.0)
    assert intr_flat["width"] == 640 and intr_flat["height"] == 480
    assert intr_flat["distortion_model"] == "plumb_bob"
    assert intr_3x3["distortion_model"] == "plumb_bob"
    assert Path(intr_flat["path"]) == cam_flat.resolve()

    intr_flat["K"][0, 0] = -999.0
    assert load_camera_intrinsics(cam_flat)["K"][0, 0] == pytest.approx(393.5)

    with pytest.raises(FileNotFoundError):
        load_camera_intrinsics(tmp_path / "missing_cam.json")

    bad_cam_payloads: list[str] = [
        "{malformed_json",
        json.dumps(["not", "an", "object"]),
        json.dumps({"D": D_vec, "width": 640, "height": 480}),
        json.dumps({"K": K_mat, "width": 640, "height": 480}),
        json.dumps({"K": [1.0, 2.0, 3.0], "D": D_vec, "width": 640, "height": 480}),
        json.dumps({"K": [0.0, 0.0, 320.0, 0.0, 400.0, 240.0, 0.0, 0.0, 1.0], "D": D_vec, "width": 640, "height": 480}),
        json.dumps({"K": [400.0, 0.0, 320.0, 0.0, -1.0, 240.0, 0.0, 0.0, 1.0], "D": D_vec, "width": 640, "height": 480}),
        json.dumps({"K": [True, 0.0, 320.0, 0.0, 400.0, 240.0, 0.0, 0.0, 1.0], "D": D_vec, "width": 640, "height": 480}),
        json.dumps({"K": K_mat, "D": [False, 0.0, 0.0, 0.0, 0.0], "width": 640, "height": 480}),
        json.dumps({"K": K_mat, "D": [float("nan"), 0.0, 0.0, 0.0, 0.0], "width": 640, "height": 480}, allow_nan=True),
        json.dumps({"K": K_mat, "D": D_vec, "width": 0, "height": 480}),
        json.dumps({"K": K_mat, "D": D_vec, "width": 640, "height": -480}),
        json.dumps({"K": K_mat, "D": D_vec, "width": True, "height": 480}),
        json.dumps({"K": K_mat, "D": D_vec, "width": 640.0, "height": 480}),
        json.dumps({"K": K_mat, "D": D_vec, "width": "640", "height": 480}),
    ]
    for idx, text in enumerate(bad_cam_payloads):
        bad_cam = tmp_path / f"bad_cam_{idx}.json"
        bad_cam.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            load_camera_intrinsics(bad_cam)


def test_virtual_camera_ast_dependency_whitelist_and_subprocess_isolation() -> None:
    import ast
    import os
    import subprocess
    import sys

    exp_root = Path(__file__).resolve().parents[3]
    vc_dir = exp_root / "embodiment" / "virtual_camera"
    top_allowed = set(sys.stdlib_module_names) | {
        "numpy",
        "se3_math",
        "rigid_body",
        "embodiment_specs",
        "virtual_camera",
    }
    lazy_allowed = top_allowed | {"yaml", "cv2"}
    forbidden_helper_defs = {
        "_strict_bool",
        "_strict_pos_int",
        "_frozen_vec",
        "_req_finite_float",
        "_bound",
        "_freeze_copy",
    }

    py_files = sorted(vc_dir.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    pkg = alias.name.split(".")[0]
                    assert pkg in top_allowed, f"Disallowed top-level import {pkg!r} in {py_file}"
            elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
                pkg = stmt.module.split(".")[0]
                assert pkg in top_allowed, f"Disallowed top-level from-import {pkg!r} in {py_file}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    pkg = alias.name.split(".")[0]
                    assert pkg in lazy_allowed, f"Disallowed import {pkg!r} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                pkg = node.module.split(".")[0]
                assert pkg in lazy_allowed, f"Disallowed from-import {pkg!r} in {py_file}"
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in forbidden_helper_defs, (
                    f"Duplicate private validator/helper {node.name!r} forbidden in {py_file}"
                )

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(exp_root / s) if s else str(exp_root)
        for s in ("", "core", "embodiment", "policy", "robot_ops")
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe = (
        "import sys, virtual_camera as vc; "
        "forbidden = {"
        "'gripper_mapping', 'device_connect', 'robot_posture', 'robot_safety', "
        "'policy_contract', 'robot_kinematics', 'spatial_calibration', "
        "'torch', 'scipy', 'lerobot', 'rerun'"
        "}; "
        "assert 'yaml' not in sys.modules; "
        "assert 'cv2' not in sys.modules; "
        "assert not (forbidden & set(sys.modules)); "
        "rig = vc.build_virtual_camera_rig(); "
        "assert len(rig.views) == 3; "
        "assert 'cv2' not in sys.modules; "
        "assert not (forbidden & set(sys.modules))"
    )
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


