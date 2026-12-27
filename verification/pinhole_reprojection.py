"""3D 规范指尖系 ``E*`` 到头摄 RGB 图像的针孔+畸变 2D 重投影与 2×3 接触表拼图工具。"""

from __future__ import annotations  # 启用类型注解延迟求值

from pathlib import Path  # 引入跨平台路径对象
from typing import Any  # 引入通用字典与返回类型注解

import numpy as np  # 引入数值矩阵与图像数组库

from embodiment_specs import ArmSide
from se3_math import as_finite_float, as_float_array, reject_booleans, validate_se3
from verification.ascii_json import assert_pure_ascii


def project_canonical_axes_to_head_image(  # 定义双臂规范指尖系向头摄图像的投影函数
    img_bgr: np.ndarray,  # 输入 H×W×3 的 BGR 头摄原图
    T_C_El: np.ndarray,  # 左臂规范指尖系 E* 在相机系 C 下的 4×4 位姿
    T_C_Er: np.ndarray,  # 右臂规范指尖系 E* 在相机系 C 下的 4×4 位姿
    K: np.ndarray,  # 3×3 相机内参矩阵（像素单位）
    D: np.ndarray,  # 相机镜头畸变系数向量
    *,  # 以下可选参数强制使用关键字传参
    axis_len_m: float = 0.06,  # 绘制三轴箭头的物理长度（米，默认 6 cm）
    title_ascii: str | None = None,  # 可选的顶部半透明纯 ASCII 标题
) -> tuple[np.ndarray, dict[str, Any]]:  # 返回叠加坐标轴后的图像副本与诊断字典
    """将双臂 ``T_{C<-E*}`` 原点与三轴按真实内参 ``(K, D)`` 投影至头摄 RGB 图像并返回诊断。"""
    import cv2  # 延迟导入 OpenCV 以降低无视觉需求时的导入开销

    if not isinstance(img_bgr, np.ndarray) or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:  # 校验输入图像为三通道 ndarray
        raise ValueError(f"img_bgr must be HxWx3 uint8/numeric image, got shape={getattr(img_bgr, 'shape', None)}.")  # 图像形状非法时立即报错
    ax_len = as_finite_float(axis_len_m, "axis_len_m")  # 校验轴长为有限标量浮点（拒绝布尔与 NaN）
    if ax_len <= 0.0:  # 确保坐标轴长度严格为正
        raise ValueError(f"axis_len_m must be > 0, got {ax_len}.")  # 轴长非正时抛出参数错误
    if title_ascii is not None:  # 仅在传入标题时校验字符集
        assert_pure_ascii(title_ascii, "title_ascii")  # 拒绝非 ASCII 字符以免 cv2.putText 显示问号

    Km = as_float_array(K, (3, 3), "K")  # 将内参转为严格 3×3 float64 有限数组
    reject_booleans(D, "D")  # 禁止布尔数组混充畸变系数
    Dm = np.asarray(D, dtype=np.float64).reshape(-1)  # 展平为一维 float64 畸变系数向量
    if not np.all(np.isfinite(Dm)):  # 检查畸变系数无 NaN 或 Inf
        raise ValueError("Distortion vector D contains non-finite values.")  # 含非有限畸变系数时报错

    poses: dict[ArmSide, np.ndarray] = {  # 构造左右臂已校验的 SE(3) 位姿映射
        "left": validate_se3(T_C_El),  # 校验左臂位姿满足齐次矩阵与 SO(3) 约束
        "right": validate_se3(T_C_Er),  # 校验右臂位姿满足齐次矩阵与 SO(3) 约束
    }

    canvas = img_bgr.copy()  # 复制原图避免就地涂改调用方缓冲
    H, W = int(canvas.shape[0]), int(canvas.shape[1])  # 提取图像高度与宽度（像素）
    rvec0 = np.zeros(3, dtype=np.float64)  # 点已位于相机系 C 下，故外参旋转向量置零
    tvec0 = np.zeros(3, dtype=np.float64)  # 点已位于相机系 C 下，故外参平移向量置零

    # OpenCV BGR 配色：+X 红，+Y 绿，+Z 蓝
    axis_specs = (  # 定义各坐标轴索引、BGR 颜色与标签
        (0, (0, 0, 255), "+X"),  # +X 轴使用红色绘制
        (1, (0, 220, 0), "+Y"),  # +Y 轴使用绿色绘制
        (2, (255, 110, 0), "+Z"),  # +Z 轴使用偏亮蓝色绘制
    )
    origin_colors: dict[ArmSide, tuple[int, int, int]] = {  # 定义左右臂原点圆点与文字的 BGR 配色
        "left": (110, 245, 70),  # 左臂原点使用亮绿色高亮
        "right": (245, 95, 245),  # 右臂原点使用品红色高亮
    }

    diag: dict[str, Any] = {  # 初始化重投影诊断汇总结构
        "image_width": W,  # 记录画布宽度（像素）
        "image_height": H,  # 记录画布高度（像素）
        "axis_len_m": ax_len,  # 记录所绘制坐标轴物理长度（米）
        "arms": {},  # 预留左右臂逐臂投影诊断字典
    }

    for side in ("left", "right"):  # 依次投影左臂与右臂规范指尖系
        T_CE = poses[side]  # 取出当前臂 T_{C<-E*} 矩阵
        o_c = T_CE[:3, 3]  # 提取原点在相机系 C 下的 3D 坐标（米）
        R_ce = T_CE[:3, :3]  # 提取 E* 到 C 的 3×3 旋转矩阵
        z_c = float(o_c[2])  # 提取原点相机前向深度 Z（米）
        tag = "L" if side == "left" else "R"  # 生成图像标注前缀（L/R）

        arm_diag: dict[str, Any] = {  # 初始化当前臂诊断字段
            "xyz_c_m": [float(v) for v in o_c],  # 原点在相机系中的 XYZ 坐标（米）
            "z_c_m": z_c,  # 原点前向深度 Z（米）
            "positive_z": bool(z_c > 0.0),  # 原点是否严格位于相机成像平面前方
            "uv_px": None,  # 原点像素坐标（深度不足时保持 None）
            "in_bounds": False,  # 原点投影是否落在图像边界内
            "all_axes_positive_z": False,  # 三个轴尖端是否全部位于相机前方
            "axes_uv_px": {},  # 各轴尖端投影像素坐标字典
        }

        if z_c > 0.02:  # 深度大于 2 cm 才投影，避免近零除数与严重畸变爆炸
            axis_tips = [o_c + ax_len * R_ce[:, k] for k in range(3)]  # 计算相机系下 +X/+Y/+Z 三轴尖端 3D 点
            uv_origin, _ = cv2.projectPoints(o_c.reshape(1, 1, 3), rvec0, tvec0, Km, Dm)  # 按真实 (K, D) 投影原点
            u0, v0 = float(uv_origin[0, 0, 0]), float(uv_origin[0, 0, 1])  # 解包原点浮点像素坐标 (u, v)
            in_bounds = bool(0.0 <= u0 < W and 0.0 <= v0 < H)  # 判断原点投影是否处于 [0, W)×[0, H) 内
            arm_diag["uv_px"] = [u0, v0]  # 写入原点像素坐标诊断
            arm_diag["in_bounds"] = in_bounds  # 写入原点视场内标志

            arm_diag["all_axes_positive_z"] = bool(all(float(pt[2]) > 0.02 for pt in axis_tips))  # 判断三轴尖端是否均超过 2 cm 深度
            po = (int(round(u0)), int(round(v0)))  # 原点像素坐标四舍五入为整数画图点
            for k, bgr, ax_lbl in axis_specs:  # 遍历三轴绘制带箭头线段与轴标签
                tip_pt = axis_tips[k]  # 取出第 k 轴尖端 3D 点（米）
                if float(tip_pt[2]) <= 0.02:  # 尖端过近或位于相机后方时跳过该轴
                    continue  # 防止背面点投影产生反向假箭头
                uv_tip, _ = cv2.projectPoints(tip_pt.reshape(1, 1, 3), rvec0, tvec0, Km, Dm)  # 投影当前轴尖端至像素平面
                uk, vk = float(uv_tip[0, 0, 0]), float(uv_tip[0, 0, 1])  # 解包尖端浮点像素坐标
                arm_diag["axes_uv_px"][ax_lbl] = [uk, vk]  # 记录该轴尖端像素坐标诊断
                if -W <= uk <= 2 * W and -H <= vk <= 2 * H and -W <= u0 <= 2 * W and -H <= v0 <= 2 * H:  # 限制端点在画布 1 倍外扩范围内，防止 OpenCV 溢出报错
                    pe = (int(round(uk)), int(round(vk)))  # 尖端像素坐标转为整数端点
                    cv2.arrowedLine(canvas, po, pe, bgr, 2, tipLength=0.22, line_type=cv2.LINE_AA)  # 绘制抗锯齿彩色坐标轴箭头
                    if 4 <= pe[0] <= W - 36 and 16 <= pe[1] <= H - 6:  # 仅当标签区域距边缘有余量时才写文字
                        cv2.putText(  # 在轴尖附近标注 L/R + 轴向名
                            canvas,  # 目标画布
                            f"{tag}{ax_lbl}",  # 如 L+X、R+Z 的短标签
                            (pe[0] + 3, pe[1] - 3),  # 标签相对箭头尖端右上偏移
                            cv2.FONT_HERSHEY_SIMPLEX,  # 无衬线标准字体
                            0.42,  # 小号字号避免遮挡画面
                            bgr,  # 文字颜色与对应轴保持一致
                            1,  # 线宽 1 px
                            cv2.LINE_AA,  # 启用抗锯齿
                        )
            if in_bounds:  # 仅当原点在图像内时绘制原点高亮圆点与臂标签
                cv2.circle(canvas, po, 6, (0, 0, 0), -1, lineType=cv2.LINE_AA)  # 先画 6 px 黑色底圈提升对比度
                cv2.circle(canvas, po, 4, origin_colors[side], -1, lineType=cv2.LINE_AA)  # 再画 4 px 彩色前景圆点
                tx = min(max(6, po[0] + 8), W - 26)  # 钳制臂标签 X 坐标避免越过左右边缘
                ty = min(max(22, po[1] - 8), H - 8)  # 钳制臂标签 Y 坐标避免越过上下边缘
                cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)  # 绘制 L/R 黑色描边增强可读性
                cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, origin_colors[side], 2, cv2.LINE_AA)  # 叠加与圆点同色的 L/R 前景文字

        diag["arms"][side] = arm_diag  # 将当前臂诊断写入总结果

    if title_ascii is not None:  # 若指定标题则绘制顶部半透明标题栏
        bar_h = 28  # 标题条高度（像素）
        overlay = canvas.copy()  # 复制画布用于半透明矩形混合
        cv2.rectangle(overlay, (0, 0), (W, bar_h), (18, 24, 38), -1)  # 填充深色背景标题条
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)  # 按 72% 不透明度将标题条叠加回画布
        cv2.putText(  # 在标题条内绘制纯 ASCII 文本
            canvas,  # 目标画布
            title_ascii,  # 已经过纯 ASCII 校验的标题文本
            (8, 19),  # 标题文字基线起始位置（像素）
            cv2.FONT_HERSHEY_SIMPLEX,  # 标准无衬线字体
            0.50,  # 适配 28 px 高度的字号
            (240, 245, 255),  # 浅白蓝色前景文字
            1,  # 线宽 1 px
            cv2.LINE_AA,  # 启用抗锯齿
        )

    return canvas, diag  # 返回标注图像与投影诊断字典


def build_reprojection_contact_sheet(  # 定义 2×3 重投影接触表拼图与页眉生成函数
    out_jpg: Path,  # 输出 JPEG 文件路径
    tiles_bgr: list[np.ndarray],  # 6 张等尺寸 BGR 标注子图列表
    header_ascii: str,  # 顶部横幅的纯 ASCII 说明文字
) -> tuple[Path, dict[str, Any]]:  # 返回绝对输出路径与页眉自适应排版诊断
    """将 6 张标注帧拼为 2×3 接触表并加纯 ASCII 自适应缩放页眉（绝不右边界裁切）。"""
    import cv2  # 延迟导入 OpenCV 用于文字测量与 JPEG 编码

    assert_pure_ascii(header_ascii, "header_ascii")  # 校验页眉为纯 ASCII 文本
    if len(tiles_bgr) != 6:  # 强制子图数量正好构成 2×3 网格
        raise ValueError(f"Expected 6 tiles for 2x3 contact sheet, got {len(tiles_bgr)}.")  # 子图数量不符时抛出异常
    grid = np.vstack([np.hstack(tiles_bgr[0:3]), np.hstack(tiles_bgr[3:6])])  # 按两行三列水平再垂直拼接图像网格
    W = int(grid.shape[1])  # 读取整张接触表总宽度（像素）
    banner_h, margin_x = 46, 18  # 设定顶部页眉高度与左右最小留白（像素）
    banner = np.full((banner_h, W, 3), (15, 23, 42), dtype=np.uint8)  # 构造深蓝灰纯色页眉底图

    max_text_w = W - 2 * margin_x  # 计算页眉允许的最大文字宽度（像素）
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2  # 初始化页眉字体、字号与线宽
    (text_w, text_h), _ = cv2.getTextSize(header_ascii, font, scale, thickness)  # 测量初始文字包围盒尺寸
    while text_w > max_text_w and scale > 0.30:  # 文字超宽时逐步缩小字号直至贴合留白或触及下限
        scale = round(scale - 0.02, 3)  # 每次将字号递减 0.02 并圆整避免浮点尾差
        thickness = 2 if scale >= 0.56 else 1  # 小字号时降为 1 px 线宽防止笔画粘连
        (text_w, text_h), _ = cv2.getTextSize(header_ascii, font, scale, thickness)  # 重新测量缩放后的文字尺寸
    cv2.putText(  # 将页眉文字垂直居中绘制在横幅左侧留白处
        banner,  # 页眉画布
        header_ascii,  # 纯 ASCII 页眉文本
        (margin_x, (banner_h + text_h) // 2),  # 左侧留白并垂直居中基线位置
        font,  # 字体句柄
        scale,  # 自适应缩放后的字号
        (241, 245, 249),  # 高对比浅色文字
        thickness,  # 随字号匹配的线宽
        cv2.LINE_AA,  # 启用抗锯齿
    )

    out_jpg = Path(out_jpg).resolve()  # 规范化输出 JPEG 为绝对路径
    out_jpg.parent.mkdir(parents=True, exist_ok=True)  # 自动创建缺失的父目录
    if not cv2.imwrite(str(out_jpg), np.vstack([banner, grid]), [cv2.IMWRITE_JPEG_QUALITY, 92]):  # 拼接页眉与网格并以 92 质量写出 JPEG
        raise OSError(f"Failed to write contact sheet JPEG: {out_jpg}")  # 写入失败时显式抛出 IO 异常
    return out_jpg, {  # 返回输出路径与页眉排版校验信息
        "banner_width_px": W,  # 页眉总宽度（像素）
        "banner_text_width_px": int(text_w),  # 最终渲染文字宽度（像素）
        "banner_margin_x_px": margin_x,  # 左右安全留白（像素）
        "banner_font_scale": float(scale),  # 最终选用字号缩放值
        "banner_fits_without_clip": bool(margin_x + text_w <= W - margin_x),  # 标记文字是否未触碰右边界留白
    }


__all__ = [  # 显式导出本模块对外公共 API
    "build_reprojection_contact_sheet",  # 导出 2×3 接触表拼图函数
    "project_canonical_axes_to_head_image",  # 导出规范指尖系头摄重投影函数
]
