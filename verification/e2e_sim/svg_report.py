"""6 面板 Stage 1->5 闭环与四组曲线对比工程证明 SVG 绘制（精确坐标轴缩放、0 步安全、零文本碰撞）。"""

from __future__ import annotations  # 启用注解延迟求值，避免运行时前向引用问题

import html  # 导入 HTML/XML 字符转义工具，防止 SVG 文本注入或解析错误
import math  # 导入数学取整函数，用于百分比与坐标轴边界计算
from pathlib import Path  # 导入跨平台路径处理类
from typing import Any, Mapping, Sequence  # 导入通用映射与序列类型注解

import numpy as np  # 导入 NumPy 数值数组库

__all__ = [  # 声明模块对外导出的公共 API
    "fmt_pct",  # 比例值防误显 100% 的百分比格式化函数
    "generate_stage_1_to_5_svg",  # 6 面板工程验证 SVG 报告生成函数
]  # 导出列表结束


def fmt_pct(frac: float) -> str:  # 将 [0, 1] 区间比例格式化为不误显 100% 的百分比字符串
    """保留小数精度并保证任何严格小于 1.0 的比例（含 nextafter(1,0)）绝不误显为 100%。"""
    f = float(frac)  # 统一转为原生 float 便于边界比较
    if f >= 1.0:  # 达到或超过 1.0 时直接显示 100%
        return "100%"  # 返回满额百分比字符串
    if f <= 0.0:  # 小于或等于 0.0 时直接显示 0%
        return "0%"  # 返回零百分比字符串
    pct = 100.0 * f  # 将小数比例换算为百分数（0 < pct < 100）
    if round(pct, 1) >= 100.0:  # 防止极接近 1.0 的值经一位小数四舍五入后误显为 100.0%
        return f"{min(99.99, math.floor(pct * 100.0) / 100.0):.2f}%"  # 向下截断至两位小数并封顶 99.99%
    return f"{pct:.1f}%"  # 常规比例保留 1 位小数输出百分比


def _polyline_points(  # 将数据序列下采样并线性映射到 SVG 绘图区坐标串
    xs: np.ndarray,  # 横轴索引/时间序列（通常为帧号或指令步号）
    ys: np.ndarray,  # 与 xs 等长的纵轴数据序列
    x0: float,  # 绘图区左上角 X 像素坐标
    y0: float,  # 绘图区左上角 Y 像素坐标
    pw: float,  # 绘图区宽度（px）
    ph: float,  # 绘图区高度（px）
    y_min: float,  # 纵轴下边界数据值
    y_max: float,  # 纵轴上边界数据值
) -> str:  # 返回空格分隔的 SVG polyline "x,y" 坐标点串
    n = len(ys)  # 读取采样点总数
    if n == 0:  # 空序列（如 0 步指令）直接返回空点串
        return ""  # 避免除零与越界索引
    step = max(1, n // 360)  # 将最长折线近似下采样到 ~360 点，控制 SVG 文件体积
    idxs = list(range(0, n, step))  # 生成等步长抽样索引
    if idxs[-1] != n - 1:  # 确保末端帧一定被保留，避免曲线截断
        idxs.append(n - 1)  # 追加最后一个数据点索引
    pts: list[str] = []  # 收集映射后的像素坐标字符串列表
    span = max(1e-9, y_max - y_min)  # 纵轴跨度，保底 1e-9 防止常值曲线除零
    x_span = max(1.0, float(xs[-1] - xs[0])) if n > 1 else 1.0  # 横轴跨度，保底 1.0 兼容单点与多点
    for i in idxs:  # 遍历抽样后的索引并投影至像素空间
        px = x0 + (((float(xs[i]) - float(xs[0])) / x_span) * pw if n > 1 else 0.5 * pw)  # 单点居中，多点按横轴比例线性映射
        py = y0 + ph - ((float(ys[i]) - y_min) / span) * ph  # SVG Y 轴向下，从底部向上线性映射数据值
        py = max(y0, min(y0 + ph, py))  # 将超出坐标轴范围的 Y 像素裁剪在绘图区框内
        pts.append(f"{px:.1f},{py:.1f}")  # 保留 1 位小数记录点坐标（px）
    return " ".join(pts)  # 用空格拼接为合法 SVG polyline points 属性值


def _append_card_scaffold(  # 向 SVG 行缓冲区追加单个面板卡片外框、标题、图例与绘图底框
    lines: list[str],  # 待追加 SVG XML 字符串的缓冲区
    *,  # 强制布局参数使用关键字传入以提高可读性
    px0: int,  # 卡片左上角 X 坐标（px）
    py0: int,  # 卡片左上角 Y 坐标（px）
    pw_card: int,  # 卡片总宽度（px）
    ph_card: int,  # 卡片总高度（px）
    gx: int,  # 内部绘图区左上角 X 坐标（px）
    gy: int,  # 内部绘图区左上角 Y 坐标（px）
    gw: int,  # 内部绘图区宽度（px）
    gh: int,  # 内部绘图区高度（px）
    title: str,  # 面板标题文本（自动做 XML 转义）
    legend_items: Sequence[tuple[str, str]],  # 图例项列表：(标签文本, 十六进制颜色)
    legend_step_x: int,  # 相邻图例项起始 X 的水平步距（px）
    legend_line_len: int,  # 图例示例线段长度（px）
    legend_text_dx: int,  # 图例文字相对线段起点的水平偏移（px）
    legend_y_off: int = 48,  # 图例中心线相对卡片顶边的垂直偏移（px）
    legend_stroke_w: float = 2.4,  # 图例示例线段描边宽度（px）
) -> None:  # 原地修改 lines 列表，无返回值
    # 追加深色圆角卡片外框矩形（暗色主题背景与边框）
    lines.append(f'<rect x="{px0}" y="{py0}" width="{pw_card}" height="{ph_card}" rx="10" fill="#161b22" stroke="#30363d"/>')
    lines.append(f'<text x="{px0 + 18}" y="{py0 + 28}" class="ptitle">{html.escape(title)}</text>')  # 写入 XML 转义后的面板标题
    for ci, (lbl, col) in enumerate(legend_items):  # 逐项横排绘制图例色线与文字标签
        lx = px0 + 18 + ci * legend_step_x  # 当前图例色线起点 X 坐标
        ly = py0 + legend_y_off  # 当前图例水平基准 Y 坐标
        lines.append(  # 绘制图例色线
            f'<line x1="{lx}" y1="{ly}" x2="{lx + legend_line_len}" y2="{ly}" stroke="{col}" stroke-width="{legend_stroke_w}"/>'
        )  # 结束图例线段 SVG 元素拼接
        lines.append(f'<text x="{lx + legend_text_dx}" y="{ly + 4}" class="leg">{lbl}</text>')  # 垂直居中(+4px)写入图例文字标签
    lines.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" fill="#0d1117" stroke="#21262d"/>')  # 绘制内部深黑绘图区边框


def _append_y_ticks(  # 绘制 Y 轴水平虚线网格及右对齐数值刻度标签
    lines: list[str],  # 待追加 SVG XML 行的列表
    *,  # 强制坐标与刻度参数使用关键字传入
    gx: int,  # 绘图区左边界 X 坐标（px）
    gy: int,  # 绘图区顶边界 Y 坐标（px）
    gw: int,  # 绘图区宽度（px）
    gh: int,  # 绘图区高度（px）
    y_min: float,  # Y 轴下界数据值
    y_max: float,  # Y 轴上界数据值
    tick_values: Sequence[float],  # 待绘制的刻度数据值序列
    fmt: str,  # Python format 格式串（如 "+.1f"、".2f"）
) -> None:  # 原地修改 lines，无返回值
    span = max(1e-9, y_max - y_min)  # 纵轴跨度保底 1e-9 防止除零
    for yv in tick_values:  # 为每个指定刻度绘制网格线与标签
        yy = gy + gh - ((yv - y_min) / span) * gh  # 将数据刻度映射为画布 Y 坐标（px）
        # 绘制贯穿绘图区的灰色虚线网格线
        lines.append(f'<line x1="{gx}" y1="{yy:.1f}" x2="{gx + gw}" y2="{yy:.1f}" stroke="#21262d" stroke-dasharray="3,3"/>')
        # 在左轴外侧 8px 处绘制右对齐的刻度数值文本
        lines.append(f'<text x="{gx - 8}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{format(yv, fmt)}</text>')


def _auto_bounds(values: np.ndarray, *, default_lo: float, default_hi: float) -> tuple[float, float]:  # 自动计算留白并按 0.1 对齐的 Y 轴范围
    if values.size == 0:  # 空数组直接回退默认坐标范围
        return default_lo, default_hi  # 返回预设上下界
    lo = math.floor((float(values.min()) - 0.05) * 10.0) / 10.0  # 最小值减去 0.05 余量后向下对齐到 0.1
    hi = math.ceil((float(values.max()) + 0.05) * 10.0) / 10.0  # 最大值加上 0.05 余量后向上对齐到 0.1
    if hi - lo < 0.2:  # 当数据波动过窄（跨度 < 0.2）时向两侧各扩 0.1，保证刻度可读
        lo, hi = lo - 0.1, hi + 0.1  # 对称拓宽纵轴显示窗口
    return lo, hi  # 返回对齐后的 (下界, 上界)


def generate_stage_1_to_5_svg(  # 生成 6 面板 Stage 1->5 闭环验证与四组曲线对比 SVG 文件
    out_svg: Path | str,  # 目标 SVG 输出路径
    report: Mapping[str, Any],  # 汇总验证报告字典（含各 Stage 状态与四组曲线指标）
    trace: Mapping[str, Any],  # 逐帧仿真追踪字典（含 ROS2 下发指令与四组曲线序列）
) -> dict[str, Any]:  # 返回 SVG 路径、画布尺寸及字节数元数据
    """生成 6 面板 Stage 1->5 闭环与四组曲线对比 SVG（覆盖 Stage 2/3/4/5，零硬编码、零碰撞）。"""
    out_path = Path(out_svg).resolve()  # 解析并规范化目标输出绝对路径
    out_path.parent.mkdir(parents=True, exist_ok=True)  # 递归创建缺失的父目录

    W, H = 1440, 1280  # 固定 2x3 网格报告画布分辨率（宽 1440 px，高 1280 px）
    pub_eef = trace.get("published_eef_commands") or []  # 读取已发布的 ROS2 末端位姿指令（缺失时视为空列表）
    n_cmd = len(pub_eef)  # 统计实际发布的控制步数（允许为 0）
    q_l = np.array([c["quat_left_in_robot"] for c in pub_eef], dtype=np.float64).reshape(-1, 4)  # 左臂指令四元数 (n_cmd, 4)，xyzw
    q_r = np.array([c["quat_right_in_robot"] for c in pub_eef], dtype=np.float64).reshape(-1, 4)  # 右臂指令四元数 (n_cmd, 4)，xyzw

    fc = trace["four_curves"]  # 读取四组曲线原始与处理后数据集合
    fc_l, fc_r = fc["left"], fc["right"]  # 拆分左右臂曲线字典
    n_fc = int(fc["n_frames"])  # 读取 episode 曲线帧数
    xs_fc = np.arange(n_fc, dtype=np.float64)  # 构造曲线帧号横轴 [0, n_fc-1]
    xs_cmd = np.arange(n_cmd, dtype=np.float64)  # 构造 ROS2 指令步号横轴 [0, n_cmd-1]

    s1r = report["stage_1_data_filter"]  # 提取 Stage 1 数据筛选结果摘要
    s3r = report["stage_3_action_chunks"]  # 提取 Stage 3 动作块切分摘要
    s4r = report["stage_4_head_camera_and_state_loop"]  # 提取 Stage 4 头部相机与状态闭环摘要
    s5r = report["stage_5_safe_motion_and_7dof_ik"]  # 提取 Stage 5 安全运动与 7DoF IK 摘要
    fc_m = report["four_curve_stage2_to_4_proof"]  # 提取 Stage 2->4 四组曲线定量证明指标

    ws_l_pct = fmt_pct(s4r["wrist_workspace_bounds"]["left"]["within_stage5_default_ws_fraction"])  # 左腕落入默认工作空间占比（防误显 100%）
    ws_r_pct = fmt_pct(s4r["wrist_workspace_bounds"]["right"]["within_stage5_default_ws_fraction"])  # 右腕落入默认工作空间占比（防误显 100%）
    estop_cnt = 1 if s5r.get("estop_triggered") else 0  # 将急停触发布尔标志折算为计数 0 或 1
    total_flips = (  # 统计左右两臂四元数相邻符号翻转总次数
        int(s5r["quaternion_continuity"]["left"]["sign_flips"])  # 左臂四元数符号翻转次数
        + int(s5r["quaternion_continuity"]["right"]["sign_flips"])  # 右臂四元数符号翻转次数
    )  # 完成双臂翻转计数求和

    sub_text = (  # 拼接顶部摘要栏副标题，聚合 Stage 1/3/4/5 核心指标
        f"S1:{s1r['verdict']} ({s1r['kept_frames']}/{s1r['total_ref_frames']}) | "  # Stage 1 结论及保留/总帧数
        f"S3:{s3r['n_chunks']} chunks (k={s3r['k_exec']}) | "  # Stage 3 动作块数量与每块执行步数 k
        f"S4 WS:({ws_l_pct}/{ws_r_pct}) | "  # Stage 4 左右腕默认工作空间命中率
        f"S5:{s5r['published_steps']}/{s5r['requested_transitions']} steps, "  # Stage 5 已发布/请求过渡步数
        f"{estop_cnt} E-Stops, {total_flips} Flips"  # Stage 5 急停次数与四元数翻转总数
    )  # 结束顶部副标题拼接
    badge_color = "#3fb950" if report["overall_status"] == "PASS" else "#f85149"  # PASS 使用绿色徽章，否则使用红色警示徽章
    lines: list[str] = [  # 初始化 SVG 文档头、内嵌样式、背景与顶部横幅
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',  # SVG 根元素与画布 viewBox
        "<defs><style>",  # 开启内嵌 CSS 样式块
        'text { font-family: "DejaVu Sans", Arial, sans-serif; }',  # 全局跨平台无衬线字体回退链
        ".title { font-size: 20px; font-weight: 700; fill: #f0f6fc; }",  # 主标题样式
        ".sub { font-size: 13px; fill: #9fb3c8; }",  # 副标题与空数据提示样式
        ".ptitle { font-size: 14px; font-weight: 700; fill: #e6edf3; }",  # 面板标题样式
        ".tick { font-size: 11px; fill: #8b949e; }",  # 坐标轴刻度与横轴标题样式
        ".leg { font-size: 11px; fill: #d0d7de; }",  # 图例文字样式
        ".badge { font-size: 12px; font-weight: 700; fill: #0d1117; }",  # 右上角状态徽章深色文字样式
        "</style></defs>",  # 关闭样式与 defs 块
        f'<rect width="{W}" height="{H}" fill="#0d1117"/>',  # 铺设全画布深黑底色
        f'<rect x="20" y="16" width="{W - 40}" height="74" rx="10" fill="#161b22" stroke="#30363d"/>',  # 顶部摘要卡片容器
        f'<text x="38" y="45" class="title">{html.escape("Stage 1 -> Stage 5 AutoLife 310 Verification & 4-Curve Proof")}</text>',  # 转义并写入主标题
        f'<text x="38" y="72" class="sub">{html.escape(sub_text)}</text>',  # 转义并写入指标汇总副标题
        f'<rect x="{W - 166}" y="32" width="128" height="38" rx="8" fill="{badge_color}"/>',  # 右上角整体通过/失败徽章底框
        f'<text x="{W - 102}" y="56" text-anchor="middle" class="badge">{html.escape(str(report["overall_status"]))}</text>',  # 居中显示 overall_status
    ]  # 顶部横幅初始化完毕

    # Row 1 Panel 1: RAW vs PROCESSED Stage 2-3 Right dY Step (mm) —— 第1行面板1：原始与处理后右臂本地/规范系 dY 步进误差对比（mm）
    px0, py0, pw_card, ph_card = 20, 108, 690, 360  # 第1行左面板卡片位置与宽高（px）
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240  # 面板1内部绘图区偏移与尺寸（左侧留 62px 给刻度）
    r_pika_dy = fc_r["raw_pika_local_dp_mm"][:, 1]  # 原始 Pika 右臂本地坐标系 dY 序列（mm）
    r_auto_dy = fc_r["raw_autolife_wrist_dp_mm"][:, 1]  # 原始 AutoLife 右腕坐标系 dY 序列（mm）
    p_pika_dy = fc_r["proc_pika_estar_dp_mm"][:, 1]  # 处理后 Pika 规范系 E* dY 序列（mm）
    p_auto_dy = fc_r["proc_autolife_estar_dp_mm"][:, 1]  # 处理后 AutoLife 规范系 E* dY 序列（mm）
    raw_dy_exact = float(np.max(np.abs(r_pika_dy - r_auto_dy))) if n_fc > 1 else 0.0  # 原始 dY 最大绝对偏差（mm），单帧/空帧置 0
    proc_dy_exact = float(np.max(np.abs(p_pika_dy - p_auto_dy))) if n_fc > 1 else 0.0  # 处理后 dY 最大绝对偏差（mm），验证规范系对齐精度
    y_abs = (  # 计算对称 Y 轴半幅（mm），预留 15% 边距且至少 ±2.0 mm（空帧回退 ±5.0 mm）
        max(2.0, float(np.max(np.abs(np.concatenate([r_pika_dy, r_auto_dy, p_pika_dy, p_auto_dy])))) * 1.15)  # 拼接四条曲线求峰值并放大 1.15 倍
        if n_fc > 0  # 存在帧数据时采用动态幅度
        else 5.0  # 0 帧时默认 ±5.0 mm
    )  # 完成对称纵轴半幅计算
    _append_card_scaffold(  # 绘制面板1卡片外框、标题与四条曲线图例
        lines,  # SVG 行缓冲区
        px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,  # 卡片外框几何参数
        gx=gx, gy=gy, gw=gw, gh=gh,  # 内部绘图区几何参数
        title=f"1. Stage 2-3 4-Curve Right dY (mm): Raw {raw_dy_exact:.2f}mm -> Proc {proc_dy_exact:.4f}mm",  # 标题展示对齐前后最大误差
        legend_items=(  # 四条对比曲线标签与配色
            ("1_raw_pika", "#ff8787"), ("2_raw_auto", "#74c0fc"),  # 原始曲线图例（红/蓝）
            ("3_proc_pika", "#51cf66"), ("4_proc_auto", "#ffd43b"),  # 处理后曲线图例（绿/黄）
        ),  # 结束图例元组
        legend_step_x=155, legend_line_len=18, legend_text_dx=24,  # 图例水平间距与线段尺寸（px）
    )  # 结束面板1脚手架绘制
    _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=-y_abs, y_max=y_abs,  # 绘制对称 5 档 Y 轴刻度（-1, -0.5, 0, +0.5, +1 倍半幅）
                    tick_values=[f * y_abs for f in (-1.0, -0.5, 0.0, 0.5, 1.0)], fmt="+.1f")  # 带符号保留 1 位小数
    if n_fc > 0:  # 仅在存在曲线帧时渲染折线
        for arr, col, sw, extra in (  # 依次叠加原始曲线（半透明）与处理后曲线（绿粗黄细以显现重合）
            (r_pika_dy, "#ff8787", "1.5", ' stroke-opacity="0.7"'),  # 原始 Pika dY（半透明浅红）
            (r_auto_dy, "#74c0fc", "1.5", ' stroke-opacity="0.7"'),  # 原始 AutoLife dY（半透明浅蓝）
            (p_pika_dy, "#51cf66", "2.6", ""),  # 处理后 Pika dY（加粗绿色底线）
            (p_auto_dy, "#ffd43b", "1.3", ""),  # 处理后 AutoLife dY（较细黄色叠线）
        ):  # 结束曲线样式配置循环
            lines.append(  # 生成并追加单条 SVG polyline
                f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{extra} '  # 折线颜色、线宽与可选透明度
                f'points="{_polyline_points(xs_fc, arr, gx, gy, gw, gh, -y_abs, y_abs)}"/>'  # 映射后的坐标点串
            )  # 结束 polyline 追加
    # 居中绘制横轴帧号范围标签
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 1 Panel 2: 4-Curve Right Gripper —— 第1行面板2：右臂夹爪原始量纲与归一化开合度对比
    px0, py0, pw_card, ph_card = 730, 108, 690, 360  # 第1行右面板卡片位置与宽高（px）
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240  # 面板2内部绘图区偏移与尺寸（px）
    _append_card_scaffold(  # 绘制面板2卡片外框、相关性标题与图例
        lines,  # SVG 行缓冲区
        px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,  # 卡片几何参数
        gx=gx, gy=gy, gw=gw, gh=gh,  # 绘图区几何参数
        title=(  # 标题展示夹爪原始与处理后 Pearson 相关系数及归一化最大绝对偏差
            f"2. 4-Curve Gripper Right: Raw r={fc_m['right']['raw_gripper_pearson_corr']:+.3f}"  # 原始量纲相关性 r
            f" -> Proc r={fc_m['right']['proc_gripper_pearson_corr']:+.4f} "  # 处理后归一化相关性 r
            f"(diff={fc_m['right']['proc_gripper_01_max_abs_diff']:.4f})"  # 归一化开合度最大绝对差
        ),  # 结束标题字符串拼接
        legend_items=(  # 图例标明原始缩放基准（mm/100 与 deg/360）及归一化 g01
            ("1_raw_pika(mm/100)", "#ff8787"), ("2_raw_auto(deg/360)", "#74c0fc"),  # 原始 Pika 与 AutoLife 夹爪图例
            ("3_proc_pika(g01)", "#51cf66"), ("4_proc_auto(g01)", "#ffd43b"),  # 处理后 [0, 1] 归一化夹爪图例
        ),  # 结束图例元组
        legend_step_x=165, legend_line_len=16, legend_text_dx=21,  # 略加宽步距防止长标签文本碰撞
    )  # 结束面板2脚手架绘制
    _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=0.0, y_max=1.0,  # 绘制 [0, 1] 区间 5 档归一化刻度
                    tick_values=(0.0, 0.25, 0.5, 0.75, 1.0), fmt=".2f")  # 刻度保留 2 位小数
    if n_fc > 0:  # 仅在有帧数据时绘制夹爪曲线
        for arr, col, sw, extra in (  # 原始曲线用虚线区分，处理后曲线用实线叠绘验证重合
            (fc_r["raw_pika_gripper_mm"] / 100.0, "#ff8787", "1.6", ' stroke-dasharray="5,3"'),  # 原始 Pika 夹爪开口（除以 100 mm 缩放）
            (fc_r["raw_autolife_motor_deg"] / 360.0, "#74c0fc", "1.8", ' stroke-dasharray="4,3"'),  # 原始 AutoLife 电机角度（除以 360 deg 缩放）
            (fc_r["proc_pika_gripper_01"], "#51cf66", "2.8", ""),  # 处理后 Pika 归一化开合度 [0, 1]（粗绿）
            (fc_r["proc_autolife_gripper_01"], "#ffd43b", "1.3", ""),  # 处理后 AutoLife 归一化开合度 [0, 1]（细黄）
        ):  # 结束夹爪曲线列表循环
            lines.append(  # 生成并追加单条 SVG polyline
                f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{extra} '  # 折线颜色、线宽与虚线样式
                f'points="{_polyline_points(xs_fc, arr, gx, gy, gw, gh, 0.0, 1.0)}"/>'  # 按 [0, 1] 区间映射像素点串
            )  # 结束 polyline 追加
    # 居中绘制横轴帧号范围标签
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 2 Panel 3: Stage 4 Head Camera Frame C Depth z_C (m) —— 第2行面板3：头部相机系 C 下双臂深度 z_C 对比（m）
    px0, py0, pw_card, ph_card = 20, 488, 690, 360  # 第2行左面板卡片位置与宽高（px）
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240  # 面板3内部绘图区偏移与尺寸（px）
    if n_fc > 0:  # 存在帧数据时提取双臂相机系 C 的 Z 深度分量（索引 2，单位 m）
        z_pl = np.asarray(fc_l["proc_pika_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]  # Pika 左手 z_C（m）
        z_al = np.asarray(fc_l["proc_autolife_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]  # AutoLife 左手 z_C（m）
        z_pr = np.asarray(fc_r["proc_pika_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]  # Pika 右手 z_C（m）
        z_ar = np.asarray(fc_r["proc_autolife_cam_xyz_m"], dtype=np.float64).reshape(n_fc, 3)[:, 2]  # AutoLife 右手 z_C（m）
        z_lo, z_hi = _auto_bounds(np.concatenate([z_pl, z_al, z_pr, z_ar]), default_lo=0.0, default_hi=1.0)  # 自适应计算四条深度曲线 Y 轴范围
    else:  # 0 帧时填充空数组并使用默认 [0, 1] m 显示范围
        z_pl = z_al = z_pr = z_ar = np.zeros(0, dtype=np.float64)  # 构造空 float64 占位数组
        z_lo, z_hi = 0.0, 1.0  # 默认深度轴范围 0.0 .. 1.0 m
    _append_card_scaffold(  # 绘制面板3卡片外框、误差标题与双臂图例
        lines,  # SVG 行缓冲区
        px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,  # 卡片几何参数
        gx=gx, gy=gy, gw=gw, gh=gh,  # 绘图区几何参数
        title=(  # 标题展示左右臂在头部相机系 C 中的最大位置偏差（mm）
            f"3. Stage 4 Cam C Depth z_C (m): "  # 面板编号与物理量说明
            f"L err={fc_m['left']['proc_cam_c_max_pos_diff_mm']:.4f}mm, "  # 左臂相机系最大位置误差（mm）
            f"R err={fc_m['right']['proc_cam_c_max_pos_diff_mm']:.4f}mm"  # 右臂相机系最大位置误差（mm）
        ),  # 结束标题拼接
        legend_items=(  # 四条深度曲线图例
            ("3_pika_L_zC", "#51cf66"), ("4_auto_L_zC", "#ffd43b"),  # 左臂 Pika/AutoLife 深度图例
            ("3_pika_R_zC", "#e879f9"), ("4_auto_R_zC", "#4dabf7"),  # 右臂 Pika/AutoLife 深度图例
        ),  # 结束图例元组
        legend_step_x=155, legend_line_len=18, legend_text_dx=24,  # 图例排布参数（px）
    )  # 结束面板3脚手架绘制
    _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=z_lo, y_max=z_hi,  # 按自适应范围均分 5 档 Y 轴刻度（m）
                    tick_values=[z_lo + (z_hi - z_lo) * (ti / 4.0) for ti in range(5)], fmt=".2f")  # 保留 2 位小数显示深度
    if n_fc > 0:  # 仅在有帧数据时绘制四条深度折线
        for arr, col, sw in ((z_pl, "#51cf66", "2.6"), (z_al, "#ffd43b", "1.3"), (z_pr, "#e879f9", "2.6"), (z_ar, "#4dabf7", "1.3")):  # Pika 粗线打底、AutoLife 细线叠加
            # 追加单条深度曲线 polyline 元素
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{_polyline_points(xs_fc, arr, gx, gy, gw, gh, z_lo, z_hi)}"/>')
    # 居中绘制横轴帧号范围标签
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 2 Panel 4: Stage 4 Inter-Hand Relative H_t = inv(T_EL)@T_ER (m) —— 第2行面板4：双手相对变换平移分量 H_t 对比（m）
    px0, py0, pw_card, ph_card = 730, 488, 690, 360  # 第2行右面板卡片位置与宽高（px）
    gx, gy, gw, gh = px0 + 62, py0 + 68, pw_card - 90, 240  # 面板4内部绘图区偏移与尺寸（px）
    h_p, h_a = fc["inter_hand_pika_xyz_m"], fc["inter_hand_autolife_xyz_m"]  # 读取 Pika 与 AutoLife 双手相对位置 H_t 的 xyz（m）
    h_lo, h_hi = _auto_bounds(  # 自适应计算双手相对位移三轴 Y 轴范围（空帧回退 ±0.5 m）
        np.concatenate([h_p.ravel(), h_a.ravel()]) if n_fc > 0 else np.zeros(0),  # 展平全部 xyz 数值求极值
        default_lo=-0.5,  # 空数据默认下界 -0.5 m
        default_hi=0.5,  # 空数据默认上界 +0.5 m
    )  # 完成自适应边界计算
    _append_card_scaffold(  # 绘制面板4卡片外框、误差标题与六条轴分量图例
        lines,  # SVG 行缓冲区
        px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,  # 卡片几何参数
        gx=gx, gy=gy, gw=gw, gh=gh,  # 绘图区几何参数
        title=f"4. Stage 4 Inter-Hand H_t=inv(T_EL)@T_ER (m): Max Err={fc_m['inter_hand_H_t_max_pos_diff_mm']:.4f}mm",  # 标题展示 H_t 最大位置偏差（mm）
        legend_items=(  # 三轴 xyz × 两来源（Pika/AutoLife）共 6 项图例
            ("3_pika_Hx", "#ff6b6b"), ("3_pika_Hy", "#51cf66"), ("3_pika_Hz", "#4dabf7"),  # Pika 双手相对位置 x/y/z 图例
            ("4_auto_Hx", "#ffd43b"), ("4_auto_Hy", "#e879f9"), ("4_auto_Hz", "#66d9e8"),  # AutoLife 双手相对位置 x/y/z 图例
        ),  # 结束图例元组
        legend_step_x=108, legend_line_len=14, legend_text_dx=18, legend_stroke_w=2.2,  # 紧凑排布 6 项图例避免越界或重叠
    )  # 结束面板4脚手架绘制
    _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=h_lo, y_max=h_hi,  # 按自适应范围均分 5 档带符号刻度（m）
                    tick_values=[h_lo + (h_hi - h_lo) * (ti / 4.0) for ti in range(5)], fmt="+.2f")  # 带正负号保留 2 位小数
    if n_fc > 0:  # 仅在有帧数据时叠加绘制三轴相对位移折线
        for ci, (cp, ca) in enumerate((("#ff6b6b", "#ffd43b"), ("#51cf66", "#e879f9"), ("#4dabf7", "#66d9e8"))):  # 按 x/y/z 轴循环配对 Pika/AutoLife 颜色
            # 绘制 Pika H_t 分量（加粗 2.6px 作为底层基准）
            lines.append(f'<polyline fill="none" stroke="{cp}" stroke-width="2.6" points="{_polyline_points(xs_fc, h_p[:, ci], gx, gy, gw, gh, h_lo, h_hi)}"/>')
            # 绘制 AutoLife H_t 分量（较细 1.3px 叠绘以直观显现重合度）
            lines.append(f'<polyline fill="none" stroke="{ca}" stroke-width="1.3" points="{_polyline_points(xs_fc, h_a[:, ci], gx, gy, gw, gh, h_lo, h_hi)}"/>')
    # 居中绘制横轴帧号范围标签
    lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Episode Frame Index (0 .. {max(0, n_fc - 1)})</text>')

    # Row 3 Panels 5 & 6: Stage 5 ROS 2 Quaternions Left & Right (strict [-1.05, +1.05]) —— 第3行面板5与6：左右臂 ROS2 下发四元数连续性曲线（严格锁定 [-1.05, +1.05]）
    q_colors = ("#ff6b6b", "#51cf66", "#4dabf7", "#ffd43b")  # 四元数四分量固定配色（qx红、qy绿、qz蓝、qw黄）
    q_names = ("qx", "qy", "qz", "qw")  # 四元数分量顺序标签（xyzw）
    q_ymin, q_ymax = -1.05, 1.05  # 锁定纵轴于 [-1.05, +1.05]，为单位四元数 ±1 留出上下边距
    for p_idx, (side_lbl, q_arr, px0) in enumerate((("Left", q_l, 20), ("Right", q_r, 730))):  # 复用同一逻辑绘制第5（左臂）与第6（右臂）面板
        pw_card, ph_card = 690, 392  # 底部两张四元数卡片宽高（px）
        py0 = 868  # 第3行卡片起始 Y 坐标（px）
        gx, gy, gw, gh = px0 + 62, py0 + 70, pw_card - 90, 270  # 底部面板内部绘图区偏移与高度（270px，px）
        cont = s5r["quaternion_continuity"][side_lbl.lower()]  # 读取当前手臂四元数连续性统计
        ik_arm = s5r["ik_7dof_kinematics"][side_lbl.lower()]  # 读取当前手臂 7DoF IK 跟踪误差统计
        _append_card_scaffold(  # 绘制四元数面板卡片外框、连续性/IK 标题与 xyzw 图例
            lines,  # SVG 行缓冲区
            px0=px0, py0=py0, pw_card=pw_card, ph_card=ph_card,  # 卡片几何参数
            gx=gx, gy=gy, gw=gw, gh=gh,  # 绘图区几何参数
            title=(  # 标题展示符号翻转次数、最小相邻点积与 IK 最大位置误差（mm）
                f"{p_idx + 5}. Stage 5 ROS2 Quat {side_lbl} "  # 面板编号（5/6）与手臂侧别
                f"(flips={cont['sign_flips']}, min_dot={cont['min_adjacent_dot']:.5f}, "  # 翻转数与相邻最小内积（越接近 1 越连续）
                f"IK={ik_arm['max_pos_err_mm']:.4f}mm)"  # 7DoF IK 最大位置误差（mm）
            ),  # 结束标题拼接
            legend_items=list(zip(q_names, q_colors)),  # 配对 qx/qy/qz/qw 名称与颜色作为图例
            legend_step_x=86, legend_line_len=20, legend_text_dx=26, legend_y_off=49, legend_stroke_w=2.5,  # 图例排版参数（px）
        )  # 结束面板5/6脚手架绘制
        _append_y_ticks(lines, gx=gx, gy=gy, gw=gw, gh=gh, y_min=q_ymin, y_max=q_ymax,  # 绘制单位四元数固定 5 档刻度
                        tick_values=(-1.0, -0.5, 0.0, 0.5, 1.0), fmt="+.1f")  # 带符号保留 1 位小数
        if n_cmd > 0:  # 存在已发布 ROS2 指令时绘制四分量曲线
            for ci, qc in enumerate(q_colors):  # 逐分量生成折线（qx, qy, qz, qw）
                pts = _polyline_points(xs_cmd, q_arr[:, ci], gx, gy, gw, gh, q_ymin, q_ymax)  # 将分量值映射到 [-1.05, +1.05] 像素坐标
                lines.append(f'<polyline fill="none" stroke="{qc}" stroke-width="2.0" points="{pts}"/>')  # 追加单分量四元数折线
        else:  # 0 步发布时居中渲染占位提示，确保 SVG 安全无崩溃
            lines.append(  # 写入空数据居中文本标签
                f'<text x="{gx + gw / 2:.1f}" y="{gy + gh / 2:.1f}" text-anchor="middle" class="sub">'  # 定位到绘图区几何中心
                "No published ROS2 EEF commands (0 steps)</text>"  # 提示无已发布的 ROS2 末端指令
            )  # 结束空数据提示追加
        # 居中绘制横轴已发布 ROS2 控制步号范围
        lines.append(f'<text x="{gx + gw / 2:.1f}" y="{py0 + ph_card - 14}" text-anchor="middle" class="tick">Published ROS2 Step Index (0 .. {max(0, n_cmd - 1)})</text>')

    lines.append("</svg>")  # 闭合 SVG 根标签
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")  # 以 UTF-8 编码写入 SVG 文件并保留末尾换行
    return {"svg_path": str(out_path), "width": W, "height": H, "size_bytes": out_path.stat().st_size}  # 返回生成产物路径、尺寸与文件大小（字节）
