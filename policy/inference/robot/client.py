"""AutoLife 310 同步与 RTC 滚动推理客户端入口。

严格零 ``torch`` / ``lerobot`` / ``aiohttp`` / ``pickle`` / ``common`` / ``stage_5`` 依赖。

用法（310 上）::

    python3 inference/robot/client.py --config config/robot_autolife_umi_ego.yaml --table-calibration "$ROBOT_TABLE" --token ...
"""

from __future__ import annotations  # 延迟求值类型注解

import argparse  # 构建与解析机器人端命令行参数
from dataclasses import replace  # 按命令行参数同步覆写不可变具身配置
from datetime import datetime  # 生成默认 rollout 日志目录时间戳
import logging  # 结构化会话与启动日志记录
import os  # 读取鉴权令牌环境变量
from pathlib import Path  # 路径规范化与目录拼接
import sys  # 访问 argv 与补充模块搜索路径
import uuid

import numpy as np

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录及分类目录加入导入路径
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[3],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from inference.configs.loader import apply_config_defaults_to_parser, load_robot_table_calibration  # 从配置文件注入 parser 默认值
from inference.robot.client_config import ClientConfig, SessionSummary  # 客户端配置与会话摘要数据类
from inference.robot.mock_camera import MockCameraRig  # 离线回放或合成测试用假相机
from inference.robot.rollout_loop import SyncInferenceClient  # 同步滚动推理主循环客户端
# 导入安全执行器工厂、API 加载器及双臂工作空间默认下界。
from inference.robot.safety_adapter import (
    CANONICAL_BIMANUAL_WS_MIN_M,  # 规范化双臂任务默认腕部工作空间下界（m）
    build_safety_executor,  # 构造带限幅与急停保护的安全执行器
    load_safety_api,  # 加载真机或回退 mock 的 robot_safety API
)  # 结束 safety_adapter 导入
from inference.robot.shm_camera import AutoLifeCameraRig, CameraRig, VirtualizingCameraRig  # 真机共享内存相机与虚拟相机重投影包装器
from inference.robot.state_encoder import (  # 状态编码格式集合与标定加载辅助
    CANONICAL_STATE_FORMATS,
    VALID_STATE_FORMATS,
    load_runtime_gripper_config,
    load_runtime_virtual_camera_config,
)
from embodiment_specs import VALID_GRIPPER_REFS
from inference.shared.frame_header import DEFAULT_TOKEN_ENV, VALID_IMAGE_ENCODINGS
from policy_contract import CANONICAL_TABLE_STATE_FORMAT

# 显式导出薄 CLI 入口与核心客户端类型。
__all__ = [
    "ClientConfig",  # 导出客户端配置类
    "SessionSummary",  # 导出会话摘要类
    "SyncInferenceClient",  # 导出同步推理客户端类
    "build_arg_parser",  # 导出 CLI 参数解析器构造函数
    "main",  # 导出 CLI 主入口函数
    "parse_client_args",  # 导出结合配置文件的参数解析函数
]  # 结束导出列表

_LOGGER = logging.getLogger("inference.client")  # 客户端入口模块日志器


# 构建机器人端完整 CLI 参数解析器（CLI 显式参数始终覆盖配置文件）。
def build_arg_parser() -> argparse.ArgumentParser:
    """构建机器人端 CLI 参数解析器，显式参数优先于配置文件。"""
    # 创建 ArgumentParser 实例并设置用途描述
    p = argparse.ArgumentParser(
        description="AutoLife 310 pi0.5 inference client with optional RTC (zero torch/lerobot/aiohttp)."
    )  # 结束 parser 创建
    # 机器人端 YAML/JSON 超参配置文件路径（低于 CLI 显式参数优先级）
    p.add_argument("--config", default=None, help="Path to robot rollout hyperparameter YAML/JSON; CLI flags override config values")
    # 工作站推理服务端 HTTP 地址
    p.add_argument("--server-url", default="http://127.0.0.1:8080", help="Workstation server URL, e.g. http://<ip>:8080")
    # 鉴权 Bearer Token，默认取环境变量 DEFAULT_TOKEN_ENV
    p.add_argument("--token", default=os.environ.get(DEFAULT_TOKEN_ENV, ""), help=f"Bearer token matching server (or set env {DEFAULT_TOKEN_ENV})")
    # 送入 pi0.5 策略的自然语言任务指令
    p.add_argument("--task", default="pick up the object on the table", help="Natural language task prompt for pi0.5")
    # 安全执行模式：默认 dry_run 只预测不下发真机运动
    p.add_argument("--mode", choices=("dry_run", "step_confirm", "closed_loop_safe"), default="dry_run", help="Safety execution mode (default: dry_run)")
    p.add_argument(
        "--rtc", dest="rtc_enabled", action=argparse.BooleanOptionalAction, default=False,
        help="Enable real-time chunking with an RTC server, both arms and --k-exec 2..50. "
             "Only dry_run and closed_loop_safe support RTC. Step confirmation stays synchronous.",
    )
    # 图像网络传输编码（原始 RGB 或 JPEG q90）
    p.add_argument("--image-encoding", choices=VALID_IMAGE_ENCODINGS, default="raw_rgb224", help="Image wire format: raw_rgb224 or jpeg_q90")
    # 机器人观测到策略 state 向量的编码格式
    p.add_argument("--state-format", choices=VALID_STATE_FORMATS, default=CANONICAL_TABLE_STATE_FORMAT, help="RobotObservation -> state vector encoding")
    p.add_argument("--table-calibration", type=Path, help="Measured AutoLife table frame in Link_Zero_Point (JSON/YAML)")
    # 规范化夹爪指尖参考点定义
    p.add_argument("--gripper-reference", choices=VALID_GRIPPER_REFS, default="pad_bbox_center", help="Canonical fingertip reference point")
    p.add_argument("--dynamic-e", action=argparse.BooleanOptionalAction, default=False,
                   help="Use the modelled gap-dependent finger center for table state, wrist targets and clearance.")
    # 可选启用三路统一虚拟相机重投影层（供基于 VirtualCameraRig 训练的新权重使用）
    p.add_argument("--virtual-camera", action=argparse.BooleanOptionalAction, default=False, help="Rectify 3 cameras through virtual_camera.VirtualCameraRig before 224x224 resize")
    # 可选覆盖 config/ 目录或标定 YAML 路径
    p.add_argument("--embodiment-config", default=None, help="Optional path to config/ directory or custom virtual_camera / gripper_mapping YAML")
    # 初始 t=0 状态超出 [q01, q99] 分布边界时是否 fail-closed 拦截
    p.add_argument("--strict-init-state", action=argparse.BooleanOptionalAction, default=False, help="Fail-closed if t=0 state exceeds [q01, q99] OOD limit")
    # 初始状态在 [-1, 1] 归一化空间的 OOD 判定阈值
    p.add_argument("--init-state-ood-limit", type=float, default=1.15, help="Normalized [-1, 1] OOD threshold for t=0 state")
    # 滚动推理执行的总 chunk 数（<=0 表示持续运行）
    p.add_argument("--steps", type=int, default=5, help="Number of receding-horizon chunks (<=0 for continuous)")
    # 每个返回动作块实际执行的控制步数
    p.add_argument("--k-exec", type=int, default=10, help="Steps executed per chunk (default: 10)")
    # 动作控制执行频率（Hz）
    p.add_argument("--hz", type=float, default=10.0, help="Execution rate in Hz (default: 10.0)")
    # closed_loop_safe 模式下每个 chunk 结束后的伺服稳定等待时间（s）
    p.add_argument("--post-chunk-settle-s", type=float, default=0.0, help="Servo settle seconds after each synchronous closed_loop_safe chunk (ignored with RTC)")
    # 启用控制的机械臂列表，auto 按状态格式自动推导
    p.add_argument("--active-arms", default="auto", help="Comma-separated active arms ('left,right', 'right', 'left', or 'auto')")
    p.add_argument("--max-step-m", type=float, default=ClientConfig.max_step_m)  # 单步末端最大平移限幅（m）
    p.add_argument("--adaptive-substeps", action=argparse.BooleanOptionalAction, default=ClientConfig.adaptive_substeps,
                   help="Subdivide bimanual targets before safety checks. k_exec counts original targets.")
    p.add_argument("--max-rot-deg", type=float, default=5.0)  # 单步末端最大旋转限幅（deg）
    p.add_argument("--max-gripper-step-01", type=float, default=0.15)  # 单步归一化夹爪最大变化量
    p.add_argument("--test-scale-m", type=float, default=0.01)  # 调试/缩放测试用平移尺度（m）
    # 可选腕部工作空间下界 'x,y,z'（m）
    p.add_argument("--ws-min-m", default=None, help="Optional wrist workspace lower bound 'x,y,z' in m")
    # 可选腕部工作空间上界 'x,y,z'（m）
    p.add_argument("--ws-max-m", default=None, help="Optional wrist workspace upper bound 'x,y,z' in m")
    # 可选实测桌面高度（m）供安全防撞使用
    p.add_argument("--table-height-m", type=float, default=None, help="Optional measured table height in meters")
    # AutoLife 310 ROS 2 节点标识（默认 '0_310'）
    p.add_argument("--node-id", default=None, help="Optional AutoLife 310 ROS 2 node id (default: '0_310')")
    # 启用确定性 MockCameraRig 替代真机共享内存相机
    p.add_argument("--mock-camera", action="store_true", help="Use deterministic MockCameraRig instead of AutoLife SHM cameras")
    # MockCameraRig 本地图像回放目录
    p.add_argument("--mock-camera-dir", default=None, help="Optional local directory of images for MockCameraRig playback")
    robot_group = p.add_mutually_exclusive_group()  # 真机与假机后端选项互斥
    # 强制使用 robot_safety mock 机器人后端
    robot_group.add_argument("--mock-robot", action="store_true", help="Force mock robot backend in robot_safety")
    # 强制使用真机 AutoLife 310 ROS 2 后端
    robot_group.add_argument("--real-robot", action="store_true", help="Force real AutoLife 310 ROS 2 backend in robot_safety")
    # 可选 void-cog autolife_s2 目录路径
    p.add_argument("--void-cog-root", default=None, help="Optional path to void-cog autolife_s2 dir")
    p.add_argument("--connect-timeout-s", type=float, default=1.5)  # HTTP 建连超时（s）
    p.add_argument("--read-timeout-s", type=float, default=3.0)  # HTTP 推理响应读取超时（s）
    p.add_argument("--health-timeout-s", type=float, default=1.0)  # /health 心跳探活超时（s）
    p.add_argument("--obs-timeout-s", type=float, default=1.0)  # 读取机器人观测超时（s）
    # 安全看门狗命令超时时间（s）
    p.add_argument("--command-timeout-s", type=float, default=None, help="Safety watchdog timeout in seconds")
    # 动作块 anchor_obs 最大允许陈旧时间（s）
    p.add_argument("--anchor-max-age-s", type=float, default=None, help="Maximum age of chunk anchor_obs in seconds")
    # 闭环跟踪卡滞判定位置误差阈值（m）
    p.add_argument("--tracking-stall-pos-err-m", type=float, default=None, help="Closed-loop tracking stall position error threshold (m)")
    # 闭环跟踪卡滞判定姿态误差阈值（deg）
    p.add_argument("--tracking-stall-rot-err-deg", type=float, default=None, help="Closed-loop tracking stall rotation error threshold (deg)")
    # 连续跟踪未收敛触发急停的步数阈值
    p.add_argument("--max-consecutive-tracking-stall", type=int, default=None, help="Consecutive non-converging steps before Tracking Stall E-Stop")
    p.add_argument("--max-frame-age-ms", type=float, default=250.0)  # 图像帧最大允许帧龄（ms）
    p.add_argument("--max-camera-skew-ms", type=float, default=100.0)  # 多路相机最大允许同步偏差（ms）
    p.add_argument("--max-consecutive-timeouts", type=int, default=1)  # 触发停止前允许的连续请求超时次数
    # 后台 /health 心跳线程发送间隔（s）
    p.add_argument("--heartbeat-interval-s", type=float, default=None, help="Background /health heartbeat interval in seconds")
    # 会话 session.jsonl 输出目录（默认按时间戳创建）
    p.add_argument("--log-dir", default=None, help="Directory to write session.jsonl (default: inference/rollouts/<session-id>)")
    p.add_argument("--session-id", help="Shared recording ID for the robot and workstation")
    # 是否按步保存三路 224x224 RGB 帧供事后复盘
    p.add_argument("--save-frames", action=argparse.BooleanOptionalAction, default=False,
                   help="Save native RGB and 224x224 previews on each inference capture")
    p.add_argument("--video-fps", type=float, default=0., help="Independent three-camera recorder (0 disables, max 30)")
    # 缺失真实 robot_safety 包时是否立即失败（禁止 mock 回退）
    p.add_argument("--require-real-stage5", action=argparse.BooleanOptionalAction, default=False, help="Fail immediately if real robot_safety package cannot be imported")
    # 终端日志输出级别
    p.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p  # 返回配置好的参数解析器


# 先注入 --config 文件超参为默认值，再解析最终命令行参数。
def parse_client_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, Path | None]:
    """解析 CLI 参数：先把 ``--config`` 超参注入为默认值，再解析命令行。"""
    raw_argv = list(sys.argv[1:] if argv is None else argv)  # 未传入 argv 时截取 sys.argv 参数段
    parser = build_arg_parser()  # 创建参数解析器实例
    # 加载配置文件并应用分组展开与 CSV 列表转换规则
    cfg_path = apply_config_defaults_to_parser(
        parser,  # 目标参数解析器
        raw_argv,  # 原始命令行 token 列表
        # 允许在配置文件中展开的顶层分组键
        section_keys=frozenset({"connection", "rollout", "safety", "camera", "robot", "logging"}),
        # 允许以 YAML 列表形式书写并转为 CSV 字符串的参数键
        csv_list_keys=frozenset({"active_arms", "ws_min_m", "ws_max_m"}),
    )  # 返回实际加载的配置文件路径（或 None）
    # 单步模式不继承配置中的 RTC 默认值，显式 --rtc 仍交给安全校验拒绝。
    args = parser.parse_args(raw_argv, namespace=argparse.Namespace(rtc_enabled=None))
    if args.rtc_enabled is None:
        args.rtc_enabled = parser.get_default("rtc_enabled")
        if args.mode == "step_confirm" and args.rtc_enabled is True:
            args.rtc_enabled = False
    try:
        ClientConfig(save_frames=args.save_frames, video_fps=args.video_fps, session_id=args.session_id).validate_logging()
    except ValueError as exc:
        parser.error(str(exc))
    if args.state_format not in VALID_STATE_FORMATS:
        parser.error(f"Unsupported state_format: {args.state_format!r}")
    if args.dynamic_e and args.state_format not in CANONICAL_STATE_FORMATS:
        parser.error("--dynamic-e requires a canonical table state")
    if args.rtc_enabled is not False:
        if not isinstance(args.active_arms, str):
            parser.error("RTC requires --active-arms left,right")
        try:
            ClientConfig(
                rtc_enabled=args.rtc_enabled, mode=args.mode, state_format=args.state_format,
                active_arms=_resolve_active_arms(args.active_arms, args.state_format), k_exec=args.k_exec,
            ).validate_rtc()
        except ValueError as exc:
            parser.error(str(exc))
    return args, cfg_path


# 解析固定长度的逗号分隔浮点参数字符串（如 x,y,z）。
def _parse_csv_floats(raw: str | None, expected_len: int, flag: str) -> tuple[float, ...] | None:
    if raw is None or not str(raw).strip():  # 未提供或全空白时返回 None
        return None  # 表示未覆盖可选项
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]  # 按逗号拆分并去除空段与空白
    if len(parts) != expected_len:  # 元素个数必须严格匹配预期维度
        raise SystemExit(f"ERROR: {flag} expects {expected_len} comma-separated floats, got {raw!r}")  # 终止进程并报错
    return tuple(float(p) for p in parts)  # 转换为定长浮点元组


# 根据 CLI 选项与状态格式解析最终启用的机械臂元组。
def _resolve_active_arms(raw: str, state_format: str) -> tuple[str, ...]:
    raw_arms = raw.strip().lower()  # 规范化输入文本大小写与空白
    # auto 时规范化格式默认双臂，其余遗留格式默认右臂
    active_arms: tuple[str, ...] = (
        (("left", "right") if state_format in CANONICAL_STATE_FORMATS else ("right",))  # 自动选择双臂或右臂
        if raw_arms == "auto"  # 仅在 auto 模式下按 state_format 推导
        else tuple(a.strip() for a in raw.split(",") if a.strip())  # 否则按逗号拆分显式指定的臂名
    )  # 结束臂列表推导
    if not active_arms:  # 至少须启用一条机械臂
        raise SystemExit("ERROR: --active-arms must specify at least one arm (left/right).")  # 空列表报错退出
    return active_arms  # 返回非空活跃臂元组


# 机器人端 CLI 主入口：装配安全执行器、相机与客户端并运行会话。
def main(argv: list[str] | None = None) -> int:
    """CLI 主入口；会话成功跑满返回 0，任何急停/提前停止返回 1。"""
    args, cfg_path = parse_client_args(argv)  # 解析合并后的配置与命令行参数
    # 按指定级别初始化标准日志格式
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if cfg_path is not None:  # 记录实际生效的超参配置文件路径
        _LOGGER.info("Loaded robot inference hyperparameters from %s", cfg_path)  # 输出配置来源日志

    token = args.token.strip()  # 清理鉴权令牌首尾空白
    if not token:  # 拒绝无令牌启动客户端
        raise SystemExit(f"ERROR: Bearer token is required (--token or env {DEFAULT_TOKEN_ENV}).")  # 缺失 token 报错退出

    use_mock_camera = bool(args.mock_camera or args.mock_camera_dir)  # 指定假相机或回放目录均视为 mock 相机
    # 真机优先显式 --real-robot；未显式指定机器人后端时跟随相机 mock 状态
    use_mock_robot = False if args.real_robot else (True if args.mock_robot else use_mock_camera)
    # dry_run 默认关闭后台心跳；在线模式默认 0.5 s 心跳保活
    heartbeat_interval = (0.0 if args.mode == "dry_run" else 0.5) if args.heartbeat_interval_s is None else args.heartbeat_interval_s
    session_id = args.session_id or f"{datetime.now():%Y%m%d_%H%M%S}_{args.mode}_{uuid.uuid4().hex[:8]}"
    log_dir = Path(args.log_dir) if args.log_dir else (Path(__file__).resolve().parents[1] / "rollouts").resolve() / session_id

    active_arms = _resolve_active_arms(args.active_arms, args.state_format)  # 解析启用机械臂
    ws_min_m = _parse_csv_floats(args.ws_min_m, 3, "--ws-min-m")  # 解析可选工作空间下界（m）
    ws_max_m = _parse_csv_floats(args.ws_max_m, 3, "--ws-max-m")  # 解析可选工作空间上界（m）
    if ws_min_m is None and args.state_format in CANONICAL_STATE_FORMATS:  # 规范化双臂格式未传下界时使用安全默认值
        ws_min_m = CANONICAL_BIMANUAL_WS_MIN_M  # 赋默认双臂腕部工作空间下界（m）
    from inference.robot.state_encoder import normalize_optional_config_path

    emb_cfg_path = normalize_optional_config_path(args.embodiment_config)

    if args.real_robot and use_mock_camera and args.mode != "dry_run":  # 严禁在真机运动模式下混用假相机
        raise SystemExit(f"ERROR: Refusing --real-robot with --mock-camera in live motion mode (--mode {args.mode}).")  # 安全拦截退出
    if not np.isfinite(args.hz) or not (0.5 <= float(args.hz) <= 100.0):  # 限制控制频率在有限区间 [0.5, 100] Hz
        raise SystemExit(f"ERROR: --hz must be finite in [0.5, 100.0], got {args.hz!r}")  # 非法频率退出
    if args.k_exec < 1:  # 每个动作块至少执行 1 步
        raise SystemExit(f"ERROR: --k-exec must be >= 1, got {args.k_exec!r}")  # 非法执行步数退出

    T_base_from_table = None
    if args.state_format in CANONICAL_STATE_FORMATS:
        if not args.table_calibration:
            raise SystemExit("ERROR: --table-calibration is required for table state inference.")
        T_base_from_table = load_robot_table_calibration(args.table_calibration)

    from gripper_mapping import build_gripper_mapper

    grip_cfg = load_runtime_gripper_config(emb_cfg_path)
    safety_gripper_mapper = build_gripper_mapper(grip_cfg).autolife

    # 未显式指定看门狗超时时，取 obs 超时与 read 超时 + 1s 余量中的较大值
    command_timeout_s = float(args.command_timeout_s) if args.command_timeout_s is not None else max(float(args.obs_timeout_s), float(args.read_timeout_s) + 1.0)
    safety_api = load_safety_api(allow_fallback=use_mock_robot and not (
        args.require_real_stage5 or args.rtc_enabled or args.adaptive_substeps or args.dynamic_e
    ))
    # 装配安全执行器（含限幅、看门狗、工作空间边界、卡滞急停与信号处理）
    executor = build_safety_executor(
        safety_api,  # 已加载的 robot_safety API 模块
        mode=args.mode,  # 执行安全模式
        active_arms=active_arms,  # 受控机械臂列表
        max_step_m=args.max_step_m,  # 单步最大平移限幅（m）
        max_rot_deg=args.max_rot_deg,  # 单步最大旋转限幅（deg）
        max_gripper_step_01=args.max_gripper_step_01,  # 单步最大夹爪变化量
        command_timeout_s=command_timeout_s,  # 看门狗命令超时（s）
        anchor_max_age_s=args.anchor_max_age_s,  # 动作块锚点观测最大年龄（s）
        table_height_m=args.table_height_m,  # 可选桌面安全高度（m）
        # 可选腕部工作空间下界（m），保留既有静态类型忽略注解
        ws_min_m=ws_min_m,  # type: ignore[arg-type]
        # 可选腕部工作空间上界（m），保留既有静态类型忽略注解
        ws_max_m=ws_max_m,  # type: ignore[arg-type]
        tracking_stall_pos_err_m=args.tracking_stall_pos_err_m,  # 跟踪卡滞位置误差阈值（m）
        tracking_stall_rot_err_deg=args.tracking_stall_rot_err_deg,  # 跟踪卡滞旋转误差阈值（deg）
        max_consecutive_tracking_stall=args.max_consecutive_tracking_stall,  # 连续卡滞急停步数阈值
        node_id=args.node_id,  # ROS 2 节点 ID
        use_mock_robot=use_mock_robot,  # 是否启用 mock 机器人后端
        install_signal_handlers=True,  # 安装 SIGINT/SIGTERM 安全急停信号处理器
        gripper_reference=args.gripper_reference,  # 规范化夹爪指尖参考点
        dynamic_e=args.dynamic_e,
        T_base_from_table=T_base_from_table,
        gripper_mapper=safety_gripper_mapper,  # 注入 config/gripper_mapping.yaml 统一夹爪标定表
    )  # 结束安全执行器构造
    # 按开关选择离线 MockCameraRig 或真机 AutoLife 共享内存相机
    base_cam_rig: CameraRig = MockCameraRig(image_dir=args.mock_camera_dir) if use_mock_camera else AutoLifeCameraRig(void_cog_root=args.void_cog_root)
    if args.virtual_camera:
        from virtual_camera import build_virtual_camera_rig

        vc_cfg = load_runtime_virtual_camera_config(emb_cfg_path)
        if vc_cfg.gripper_reference != args.gripper_reference:
            vc_cfg = replace(vc_cfg, gripper_reference=args.gripper_reference)
        camera_rig: CameraRig = VirtualizingCameraRig(
            base_cam_rig, build_virtual_camera_rig(vc_cfg, profile="autolife_real")
        )
    else:
        camera_rig = base_cam_rig

    # 汇编运行时不可变客户端配置对象
    cfg = ClientConfig(
        # 服务端 URL、鉴权令牌、任务指令与安全执行模式
        server_url=args.server_url, token=token, task=args.task, mode=args.mode,
        # 图像传输编码、状态格式、chunk 数
        image_encoding=args.image_encoding, state_format=args.state_format, steps=args.steps,
        T_base_from_table=T_base_from_table,
        # 单块执行步数、频率（Hz）、块后伺服稳定等待时间（s）
        k_exec=args.k_exec, hz=args.hz, post_chunk_settle_s=max(0.0, float(args.post_chunk_settle_s)),
        # 活跃臂与单步平移（m）/旋转（deg）限幅
        active_arms=active_arms, max_step_m=args.max_step_m, max_rot_deg=args.max_rot_deg,
        # 单步夹爪限幅与调试平移测试尺度（m）
        max_gripper_step_01=args.max_gripper_step_01, test_scale_m=args.test_scale_m,
        # HTTP 建连与响应读取超时（s）
        connect_timeout_s=args.connect_timeout_s, read_timeout_s=args.read_timeout_s,
        # 健康检查探活与机器人观测超时（s）
        health_timeout_s=args.health_timeout_s, obs_timeout_s=args.obs_timeout_s,
        # 帧龄上限与多路相机最大同步偏差（ms）
        max_frame_age_ms=args.max_frame_age_ms, max_camera_skew_ms=args.max_camera_skew_ms,
        # 连续超时上限与后台心跳间隔（s）
        max_consecutive_timeouts=args.max_consecutive_timeouts, heartbeat_interval_s=heartbeat_interval,
        # 是否存帧、日志目录与夹爪参考点
        save_frames=args.save_frames, log_dir=log_dir, gripper_reference=args.gripper_reference,
        video_fps=args.video_fps, session_id=session_id,
        strict_init_state=bool(args.strict_init_state),
        # 归一化 [-1, 1] 空间初始状态 OOD 判定阈值与虚拟相机开关
        init_state_ood_limit=args.init_state_ood_limit,
        virtual_camera=bool(args.virtual_camera),
        embodiment_config_path=emb_cfg_path,
        rtc_enabled=args.rtc_enabled, adaptive_substeps=args.adaptive_substeps,
    )  # 结束 ClientConfig 构造
    # 实例化同步推理客户端并执行完整滚动会话
    summary = SyncInferenceClient(cfg, camera_rig=camera_rig, executor=executor, safety_api=safety_api).run()
    # 输出会话汇总指标（步数、急停状态、延迟均值与日志路径）
    _LOGGER.info(
        # 日志模板字符串
        "Session finished | steps=%d estopped=%s stop_reason=%s rtt_mean=%s infer_mean=%s chunk=%s log=%s",
        summary.steps_completed, summary.estopped, summary.stop_reason,  # 完成步数、急停标记与停止原因
        f"{summary.rtt_ms_mean:.1f}ms" if summary.rtt_ms_mean is not None else "n/a",  # 格式化平均 RTT（ms）
        f"{summary.infer_ms_mean:.1f}ms" if summary.infer_ms_mean is not None else "n/a",  # 格式化平均推理耗时（ms）
        summary.last_chunk_shape, summary.log_path,  # 最后动作块形状与会话日志文件路径
    )  # 结束汇总日志输出
    # 发生急停、存在异常停止原因或未跑满限定步数均判为失败
    failed = bool(summary.estopped or summary.stop_reason is not None or (cfg.steps > 0 and summary.steps_completed < cfg.steps))
    return 1 if failed else 0  # 失败返回非零退出码 1，正常完成返回 0


if __name__ == "__main__":  # 作为独立脚本执行时启动 CLI 主入口
    raise SystemExit(main())  # 以 main() 返回值作为进程退出码
