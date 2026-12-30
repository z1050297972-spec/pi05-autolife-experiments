"""机器人端推理客户端的配置、边界校验与会话结果数据类。"""

# 启用注解延迟求值，支持前向引用与现代化联合类型语法
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inference.robot.state_encoder import CANONICAL_STATE_FORMATS, VALID_STATE_FORMATS
from inference.shared.log_writer import SESSION_NAME
from inference.shared.protocol import VALID_IMAGE_ENCODINGS, ImageEncoding
from inference.shared.request_codec import MAX_RTC_STEPS
from policy_contract import CANONICAL_TABLE_STATE_FORMAT
from se3_math import freeze_array, validate_se3
from se3_math.validators import as_finite_float, as_finite_int, as_positive_int, as_strict_bool, bound_scalar

# 显式导出客户端配置与会话摘要数据类
__all__ = ["ClientConfig", "SessionSummary"]


# 声明客户端运行配置数据类
@dataclass
class ClientConfig:
    """滚动推理客户端配置。默认同步，RTC 需显式启用。"""

    server_url: str = "http://127.0.0.1:8080"  # 推理服务端 HTTP 基础地址
    token: str = ""  # Bearer 鉴权令牌（validate 时强制非空）
    task: str = "pick up the object"  # 传给策略模型的语言任务指令
    mode: str = "dry_run"  # 运行模式：dry_run | step_confirm | closed_loop_safe（空跑/单步确认/闭环安全）
    image_encoding: ImageEncoding = "raw_rgb224"  # 上行三路图像编码协议
    state_format: str = CANONICAL_TABLE_STATE_FORMAT  # 上报给策略的 20D 状态坐标系/格式标识
    T_base_from_table: np.ndarray | None = None
    steps: int = 5  # <= 0 表示一直运行，直到中断或急停
    k_exec: int = 10  # 每次推理返回的动作 chunk 中实际执行的步数
    hz: float = 10.0  # 闭环控制下发频率（单位：Hz）
    post_chunk_settle_s: float = 0.0  # 单个 chunk 执行完成后的额外稳定等待时间（秒）
    active_arms: tuple[str, ...] = ("right",)  # 允许执行动作的目标机械臂集合
    max_step_m: float = 0.025  # 单步最大末端平移幅值上限（单位：米）
    max_rot_deg: float = 5.0  # 单步最大末端旋转角度上限（单位：度）
    max_gripper_step_01: float = 0.15  # 单步夹爪归一化开度变化上限（[0, 1] 标度）
    test_scale_m: float = 0.01  # 测试/标定场景使用的安全平移缩放尺度（米）
    connect_timeout_s: float = 1.5  # HTTP TCP 建连超时（秒）
    read_timeout_s: float = 3.0  # HTTP /infer 响应读取超时（秒）
    write_timeout_s: float = 2.0  # HTTP 请求体写入超时（秒）
    health_timeout_s: float = 1.0  # HTTP /health 探测超时（秒）
    obs_timeout_s: float = 1.0  # 单次机器人观测采集超时（秒）
    max_frame_age_ms: float = 250.0  # 允许的相机帧最大年龄（毫秒）
    max_camera_skew_ms: float = 100.0  # 允许的三路相机最大时间戳偏差（毫秒）
    max_consecutive_timeouts: int = 1  # 触发急停前允许的连续超时次数上限
    heartbeat_interval_s: float = 0.0  # > 0 时启用后台 /health 心跳看门狗
    save_frames: bool = False  # 是否将推理帧图像落盘保存用于离线排障
    log_dir: str | Path | None = None  # 会话日志输出目录（None 表示不指定）
    install_signal_handlers: bool = True  # 是否注册 SIGINT/SIGTERM 等退出信号处理
    gripper_reference: str = "pad_bbox_center"  # 夹爪 TCP 参考点定义
    strict_init_state: bool = False  # 是否对 t=0 初始状态 OOD 或缺失分位数执行硬拒绝
    init_state_ood_limit: float = 1.15  # 初始状态归一化分位数绝对值 OOD 判定阈值
    virtual_camera: bool = False  # 是否启用三路统一虚拟相机重投影层
    embodiment_config_path: str | Path | None = None  # 可选 config/ 目录或自定义标定 YAML 路径
    rtc_enabled: bool = False
    adaptive_substeps: bool = False
    video_fps: float = 0.0
    session_id: str | None = None

    def validate_logging(self) -> None:
        as_strict_bool(self.save_frames, "save_frames")
        if self.session_id is not None and (
            not isinstance(self.session_id, str) or not SESSION_NAME.fullmatch(self.session_id)
        ):
            raise ValueError("Invalid session_id")
        as_finite_float(self.video_fps, "video_fps", min_val=0.0, max_val=30.0)

    def validate_rtc(self) -> None:
        if not as_strict_bool(self.rtc_enabled, "rtc_enabled"):
            return
        if self.mode not in ("dry_run", "closed_loop_safe"):
            raise ValueError(f"RTC does not support mode {self.mode!r}. Use --no-rtc for step_confirm.")
        if self.state_format != CANONICAL_TABLE_STATE_FORMAT:
            raise ValueError(f"RTC requires --state-format {CANONICAL_TABLE_STATE_FORMAT}")
        if self.active_arms not in (("left", "right"), ("right", "left")):
            raise ValueError("RTC requires both arms (--active-arms left,right)")
        as_finite_int(self.k_exec, "RTC --k-exec", min_val=2, max_val=MAX_RTC_STEPS)

    def validate(self) -> None:
        """构造期参数边界检查（越界直接抛出 ``ValueError``）。"""
        if self.image_encoding not in VALID_IMAGE_ENCODINGS:
            raise ValueError(f"Invalid image_encoding: {self.image_encoding!r}")
        as_strict_bool(self.virtual_camera, "virtual_camera")
        self.validate_logging()
        if self.video_fps and self.log_dir is None:
            raise ValueError("Video recording requires log_dir")
        if as_strict_bool(self.adaptive_substeps, "adaptive_substeps"):
            if self.state_format != CANONICAL_TABLE_STATE_FORMAT or self.active_arms not in (
                ("left", "right"), ("right", "left")
            ):
                raise ValueError("Adaptive substeps require a calibrated bimanual table policy.")
        self.validate_rtc()
        if self.state_format not in VALID_STATE_FORMATS:
            raise ValueError(f"Unsupported state_format: {self.state_format!r}")
        if self.state_format in CANONICAL_STATE_FORMATS:
            if self.T_base_from_table is None:
                raise ValueError("Table policy requires T_base_from_table (--table-calibration).")
            self.T_base_from_table = freeze_array(validate_se3(self.T_base_from_table))
        as_positive_int(self.max_consecutive_timeouts, "max_consecutive_timeouts")
        if not self.token or not self.token.strip():
            raise ValueError("Client Bearer token must be non-empty")
        as_positive_int(self.k_exec, "k_exec")
        bound_scalar(self.hz, 0.5, 100.0, clip=False, name="hz")
        max_step_m = as_finite_float(self.max_step_m, "max_step_m")
        if not (0.0 < max_step_m < 0.05):
            raise ValueError(f"max_step_m must be finite in (0, 0.05), got {self.max_step_m!r}")
        max_rot_deg = as_finite_float(self.max_rot_deg, "max_rot_deg")
        if not (0.0 < max_rot_deg <= 30.0):
            raise ValueError(f"max_rot_deg must be finite in (0, 30.0], got {self.max_rot_deg!r}")
        max_grip = as_finite_float(self.max_gripper_step_01, "max_gripper_step_01")
        if not (0.0 < max_grip <= 1.0):
            raise ValueError(f"max_gripper_step_01 must be finite in (0, 1.0], got {self.max_gripper_step_01!r}")
        for tname in (
            "connect_timeout_s",
            "read_timeout_s",
            "write_timeout_s",
            "health_timeout_s",
            "obs_timeout_s",
        ):
            tv = as_finite_float(getattr(self, tname), tname)
            if tv <= 0.0:
                raise ValueError(f"{tname} must be finite > 0, got {tv!r}")


# 声明单次推理会话摘要数据类
@dataclass
class SessionSummary:  # 汇总会话执行步数、急停状态、时延均值与契约元数据
    """``SyncInferenceClient.run()`` 的返回结果。"""

    steps_completed: int  # 本次会话实际完成的控制步数
    estopped: bool  # 是否因异常或门禁拒绝触发了急停
    stop_reason: str | None  # 停止或急停原因描述（正常结束可能为 None）
    log_path: Path | None  # 生成的会话日志文件路径
    rtt_ms_mean: float | None  # 推理请求往返时延 RTT 均值（毫秒）
    infer_ms_mean: float | None  # 服务端纯模型推理耗时均值（毫秒）
    last_chunk_shape: tuple[int, int] | None  # 最后一帧返回动作 chunk 的二维形状
    has_norm_stats: bool | None  # 服务端是否携带动作归一化统计量
    action_semantics: str | None  # 服务端声明的动作语义标识
