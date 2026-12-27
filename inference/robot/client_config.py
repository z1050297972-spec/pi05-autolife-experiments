"""机器人端推理客户端的配置、边界校验与会话结果数据类。"""

# 启用注解延迟求值，支持前向引用与现代化联合类型语法
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from inference.robot.state_encoder import VALID_HEAD_EXTRINSIC_PRESETS
from inference.shared.protocol import VALID_IMAGE_ENCODINGS, ImageEncoding
from se3_math.validators import as_finite_float, as_positive_int, as_strict_bool, bound_scalar

# 显式导出客户端配置与会话摘要数据类
__all__ = ["ClientConfig", "SessionSummary"]


# 声明客户端运行配置数据类
@dataclass
class ClientConfig:
    """同步滚动推理客户端配置（默认值与 CLI 默认值保持一致）。"""

    server_url: str = "http://127.0.0.1:8080"  # 推理服务端 HTTP 基础地址
    token: str = ""  # Bearer 鉴权令牌（validate 时强制非空）
    task: str = "pick up the object"  # 传给策略模型的语言任务指令
    mode: str = "dry_run"  # 运行模式：dry_run | step_confirm | closed_loop_safe（空跑/单步确认/闭环安全）
    image_encoding: ImageEncoding = "raw_rgb224"  # 上行三路图像编码协议
    state_format: str = "eef20d"  # 上报给策略的 20D 状态坐标系/格式标识
    steps: int = 5  # <= 0 表示一直运行，直到中断或急停
    k_exec: int = 10  # 每次推理返回的动作 chunk 中实际执行的步数
    hz: float = 10.0  # 闭环控制下发频率（单位：Hz）
    post_chunk_settle_s: float = 0.0  # 单个 chunk 执行完成后的额外稳定等待时间（秒）
    active_arms: tuple[str, ...] = ("right",)  # 允许执行动作的目标机械臂集合
    max_step_m: float = 0.015  # 单步最大末端平移幅值上限（单位：米）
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
    neck_deg_fallback: tuple[float, float, float] | None = None  # 缺失颈部关节读数时的回退角度（度，3 轴）
    leg_waist_deg_fallback: tuple[float, float, float, float] | None = None  # 缺失腿/腰关节读数时的回退角度（度，4 轴）
    allow_state_format_mismatch: bool = False  # 是否放行客户端与 checkpoint 状态格式不一致
    strict_init_state: bool = False  # 是否对 t=0 初始状态 OOD 或缺失分位数执行硬拒绝
    init_state_ood_limit: float = 1.15  # 初始状态归一化分位数绝对值 OOD 判定阈值
    head_extrinsic_preset: str = "live_ba"  # 头摄外参预设：实机默认 live_ba（消除 URDF CAD 48.96mm 偏移）
    virtual_camera: bool = False  # 是否启用三路统一虚拟相机重投影层
    embodiment_config_path: str | Path | None = None  # 可选 config/ 目录或自定义标定 YAML 路径

    # 只读属性：判断当前会话是否强制要求完整头部位姿
    @property
    def require_full_head_pose(self) -> bool:  # 返回实机 canonical_c 模式下是否强依赖完整头部位姿
        """实机模式下 canonical_c 编码必须拿到完整头部位姿（拒绝零腰角静默偏差）。"""
        # 仅在非空跑实机模式且使用 canonical_c_e_star_20d 状态格式时返回 True
        return self.mode != "dry_run" and self.state_format == "canonical_c_e_star_20d"

    @property
    def effective_head_extrinsic_preset(self) -> str:
        """开启虚拟相机重投影且配置为 live_ba 时，自动同步切换至矫正后的 virtual_c_star 3D 头摄系。"""
        if self.virtual_camera and self.head_extrinsic_preset == "live_ba":
            return "virtual_c_star"
        return self.head_extrinsic_preset

    def validate(self) -> None:
        """构造期参数边界检查（越界直接抛出 ``ValueError``）。"""
        if self.image_encoding not in VALID_IMAGE_ENCODINGS:
            raise ValueError(f"Invalid image_encoding: {self.image_encoding!r}")
        as_strict_bool(self.virtual_camera, "virtual_camera")
        if self.head_extrinsic_preset not in VALID_HEAD_EXTRINSIC_PRESETS:
            raise ValueError(
                f"Invalid head_extrinsic_preset: {self.head_extrinsic_preset!r}; "
                f"expected one of {VALID_HEAD_EXTRINSIC_PRESETS}"
            )
        if not self.virtual_camera and self.head_extrinsic_preset == "virtual_c_star":
            raise ValueError("head_extrinsic_preset='virtual_c_star' requires virtual_camera=True")
        if self.virtual_camera and self.head_extrinsic_preset == "urdf_cad":
            raise ValueError("virtual_camera=True is incompatible with head_extrinsic_preset='urdf_cad'")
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
