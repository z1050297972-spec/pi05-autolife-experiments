"""无外部 ``robot_safety`` 包时的内存版 dry-run 降级桩（永不驱动真机）。"""

from __future__ import annotations  # 延迟解析类型注解，支持前向引用与联合语法

from dataclasses import dataclass, field  # 数据类与可变默认字段工厂
from enum import Enum  # 枚举基类
import logging  # 标准日志模块
import threading  # 线程锁，保护急停状态并发读写
import time  # 单调/墙钟时间戳与休眠节拍
from typing import Any, Callable

import numpy as np  # 数值数组与线性代数工具

from inference.robot.client_config import ClientConfig
from policy_contract import ActionSemantics

_LOGGER = logging.getLogger("inference.safety_adapter")  # 与适配层共用同一日志通道


class FallbackExecutionMode(str, Enum):  # 字符串兼容的降级执行模式枚举
    DRY_RUN = "dry_run"  # 仅做数值校验，不等待节拍也不确认
    STEP_CONFIRM = "step_confirm"  # 每步执行前要求人工确认
    CLOSED_LOOP_SAFE = "closed_loop_safe"  # 闭环模拟节拍模式（桩内仍不下发指令）


@dataclass  # 降级版机器人观测快照
class FallbackRobotObservation:  # 对应契约 C1 的 RobotObservation
    ts_ns: int  # 观测时间戳，单位：纳秒
    left_pos: np.ndarray  # 左腕位置向量 (3,)，单位：米
    left_quat_xyzw: np.ndarray  # 左腕姿态四元数，顺序 xyzw
    right_pos: np.ndarray  # 右腕位置向量 (3,)，单位：米
    right_quat_xyzw: np.ndarray  # 右腕姿态四元数，顺序 xyzw
    left_gripper_01: float  # 左夹爪归一化开合度 [0, 1]
    right_gripper_01: float  # 右夹爪归一化开合度 [0, 1]
    neck_deg: np.ndarray | None = None  # 可选颈部关节角度，单位：度


@dataclass  # 降级版安全限制配置
class FallbackSafetyConfig:  # 对应契约 C1 的 SafetyConfig
    mode: FallbackExecutionMode = FallbackExecutionMode.DRY_RUN  # 默认 dry-run 模式
    active_arms: tuple[str, ...] = ("right",)  # 默认启用右臂
    max_step_m: float = ClientConfig.max_step_m  # 单步最大平移限幅，单位：米
    max_rot_deg: float = 5.0  # 单步最大旋转限幅，单位：度
    max_gripper_step_01: float = 0.15  # 单步夹爪最大变化量 [0, 1]
    ws_min_m: tuple[float, float, float] = (0.15, -0.60, 0.45)  # 工作空间下界 (x,y,z)，单位：米
    ws_max_m: tuple[float, float, float] = (0.70, 0.60, 1.30)  # 工作空间上界 (x,y,z)，单位：米
    command_timeout_s: float = 1.0  # 指令超时时间，单位：秒


@dataclass  # 降级版动作块输入结构
class FallbackActionChunkInput:  # 对应契约 C1 的 ActionChunkInput
    frame_seq: int  # 对应的相机观测帧序号
    anchor_obs: FallbackRobotObservation  # 动作块锚定时刻的机器人观测
    raw_chunk: np.ndarray  # 模型原始输出动作块，第 0 维为步数
    # 动作块语义标签，决定缩放策略
    action_semantics: ActionSemantics
    test_scale_m: float = 0.01  # 未标定测试语义下的位置缩放系数，单位：米


@dataclass  # 降级版单步检查结果
class FallbackSafeStepResult:  # 对应契约 C1 的 SafeStepResult
    step_index: int  # 动作块内步索引（0 起）
    accepted: bool  # 是否通过安全检查
    clipped: bool  # 是否发生步长或工作空间裁剪
    sent: bool  # 是否已真实下发（降级桩恒为 False）
    reason: str = "ok"  # 状态或拒绝原因说明
    target_right_pos: list[float] | None = None  # 裁剪后的右腕目标位置 (x,y,z)，单位：米
    delta_norm_m: float = 0.0  # 裁剪后相对锚点的平移范数，单位：米


@dataclass  # 降级版动作块执行报告
class FallbackChunkExecutionReport:  # 对应契约 C1 的 ChunkExecutionReport
    frame_seq: int  # 关联的帧序号
    mode: str  # 执行模式字符串值
    executed_steps: int  # 通过校验的步数
    clipped_steps: int  # 被限幅裁剪的步数
    rejected_steps: int  # 被拒绝的步数
    estopped: bool  # 执行结束时是否处于急停状态
    stop_reason: str | None = None  # 提前终止原因（正常结束为 None）
    step_results: list[FallbackSafeStepResult] = field(default_factory=list)  # 各步详细结果列表

    @property
    def aborted(self) -> bool:
        return self.stop_reason is not None

    def to_dict(self) -> dict[str, Any]:  # 序列化执行报告为可 JSON 化字典
        return {  # 组装报告顶层字段
            "frame_seq": self.frame_seq,  # 帧序号
            "mode": self.mode,  # 模式名称
            "aborted": self.aborted,
            "executed_steps": self.executed_steps,  # 执行步数
            "clipped_steps": self.clipped_steps,  # 裁剪步数
            "rejected_steps": self.rejected_steps,  # 拒绝步数
            "estopped": self.estopped,  # 急停标志
            "stop_reason": self.stop_reason,  # 停止原因
            "step_results": [  # 展开每步摘要（省略冗余坐标）
                {  # 单步字典结构
                    "step_index": s.step_index,  # 步序号
                    "accepted": s.accepted,  # 是否接受
                    "clipped": s.clipped,  # 是否裁剪
                    "sent": s.sent,  # 是否下发
                    "reason": s.reason,  # 结果原因
                    "delta_norm_m": round(s.delta_norm_m, 6),  # 位移范数四舍五入至微米级
                }
                for s in self.step_results  # 遍历全部单步记录
            ],
        }


class FallbackSafeMotionExecutor:  # 内存版安全执行器降级实现
    """内存版 C1 降级执行器：仅供 dry_run / mock 自测，永不下发真实指令。"""

    # 初始化降级执行器配置与虚拟双臂初始状态
    def __init__(self, config: FallbackSafetyConfig, *, confirm_fn: Callable[[str], bool] | None = None) -> None:
        self.config = config  # 保存安全配置
        self._confirm_fn = confirm_fn  # 可选人工确认回调
        self._lock = threading.Lock()  # 互斥锁，保护急停状态与历史
        self._estopped = False  # 急停锁存标志
        self._estop_reason: str | None = None  # 首次触发急停的原因
        self._left_pos = np.array([0.35, 0.25, 0.90], dtype=np.float64)  # 虚拟左腕初始位置（米）
        self._left_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)  # 虚拟左腕单位四元数 (xyzw)
        self._right_pos = np.array([0.35, -0.25, 0.90], dtype=np.float64)  # 虚拟右腕初始位置（米）
        self._right_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)  # 虚拟右腕单位四元数 (xyzw)
        self._left_gripper = self._right_gripper = 0.5  # 左右夹爪初始半开状态 [0, 1]
        self.estop_history: list[str] = []  # 记录所有急停触发原因

    @property  # 线程安全只读急停状态
    def is_estopped(self) -> bool:  # 查询当前是否已急停
        with self._lock:  # 加锁读取状态
            return self._estopped  # 返回锁存标志

    @property  # 线程安全只读急停原因
    def estop_reason(self) -> str | None:  # 查询首次急停原因
        with self._lock:  # 加锁读取原因
            return self._estop_reason  # 返回原因字符串或 None

    def trigger_estop(self, reason: str) -> None:  # 触发急停并锁存首次原因
        with self._lock:  # 原子更新急停标志与历史
            self._estopped = True  # 置位急停状态（不可自动恢复）
            if self._estop_reason is None:  # 仅记录首个触发原因作为根因
                self._estop_reason = reason  # 保存首次原因
            self.estop_history.append(reason)  # 追加至触发历史列表
        _LOGGER.warning("[Safety-Fallback] E-STOP triggered: %s", reason)  # 输出急停告警日志

    def read_observation(self, timeout_s: float = 1.0) -> FallbackRobotObservation:  # 返回内存虚拟观测快照
        del timeout_s  # 内存读取无超时等待，显式忽略参数
        return FallbackRobotObservation(  # 拷贝数组防止调用方原地修改内部状态
            ts_ns=time.time_ns(),  # 当前墙钟时间戳（纳秒）
            left_pos=self._left_pos.copy(),  # 左腕位置副本（米）
            left_quat_xyzw=self._left_quat.copy(),  # 左腕四元数副本 (xyzw)
            right_pos=self._right_pos.copy(),  # 右腕位置副本（米）
            right_quat_xyzw=self._right_quat.copy(),  # 右腕四元数副本 (xyzw)
            left_gripper_01=self._left_gripper,  # 左夹爪开合度
            right_gripper_01=self._right_gripper,  # 右夹爪开合度
            neck_deg=np.zeros((3,), dtype=np.float64),  # 零位颈部角度（度）
        )

    def validate_and_step(  # 校验单步动作并执行步长/工作空间裁剪（不下发）
        self, raw_step: np.ndarray, anchor_obs: FallbackRobotObservation, *,  # 原始动作步与锚定观测
        step_index: int, action_semantics: str, test_scale_m: float,  # 步序号、语义与测试缩放系数
    ) -> FallbackSafeStepResult:  # 返回单步校验结果
        if self.is_estopped:  # 已急停时直接拒绝后续动作
            # 返回携带急停原因的拒绝结果
            return FallbackSafeStepResult(step_index=step_index, accepted=False, clipped=False, sent=False, reason=f"estopped:{self._estop_reason}")
        if not np.all(np.isfinite(raw_step)):  # 检测到 NaN 或 Inf 立即急停
            self.trigger_estop("non_finite_action")  # 锁存非有限动作急停
            # 返回拒绝结果
            return FallbackSafeStepResult(step_index=step_index, accepted=False, clipped=False, sent=False, reason="non_finite_action")

        scale = float(test_scale_m) if action_semantics == "base_uncalibrated_test" else 1.0  # 仅未标定测试语义使用缩放系数
        delta_xyz = np.asarray(raw_step[:3], dtype=np.float64) * scale  # 提取前三维平移增量并缩放（米）
        norm_m = float(np.linalg.norm(delta_xyz))  # 计算平移增量欧氏范数（米）
        clipped = False  # 初始化裁剪标记
        if norm_m > self.config.max_step_m and norm_m > 1e-12:  # 超出单步上限且避免除零
            delta_xyz = delta_xyz * (self.config.max_step_m / norm_m)  # 按方向等比缩放到 max_step_m
            clipped = True  # 标记发生步长裁剪
        target_pos = anchor_obs.right_pos + delta_xyz  # 基于锚点右腕位置计算目标位置（米）
        # 将目标位置逐轴钳制到工作空间包围盒 [ws_min_m, ws_max_m]
        clamped_pos = np.clip(target_pos, np.asarray(self.config.ws_min_m, dtype=np.float64), np.asarray(self.config.ws_max_m, dtype=np.float64))
        if not np.allclose(clamped_pos, target_pos):  # 若发生边界钳制则同步标记裁剪
            clipped = True  # 标记发生工作空间裁剪
        return FallbackSafeStepResult(  # 返回单步 dry-run 结果
            step_index=step_index,  # 步序号
            accepted=True,  # 通过校验
            clipped=clipped,  # 是否发生裁剪
            sent=False,  # 降级桩永远不下发真实机器人指令
            reason="dry_run_stub",  # 标识来自降级桩
            target_right_pos=clamped_pos.tolist(),  # 转为 Python 列表便于序列化
            delta_norm_m=float(np.linalg.norm(clamped_pos - anchor_obs.right_pos)),  # 实际有效位移范数（米）
        )

    def execute_chunk(  # 按步循环校验整个动作块并生成报告
        self, chunk_input: FallbackActionChunkInput, k_exec: int = 10, hz: float = 10.0  # 输入块、最多执行步数与频率
    ) -> FallbackChunkExecutionReport:  # 返回块级执行报告
        steps_to_run = min(max(0, int(k_exec)), int(chunk_input.raw_chunk.shape[0]))  # 裁剪待执行步数至 [0, chunk_len]
        results: list[FallbackSafeStepResult] = []  # 收集单步结果
        executed = clipped = rejected = 0  # 初始化统计计数器
        stop_reason: str | None = None  # 初始化提前停止原因
        for i in range(steps_to_run):  # 逐帧执行校验
            if self.is_estopped:  # 循环前检查急停状态
                stop_reason = self._estop_reason or "estopped"  # 记录急停停止原因
                break  # 立即终止动作块
            if self.config.mode == FallbackExecutionMode.STEP_CONFIRM:  # 单步确认模式下请求操作员批准
                prompt = f"[STEP_CONFIRM] frame_seq={chunk_input.frame_seq} step={i}? [y/N]: "  # 构造确认提示词
                # 优先调用注入回调，否则读取终端输入
                approved = bool(self._confirm_fn(prompt)) if self._confirm_fn is not None else input(prompt).strip().lower() in ("y", "yes")
                if not approved:  # 操作员拒绝则停止后续步
                    rejected += 1  # 拒绝计数加一
                    stop_reason = "operator_declined"  # 记录人工拒执行原因
                    break  # 终止动作块
            res = self.validate_and_step(  # 校验当前步动作
                chunk_input.raw_chunk[i], chunk_input.anchor_obs,  # 当前步数组与锚定观测
                step_index=i, action_semantics=chunk_input.action_semantics, test_scale_m=chunk_input.test_scale_m,  # 透传元信息
            )
            results.append(res)  # 保存当前步结果
            if res.accepted:  # 通过校验时累加执行/裁剪计数
                executed += 1  # 执行计数加一
                if res.clipped:  # 若被限幅裁剪
                    clipped += 1  # 裁剪计数加一
            else:  # 校验拒绝时立即中止整个动作块
                rejected += 1  # 拒绝计数加一
                stop_reason = res.reason  # 记录拒绝原因
                break  # 终止动作块
            if hz > 0 and self.config.mode != FallbackExecutionMode.DRY_RUN:  # 非 dry-run 模式按目标频率休眠
                time.sleep(1.0 / hz)  # 等待一个控制周期（秒）
        return FallbackChunkExecutionReport(  # 汇总返回动作块执行报告
            frame_seq=chunk_input.frame_seq,  # 帧序号
            mode=self.config.mode.value,  # 模式字符串值
            executed_steps=executed,  # 通过步数
            clipped_steps=clipped,  # 裁剪步数
            rejected_steps=rejected,  # 拒绝步数
            estopped=self.is_estopped,  # 当前急停标志
            stop_reason=stop_reason,  # 停止原因
            step_results=results,  # 全步结果列表
        )

    def close(self) -> None:  # 释放资源占位接口（内存桩无外部句柄）
        return  # 直接返回


__all__ = [  # 显式导出降级桩公共类型
    "FallbackActionChunkInput",  # 降级动作块输入
    "FallbackChunkExecutionReport",  # 降级动作块报告
    "FallbackExecutionMode",  # 降级执行模式枚举
    "FallbackRobotObservation",  # 降级观测结构
    "FallbackSafeMotionExecutor",  # 降级安全执行器
    "FallbackSafeStepResult",  # 降级单步结果
    "FallbackSafetyConfig",  # 降级安全配置
]
