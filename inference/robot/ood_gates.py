"""机载纯判定门禁（健康检查契约、初始状态 OOD 与每帧响应动作契约校验）。"""

# 启用注解延迟求值，支持前向引用与联合类型语法
from __future__ import annotations

# 导入 dataclass 声明不可变门禁失败结构
from dataclasses import dataclass
# 导入 logging 输出非严格模式告警
import logging

# 导入 NumPy 标注状态向量类型
import numpy as np

# 导入客户端配置类型
from inference.robot.client_config import ClientConfig
# 导入合法 canonical 状态格式集合与分位数分布评估函数
from inference.robot.state_encoder import CANONICAL_STATE_FORMATS, evaluate_state_distribution
# 导入协议异常类型，用于响应契约失配时中断会话
from inference.shared.frame_header import ProtocolError
from inference.shared.response_codec import HealthResponse, InferResponse
from policy_contract import EXPECTED_ACTION_SEMANTICS

# 获取推理客户端命名空间日志器
_LOGGER = logging.getLogger("inference.client")


# 不可变的门禁拒绝结果容器，供上层客户端统一转译为 Fail-Closed 急停
@dataclass(frozen=True)
class GateFailure:  # 封装门禁拒绝原因、错误类型与排查详情
    """门禁拒绝原因（由客户端转成 Fail-Closed 急停）。"""

    reason: str  # 机器可读的简明拒绝原因与关键参数
    error_type: str  # 结构化错误类别名（用于日志与摘要归类）
    detail: str | None = None  # 可选的补充排查建议与上下文说明


# 预检服务端 /health 声明的动作语义、归一化统计、状态格式与分位数完整性
def check_health_contract(health: HealthResponse, config: ClientConfig) -> GateFailure | None:
    """预检 ``/health`` 契约：已标定 canonical 策略的状态格式、分位数可用性等；通过返回 ``None``。"""
    # 若服务端声明使用项目 20D canonical 动作语义，则执行严格标定与格式匹配检查
    if health.action_semantics == EXPECTED_ACTION_SEMANTICS:
        # 已标定的 canonical 策略必须具备归一化统计量且动作维度严格为 20
        if not health.has_norm_stats or health.action_dim != 20:
            # 拒绝未标定或维度不符的 canonical checkpoint，防止输出失真动作
            return GateFailure(
                # 拼装未标定策略拒绝原因
                reason=(
                    # 说明动作语义要求的归一化与维度前提
                    f"uncalibrated_canonical_policy: {EXPECTED_ACTION_SEMANTICS} requires has_norm_stats=True "
                    # 附带服务端实际返回字段便于排查
                    f"and action_dim=20 (got has_norm_stats={health.has_norm_stats}, action_dim={health.action_dim})"
                ),
                error_type="UncalibratedCanonicalPolicy",  # 标记为未标定 canonical 策略错误
            )
        # 未显式放行格式不一致时，校验客户端与 checkpoint 的 state_format 契约
        if not config.allow_state_format_mismatch:
            # 若服务端部署元数据声明了预期状态格式，则必须与客户端配置完全一致
            if health.expected_state_format is not None and config.state_format != health.expected_state_format:
                # 拒绝不匹配的状态格式，避免坐标系错误引发危险动作
                return GateFailure(
                    # 拼装状态格式失配原因
                    reason=(
                        # 提示 checkpoint 要求的状态格式参数
                        f"state_format_mismatch: checkpoint requires --state-format "
                        # 回显预期值与客户端当前值
                        f"{health.expected_state_format!r} (got {config.state_format!r})"
                    ),
                    error_type="StateFormatMismatch",  # 标记为状态格式失配错误
                    # 附带部署元数据冲突详细说明
                    detail=(
                        # 说明冲突来源为部署元数据 expected_state_format
                        f"Checkpoint deploy metadata declares expected_state_format="
                        # 说明与客户端 state_format 不一致
                        f"{health.expected_state_format!r}, which does not match client "
                        # 输出客户端当前状态格式值
                        f"state_format={config.state_format!r}."
                    ),
                )
            # 即使服务端未声明具体格式，也禁止向已标定 canonical 策略发送非 canonical（如基座系）状态
            if config.state_format not in CANONICAL_STATE_FORMATS:
                # 拒绝非法状态坐标系以防止严重 OOD 运动
                return GateFailure(
                    # 拼装要求 canonical 状态格式集合的拒绝原因
                    reason=(
                        # 指出已标定语义所需的格式约束
                        f"state_format_mismatch: calibrated {EXPECTED_ACTION_SEMANTICS} checkpoint requires "
                        # 列出合法格式元组与实际传入值
                        f"--state-format in {CANONICAL_STATE_FORMATS} (got {config.state_format!r})"
                    ),
                    error_type="StateFormatMismatch",  # 标记为状态格式失配错误
                    # 给出可选合法 --state-format 的修复指引
                    detail=(
                        # 警告基座系状态会导致严重 OOD 动作
                        f"Refusing to send base-frame state to a fine-tuned {EXPECTED_ACTION_SEMANTICS} "
                        # 提示默认推荐格式
                        "policy (would cause severe OOD motion). Pass --state-format "
                        # 提示 umi_ego 与 umi 默认采用的双手间 canonical 格式
                        "canonical_inter_hand_e_star_20d (default for umi_ego & umi), "
                        # 提示历史兼容与可选替代格式
                        "canonical_c_e_star_20d (legacy umi_ego), or canonical_init_e_star_20d (optional umi_ego)."
                    ),
                )

    # 运行已标定双手 20D 策略但仅启用单臂时发出告警（不阻断单臂联调）
    if (
        health.has_norm_stats  # 服务端具备归一化统计量
        and health.action_semantics == EXPECTED_ACTION_SEMANTICS  # 且为 20D canonical 语义
        and set(config.active_arms) != {"left", "right"}  # 但激活机械臂未同时包含左右双臂
    ):
        # 提示用户如需完整双臂执行请显式传入 --active-arms left,right
        _LOGGER.warning(
            # 告警模板说明当前仅部分臂生效
            "Running bimanual 20D %s policy with active_arms=%s (pass --active-arms left,right for full dual-arm execution).",
            EXPECTED_ACTION_SEMANTICS,  # 填入动作语义名
            config.active_arms,  # 填入当前激活臂元组
        )

    # 开启严格初始状态检查时，要求 /health 必须返回维度匹配的 q01/q99 分位数
    if config.strict_init_state:
        # 校验上下分位数非空且长度均等于服务端声明的期望状态维度
        if (
            health.state_q01 is None  # 缺少 1% 下分位数
            or health.state_q99 is None  # 或缺少 99% 上分位数
            or len(health.state_q01) != health.expected_state_dim  # 或 q01 维度不匹配
            or len(health.state_q99) != health.expected_state_dim  # 或 q99 维度不匹配
        ):
            # 拒绝启动，因为缺乏分位数无法执行严格 t=0 OOD 门禁
            return GateFailure(
                # 拼装缺失分位数的拒绝原因
                reason=(
                    # 说明严格模式依赖 q01/q99 字段
                    f"strict_init_state_missing_quantiles: --strict-init-state requires checkpoint "
                    # 注明需要匹配的 expected_state_dim
                    f"state_q01/state_q99 matching expected_state_dim={health.expected_state_dim} in GET /health."
                ),
                error_type="MissingStateQuantiles",  # 标记为缺失状态分位数错误
            )
    # 全部健康契约检查通过，返回 None 表示放行
    return None


# 校验 rollout 起始时刻 t=0 的观测状态是否落在训练分布分位数区间内
def check_initial_state(
    state: np.ndarray,  # t=0 编码后的观测状态向量
    health: HealthResponse,  # 已校验的 /health 响应（携带 q01/q99 分位数）
    *,  # 强制后续门禁策略以关键字参数传入
    strict: bool,  # 是否在缺分位数或 OOD 时直接抛错阻断
    ood_limit: float,  # 归一化分位数绝对值上限（|norm| > ood_limit 判为 OOD）
) -> None:
    """t=0 状态分布检查：严格模式下 OOD 或缺分位数直接抛 ``RuntimeError``，否则仅告警。"""
    # 判断分位数是否齐全且长度与当前状态向量维度一致
    has_valid_q = (
        health.state_q01 is not None  # 下分位数存在
        and health.state_q99 is not None  # 上分位数存在
        and len(health.state_q01) == int(state.shape[0])  # q01 长度等于状态维数
        and len(health.state_q99) == int(state.shape[0])  # q99 长度等于状态维数
    )
    # 严格模式下缺少有效分位数立即抛 RuntimeError 终止
    if strict and not has_valid_q:
        # 抛出缺少分位数异常
        raise RuntimeError(
            # 说明严格模式需要与状态维数匹配的 q01/q99
            "--strict-init-state requires checkpoint state_q01/state_q99 quantiles "
            # 附带实际 state_dim 方便排查
            f"matching state_dim={state.shape[0]} in GET /health."
        )
    # 非严格模式下缺少分位数则跳过分布检查直接返回
    if not has_valid_q:
        return  # 无分位数统计时仅放行
    # 类型收窄断言，确保静态检查器知晓 q01/q99 非空
    assert health.state_q01 is not None and health.state_q99 is not None
    # 根据 q01/q99 归一化评估每一维是否越出 ood_limit
    dist_eval = evaluate_state_distribution(state, health.state_q01, health.state_q99, ood_norm_limit=ood_limit)
    # 全部维度均在分布内时直接通过
    if dist_eval["in_distribution"]:
        return  # 初始状态分布健康
    # 将超限维度汇总为包含名称、实测值、归一化偏离与分位数区间的可读摘要
    ood_summary = ", ".join(
        # 逐维格式化 OOD 详情
        f"{d['name']}={d['value']} (norm={d['norm']:+.2f}, q01..q99=[{d['q01']},{d['q99']}])"
        # 遍历所有越界维度记录
        for d in dist_eval["ood_dims"]
    )
    if strict:
        raise RuntimeError(
            f"Initial observation.state OOD (|norm|>{ood_limit}): {ood_summary}. "
            "Check the robot's reset position and gripper openings before restarting."
        )
    _LOGGER.warning(
        "Initial t=0 observation.state has %d OOD dim(s) (|norm|>%.2f): %s",
        len(dist_eval["ood_dims"]),  # 填入越界维度总数
        ood_limit,  # 填入归一化判定阈值
        ood_summary,  # 填入逐维详情字符串
    )


# 校验每帧 /infer 响应是否仍与会话启动时批准的模型契约和服务端代际完全一致
def check_response_contract(infer_resp: InferResponse, health: HealthResponse, *, frame_seq: int) -> None:
    """每帧响应必须严格匹配会话批准的模型契约与服务端代际，否则抛 ``ProtocolError``。"""
    # 核对模型 ID、动作语义、归一化开关、chunk 形状及服务端代际 ID（防热切换或重启漂移）
    if (
        infer_resp.model_id != health.model_id  # 模型标识发生变化
        or infer_resp.action_semantics != health.action_semantics  # 或动作语义不一致
        or infer_resp.has_norm_stats != health.has_norm_stats  # 或归一化状态发生变化
        or tuple(infer_resp.chunk.shape) != (health.chunk_size, health.action_dim)  # 或输出 chunk 形状不匹配
        or (
            health.server_generation_id is not None  # 若 /health 声明了服务端代际号
            and infer_resp.server_generation_id != health.server_generation_id  # 则响应代际号必须严格相等
        )
    ):
        # 契约发生漂移立即抛出 ProtocolError 触发 Fail-Closed 急停
        raise ProtocolError(
            # 标注发生失配的帧序号
            f"model_contract_mismatch on frame_seq={frame_seq}: "
            # 打印会话启动时批准的模型 ID 与动作语义
            f"approved=({health.model_id!r}, {health.action_semantics!r}, "
            # 打印批准的归一化标志与期望 chunk 形状
            f"norm={health.has_norm_stats}, shape=({health.chunk_size},{health.action_dim}), "
            # 打印批准的服务端代际 ID
            f"gen={health.server_generation_id!r}) "
            # 打印本帧实际返回的模型 ID 与动作语义
            f"!= response=({infer_resp.model_id!r}, {infer_resp.action_semantics!r}, "
            # 打印本帧实际的归一化标志与 chunk 形状
            f"norm={infer_resp.has_norm_stats}, shape={tuple(infer_resp.chunk.shape)}, "
            # 打印本帧实际的服务端代际 ID
            f"gen={infer_resp.server_generation_id!r})"
        )


# 显式导出门禁失败结构及三个纯判定门禁函数
__all__ = [
    "GateFailure",  # 门禁拒绝数据类
    "check_health_contract",  # /health 契约预检门禁
    "check_initial_state",  # t=0 初始状态 OOD 门禁
    "check_response_contract",  # 每帧 /infer 响应契约门禁
]
