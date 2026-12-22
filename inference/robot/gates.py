"""会话门禁（纯判定，不做 I/O）：

- ``check_health_contract``：首条运动前核对 ``/health`` 声明的模型契约与客户端配置；
- ``check_initial_state``：t=0 ``observation.state`` 对照 checkpoint ``[q01, q99]`` 的分布检查；
- ``check_response_contract``：每帧响应必须与会话批准的模型契约、服务端代际严格一致。
"""

from __future__ import annotations

from dataclasses import dataclass
import logging

import numpy as np

from inference.robot.client_config import ClientConfig
from inference.robot.state_encoding import CANONICAL_STATE_FORMATS, evaluate_state_distribution
from inference.shared.protocol import HealthResponse, InferResponse, ProtocolError

_LOGGER = logging.getLogger("inference.client")


@dataclass(frozen=True)
class GateFailure:
    """门禁拒绝原因（由客户端转成 Fail-Closed 急停）。"""

    reason: str
    error_type: str
    detail: str | None = None


def check_health_contract(health: HealthResponse, config: ClientConfig) -> GateFailure | None:
    """预检 ``/health`` 契约：已标定 canonical 策略的状态格式、分位数可用性等；通过返回 ``None``。"""
    if health.action_semantics == "canonical_e_star_20d":
        if not health.has_norm_stats or health.action_dim != 20:
            return GateFailure(
                reason=(
                    f"uncalibrated_canonical_policy: canonical_e_star_20d requires has_norm_stats=True "
                    f"and action_dim=20 (got has_norm_stats={health.has_norm_stats}, action_dim={health.action_dim})"
                ),
                error_type="UncalibratedCanonicalPolicy",
            )
        if not config.allow_state_format_mismatch:
            if (
                health.expected_state_format is not None
                and config.state_format != health.expected_state_format
            ):
                return GateFailure(
                    reason=(
                        f"state_format_mismatch: checkpoint requires --state-format "
                        f"{health.expected_state_format!r} (got {config.state_format!r})"
                    ),
                    error_type="StateFormatMismatch",
                    detail=(
                        f"Checkpoint deploy metadata declares expected_state_format="
                        f"{health.expected_state_format!r}, which does not match client "
                        f"state_format={config.state_format!r}."
                    ),
                )
            if config.state_format not in CANONICAL_STATE_FORMATS:
                return GateFailure(
                    reason=(
                        f"state_format_mismatch: calibrated canonical_e_star_20d checkpoint requires "
                        f"--state-format in {CANONICAL_STATE_FORMATS} (got {config.state_format!r})"
                    ),
                    error_type="StateFormatMismatch",
                    detail=(
                        "Refusing to send base-frame state to a fine-tuned canonical_e_star_20d "
                        "policy (would cause severe OOD motion). Pass --state-format "
                        "canonical_c_e_star_20d (umi_ego) or canonical_inter_hand_e_star_20d (umi)."
                    ),
                )

    if (
        health.has_norm_stats
        and health.action_semantics == "canonical_e_star_20d"
        and set(config.active_arms) != {"left", "right"}
    ):
        _LOGGER.warning(
            "Running bimanual 20D canonical_e_star_20d policy with active_arms=%s "
            "(pass --active-arms left,right for full dual-arm execution).",
            config.active_arms,
        )

    # --strict-init-state 需要的分位数必须在任何实机预置运动之前确认可用
    if config.strict_init_state:
        if (
            health.state_q01 is None
            or health.state_q99 is None
            or len(health.state_q01) != health.expected_state_dim
            or len(health.state_q99) != health.expected_state_dim
        ):
            return GateFailure(
                reason=(
                    f"strict_init_state_missing_quantiles: --strict-init-state requires checkpoint "
                    f"state_q01/state_q99 matching expected_state_dim={health.expected_state_dim} in GET /health."
                ),
                error_type="MissingStateQuantiles",
            )
    return None


def check_initial_state(
    state: np.ndarray,
    health: HealthResponse,
    *,
    strict: bool,
    ood_limit: float,
) -> None:
    """t=0 状态分布检查：严格模式下 OOD 或缺分位数直接抛 ``RuntimeError``，否则仅告警。"""
    has_valid_q = (
        health.state_q01 is not None
        and health.state_q99 is not None
        and len(health.state_q01) == int(state.shape[0])
        and len(health.state_q99) == int(state.shape[0])
    )
    if strict and not has_valid_q:
        raise RuntimeError(
            "--strict-init-state requires checkpoint state_q01/state_q99 quantiles "
            f"matching state_dim={state.shape[0]} in GET /health."
        )
    if not has_valid_q:
        return
    assert health.state_q01 is not None and health.state_q99 is not None
    dist_eval = evaluate_state_distribution(
        state,
        health.state_q01,
        health.state_q99,
        ood_norm_limit=ood_limit,
    )
    if dist_eval["in_distribution"]:
        return
    ood_summary = ", ".join(
        f"{d['name']}={d['value']} (norm={d['norm']:+.2f}, q01..q99=[{d['q01']},{d['q99']}])"
        for d in dist_eval["ood_dims"]
    )
    if strict:
        raise RuntimeError(
            f"Initial observation.state OOD (|norm|>{ood_limit}): "
            f"{ood_summary}. Run with --pre-pose umi_ego_ready."
        )
    _LOGGER.warning(
        "Initial t=0 observation.state has %d OOD dim(s) (|norm|>%.2f): %s | "
        "Recommend passing --pre-pose umi_ego_ready before rollout.",
        len(dist_eval["ood_dims"]),
        ood_limit,
        ood_summary,
    )


def check_response_contract(infer_resp: InferResponse, health: HealthResponse, *, frame_seq: int) -> None:
    """每帧响应都必须绑定会话批准的模型契约与服务端代际，否则抛 ``ProtocolError``（P0-05 / P0-08）。"""
    if (
        infer_resp.model_id != health.model_id
        or infer_resp.action_semantics != health.action_semantics
        or infer_resp.has_norm_stats != health.has_norm_stats
        or tuple(infer_resp.chunk.shape) != (health.chunk_size, health.action_dim)
        or (
            health.server_generation_id is not None
            and infer_resp.server_generation_id != health.server_generation_id
        )
    ):
        raise ProtocolError(
            f"model_contract_mismatch on frame_seq={frame_seq}: "
            f"approved=({health.model_id!r}, {health.action_semantics!r}, "
            f"norm={health.has_norm_stats}, shape=({health.chunk_size},{health.action_dim}), "
            f"gen={health.server_generation_id!r}) "
            f"!= response=({infer_resp.model_id!r}, {infer_resp.action_semantics!r}, "
            f"norm={infer_resp.has_norm_stats}, shape={tuple(infer_resp.chunk.shape)}, "
            f"gen={infer_resp.server_generation_id!r})"
        )
