#!/usr/bin/env python3
"""``inference`` 可交互终端诊断工具：双端 YAML 超参对账、Checkpoint 部署契约核查、C2 二进制协议与 MockEngine 压测及在线 /health 探测。"""

from __future__ import annotations

import argparse
import builtins
from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import sys
import time
from typing import Callable, Literal, Sequence

import numpy as np

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from inference.configs.loader import (
    DEFAULT_ROBOT_CONFIG_PATH,
    DEFAULT_WORKSTATION_CONFIG_PATH,
)
from inference.robot.client import parse_client_args
from inference.robot.http_transport import C2HttpTransport
from inference.shared import (
    CAMERA_NAMES,
    DEFAULT_TOKEN_ENV,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PROTOCOL_VERSION,
    VALID_IMAGE_ENCODINGS,
    ImageEncoding,
    InferRequest,
    InferResponse,
    decode_infer_request,
    decode_infer_response,
    encode_infer_request,
    encode_infer_response,
    verify_bearer_token,
)
from inference.workstation.checkpoint_validator import (
    DEFAULT_PI05_BASE_CHECKPOINT,
    checkpoint_metadata_matches_contract,
    inspect_processor_has_step,
    load_deploy_metadata,
    resolve_camera_feature_map,
)
from inference.workstation.mock_engine import MockPI05Engine
from inference.workstation.server import parse_server_args
from policy_contract import (
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)
from se3_math import rot6d_col_major_to_rotmat, so3_orthogonality_metrics

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]

_EXP_ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)


@dataclass(frozen=True)
class SelfCheckItem:
    name: str
    status: Literal["PASS", "FAIL", "SKIP"]
    detail: str


def _clean_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].strip()
    return s


def format_banner() -> str:
    return "\n".join(
        [
            "=" * 86,
            "  Inference C2 双端推理协议、配置对账与连通性交互诊断工具 (工作站离线)",
            f"  协议版本 / 图像规格 : {PROTOCOL_VERSION} | 3x({IMAGE_HEIGHT}x{IMAGE_WIDTH}x{IMAGE_CHANNELS}) uint8 | 编码={list(VALID_IMAGE_ENCODINGS)}",
            f"  工作站默认配置      : {DEFAULT_WORKSTATION_CONFIG_PATH}",
            f"  AutoLife 310 配置   : {DEFAULT_ROBOT_CONFIG_PATH}",
            f"  鉴权环境变量        : {DEFAULT_TOKEN_ENV} (已设置={bool(os.environ.get(DEFAULT_TOKEN_ENV))})",
            "=" * 86,
        ]
    )


def inspect_dual_configs(
    ws_cfg: Path = DEFAULT_WORKSTATION_CONFIG_PATH,
    rb_cfg: Path = DEFAULT_ROBOT_CONFIG_PATH,
) -> str:
    ws_args, _ = parse_server_args(["--config", str(ws_cfg), "--token", "cfg_audit_token"])
    rb_args, _ = parse_client_args(["--config", str(rb_cfg), "--token", "cfg_audit_token"])
    return "\n".join(
        [
            "\n[双端受管 YAML 配置严格解析与契约对账]",
            f"  工作站服务端 ({ws_cfg.name}):",
            f"    bind={ws_args.host}:{ws_args.port} | device={ws_args.device} | dtype={ws_args.dtype} | denoise_steps={ws_args.num_inference_steps}",
            f"    checkpoint={ws_args.checkpoint}",
            f"  机器人客户端 ({rb_cfg.name}):",
            f"    server_url={rb_args.server_url} | mode={rb_args.mode} | encoding={rb_args.image_encoding}",
            f"    state_format={rb_args.state_format} | virtual_camera={rb_args.virtual_camera}",
            f"    AutoLife 桌面标定 = {rb_args.table_calibration or '待指定 --table-calibration'}",
            f"    k_exec={rb_args.k_exec} @ {rb_args.hz} Hz | max_step={rb_args.max_step_m * 1000.0:.1f} mm / {rb_args.max_rot_deg:.1f}°",
        ]
    )


def inspect_checkpoint_dir(ckpt_dir: Path) -> str:
    resolved = ckpt_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Checkpoint 目录不存在: {resolved}")
    weights = resolved / "model.safetensors"
    w_desc = f"存在 ({weights.stat().st_size / (1024 ** 2):.1f} MiB)" if weights.is_file() else "缺失!"
    deploy_meta, state_fmt, cal_fp = load_deploy_metadata(resolved)
    has_pre = (resolved / "policy_preprocessor.json").is_file()
    has_post = (resolved / "policy_postprocessor.json").is_file()
    has_rel = inspect_processor_has_step(resolved, "policy_preprocessor.json", "relative_actions_processor")

    lines = [
        f"\n[Checkpoint 目录静态契约审计: {resolved}]",
        f"  model.safetensors      : {w_desc}",
        f"  前后处理器 JSON        : preprocessor={has_pre}, postprocessor={has_post} (含相对动作步={has_rel})",
        f"  期望状态格式 / 指纹    : state_format={state_fmt} | calibration_fingerprint={cal_fp}",
    ]
    if deploy_meta is None:
        lines.append("  autolife_deploy_meta   : 未找到 (仅可作为未标定基座测试，禁止 canonical_e_star_20d 真机部署)")
    else:
        contract_ok = checkpoint_metadata_matches_contract(deploy_meta)
        lines.append(
            f"  20D 部署契约校验       : {'PASS' if contract_ok else 'FAIL'} "
            f"(mode={deploy_meta.get('mode')}, unit={deploy_meta.get('gripper_unit')}, semantics={deploy_meta.get('action_semantics')})"
        )
    return "\n".join(lines)


def run_c2_mock_roundtrip_benchmark(encoding: ImageEncoding = "raw_rgb224") -> dict[str, object]:
    rng = np.random.default_rng(42)
    imgs = {
        cam: rng.integers(0, 256, size=(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
        for cam in CAMERA_NAMES
    }
    state = np.zeros(20, dtype=np.float32)
    state[3], state[7] = 1.0, 1.0
    state[13], state[17] = 1.0, 1.0
    state[9], state[19] = 0.045, 0.045
    now_ns = time.time_ns()

    req = InferRequest(
        request_id="cli_bench_0001",
        frame_seq=1,
        client_ts_ns=now_ns,
        image_encoding=encoding,
        task="pick up the object",
        state=state,
        images=imgs,
    )
    t0 = time.perf_counter()
    wire_req = encode_infer_request(req)
    dec_req = decode_infer_request(wire_req)
    codec_req_ms = (time.perf_counter() - t0) * 1000.0

    engine = MockPI05Engine(
        chunk_size=50,
        action_dim=20,
        expected_state_dim=20,
        has_norm_stats=True,
        action_semantics="canonical_e_star_20d",
        latency_ms=0.0,
    )
    engine.warmup()
    out = engine.infer(dec_req)

    resp = InferResponse(
        request_id=dec_req.request_id,
        frame_seq=dec_req.frame_seq,
        server_ts_ns=time.time_ns(),
        chunk=out.chunk,
        infer_ms=out.infer_ms,
        decode_ms=dec_req.decode_ms,
        has_norm_stats=engine.has_norm_stats,
        action_semantics=engine.action_semantics,
        model_id=engine.model_id,
        device=engine.device,
        dtype=engine.dtype,
    )
    wire_resp = encode_infer_response(resp)
    dec_resp = decode_infer_response(wire_resp, expected_request_id=req.request_id, expected_frame_seq=req.frame_seq)

    R0 = rot6d_col_major_to_rotmat(dec_resp.chunk[0, 3:9])
    ortho_err = float(so3_orthogonality_metrics(R0)["orthogonality_fro_err"])
    return {
        "encoding": encoding,
        "request_bytes": len(wire_req),
        "response_bytes": len(wire_resp),
        "codec_req_ms": round(codec_req_ms, 3),
        "chunk_shape": list(dec_resp.chunk.shape),
        "rot6d_ortho_err": ortho_err,
        "left_gripper_m": float(dec_resp.chunk[0, 9]),
    }


def run_offline_self_checks() -> tuple[bool, list[SelfCheckItem]]:
    items: list[SelfCheckItem] = []

    # 1. 双端受管 YAML 配置零未知键加载
    ws_args, _ = parse_server_args(["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH), "--token", "t_self"])
    rb_args, _ = parse_client_args(["--config", str(DEFAULT_ROBOT_CONFIG_PATH), "--token", "t_self"])
    cfg_ok = ws_args.port > 0 and rb_args.k_exec > 0 and rb_args.hz > 0.0
    items.append(
        SelfCheckItem(
            "工作站与 310 双端受管 YAML 超参严格白名单加载",
            "PASS" if cfg_ok else "FAIL",
            f"server_port={ws_args.port}, client_mode={rb_args.mode}, state_fmt={rb_args.state_format}",
        )
    )

    # 2. C2 二进制信封 raw_rgb224 编解码 + MockPI05Engine 20D 往返
    bench = run_c2_mock_roundtrip_benchmark("raw_rgb224")
    c2_ok = (
        bench["chunk_shape"] == [50, 20]
        and float(bench["rot6d_ortho_err"]) < 1e-6  # type: ignore[arg-type]
        and abs(float(bench["left_gripper_m"]) - 0.045) < 1e-6  # type: ignore[arg-type]
    )
    items.append(
        SelfCheckItem(
            "C2 二进制协议无 pickle 帧往返 + MockPI05Engine 20D 动作校验",
            "PASS" if c2_ok else "FAIL",
            f"req={bench['request_bytes']}B, resp={bench['response_bytes']}B, chunk={bench['chunk_shape']}",
        )
    )

    # 3. Bearer 常量时间鉴权正反例校验
    auth_ok = verify_bearer_token("Bearer secret_123", "secret_123") and (
        not verify_bearer_token("Bearer wrong_token", "secret_123")
    ) and (not verify_bearer_token(None, "secret_123"))
    items.append(
        SelfCheckItem(
            "Bearer Token 常量时间鉴权正反例拦截",
            "PASS" if auth_ok else "FAIL",
            f"合法令牌放行且伪造/缺失令牌拦截={auth_ok}",
        )
    )

    # 4. 协议三路相机特征映射与 empty_camera 剔除
    fmap = resolve_camera_feature_map(
        [HEAD_CAM_KEY, LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY, "observation.images.empty_camera_0"]
    )
    cam_ok = set(fmap.keys()) == set(CAMERA_NAMES) and all("empty_camera" not in v for v in fmap.values())
    items.append(
        SelfCheckItem(
            "三路相机特征键自动映射与 empty_camera 占位剔除",
            "PASS" if cam_ok else "FAIL",
            f"resolved_keys={list(fmap.keys())}",
        )
    )

    all_ok = all(it.status != "FAIL" for it in items)
    return all_ok, items


def format_self_check_report(all_ok: bool, items: Sequence[SelfCheckItem]) -> str:
    verdict = "PASS" if all_ok else "FAIL"
    lines = [f"\n=== Inference 离线自检报告 [{verdict}] ==="]
    for it in items:
        lines.append(f"  [{it.status:4s}] {it.name}: {it.detail}")
    return "\n".join(lines)


def run_interactive_session(
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    output_fn(format_banner())
    while True:
        output_fn(
            "\n请选择双端推理诊断操作:\n"
            "  1) 核验工作站与 AutoLife 310 双端 YAML 超参配置契约\n"
            "  2) 静态审计本地 Checkpoint 权重、处理器与 autolife_deploy_meta.json\n"
            "  3) 运行 C2 二进制协议帧编解码 + MockPI05Engine 本地零网络往返压测\n"
            "  4) 在线探测工作站推理服务端 (/health 健康检查与可选单帧 /infer RTT 测量)\n"
            "  5) 生成双端启动命令 (工作站 Server + 310 Client dry_run / step_confirm / closed_loop_safe)\n"
            "  6) 运行离线确定性自检\n"
            "  0) 退出 (0 / q)"
        )
        try:
            choice = input_fn("请输入选项 [0-6]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Inference 交互诊断工具。")
            return 0

        if choice in ("0", "q", "quit", "exit"):
            output_fn("已退出 Inference 交互诊断工具。")
            return 0
        try:
            if choice == "1":
                output_fn(inspect_dual_configs())
            elif choice == "2":
                ckpt_in = _clean_path(
                    input_fn(f"请输入 Checkpoint 目录 [默认 {DEFAULT_PI05_BASE_CHECKPOINT}]: ")
                )
                target = Path(ckpt_in) if ckpt_in else Path(DEFAULT_PI05_BASE_CHECKPOINT)
                output_fn(inspect_checkpoint_dir(target))
            elif choice == "3":
                enc_in = input_fn("选择图像编码 (1=raw_rgb224, 2=jpeg_q90) [默认 1]: ").strip() or "1"
                enc: ImageEncoding = "jpeg_q90" if enc_in in ("2", "jpeg_q90") else "raw_rgb224"
                res = run_c2_mock_roundtrip_benchmark(enc)
                output_fn(
                    f"  [C2 往返通过] encoding={res['encoding']} | 上行={res['request_bytes']} B | "
                    f"下行={res['response_bytes']} B | 请求编解码={res['codec_req_ms']} ms | "
                    f"chunk={res['chunk_shape']} | rot6d正交误差={res['rot6d_ortho_err']:.2e}"
                )
            elif choice == "4":
                url = input_fn("服务端 URL [默认 http://127.0.0.1:8080]: ").strip() or "http://127.0.0.1:8080"
                env_tok = os.environ.get(DEFAULT_TOKEN_ENV, "")
                tok = input_fn(f"Bearer Token [回车使用环境变量 {DEFAULT_TOKEN_ENV}]: ").strip() or env_tok
                if not tok:
                    output_fn("  Token 为空，请提供有效 Bearer Token。")
                    continue
                transport = C2HttpTransport(server_url=url, token=tok)
                try:
                    h = transport.check_health()
                    output_fn(
                        f"  [/health OK] model={h.model_id} | device={h.device} ({h.dtype}) | "
                        f"chunk=({h.chunk_size}, {h.action_dim}) | semantics={h.action_semantics} | "
                        f"norm_stats={h.has_norm_stats} | state_fmt={h.expected_state_format}"
                    )
                    do_inf = input_fn("是否发送 1 帧合成观测测量 /infer 端到端 RTT？[y/N]: ").strip().lower()
                    if do_inf in ("y", "yes"):
                        imgs = {
                            cam: np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
                            for cam in CAMERA_NAMES
                        }
                        st = np.zeros(h.expected_state_dim, dtype=np.float32)
                        if h.expected_state_dim == 20:
                            st[3], st[7], st[13], st[17] = 1.0, 1.0, 1.0, 1.0
                        req = InferRequest(
                            request_id="cli_live_probe",
                            frame_seq=0,
                            client_ts_ns=time.time_ns(),
                            image_encoding="raw_rgb224",
                            task="probe latency",
                            state=st,
                            images=imgs,
                        )
                        resp, rtt_ms, nbytes = transport.request_inference(req)
                        output_fn(
                            f"  [/infer OK] RTT={rtt_ms:.2f} ms | infer_ms={resp.infer_ms:.2f} ms | "
                            f"上行={nbytes} B | chunk={list(resp.chunk.shape)}"
                        )
                finally:
                    transport.close()
            elif choice == "5":
                ckpt_in = _clean_path(input_fn("工作站 Checkpoint 路径 [回车使用 config/workstation_pi05.yaml 默认值]: "))
                mode_raw = (
                    input_fn("310 客户端安全模式 (1/dry_run, 2/step_confirm, 3/closed_loop_safe) [默认 dry_run]: ")
                    .strip()
                    .lower()
                    or "dry_run"
                )
                mode_map = {
                    "1": "dry_run",
                    "dry_run": "dry_run",
                    "2": "step_confirm",
                    "step_confirm": "step_confirm",
                    "3": "closed_loop_safe",
                    "closed_loop_safe": "closed_loop_safe",
                }
                if mode_raw not in mode_map:
                    raise ValueError(
                        f"不支持的客户端安全模式 {mode_raw!r}，可选 dry_run / step_confirm / closed_loop_safe。"
                    )
                mode_in = mode_map[mode_raw]
                table = input_fn("310 本机的桌面标定 JSON/YAML 路径（回车使用机器人配置）: ").strip()
                srv_cmd = [
                    sys.executable,
                    str(_EXP_ROOT / "policy" / "inference" / "workstation" / "server.py"),
                    "--config",
                    str(DEFAULT_WORKSTATION_CONFIG_PATH),
                ]
                if ckpt_in:
                    srv_cmd.extend(["--checkpoint", ckpt_in])
                cli_cmd = [
                    "python3",
                    "inference/robot/client.py",
                    "--config",
                    "config/robot_autolife_umi_ego.yaml",
                    "--mode",
                    mode_in,
                ]
                if table:
                    cli_cmd.extend(["--table-calibration", table])
                else:
                    output_fn("  请确认 310 的 rollout.table_calibration 已配置，否则客户端将拒绝启动。")
                output_fn(
                    f"\n  [1. 工作站推理服务端 (先 export {DEFAULT_TOKEN_ENV}=<随机令牌>)]\n    "
                    + " ".join(shlex.quote(x) for x in srv_cmd)
                    + f"\n  [2. AutoLife 310 机载客户端 (同样 export {DEFAULT_TOKEN_ENV}=<相同令牌>)]\n    "
                    + " ".join(shlex.quote(x) for x in cli_cmd)
                )
            elif choice == "6":
                ok, items = run_offline_self_checks()
                output_fn(format_self_check_report(ok, items))
            else:
                output_fn("无效选项，请输入 0-6。")
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Inference 交互诊断工具。")
            return 0
        except Exception as exc:
            output_fn(f"  执行出错: {type(exc).__name__}: {exc}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive C2 protocol, config contract, and live server diagnostic CLI for inference/."
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run fast zero-GPU C2 wire protocol, config whitelist, and mock engine self-checks.",
    )
    parser.add_argument(
        "--inspect-configs",
        action="store_true",
        help="Validate and display workstation and robot managed YAML inference configs, then exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.self_check or args.inspect_configs:
            print(format_banner())
            rc = 0
            if args.inspect_configs:
                print(inspect_dual_configs())
            if args.self_check:
                ok, items = run_offline_self_checks()
                print(format_self_check_report(ok, items))
                if not ok:
                    rc = 1
            return rc
        return run_interactive_session()
    except (KeyboardInterrupt, EOFError):
        print("\n已中断并退出。")
        return 130


__all__ = [
    "SelfCheckItem",
    "build_arg_parser",
    "format_banner",
    "format_self_check_report",
    "inspect_checkpoint_dir",
    "inspect_dual_configs",
    "main",
    "run_c2_mock_roundtrip_benchmark",
    "run_interactive_session",
    "run_offline_self_checks",
]


if __name__ == "__main__":
    raise SystemExit(main())
