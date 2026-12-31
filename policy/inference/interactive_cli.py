#!/usr/bin/env python3
"""``inference`` 可交互终端诊断工具：双端 YAML 超参对账、Checkpoint 部署契约核查、C2 二进制协议与 MockEngine 压测及在线 /health 探测。"""

from __future__ import annotations

import argparse
import builtins
from dataclasses import dataclass, replace
import os
from pathlib import Path
import shlex
import subprocess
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

from device_connect import (
    DEFAULT_ROBOT_DIR,
    DEFAULT_ROBOT_HOST,
    DEFAULT_ROBOT_PYTHON,
    format_preflight_report,
    run_autolife_preflight,
)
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
from policy_contract import (
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)
from se3_math import rot6d_col_major_to_rotmat, so3_orthogonality_metrics

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]
CommandRunnerFn = Callable[[Sequence[str]], int]

_EXP_ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)
DEFAULT_ROLLOUT_SCRIPT_PATH = _EXP_ROOT / "scripts" / "launch_real_rollout.sh"
_ROLLOUT_TABLE_BY_HOST = {DEFAULT_ROBOT_HOST: "table_calib/autolife_table.json"}
_DEFAULT_ROLLOUT_CHECKPOINT = (
    _EXP_ROOT / "artifacts" / "train" / "pi05_b3_rec_30ep_vc_3k" / "checkpoints" / "003000" / "pretrained_model"
)


@dataclass(frozen=True)
class LiveRolloutParams:
    """真机实时推理向导会话参数（与 ``scripts/launch_real_rollout.sh`` 一一对应）。"""

    checkpoint: str
    device: str = "cuda:1"
    port: int = 18080
    workstation_ip: str = "10.1.179.3"
    robot_host: str = DEFAULT_ROBOT_HOST
    table_calibration: str = ""
    steps: str = ""
    k_exec: str = ""
    hz: str = ""
    image_encoding: ImageEncoding = "jpeg_q90"
    use_virtual_camera: bool = True
    task_override: str = ""


def _discover_default_checkpoint() -> str:
    env_ckpt = os.environ.get("PI05_CHECKPOINT", "").strip()
    if env_ckpt:
        return env_ckpt
    train_artifacts = _EXP_ROOT / "artifacts" / "train"
    if train_artifacts.is_dir():
        candidates = sorted(
            (p for p in train_artifacts.glob("*/checkpoints/*/pretrained_model") if (p / "model.safetensors").is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return str(candidates[0])
    return str(_DEFAULT_ROLLOUT_CHECKPOINT)


def make_default_rollout_params() -> LiveRolloutParams:
    robot_host = os.environ.get("ROBOT_HOST", "").strip() or DEFAULT_ROBOT_HOST
    raw_enc = os.environ.get("PI05_IMAGE_ENCODING", "jpeg_q90").strip()
    enc: ImageEncoding = "raw_rgb224" if raw_enc == "raw_rgb224" else "jpeg_q90"
    raw_port = os.environ.get("PI05_PORT", "18080").strip() or "18080"
    try:
        port = int(raw_port)
    except ValueError:
        port = 18080
    return LiveRolloutParams(
        checkpoint=_discover_default_checkpoint(),
        device=os.environ.get("PI05_DEVICE", "cuda:1").strip() or "cuda:1",
        port=port if port > 0 else 18080,
        workstation_ip=os.environ.get("WORKSTATION_IP", "10.1.179.3").strip() or "10.1.179.3",
        robot_host=robot_host,
        table_calibration=os.environ.get("ROBOT_TABLE", "").strip() or _ROLLOUT_TABLE_BY_HOST.get(robot_host, ""),
        image_encoding=enc,
    )


def _default_foreground_runner(cmd: Sequence[str]) -> int:
    """前台直连当前 TTY 运行子进程；收到 Ctrl-C 时等待子进程完成急停收尾后再返回菜单。"""
    proc = subprocess.Popen(list(cmd))
    while True:
        try:
            return int(proc.wait())
        except KeyboardInterrupt:
            continue


def build_rollout_script_command(
    subcmd: Literal["sync", "health", "server", "dry", "step", "run"],
    params: LiveRolloutParams,
    *,
    script_path: Path = DEFAULT_ROLLOUT_SCRIPT_PATH,
) -> list[str]:
    """按向导参数构造 ``bash scripts/launch_real_rollout.sh ...`` 命令列表。"""
    cmd: list[str] = ["bash", str(script_path), subcmd]
    if subcmd == "sync":
        cmd.extend(["--robot-host", params.robot_host])
        return cmd
    if subcmd == "health":
        cmd.extend(["--port", str(params.port)])
        return cmd
    if subcmd == "server":
        cmd.extend(
            [
                "--checkpoint",
                params.checkpoint,
                "--device",
                params.device,
                "--port",
                str(params.port),
            ]
        )
        return cmd

    cmd.extend(
        [
            "--workstation-ip",
            params.workstation_ip,
            "--port",
            str(params.port),
            "--robot-host",
            params.robot_host,
            "--image-encoding",
            params.image_encoding,
        ]
    )
    if params.table_calibration:
        cmd.extend(["--table-calibration", params.table_calibration])
    if params.steps:
        cmd.extend(["--steps", params.steps])
    if params.k_exec:
        cmd.extend(["--k-exec", params.k_exec])
    if params.hz:
        cmd.extend(["--hz", params.hz])

    extra: list[str] = []
    if not params.use_virtual_camera:
        extra.append("--no-virtual-camera")
    if params.task_override:
        extra.extend(["--task", params.task_override])
    if extra:
        cmd.extend(["--", *extra])
    return cmd


def format_rollout_command_pair(
    params: LiveRolloutParams,
    *,
    script_path: Path = DEFAULT_ROLLOUT_SCRIPT_PATH,
) -> str:
    """格式化双终端真机启动命令（供复制留档或核对）。"""
    q = lambda argv: " ".join(shlex.quote(x) for x in argv)
    return "\n".join(
        [
            "\n[当前参数对应的双终端命令]",
            "  0. 同步最新机载代码到 310:",
            f"     {q(build_rollout_script_command('sync', params, script_path=script_path))}",
            "  1. 终端 1（工作站常驻 GPU 推理服务）:",
            f"     {q(build_rollout_script_command('server', params, script_path=script_path))}",
            "  2. 终端 2（按顺序渐进驱动 AutoLife 310 真机）:",
            f"     {q(build_rollout_script_command('dry', params, script_path=script_path))}",
            f"     {q(build_rollout_script_command('step', params, script_path=script_path))}",
            f"     {q(build_rollout_script_command('run', params, script_path=script_path))}",
        ]
    )


def _format_rollout_wizard_card(params: LiveRolloutParams) -> str:
    ckpt_ok = Path(params.checkpoint).expanduser().is_dir()
    ckpt_tag = "目录存在" if ckpt_ok else "目录未找到（请先按 c 修改）"
    table_desc = params.table_calibration or "未填写（启动 dry/step/run 时会提示填写 310 本机标定路径）"
    steps_desc = params.steps if params.steps else "默认 (dry=2 / step=3 / run=40，填 0 持续运行)"
    k_desc = params.k_exec if params.k_exec else "默认 (8)"
    hz_desc = params.hz if params.hz else "默认 (step=0.5 / run=10.0)"
    vc_desc = "开启" if params.use_virtual_camera else "关闭 (--no-virtual-camera)"
    task_desc = params.task_override if params.task_override else "使用 robot_autolife_umi_ego.yaml 默认值"
    return "\n".join(
        [
            "\n" + "=" * 86,
            "  真机实时推理启动向导（前台直连终端，支持按键确认与 Ctrl-C 立即急停）",
            "  双终端用法：开两个终端都进本向导 —— 终端 1 选 [2] 跑显卡服务；终端 2 依次选 [1]→[3]→[4]→[5]",
            "-" * 86,
            f"  模型权重 (--checkpoint)     : {params.checkpoint} [{ckpt_tag}]",
            f"  工作站显卡 / 端口 / 本机 IP : {params.device} | port={params.port} | workstation_ip={params.workstation_ip}",
            f"  机器人 SSH 地址             : {params.robot_host}",
            f"  310 本机桌面标定路径        : {table_desc}",
            "  标准配置下 dry 和 run 默认启用 RTC，step 保持逐拍确认。首块无前缀，后续查看 rtc_applied。",
            f"  步数 / 每块执行步 / 频率    : steps={steps_desc} | k_exec={k_desc} | hz={hz_desc}",
            f"  图像传输 / 虚拟相机 / 任务  : {params.image_encoding} | 虚拟相机={vc_desc} | task={task_desc}",
            "=" * 86,
        ]
    )


def _prompt_edit_rollout_params(
    params: LiveRolloutParams,
    *,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> LiveRolloutParams:
    output_fn("\n[修改真机推理参数（直接按回车保持当前值；输入 - 可清空可选覆盖项）]")
    ckpt_in = _clean_path(input_fn(f"  1. 工作站微调权重目录 [{params.checkpoint}]: "))
    dev_in = input_fn(f"  2. 工作站显卡 (如 cuda:0 / cuda:1) [{params.device}]: ").strip()
    port_in = input_fn(f"  3. 工作站推理端口 [{params.port}]: ").strip()
    ws_ip_in = input_fn(f"  4. 工作站局域网 IP（供 310 访问）[{params.workstation_ip}]: ").strip()
    robot_host = input_fn(f"  5. 310 机器人 SSH 地址 [{params.robot_host}]: ").strip() or params.robot_host
    table = params.table_calibration if robot_host == params.robot_host else _ROLLOUT_TABLE_BY_HOST.get(robot_host, "")
    tbl_in = _clean_path(
        input_fn(f"  6. 310 本机桌面标定路径（填 - 清空）[{table or '未设置'}]: ")
    )
    enc_in = input_fn(
        f"  7. 图像传输编码 (1=jpeg_q90 省带宽, 2=raw_rgb224 无损) [{params.image_encoding}]: "
    ).strip()
    vc_in = input_fn(
        f"  8. 是否启用虚拟相机重映射 (y=开启, n=旧权重关闭) [{'y' if params.use_virtual_camera else 'n'}]: "
    ).strip().lower()
    steps_in = input_fn(
        f"  9. 覆盖总 chunk 步数（填 0 持续运行，填 - 恢复默认）[{params.steps or '默认'}]: "
    ).strip()
    k_in = input_fn(f" 10. 覆盖每块执行步数 k_exec（填 - 恢复默认 8）[{params.k_exec or '默认'}]: ").strip()
    hz_in = input_fn(f" 11. 覆盖控制频率 Hz（填 - 恢复默认）[{params.hz or '默认'}]: ").strip()
    task_in = input_fn(
        f" 12. 覆盖英文任务提示词 task（填 - 恢复 YAML 默认）[{params.task_override or 'YAML默认'}]: "
    ).strip()

    new_port = params.port
    if port_in:
        parsed_port = int(port_in)
        if parsed_port <= 0 or parsed_port > 65535:
            raise ValueError(f"端口号必须在 1..65535 之间，收到: {port_in!r}")
        new_port = parsed_port

    new_enc: ImageEncoding = params.image_encoding
    if enc_in:
        enc_map: dict[str, ImageEncoding] = {
            "1": "jpeg_q90",
            "jpeg_q90": "jpeg_q90",
            "2": "raw_rgb224",
            "raw_rgb224": "raw_rgb224",
        }
        if enc_in not in enc_map:
            raise ValueError(f"不支持的图像编码 {enc_in!r}，请输入 1 (jpeg_q90) 或 2 (raw_rgb224)。")
        new_enc = enc_map[enc_in]

    new_vc = params.use_virtual_camera
    if vc_in in ("y", "yes", "1", "true"):
        new_vc = True
    elif vc_in in ("n", "no", "0", "false"):
        new_vc = False
    elif vc_in:
        raise ValueError(f"虚拟相机开关请输入 y 或 n，收到: {vc_in!r}")

    def _opt_field(raw_val: str, cur_val: str, validator: Callable[[str], None] | None = None) -> str:
        if raw_val == "-":
            return ""
        if not raw_val:
            return cur_val
        if validator is not None:
            validator(raw_val)
        return raw_val

    def _check_int(s: str) -> None:
        int(s)

    def _check_pos_int(s: str) -> None:
        if int(s) <= 0:
            raise ValueError("k_exec 必须为正整数")

    def _check_pos_float(s: str) -> None:
        if float(s) <= 0.0:
            raise ValueError("hz 必须大于 0")

    return replace(
        params,
        checkpoint=ckpt_in or params.checkpoint,
        device=dev_in or params.device,
        port=new_port,
        workstation_ip=ws_ip_in or params.workstation_ip,
        robot_host=robot_host,
        table_calibration=_opt_field(tbl_in, table),
        image_encoding=new_enc,
        use_virtual_camera=new_vc,
        steps=_opt_field(steps_in, params.steps, _check_int),
        k_exec=_opt_field(k_in, params.k_exec, _check_pos_int),
        hz=_opt_field(hz_in, params.hz, _check_pos_float),
        task_override=_opt_field(task_in, params.task_override),
    )


def run_live_rollout_wizard(
    *,
    initial_params: LiveRolloutParams | None = None,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
    run_cmd_fn: CommandRunnerFn = _default_foreground_runner,
    ssh_runner_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> int:
    """运行真机实时推理交互向导（配置参数、上机前体检、前台调用 ``launch_real_rollout.sh``）。"""
    params = initial_params if initial_params is not None else make_default_rollout_params()

    while True:
        output_fn(_format_rollout_wizard_card(params))
        output_fn(
            "请选择真机推理操作:\n"
            "  c) 修改参数（权重目录、310 桌面标定、显卡、端口、工作站 IP、步数与频率）\n"
            "  p) 上机前一键体检（检查本地权重契约 + 工作站服务 /health + 可选 310 SSH 预检）\n"
            "  1) [同步代码] 将最新机载最小运行时同步到 AutoLife 310 (sync)\n"
            "  2) [终端 1 用] 在当前终端启动工作站 GPU 推理服务 (server，常驻运行，Ctrl-C 停服)\n"
            "  3) [终端 2 第1步] Level 0 干跑验证 (dry：只拍照推理查状态，绝对不动真机)\n"
            "  4) [终端 2 第2步] Level 1 单步确认 (step：每步按回车确认后才动真机)\n"
            "  5) [终端 2 第3步] Level 2 闭环实时推理 (run：连续闭环控制，随时按 Ctrl-C 急停)\n"
            "  g) 打印当前参数对应的双终端命令（方便复制留档）\n"
            "  0) 返回 / 退出 (0 / q)"
        )
        try:
            choice = input_fn("请输入选项 [c/p/1-5/g/0]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出真机实时推理向导。")
            return 0

        if choice in ("0", "q", "quit", "exit", "b", "back"):
            output_fn("已退出真机实时推理向导。")
            return 0

        try:
            if choice == "c":
                params = _prompt_edit_rollout_params(params, input_fn=input_fn, output_fn=output_fn)
            elif choice == "p":
                ckpt_path = Path(params.checkpoint).expanduser()
                if ckpt_path.is_dir():
                    output_fn(inspect_checkpoint_dir(ckpt_path))
                else:
                    output_fn(f"  [权重检查 FAIL] 本地未找到目录: {ckpt_path}（请按 c 修改模型权重路径）")
                health_cmd = build_rollout_script_command("health", params)
                output_fn(f"\n  [检查本机推理服务 /health] {' '.join(shlex.quote(x) for x in health_cmd)}")
                rc_h = run_cmd_fn(health_cmd)
                output_fn(f"  [/health 检查退出码] {rc_h}")
                ask_ssh = input_fn("  是否同时通过 SSH 检查 310 机器人网络与 ROS 2 连通？[y/N]: ").strip().lower()
                if ask_ssh in ("y", "yes"):
                    ok_ssh, steps_ssh, _ = run_autolife_preflight(
                        params.robot_host,
                        robot_dir=DEFAULT_ROBOT_DIR,
                        robot_python=DEFAULT_ROBOT_PYTHON,
                        run_cmd_fn=ssh_runner_fn,
                    )
                    output_fn(format_preflight_report(params.robot_host, ok_ssh, steps_ssh))
            elif choice == "g":
                output_fn(format_rollout_command_pair(params))
            elif choice == "1":
                cmd = build_rollout_script_command("sync", params)
                output_fn(f"\n  [执行同步] {' '.join(shlex.quote(x) for x in cmd)}")
                rc = run_cmd_fn(cmd)
                output_fn(f"  [同步结束] 退出码={rc}")
            elif choice == "2":
                if not Path(params.checkpoint).expanduser().is_dir():
                    output_fn(
                        f"  [拦截] 模型权重目录不存在: {params.checkpoint}\n"
                        "  请先输入 c 设置有效的微调权重目录（.../pretrained_model）。"
                    )
                    continue
                cmd = build_rollout_script_command("server", params)
                output_fn(
                    f"\n  [启动工作站 GPU 服务端] {' '.join(shlex.quote(x) for x in cmd)}\n"
                    "  提示：服务启动后请保持本终端运行，另开终端 2 执行 dry -> step -> run；按 Ctrl-C 可停止服务。"
                )
                rc = run_cmd_fn(cmd)
                output_fn(f"  [服务端已退出] 退出码={rc}")
            elif choice in ("3", "4", "5"):
                subcmd_map: dict[str, Literal["dry", "step", "run"]] = {
                    "3": "dry",
                    "4": "step",
                    "5": "run",
                }
                subcmd = subcmd_map[choice]
                if not params.table_calibration:
                    tbl_now = _clean_path(
                        input_fn(
                            "  请输入 310 本机的桌面标定文件路径（可相对部署目录，回车使用 310 YAML 内配置）: "
                        )
                    )
                    if tbl_now:
                        params = replace(params, table_calibration=tbl_now)
                cmd = build_rollout_script_command(subcmd, params)
                output_fn(
                    f"\n  [启动 310 真机客户端 ({subcmd})] {' '.join(shlex.quote(x) for x in cmd)}\n"
                    "  提示：运行期间随时按 Ctrl-C 可立即触发急停并返回本菜单。"
                )
                rc = run_cmd_fn(cmd)
                output_fn(f"  [{subcmd} 执行结束] 退出码={rc}")
            else:
                output_fn("无效选项，请输入 c、p、1-5、g 或 0。")
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出真机实时推理向导。")
            return 0
        except Exception as exc:
            output_fn(f"  执行出错: {type(exc).__name__}: {exc}")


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
            "  双端推理联调工具（离线，检查配置、测通信、生成启动命令）",
            f"  通信协议与画面    : {PROTOCOL_VERSION} | 3路 {IMAGE_HEIGHT}x{IMAGE_WIDTH} RGB | 编码={list(VALID_IMAGE_ENCODINGS)}",
            f"  工作站配置文件    : {DEFAULT_WORKSTATION_CONFIG_PATH}",
            f"  机器人配置文件    : {DEFAULT_ROBOT_CONFIG_PATH}",
            f"  通信令牌环境变量  : {DEFAULT_TOKEN_ENV} (已设置={bool(os.environ.get(DEFAULT_TOKEN_ENV))})",
            "=" * 86,
        ]
    )


def inspect_dual_configs(
    ws_cfg: Path = DEFAULT_WORKSTATION_CONFIG_PATH,
    rb_cfg: Path = DEFAULT_ROBOT_CONFIG_PATH,
) -> str:
    from inference.workstation.server import parse_server_args

    ws_args, _ = parse_server_args(["--config", str(ws_cfg), "--token", "cfg_audit_token"])
    rb_args, _ = parse_client_args(["--config", str(rb_cfg), "--token", "cfg_audit_token"])
    return "\n".join(
        [
            "\n[双端受管 YAML 配置严格解析与契约对账]",
            f"  工作站服务端 ({ws_cfg.name}):",
            f"    bind={ws_args.host}:{ws_args.port} | device={ws_args.device} | dtype={ws_args.dtype} | denoise_steps={ws_args.num_inference_steps}",
            f"    checkpoint={ws_args.checkpoint} | rtc_enabled={ws_args.rtc_enabled}",
            f"  机器人客户端 ({rb_cfg.name}):",
            f"    server_url={rb_args.server_url} | mode={rb_args.mode} | encoding={rb_args.image_encoding}",
            f"    state_format={rb_args.state_format} | virtual_camera={rb_args.virtual_camera} | rtc_enabled={rb_args.rtc_enabled} | dynamic_e={rb_args.dynamic_e}",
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
    from inference.workstation.server import parse_server_args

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
    run_cmd_fn: CommandRunnerFn = _default_foreground_runner,
) -> int:
    output_fn(format_banner())
    while True:
        output_fn(
            "\n请选择推理联调操作:\n"
            "  1) 检查工作站和机器人两端的配置文件有没有问题\n"
            "  2) 检查本地模型权重目录是否完整、配置是否匹配\n"
            "  3) 离线测试通信打包和模拟推理速度（无需连网或显卡）\n"
            "  4) 测试连接已启动的工作站推理服务（查状态并可测一次延迟）\n"
            "  5) 生成工作站服务端和机器人客户端的启动命令\n"
            "  6) 运行离线自检\n"
            "  7) 真机实时推理向导（配置参数、上机前体检、直接启动 server 与 dry/step/run）\n"
            "  0) 退出 (0 / q)"
        )
        try:
            choice = input_fn("请输入选项 [0-7]: ").strip().lower()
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
                enc_in = input_fn("选择图片传输方式：1=原图无压缩 (raw_rgb224)，2=JPEG 压缩 (jpeg_q90) [默认 1]: ").strip() or "1"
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
                        f"norm_stats={h.has_norm_stats} | state_fmt={h.expected_state_format} | rtc_enabled={h.rtc_enabled}"
                    )
                    do_inf = input_fn("是否发一帧测试图片，测一下推理往返延迟？[y/N]: ").strip().lower()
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
                    input_fn("机器人运行模式：1=干跑不动真机 (dry_run)，2=单步确认 (step_confirm)，3=闭环安全运行 (closed_loop_safe) [默认 dry_run]: ")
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
                    DEFAULT_ROBOT_PYTHON,
                    "inference/robot/client.py",
                    "--config",
                    "config/robot_autolife_umi_ego.yaml",
                    "--real-robot",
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
            elif choice == "7":
                run_live_rollout_wizard(
                    input_fn=input_fn,
                    output_fn=output_fn,
                    run_cmd_fn=run_cmd_fn,
                )
            else:
                output_fn("无效选项，请输入 0-7。")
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
    parser.add_argument(
        "--rollout",
        action="store_true",
        help="Jump directly into the interactive real-robot live rollout wizard (sync / server / dry / step / run).",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
    run_cmd_fn: CommandRunnerFn = _default_foreground_runner,
) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.self_check or args.inspect_configs:
            output_fn(format_banner())
            rc = 0
            if args.inspect_configs:
                output_fn(inspect_dual_configs())
            if args.self_check:
                ok, items = run_offline_self_checks()
                output_fn(format_self_check_report(ok, items))
                if not ok:
                    rc = 1
            return rc
        if args.rollout:
            return run_live_rollout_wizard(
                input_fn=input_fn,
                output_fn=output_fn,
                run_cmd_fn=run_cmd_fn,
            )
        return run_interactive_session(
            input_fn=input_fn,
            output_fn=output_fn,
            run_cmd_fn=run_cmd_fn,
        )
    except (KeyboardInterrupt, EOFError):
        output_fn("\n已中断并退出。")
        return 130


__all__ = [
    "CommandRunnerFn",
    "DEFAULT_ROLLOUT_SCRIPT_PATH",
    "LiveRolloutParams",
    "SelfCheckItem",
    "build_arg_parser",
    "build_rollout_script_command",
    "format_banner",
    "format_rollout_command_pair",
    "format_self_check_report",
    "inspect_checkpoint_dir",
    "inspect_dual_configs",
    "main",
    "make_default_rollout_params",
    "run_c2_mock_roundtrip_benchmark",
    "run_interactive_session",
    "run_live_rollout_wizard",
    "run_offline_self_checks",
]


if __name__ == "__main__":
    raise SystemExit(main())
