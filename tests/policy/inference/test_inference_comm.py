"""Unit and integration tests for Workstation <-> AutoLife 310 pi0.5 inference (Contract C2).

Run with:
    cd /home/shawn/Desktop/pi0.5微调实验记录
    /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore tests/policy/inference
"""

from __future__ import annotations  # 启用注解延迟求值，支持前向引用类型标注

import ast  # 解析 Python 源码 AST，用于静态导入审计
import asyncio  # 驱动测试内嵌的异步 HTTP 服务端事件循环
from concurrent.futures import ThreadPoolExecutor  # 并发发送推理请求以测试背压
import json  # 编解码测试中的 JSON 载荷与日志记录
from pathlib import Path  # 跨平台路径操作与测试目录拼接
import socket  # 分配本地空闲 TCP 端口
import struct  # 打包/解包协议帧头与共享内存元数据
import subprocess  # 在独立子进程中验证无 ML 依赖导入与信号处理
import sys  # 访问当前解释器路径与模块搜索路径
import tempfile  # 创建用完即删的临时测试目录
import threading  # 在后台线程运行模拟推理服务端
import time  # 生成测试时间戳与控制超时/休眠
import unittest  # Python 标准单元测试框架
from unittest.mock import Mock, patch

from aiohttp import web  # 构建本地异步模拟推理 HTTP 服务
import cv2  # 生成、编码与绘制测试图像
import httpx  # 发起同步 HTTP 请求与构造 MockTransport
import numpy as np  # 构造和校验图像、状态及动作张量
from scipy.spatial.transform import Rotation  # 生成参考旋转矩阵与四元数用于交叉核对

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录及分类目录加入导入路径
    _boot_root = Path(__file__).resolve().parents[3]
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _boot_root / _sub if _sub else _boot_root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

_EXPERIMENT_ROOT = Path(__file__).resolve().parents[3]  # 实验仓库根目录绝对路径
_INFERENCE_DIR = _EXPERIMENT_ROOT / "policy" / "inference"

from inference.robot.camera_image import CameraCaptureError, bgr_to_rgb224  # 相机异常类型与 BGR 转 224x224 RGB 工具
from inference.robot.client import ClientConfig, SyncInferenceClient, parse_client_args  # 机载客户端配置、主循环与 CLI 解析器
from inference.robot.mock_camera import MockCameraRig  # 模拟三路相机采集器
from inference.robot.safety_adapter import build_safety_executor, load_safety_api  # 安全执行器工厂与 C1 安全模块加载器
from inference.robot.shm_camera import _LEGACY_META_FMT, _LegacyShmReader  # 旧版共享内存元数据格式与读取器
from inference.robot.state_encoder import observation_to_state_vector  # 机器人观测到策略状态向量的编码器
from inference.shared.protocol import (  # 导入 C2 通信协议常量、数据结构与编解码接口
    CAMERA_NAMES,  # 规范相机名称列表（head、left_wrist、right_wrist）
    CONTENT_TYPE_INFER,  # /infer 二进制请求体 Content-Type
    ENVELOPE_MAGIC,  # 二进制封包魔数字节
    IMAGE_CHANNELS,  # 协议图像通道数（3）
    IMAGE_HEIGHT,  # 协议图像高度（224）
    IMAGE_WIDTH,  # 协议图像宽度（224）
    MAX_PAYLOAD_BYTES,  # 单次请求/响应允许的最大字节数上限
    PROTOCOL_VERSION,  # 当前 C2 协议版本号
    RAW_RGB224_BYTES,  # 单张未压缩 224x224x3 uint8 图像字节数
    InferRequest,  # 推理请求数据对象
    InferResponse,  # 推理响应数据对象
    ProtocolError,  # 协议校验/解析失败异常（含 HTTP 状态码）
    decode_infer_request,  # 解码二进制推理请求封包
    decode_infer_response,  # 解码二进制推理响应封包
    encode_infer_request,  # 编码推理请求为二进制封包
    encode_infer_response,  # 编码推理响应为二进制封包
    verify_bearer_token,  # 校验 HTTP Bearer 鉴权令牌
)
from inference.workstation.http_app import InferenceServerApp  # 工作站端 aiohttp HTTP 推理服务应用
from inference.workstation.mock_engine import MockPI05Engine  # 模拟 pi0.5 推理引擎（免 GPU/权重）
from inference.workstation.server import parse_server_args  # 工作站服务端 CLI/YAML 参数解析器
from se3_math.quaternion import quat_xyzw_to_rotmat  # xyzw 四元数转 3x3 旋转矩阵
from se3_math.rot6d import rotmat_to_rot6d_col_major  # 旋转矩阵转列主序 6D 旋转表示

PI05_BASE_SNAPSHOT = Path(  # 本地缓存的 pi0.5 基础模型快照目录
    # HuggingFace 本地缓存中 lerobot/pi05_base 仓库路径前缀
    "/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/"
    # 锁定的快照提交哈希目录名
    "snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
)
ROLLOUT_INIT_POSE_JSON = _EXPERIMENT_ROOT / "assets" / "autolife_310" / "rollout_init_pose.json"  # AutoLife 310 真机待机初始位姿样本 JSON


_BASE_TABLE = np.eye(4)
_BASE_TABLE[:3, 3] = [0.30, 0.0, 0.76]


def _find_free_port() -> int:  # 向操作系统申请一个本机空闲 TCP 端口
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:  # 创建临时 IPv4 TCP 套接字
        sock.bind(("127.0.0.1", 0))  # 绑定回环地址的 0 号端口由内核自动分配
        return int(sock.getsockname()[1])  # 返回实际分配到的端口号


class _BackgroundMockServer:  # 在独立后台线程中托管模拟推理 HTTP 服务供同步测试调用
    """Runs ``InferenceServerApp`` inside a dedicated asyncio thread for sync client tests."""

    def __init__(  # 初始化模拟服务参数、引擎与同步原语
        self,
        *,  # 以下参数全部强制使用关键字传递
        token: str = "test-secret-token",  # 服务端期望的 Bearer 鉴权令牌
        latency_ms: float = 2.0,  # 模拟单次推理耗时（毫秒）
        max_wait_ms: float = 0.0,  # 引擎繁忙时请求排队最大等待时间（毫秒，0 表示立即 429）
        chunk_size: int = 50,  # 每次返回的动作块时间步长度
        action_dim: int = 32,  # 动作向量维度
        expected_state_dim: int = 32,  # 服务端期望的输入状态维度
        has_norm_stats: bool = False,  # 模型是否附带归一化统计量
        action_semantics: str = "base_uncalibrated_test",  # 动作语义标签
        expected_state_format: str | None = None,  # 期望的输入状态格式标识
        calibration_fingerprint: str | None = None,  # 标定指纹哈希
        state_q01: tuple[float, ...] | None = None,  # 状态各维 1% 分位下界（用于 OOD 门控）
        state_q99: tuple[float, ...] | None = None,  # 状态各维 99% 分位上界（用于 OOD 门控）
    ) -> None:
        self.token = token  # 保存鉴权令牌
        self.port = _find_free_port()  # 分配本机空闲监听端口
        self.url = f"http://127.0.0.1:{self.port}"  # 拼接服务根 URL
        self.engine = MockPI05Engine(  # 实例化模拟推理引擎
            chunk_size=chunk_size,  # 设置输出动作块步数
            action_dim=action_dim,  # 设置输出动作维度
            expected_state_dim=expected_state_dim,  # 设置期望状态维度
            has_norm_stats=has_norm_stats,  # 标记是否包含归一化统计
            # 传入动作语义标识（忽略字面量联合类型检查）
            action_semantics=action_semantics,  # type: ignore[arg-type]
            latency_ms=latency_ms,  # 设置模拟推理延迟（毫秒）
            expected_state_format=expected_state_format,  # 设置期望状态格式
            calibration_fingerprint=calibration_fingerprint,  # 设置标定指纹
            state_q01=state_q01,  # 设置状态分位下界 q01
            state_q99=state_q99,  # 设置状态分位上界 q99
        )
        self.server_app = InferenceServerApp(self.engine, token=token, max_wait_ms=max_wait_ms)  # 封装为 aiohttp 推理应用
        self._loop: asyncio.AbstractEventLoop | None = None  # 后台线程专用的 asyncio 事件循环
        self._thread: threading.Thread | None = None  # 后台服务线程句柄
        self._ready_event = threading.Event()  # 通知主线程端口已开始监听的就绪事件
        self._stop_event: asyncio.Event | None = None  # 通知协程优雅停机的异步事件
        self._startup_error: BaseException | None = None  # 记录启动阶段的异常以便透传到主线程

    def start(self) -> None:  # 启动后台线程并阻塞等待服务就绪
        self._thread = threading.Thread(target=self._run, daemon=True)  # 创建守护线程执行事件循环
        self._thread.start()  # 启动后台线程
        if not self._ready_event.wait(timeout=5.0):  # 最多等待 5 秒服务就绪信号
            raise RuntimeError("Mock server failed to start within 5s")  # 启动超时则显式报错
        if self._startup_error is not None:  # 若后台启动时捕获到异常
            raise self._startup_error  # 在主线程重新抛出便于定位失败原因

    def _run(self) -> None:  # 后台线程入口：创建事件循环并运行 aiohttp 站点
        loop = asyncio.new_event_loop()  # 为当前线程创建独立事件循环
        asyncio.set_event_loop(loop)  # 绑定为当前线程默认事件循环
        self._loop = loop  # 保存事件循环引用供 stop() 跨线程唤醒
        self._stop_event = asyncio.Event()  # 在该循环内创建异步停止事件

        async def _serve() -> None:  # 异步启动 HTTP 站点并等待停机信号
            app = self.server_app.build_app()  # 构建挂载了路由的 aiohttp Application
            runner = web.AppRunner(app, access_log=None)  # 创建无访问日志的应用运行器
            await runner.setup()  # 初始化应用生命周期
            site = web.TCPSite(runner, "127.0.0.1", self.port)  # 绑定本机回环地址与端口
            await site.start()  # 开始监听传入 TCP 连接
            self._ready_event.set()  # 通知主线程服务已就绪可接受请求
            assert self._stop_event is not None  # 断言停机事件已初始化
            await self._stop_event.wait()  # 挂起等待外部调用 stop()
            await runner.cleanup()  # 优雅关闭连接并清理站点资源

        try:  # 保护事件循环执行以捕获启动异常
            loop.run_until_complete(_serve())  # 运行直至 _serve() 完成停机
        except BaseException as exc:  # 捕获包括系统异常在内的任意启动错误
            self._startup_error = exc  # 缓存异常供主线程抛出
            self._ready_event.set()  # 立即唤醒主线程避免死等超时
        finally:  # 无论成功或异常都必须关闭事件循环
            loop.close()  # 释放事件循环底层描述符

    def stop(self) -> None:  # 跨线程请求停机并回收后台服务线程
        if self._loop is not None and self._stop_event is not None and not self._loop.is_closed():  # 确认事件循环仍处于活跃状态
            self._loop.call_soon_threadsafe(self._stop_event.set)  # 线程安全地触发异步停机事件
        if self._thread is not None:  # 若后台线程已创建
            self._thread.join(timeout=5.0)  # 最多等待 5 秒线程退出
            self._thread = None  # 清空线程句柄避免重复 join
        self._loop = None  # 释放事件循环引用
        self._stop_event = None  # 释放停机事件引用

    def __enter__(self) -> _BackgroundMockServer:  # 支持 with 上下文自动启动服务
        self.start()  # 进入上下文时启动模拟服务
        return self  # 返回服务实例供测试体访问 url/engine

    def __exit__(self, *_args: object) -> None:  # 退出上下文时自动停止服务
        self.stop()  # 停止并清理后台服务


def _make_sample_images() -> dict[str, np.ndarray]:  # 构造三路通道特征明显可区分的测试 RGB 图像
    head = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)  # 分配头部相机全零 uint8 图像
    head[:, :, 0], head[:, :, 1], head[:, :, 2] = 240, 20, 10  # 填充偏红 RGB 值（R=240, G=20, B=10）用于校验通道顺序
    left = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)  # 分配左腕相机全零 uint8 图像
    left[:, :, 0], left[:, :, 1], left[:, :, 2] = 15, 220, 25  # 填充偏绿 RGB 值（R=15, G=220, B=25）
    right = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)  # 分配右腕相机全零 uint8 图像
    right[:, :, 0], right[:, :, 1], right[:, :, 2] = 10, 30, 245  # 填充偏蓝 RGB 值（R=10, G=30, B=245）
    return {"head": head, "left_wrist": left, "right_wrist": right}  # 返回按规范相机名索引的图像字典


def _make_sample_request(  # 构造可用于协议测试的标准 InferRequest 样本
    *,  # 全部参数强制以关键字传递
    encoding: str = "raw_rgb224",  # 图像编码方式（raw_rgb224 或 jpeg_q90）
    frame_seq: int = 1,  # 帧序号
    request_id: str = "req-1",  # 请求唯一标识
    state: np.ndarray | None = None,  # 可选自定义状态向量（默认生成 20 维线性序列）
) -> InferRequest:
    return InferRequest(  # 组装推理请求对象
        request_id=request_id,  # 写入请求 ID
        frame_seq=frame_seq,  # 写入帧序号
        client_ts_ns=time.time_ns(),  # 记录客户端纳秒级墙钟时间戳
        # 写入图像编码模式（忽略字面量联合类型检查）
        image_encoding=encoding,  # type: ignore[arg-type]
        task="pick up the red cup",  # 设置测试语言指令文本
        state=state if state is not None else np.linspace(-0.5, 0.5, 20, dtype=np.float32),  # 复用传入状态或默认构造 [-0.5, 0.5] 的 20 维 float32 向量
        images=_make_sample_images(),  # 附加三路样本 RGB 图像
    )


class TestClientZeroMLDependencies(unittest.TestCase):
    def test_client_imports_zero_torch_lerobot_and_zero_pickle_in_source(self) -> None:
        repo_paths = [
            str(_EXPERIMENT_ROOT / s) if s else str(_EXPERIMENT_ROOT)
            for s in ("", "core", "embodiment", "policy", "robot_ops")
        ]
        code = (
            "import sys; "
            f"sys.path[:0] = {repo_paths!r}; "
            "import inference, inference.shared.frame_header, inference.shared.request_codec, "
            "inference.shared.response_codec, inference.shared.protocol, inference.configs.loader, "
            "inference.robot, inference.robot.camera_image, inference.robot.shm_camera, inference.robot.mock_camera, "
            "inference.robot.client_config, inference.robot.ood_gates, inference.robot.heartbeat, "
            "inference.robot.http_transport, inference.robot.telemetry_logger, "
            "inference.robot.rollout_loop, inference.robot.safety_fallback, inference.robot.safety_adapter, "
            "inference.robot.state_encoder, inference.robot.client; "
            "banned = [m for m in ("
            "'torch', 'lerobot', 'aiohttp', 'rclpy', 'scipy', 'cv2', 'rerun', 'yaml', "
            "'common', 'stage_1', 'stage_2', 'stage_3', 'stage_4', 'stage_5', 'verification', "
            "'robot_posture', 'robot_kinematics', 'spatial_calibration', 'data_pipeline', 'train', 'studio'"
            ") if m in sys.modules]; "
            "assert not banned, f'Banned workstation/ML/heavy/offline modules imported on robot side: {banned}'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        robot_side_banned = {
            "torch", "lerobot", "aiohttp", "rclpy", "scipy", "rerun", "common",
            "stage_1", "stage_2", "stage_3", "stage_4", "stage_5", "verification",
            "robot_posture", "robot_kinematics", "spatial_calibration",
            "data_pipeline", "train", "studio",
        }
        retired_module_prefixes = (
            "rigid_body.autolife_extrinsics",
            "rigid_body.rigid_attachment",
            "relative_pose.autolife_action_rollout",
            "relative_pose.camera_relative_state",
            "relative_pose.canonical_frame",
            "relative_pose.contract_20d",
            "relative_pose.gripper_norm",
            "relative_pose.initial_anchored_state",
            "relative_pose.inter_hand_state",
            "relative_pose.local_action_delta",
            "robot_safety.gripper_mapper",
        )
        for py_file in sorted(_INFERENCE_DIR.rglob("*.py")):
            rel_parts = py_file.relative_to(_INFERENCE_DIR).parts
            is_robot_side = rel_parts[0] not in ("workstation", "tests", "rollouts")
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            if is_robot_side:
                for top_stmt in tree.body:
                    if isinstance(top_stmt, ast.Import):
                        for alias in top_stmt.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(top, ("cv2", "yaml"), f"Top-level {top!r} import forbidden in {py_file}")
                    elif isinstance(top_stmt, ast.ImportFrom) and top_stmt.module:
                        top = top_stmt.module.split(".")[0]
                        self.assertNotIn(top, ("cv2", "yaml"), f"Top-level {top!r} from-import forbidden in {py_file}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, ("pickle", "_pickle", "cPickle"), f"Forbidden pickle import in {py_file.name}")
                        for retired in retired_module_prefixes:
                            self.assertFalse(alias.name.startswith(retired), f"Retired import {alias.name!r} in {py_file}")
                        if is_robot_side:
                            self.assertNotIn(top, robot_side_banned, f"Forbidden robot-side import {top!r} in {py_file}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, ("pickle", "_pickle", "cPickle"), f"Forbidden pickle from-import in {py_file.name}")
                    for retired in retired_module_prefixes:
                        self.assertFalse(node.module.startswith(retired), f"Retired from-import {node.module!r} in {py_file}")
                    if is_robot_side:
                        self.assertNotIn(top, robot_side_banned, f"Forbidden robot-side from-import {top!r} in {py_file}")

    def test_sync_deploys_project_table_only_to_default_robot(self) -> None:
        from device_connect import DEFAULT_ROBOT_HOST
        from inference.configs.loader import load_robot_table_calibration

        table = Path("table_calib/autolife_table.json")
        with tempfile.TemporaryDirectory() as tmp:
            for host in (DEFAULT_ROBOT_HOST, "ubuntu@other-robot"):
                staging = Path(tmp) / host
                subprocess.run(
                    ["bash", "scripts/sync_to_310.sh", "--host", host, "--local-dest", str(staging)],
                    cwd=_EXPERIMENT_ROOT, check=True, capture_output=True,
                )
                if host == DEFAULT_ROBOT_HOST:
                    self.assertEqual((staging / table).read_bytes(), (_EXPERIMENT_ROOT / table).read_bytes())
                    load_robot_table_calibration(staging / table)
                else:
                    self.assertFalse((staging / table).exists())

    def test_sync_to_310_local_staging_manifest_cleanup_and_isolated_onboard_imports(self) -> None:
        sync_script = _EXPERIMENT_ROOT / "scripts" / "sync_to_310.sh"
        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp) / "pi05_rollout_staging"
            retired_files = (
                "rigid_body/rigid_attachment.py",
                "rigid_body/autolife_extrinsics.py",
                "relative_pose/camera_relative_state.py",
                "relative_pose/contract_20d.py",
                "relative_pose/gripper_norm.py",
                "relative_pose/initial_anchored_state.py",
                "robot_safety/gripper_mapper.py",
                "robot_posture/rollout_init_pose.py",
                "robot_posture/rerun_preview.py",
                "robot_kinematics/serial_arm_ik.py",
                "spatial_calibration/pivot_solver.py",
                "config/workstation_pi05.yaml",
                "inference/workstation/server.py",
            )
            for rel in retired_files:
                fp = staging / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text("# retired legacy file\n", encoding="utf-8")
            precious_log = staging / "inference" / "rollouts" / "20261226_live" / "session.jsonl"
            precious_log.parent.mkdir(parents=True, exist_ok=True)
            precious_log.write_text('{"event":"session_start"}\n', encoding="utf-8")

            dry_proc = subprocess.run(
                ["bash", str(sync_script), "--local-dest", str(staging), "--dry-run"],
                cwd=str(_EXPERIMENT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dry_proc.returncode, 0, msg=dry_proc.stderr or dry_proc.stdout)
            for rel in retired_files:
                self.assertTrue((staging / rel).exists(), f"dry-run unexpectedly deleted {rel}")

            live_proc = subprocess.run(
                ["bash", str(sync_script), "--local-dest", str(staging)],
                cwd=str(_EXPERIMENT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(live_proc.returncode, 0, msg=live_proc.stderr or live_proc.stdout)
            self.assertTrue(precious_log.is_file(), "sync_to_310.sh must preserve inference/rollouts/")
            for rel in retired_files:
                self.assertFalse((staging / rel).exists(), f"Retired path not cleaned: {rel}")

            rb_files = {p.name for p in (staging / "rigid_body").iterdir() if p.is_file()}
            self.assertEqual(rb_files, {"__init__.py", "attachment.py", "serial_chain.py"})
            rp_files = {p.name for p in (staging / "relative_pose").iterdir() if p.is_file()}
            self.assertEqual(
                rp_files,
                {
                    "__init__.py",
                    "chunk_composition.py",
                    "frame_projection.py",
                    "geodesic_subdivider.py",
                    "pose_delta.py",
                    "trajectory_rollout.py",
                },
            )

            probe_code = (
                "import ast, os, pathlib, sys\n"
                f"exp_root = pathlib.Path({str(_EXPERIMENT_ROOT)!r}).resolve()\n"
                f"staging_root = pathlib.Path({str(staging)!r}).resolve()\n"
                "sys.path = [str(staging_root)] + [\n"
                "    p for p in sys.path\n"
                "    if p and pathlib.Path(p).resolve() != exp_root and exp_root not in pathlib.Path(p).resolve().parents\n"
                "]\n"
                "for py_path in sorted(staging_root.rglob('*.py')):\n"
                "    tree = ast.parse(py_path.read_text(encoding='utf-8'), filename=str(py_path))\n"
                "    for node in ast.walk(tree):\n"
                "        if isinstance(node, ast.Import):\n"
                "            for a in node.names:\n"
                "                assert a.name.split('.')[0] not in ('pickle', '_pickle', 'cPickle'), py_path\n"
                "        elif isinstance(node, ast.ImportFrom) and node.module:\n"
                "            assert node.module.split('.')[0] not in ('pickle', '_pickle', 'cPickle'), py_path\n"
                "import se3_math, rigid_body, relative_pose, embodiment_specs, policy_contract, "
                "virtual_camera, gripper_mapping, device_connect, robot_safety, inference.robot.client\n"
                "mods = (\n"
                "    se3_math, rigid_body, relative_pose, embodiment_specs, policy_contract,\n"
                "    virtual_camera, gripper_mapping, device_connect, robot_safety, inference.robot.client,\n"
                ")\n"
                "for m in mods:\n"
                "    mf = pathlib.Path(m.__file__).resolve()\n"
                "    assert mf.is_relative_to(staging_root), f'{m.__name__} loaded outside staging: {mf}'\n"
                "banned = [b for b in (\n"
                "    'torch', 'lerobot', 'aiohttp', 'rclpy', 'scipy', 'cv2', 'rerun', 'yaml',\n"
                "    'robot_kinematics', 'spatial_calibration', 'data_pipeline', 'train', 'verification', 'studio'\n"
                ") if b in sys.modules]\n"
                "assert not banned, f'Banned heavy/offline modules loaded during onboard import: {banned}'\n"
                "print('ONBOARD_STAGE_OK')\n"
            )
            env = {
                k: v
                for k, v in subprocess.os.environ.items()
                if k != "PYTHONPATH"
            }
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            imp_proc = subprocess.run(
                [sys.executable, "-c", probe_code],
                cwd=str(staging),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp_proc.returncode, 0, msg=imp_proc.stderr or imp_proc.stdout)
            self.assertIn("ONBOARD_STAGE_OK", imp_proc.stdout)


class TestProtocolC2(unittest.TestCase):  # 验证 C2 二进制通信协议编解码、鉴权与异常校验
    def test_pi05_prepares_custom_camera_features_on_cpu(self) -> None:
        import torch
        from lerobot.utils.constants import OBS_STATE
        from inference.workstation.pi05_engine import PI05InferenceEngine

        engine = object.__new__(PI05InferenceEngine)
        engine._torch = torch
        engine._state_key = OBS_STATE
        engine.camera_feature_map = {"head": "front", "right_wrist": "observation.images.right"}
        engine.has_norm_stats = False
        engine.max_state_dim = engine.expected_state_dim = 32
        req = _make_sample_request(state=np.linspace(-2, 2, 20, dtype=np.float32))
        obs = engine._build_observation(req)
        self.assertEqual(obs["task"], req.task)
        expected = np.pad(np.clip(req.state, -1, 1), (0, 12))
        np.testing.assert_array_equal(obs[OBS_STATE].numpy(), expected[None, :])
        for camera, key in engine.camera_feature_map.items():
            image = req.images[camera].transpose(2, 0, 1).astype(np.float32) / 255
            np.testing.assert_array_equal(obs[key].numpy(), image[None, ...])
        engine.has_norm_stats = True
        with self.assertRaises(ProtocolError):
            engine._build_observation(req)

    def test_raw_rgb224_lossless_roundtrip(self) -> None:  # 测试 raw_rgb224 无损往返编解码
        req = _make_sample_request(encoding="raw_rgb224", frame_seq=7)  # 构造帧号为 7 的原始 RGB 请求
        wire = encode_infer_request(req)  # 序列化为二进制网络封包
        self.assertGreater(len(wire), 3 * RAW_RGB224_BYTES)  # 总字节数应大于三张裸图字节之和（含魔数与 JSON 头）
        self.assertLess(len(wire), 3 * RAW_RGB224_BYTES + 4096)  # 协议头额外开销应小于 4 KiB

        decoded = decode_infer_request(wire)  # 将二进制封包解码回请求对象
        self.assertEqual(decoded.protocol_version, PROTOCOL_VERSION)  # 校验协议版本号一致
        self.assertEqual(decoded.request_id, "req-1")  # 校验请求 ID 一致
        self.assertEqual(decoded.frame_seq, 7)  # 校验帧序号一致
        self.assertEqual(decoded.image_encoding, "raw_rgb224")  # 校验图像编码标识一致
        self.assertEqual(decoded.task, "pick up the red cup")  # 校验任务文本指令一致
        np.testing.assert_allclose(decoded.state, req.state, atol=1e-6)  # 校验浮点状态向量误差不超过 1e-6
        for cam in CAMERA_NAMES:  # 遍历三路规范相机
            np.testing.assert_array_equal(decoded.images[cam], req.images[cam])  # 断言原始 RGB 像素逐字节完全一致

    def test_jpeg_q90_roundtrip_preserves_rgb_channels(self) -> None:  # 测试 jpeg_q90 压缩往返且不反转 RGB/BGR 通道
        req = _make_sample_request(encoding="jpeg_q90", frame_seq=3)  # 构造 JPEG q90 编码请求样本
        wire = encode_infer_request(req)  # 序列化为带 JPEG 载荷的二进制封包
        self.assertLess(len(wire), 60 * 1024)  # 压缩后三路纯色图封包应显著小于 60 KiB

        decoded = decode_infer_request(wire)  # 解码还原请求对象
        self.assertEqual(decoded.image_encoding, "jpeg_q90")  # 校验编码格式字段未变
        self.assertGreater(float(decoded.images["head"][:, :, 0].mean()), 220.0)  # 头部图 R 通道均值应保持高值（>220）
        self.assertLess(float(decoded.images["head"][:, :, 2].mean()), 30.0)  # 头部图 B 通道均值应保持低值（<30）
        self.assertGreater(float(decoded.images["right_wrist"][:, :, 2].mean()), 220.0)  # 右腕图 B 通道均值应保持高值（>220）
        self.assertLess(float(decoded.images["right_wrist"][:, :, 0].mean()), 30.0)  # 右腕图 R 通道均值应保持低值（<30）

    def test_rejects_nan_and_inf_state(self) -> None:  # 测试编码端拒绝包含 NaN 或 Inf 的非法状态向量
        for bad_val in (np.nan, np.inf, -np.inf):  # 依次测试 NaN、正无穷与负无穷
            bad_state = np.zeros((20,), dtype=np.float32)  # 初始化 20 维全零 float32 状态
            bad_state[5] = bad_val  # 在第 5 维注入非有限浮点值
            req = _make_sample_request(state=bad_state)  # 包装为推理请求对象
            with self.assertRaises(ProtocolError):  # 期望编码阶段抛出 ProtocolError
                encode_infer_request(req)  # 触发非有限状态拦截校验

    def test_rejects_raw_json_nan_on_decode(self) -> None:  # 测试解码端拒绝 JSON 头中的非法 NaN 字面量
        header = (  # 手工拼接含非标准 JSON token NaN 的协议头字节
            '{"protocol_version":"1.0","request_id":"r1","frame_seq":1,'  # 基础协议元数据字段
            '"client_ts_ns":1000,"image_encoding":"raw_rgb224","task":"t",'  # 时间戳、编码格式与任务字段
            '"state":[0.0,NaN],"cameras":[]}'  # 在 state 数组内写入非法 NaN
        ).encode("utf-8")  # 编码为 UTF-8 字节串
        wire = ENVELOPE_MAGIC + struct.pack(">I", len(header)) + header  # 按魔数 + 4 字节大端长度 + 头字节拼装封包
        with self.assertRaises(ProtocolError):  # 期望解码器严格拒绝非有限 JSON 常量
            decode_infer_request(wire)  # 尝试解码含 NaN 的伪造报文

    def test_rejects_corrupted_jpeg_truncated_and_trailing_bytes(self) -> None:  # 测试损坏 JPEG、截断、尾随字节、错尺寸与超限报文拦截
        bad_jpeg = b"\xff\xd8NOT_A_VALID_JPEG_STREAM"  # 构造仅含 SOI 头的损坏 JPEG 字节流
        header_obj = {  # 构造声称携带三路损坏 JPEG 的请求头字典
            "protocol_version": PROTOCOL_VERSION,  # 填入有效协议版本
            "request_id": "bad-jpg",  # 填入请求 ID
            "frame_seq": 1,  # 填入帧序号
            "client_ts_ns": time.time_ns(),  # 填入客户端时间戳
            "image_encoding": "jpeg_q90",  # 声明使用 JPEG 编码
            "task": "test",  # 填入占位任务名
            "state": [0.0, 0.1],  # 填入合法二维状态向量
            "cameras": [  # 为三路相机生成对应长度元数据
                # 单路损坏 JPEG 的相机描述字典
                {"name": cam, "encoding": "jpeg_q90", "shape": [224, 224, 3], "byte_length": len(bad_jpeg), "ts_ns": time.time_ns()}
                for cam in CAMERA_NAMES  # 遍历规范三路相机
            ],
        }
        hdr = json.dumps(header_obj).encode("utf-8")  # 将请求头序列化为 UTF-8 JSON 字节
        wire = ENVELOPE_MAGIC + struct.pack(">I", len(hdr)) + hdr + bad_jpeg * 3  # 拼装三段损坏 JPEG 载荷的封包
        with self.assertRaises(ProtocolError):  # 期望解码损坏 JPEG 时抛出 ProtocolError
            decode_infer_request(wire)  # 触发 JPEG 解码失败分支

        good = encode_infer_request(_make_sample_request())  # 生成一份合法封包作为变体基准
        with self.assertRaises(ProtocolError):  # 期望截断载荷触发校验异常
            decode_infer_request(good[:-10])  # 截掉末尾 10 字节后尝试解码
        with self.assertRaises(ProtocolError):  # 期望多余尾随字节触发校验异常
            decode_infer_request(good + b"\x00")  # 在合法封包末尾追加 1 个零字节后解码

        bad_req = _make_sample_request()  # 构造待篡改尺寸的合法请求
        bad_req.images["head"] = np.zeros((128, 128, 3), dtype=np.uint8)  # 将头部图像改为非协议规定的 128x128 尺寸
        with self.assertRaises(ProtocolError):  # 期望编码阶段拒绝错误分辨率图像
            encode_infer_request(bad_req)  # 触发图像 shape 校验失败

        with self.assertRaises(ProtocolError) as ctx:  # 捕获超过最大载荷限制的协议异常
            decode_infer_request(b"x" * (MAX_PAYLOAD_BYTES + 1))  # 传入超出上限 1 字节的报文
        self.assertEqual(ctx.exception.status_code, 413)  # 断言 HTTP 状态码为 413 Payload Too Large

    def test_bearer_token_validation(self) -> None:  # 测试 HTTP Bearer 令牌校验的各种边界情况
        self.assertTrue(verify_bearer_token("Bearer my-token-123", "my-token-123"))  # 标准 Bearer 前缀且令牌匹配应放行
        self.assertTrue(verify_bearer_token("bearer my-token-123", "my-token-123"))  # 小写 bearer 方案应大小写不敏感放行
        self.assertFalse(verify_bearer_token("Bearer wrong-token", "my-token-123"))  # 错误令牌应拒绝
        self.assertFalse(verify_bearer_token("Basic my-token-123", "my-token-123"))  # 非 Bearer 认证方案应拒绝
        self.assertFalse(verify_bearer_token("Bearer ", "my-token-123"))  # 空令牌应拒绝
        self.assertFalse(verify_bearer_token(None, "my-token-123"))  # 缺失 Authorization 头应拒绝
        self.assertFalse(verify_bearer_token("Bearer my-token-123", ""))  # 服务端未配置期望令牌时应拒绝

    def test_response_validation_and_mismatch_rejection(self) -> None:  # 测试响应往返编解码及 ID/帧号不匹配拦截
        resp = InferResponse(  # 构造模拟推理响应对象
            request_id="req-42",  # 响应绑定的请求 ID
            frame_seq=42,  # 响应绑定的帧序号
            server_ts_ns=time.time_ns(),  # 服务端纳秒时间戳
            chunk=np.zeros((50, 32), dtype=np.float32),  # 50x32 全零测试动作块
            infer_ms=12.5,  # 模拟推理耗时（毫秒）
            decode_ms=0.4,  # 模拟解码耗时（毫秒）
            has_norm_stats=False,  # 标记无归一化统计量
            action_semantics="base_uncalibrated_test",  # 标记未标定测试语义
            model_id="lerobot/pi05_base",  # 模型标识字符串
        )
        encoded = encode_infer_response(resp)  # 序列化响应为二进制载荷
        decoded = decode_infer_response(encoded, expected_request_id="req-42", expected_frame_seq=42)  # 携带匹配期望值解码响应
        self.assertEqual(decoded.chunk.shape, (50, 32))  # 校验解码后动作块维度为 (50, 32)
        with self.assertRaises(ProtocolError):  # 期望 request_id 不匹配时抛出异常
            decode_infer_response(encoded, expected_request_id="req-99")  # 传入错误的期望 request_id
        with self.assertRaises(ProtocolError):  # 期望 frame_seq 不匹配时抛出异常
            decode_infer_response(encoded, expected_frame_seq=43)  # 传入错误的期望 frame_seq


class TestCameraCaptureAndStateEncoding(unittest.TestCase):  # 验证图像缩放通道转换、共享内存读取与状态编码
    def test_bgr_to_rgb224_resizes_and_swaps_channels(self) -> None:  # 测试 4:3 BGR 图像 letterbox 缩放与通道交换
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)  # 创建 640x480 全黑 BGR 测试图
        bgr[:, :, 0] = 255  # 仅将 B 通道置 255（纯蓝）
        rgb = bgr_to_rgb224(bgr)  # 执行等比缩放补边并转为 224x224 RGB
        self.assertEqual(rgb.shape, (224, 224, 3))  # 断言输出尺寸为 224x224x3
        self.assertEqual(rgb.dtype, np.uint8)  # 断言像素类型为 uint8
        self.assertTrue(np.all(rgb[:28, :, :] == 0))  # 4:3 缩放后顶部 28 行应为纯黑补边
        self.assertTrue(np.all(rgb[196:, :, :] == 0))  # 底部 28 行（196..223）应为纯黑补边
        self.assertEqual(int(rgb[112, 112, 0]), 0)  # 中心点 R 通道应为 0
        self.assertEqual(int(rgb[112, 112, 2]), 255)  # 原 B 通道值 255 应落在 RGB 的第 2 通道

    def test_letterbox_resize_matches_pi05_resize_with_pad_torch(self) -> None:  # 验证等比补边实现与 pi0.5 参考函数像素一致
        yy = np.linspace(0, 255, 480, dtype=np.float32)[:, None]  # 生成纵向 [0, 255] 渐变列向量
        xx = np.linspace(0, 255, 640, dtype=np.float32)[None, :]  # 生成横向 [0, 255] 渐变行向量
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)  # 分配 640x480 BGR 画布
        bgr[:, :, 0] = np.clip(xx, 0, 255).astype(np.uint8)  # B 通道写入横向渐变
        bgr[:, :, 1] = np.clip(yy, 0, 255).astype(np.uint8)  # G 通道写入纵向渐变
        bgr[:, :, 2] = np.clip(0.5 * (xx + yy), 0, 255).astype(np.uint8)  # R 通道写入对角平均渐变
        cv2.circle(bgr, (210, 250), 65, (30, 220, 240), -1)  # 绘制实心圆以检验边缘插值一致性
        cv2.rectangle(bgr, (380, 120), (520, 360), (245, 40, 90), 4)  # 绘制矩形框以检验锐利轮廓插值

        out_u8 = bgr_to_rgb224(bgr)  # 执行机载端 NumPy/OpenCV letterbox 缩放
        self.assertEqual(out_u8.shape, (224, 224, 3))  # 断言输出形状为 224x224x3
        self.assertTrue(np.all(out_u8[:28, :, :] == 0))  # 断言 4:3 上方 28 行补零
        self.assertTrue(np.all(out_u8[196:, :, :] == 0))  # 断言 4:3 下方 28 行补零

        bgr_16_9 = np.full((720, 1280, 3), (20, 180, 240), dtype=np.uint8)  # 构造 16:9 纯色测试图
        out_16_9 = bgr_to_rgb224(bgr_16_9)  # 对 16:9 图像执行 letterbox 缩放
        self.assertTrue(np.all(out_16_9[:49, :, :] == 0))  # 16:9 缩至 224x126 后顶部 49 行应补零
        self.assertTrue(np.all(out_16_9[175:, :, :] == 0))  # 底部 49 行（175..223）应补零
        self.assertEqual(int(out_16_9[112, 112, 0]), 240)  # 中心像素 R 通道应为原 BGR 中的 240

        try:  # 仅在安装了 torch 与 lerobot 的环境执行数值对齐对比
            import torch  # 动态导入 PyTorch（机载端无此依赖）
            from lerobot.policies.pi05.modeling_pi05 import resize_with_pad_torch  # 导入 pi0.5 官方参考补边缩放函数
        except ImportError:  # 若当前环境缺少工作站依赖
            return  # 跳过与参考 Torch 实现的逐像素对比

        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # 先将原图转为 RGB 供 Torch 函数输入
        t_in = torch.from_numpy(rgb_orig).float() / 255.0  # 归一化到 [0, 1] float32 张量
        t_ref = resize_with_pad_torch(t_in, 224, 224)[0].numpy()  # 获取官方 224x224 输出并转回 NumPy
        max_diff_255 = float(np.max(np.abs(out_u8.astype(np.float32) - t_ref * 255.0)))  # 计算 [0,255] 尺度最大绝对像素差
        mae_255 = float(np.mean(np.abs(out_u8.astype(np.float32) - t_ref * 255.0)))  # 计算平均绝对像素误差
        self.assertLess(max_diff_255, 1.05, f"max_diff_255={max_diff_255}")  # 最大误差应小于约 1 个量化级
        self.assertLess(mae_255, 0.25, f"mae_255={mae_255}")  # 平均误差应小于 0.25 个灰度级

    def test_legacy_shm_reader_decodes_struct_and_frame(self) -> None:  # 测试旧版共享内存元数据与图像帧解析
        with tempfile.TemporaryDirectory() as tmp:  # 创建临时目录模拟 /dev/shm
            h, w, c = 60, 80, 3  # 设定 80x60 三通道测试图尺寸
            ts_ns = time.time_ns()  # 生成纳秒级写入时间戳
            bgr = np.full((h, w, c), (10, 20, 200), dtype=np.uint8)  # 填充偏红 BGR 图像（R=200）
            meta = struct.pack(_LEGACY_META_FMT, ts_ns, w, h, c, 0, bgr.nbytes)  # 按旧版结构体格式打包元数据
            (Path(tmp) / "camera_metadata_struct_hand_left").write_bytes(meta)  # 写入左腕元数据文件
            (Path(tmp) / "camera_image_buffer_hand_left").write_bytes(bgr.tobytes())  # 写入左腕图像原始字节缓冲

            reader = _LegacyShmReader("hand_left", shm_dir=tmp)  # 实例化指向临时目录的旧版读取器
            sample = reader.read_bgr_with_ts()  # 读取图像帧与对应时间戳
            self.assertIsNotNone(sample)  # 断言读取成功返回非空样本
            assert sample is not None  # 收窄类型以通过静态检查
            frame, read_ts = sample  # 解包 BGR 帧数组与时间戳
            self.assertEqual(read_ts, ts_ns)  # 校验时间戳与写入值一致
            self.assertEqual(frame.shape, (h, w, c))  # 校验还原的图像形状为 (60, 80, 3)
            rgb224 = bgr_to_rgb224(frame)  # 经 letterbox 转为 224x224 RGB
            self.assertEqual(rgb224.shape, (224, 224, 3))  # 断言目标尺寸为 224x224x3
            self.assertEqual(int(rgb224[0, 0, 0]), 0)  # 顶部补边像素 R 通道应为 0
            self.assertEqual(int(rgb224[112, 112, 0]), 200)  # 中心像素 R 通道应保留 200

    def test_camera_open_failure_closes_previous_reader(self) -> None:
        from inference.robot.shm_camera import AutoLifeCameraRig

        reader = Mock()
        with patch.object(AutoLifeCameraRig, "_open_single_camera", side_effect=[reader, CameraCaptureError("camera")]):
            with self.assertRaises(CameraCaptureError):
                AutoLifeCameraRig()
        reader.close.assert_called_once()

    def test_log_open_failure_releases_resources(self) -> None:
        api = load_safety_api()
        camera = MockCameraRig()
        executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = Path(tmp) / "file"
            bad_dir.touch()
            client = SyncInferenceClient(
                ClientConfig(state_format="eef20d", token="local", log_dir=bad_dir, install_signal_handlers=False),
                camera_rig=camera, executor=executor, safety_api=api,
            )
            with (
                patch.object(camera, "close", wraps=camera.close) as close_camera,
                patch.object(executor, "close", wraps=executor.close) as close_executor,
                patch.object(client._transport, "close", wraps=client._transport.close) as close_transport,
                patch.object(client, "_restore_signals") as restore,
            ):
                with self.assertRaises(OSError):
                    client.run()
                for cleanup in (close_camera, close_executor, close_transport, restore):
                    cleanup.assert_called_once()

    def test_fallback_decline_aborts_chunk(self) -> None:
        from inference.robot.safety_fallback import (
            FallbackActionChunkInput, FallbackExecutionMode, FallbackSafeMotionExecutor, FallbackSafetyConfig,
        )

        executor = FallbackSafeMotionExecutor(
            FallbackSafetyConfig(mode=FallbackExecutionMode.STEP_CONFIRM), confirm_fn=lambda _: False
        )
        request = FallbackActionChunkInput(1, executor.read_observation(), np.zeros((2, 20)), "base_uncalibrated_test")
        report = executor.execute_chunk(request)
        self.assertTrue(report.aborted)
        self.assertEqual(report.executed_steps, 0)
        self.assertEqual(report.stop_reason, "operator_declined")

    def test_mock_camera_dir_and_staleness_checks(self) -> None:  # 测试目录图像加载及帧陈旧度/多相机时间偏斜门控
        with tempfile.TemporaryDirectory() as tmp:  # 创建临时图像目录
            root = Path(tmp)  # 封装为 Path 对象
            # 遍历三路相机及其测试 BGR 颜色（红、绿、蓝）
            for name, bgr_color in (("head", (0, 0, 255)), ("left_wrist", (0, 255, 0)), ("right_wrist", (255, 0, 0))):
                # 写入 160x120 纯色 PNG 文件供模拟相机读取
                cv2.imwrite(str(root / f"{name}.png"), np.full((120, 160, 3), bgr_color, dtype=np.uint8))

            rig = MockCameraRig(image_dir=root)  # 从临时目录初始化模拟相机组
            bundle = rig.capture(max_frame_age_ms=250.0, max_skew_ms=100.0)  # 采集一帧并检查帧龄≤250ms、偏斜≤100ms
            self.assertEqual(bundle.images["head"].shape, (224, 224, 3))  # 头部图应已缩放到 224x224x3
            self.assertEqual(int(bundle.images["head"][10, 10, 0]), 0)  # 顶部补边像素 R 通道应为 0
            self.assertEqual(int(bundle.images["head"][112, 112, 0]), 255)  # 中心红色像素 R 通道应为 255

        with self.assertRaises(CameraCaptureError):  # 期望超龄帧被拒绝
            MockCameraRig(synthetic_age_ms=500.0).capture(max_frame_age_ms=100.0)  # 模拟 500ms 陈旧帧超过 100ms 上限
        with self.assertRaises(CameraCaptureError):  # 期望过大跨相机时间差被拒绝
            MockCameraRig(synthetic_skew_ms=200.0).capture(max_skew_ms=50.0)  # 模拟 200ms 同步偏斜超过 50ms 上限

    def test_observation_to_state_20d_matches_scipy_colmajor_rot6d(self) -> None:  # 验证 eef20d 编码与 scipy 列主序 rot6d 一致
        api = load_safety_api(allow_fallback=True)  # 加载安全接口（允许回退存根）
        q_l = Rotation.from_euler("xyz", [15.0, -25.0, 40.0], degrees=True).as_quat()  # 生成左臂测试姿态 xyzw 四元数（度）
        q_r = Rotation.from_euler("xyz", [-30.0, 10.0, 85.0], degrees=True).as_quat()  # 生成右臂测试姿态 xyzw 四元数（度）
        obs = api.RobotObservation(  # 构造双臂机器人观测样本
            ts_ns=time.time_ns(),  # 纳秒时间戳
            left_pos=np.array([0.3, 0.2, 0.9]),  # 左臂末端位置（米）
            left_quat_xyzw=q_l,  # 左臂末端姿态四元数（xyzw）
            right_pos=np.array([0.4, -0.2, 0.85]),  # 右臂末端位置（米）
            right_quat_xyzw=q_r,  # 右臂末端姿态四元数（xyzw）
            left_gripper_01=0.25,  # 左夹爪归一化开合度
            right_gripper_01=0.75,  # 右夹爪归一化开合度
            neck_deg=np.zeros(3),  # 颈部三轴角度置零（度）
        )
        vec = observation_to_state_vector(obs, state_format="eef20d")  # 编码为基座系 20 维末端状态向量
        self.assertEqual(vec.shape, (20,))  # 断言输出维度为 20

        R_l = Rotation.from_quat(q_l).as_matrix()  # 用 scipy 计算左臂参考 3x3 旋转矩阵
        R_r = Rotation.from_quat(q_r).as_matrix()  # 用 scipy 计算右臂参考 3x3 旋转矩阵
        np.testing.assert_allclose(quat_xyzw_to_rotmat(q_l), R_l, atol=1e-6)  # 核对自研四元数转矩阵与 scipy 一致
        expected_r6_l = np.concatenate([R_l[:, 0], R_l[:, 1]])  # 拼接左臂旋转矩阵前两列得到列主序 rot6d
        expected_r6_r = np.concatenate([R_r[:, 0], R_r[:, 1]])  # 拼接右臂旋转矩阵前两列得到列主序 rot6d
        np.testing.assert_allclose(vec[3:9], expected_r6_l, atol=1e-6)  # 校验左臂 rot6d 切片（索引 3..8）
        np.testing.assert_allclose(vec[13:19], expected_r6_r, atol=1e-6)  # 校验右臂 rot6d 切片（索引 13..18）
        self.assertAlmostEqual(float(vec[9]), 0.25, places=6)  # 校验左夹爪状态位于索引 9
        self.assertAlmostEqual(float(vec[19]), 0.75, places=6)  # 校验右夹爪状态位于索引 19
        np.testing.assert_allclose(rotmat_to_rot6d_col_major(R_l), expected_r6_l, atol=1e-6)  # 核对 rotmat_to_rot6d_col_major 输出一致


class TestServerAndClientIntegration(unittest.TestCase):  # 验证工作站服务端与机载端客户端的端到端集成行为
    def test_auth_success_and_failure_and_bad_payloads(self) -> None:  # 测试 /health 鉴权成败与 /infer 非法载荷拦截
        with _BackgroundMockServer(token="tok-abc") as srv:  # 启动需要 tok-abc 鉴权的本地模拟服务
            with httpx.Client(timeout=2.0, trust_env=False) as hc:  # 禁用环境代理，直连本地回环服务
                self.assertEqual(hc.get(f"{srv.url}/health").status_code, 401)  # 无 Authorization 头应返回 401 未授权
                self.assertEqual(hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer wrong"}).status_code, 401)  # 错误令牌应返回 401
                r = hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer tok-abc"})  # 携带正确 Bearer 令牌请求健康接口
                self.assertEqual(r.status_code, 200)  # 鉴权通过应返回 200 OK
                body = r.json()  # 解析健康检查 JSON 响应体
                self.assertTrue(body["ready"])  # 服务启动后应处于就绪状态
                self.assertEqual(body["protocol_version"], PROTOCOL_VERSION)  # 协议版本应与常量一致
                self.assertFalse(body["has_norm_stats"])  # 默认模拟模型不包含归一化统计
                self.assertEqual(body["action_semantics"], "base_uncalibrated_test")  # 动作语义应匹配默认值

                r_bad = hc.post(  # 向 /infer 发送非协议格式的损坏字节流
                    f"{srv.url}/infer",  # 推理端点地址
                    content=b"not-a-valid-envelope",  # 缺少魔数与帧头的非法载荷
                    headers={"Authorization": "Bearer tok-abc", "Content-Type": CONTENT_TYPE_INFER},  # 携带合法鉴权与内容类型头
                )
                self.assertEqual(r_bad.status_code, 400)  # 服务端应返回 400 Bad Request

    def test_backpressure_returns_429_when_gpu_busy(self) -> None:  # 测试推理忙且零排队等待时触发 429 背压保护
        with _BackgroundMockServer(token="tok-busy", latency_ms=180.0, max_wait_ms=0.0) as srv:  # 模拟 180ms 推理延迟且不排队
            wire = encode_infer_request(_make_sample_request(frame_seq=1))  # 预编码二进制请求报文
            headers = {"Authorization": "Bearer tok-busy", "Content-Type": CONTENT_TYPE_INFER}  # 构造通用请求头

            def _call() -> int:  # 子线程函数：向 /infer 发送请求并返回 HTTP 状态码
                with httpx.Client(timeout=3.0, trust_env=False) as hc:  # 每个线程独立持有 httpx 客户端
                    return hc.post(f"{srv.url}/infer", content=wire, headers=headers).status_code  # 发送推理请求并提取状态码

            with ThreadPoolExecutor(max_workers=2) as pool:  # 创建双线程并发池模拟请求重叠
                f1 = pool.submit(_call)  # 提交第一个请求占据推理锁
                time.sleep(0.04)  # 错开 40ms 确保第一个请求已进入模拟推理区间
                f2 = pool.submit(_call)  # 在引擎繁忙期间提交第二个并发请求
                with httpx.Client(timeout=1.0, trust_env=False) as hc:  # 验证推理繁忙期间健康检查不被阻塞
                    hr = hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer tok-busy"})  # 请求 /health 探测存活
                    self.assertEqual(hr.status_code, 200)  # 健康检查应立即返回 200
                self.assertEqual(sorted([f1.result(), f2.result()]), [200, 429])  # 两个推理请求应恰好一个成功(200)一个被限流(429)

    def test_client_server_closed_loop_raw_and_jpeg_with_logging(self) -> None:  # 测试 raw/jpeg 两种编码下的完整闭环与日志落盘
        api = load_safety_api(allow_fallback=True)  # 加载安全接口（允许回退存根）
        with _BackgroundMockServer(token="tok-loop", latency_ms=3.0) as srv:  # 启动低延迟模拟推理服务
            for enc in ("raw_rgb224", "jpeg_q90"):  # 分别验证无损原始图与 JPEG 压缩图模式
                with tempfile.TemporaryDirectory() as tmp:  # 为每种模式分配独立日志目录
                    executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 构建不装信号处理的 dry_run 模拟执行器
                    cfg = ClientConfig(  # 组装机载同步推理客户端配置
                        state_format="eef20d",
                        server_url=srv.url,  # 指向本地模拟服务
                        token="tok-loop",  # 配置匹配令牌
                        task="test grasping cup",  # 设置测试语言指令
                        mode="dry_run",  # 演练模式不下发真机指令
                        # 设置当前测试轮次的图像编码方式（忽略字面量联合类型检查）
                        image_encoding=enc,  # type: ignore[arg-type]
                        steps=3,  # 执行 3 个推理控制步
                        k_exec=10,  # 每步执行动作块前 10 拍
                        hz=10.0,  # 控制频率 10 Hz
                        save_frames=(enc == "raw_rgb224"),  # 仅在 raw 模式下验证三路图像落盘
                        log_dir=tmp,  # 指定 JSONL 遥测日志输出目录
                        install_signal_handlers=False,  # 测试内禁用信号处理器接管
                    )
                    summary = SyncInferenceClient(cfg, camera_rig=MockCameraRig(), executor=executor, safety_api=api).run()  # 运行完整闭环直至完成 3 步
                    self.assertEqual(summary.steps_completed, 3)  # 应完整执行 3 步
                    self.assertFalse(summary.estopped)  # 不应触发急停
                    self.assertEqual(summary.last_chunk_shape, (50, 32))  # 最新动作块形状应为 (50, 32)
                    self.assertFalse(summary.has_norm_stats)  # 汇总元信息应反映无归一化统计
                    self.assertEqual(summary.action_semantics, "base_uncalibrated_test")  # 动作语义应透传服务端声明
                    assert summary.log_path is not None  # 断言已生成遥测日志文件路径
                    lines = [json.loads(line) for line in summary.log_path.read_text(encoding="utf-8").splitlines()]  # 逐行解析 JSONL 日志记录
                    self.assertEqual(lines[0]["event"], "session_start")  # 首条记录应为 session_start
                    self.assertEqual(len([e for e in lines if e["event"] == "step"]), 3)  # 应恰好包含 3 条 step 记录
                    self.assertEqual(lines[-1]["event"], "session_end")  # 末条记录应为 session_end
                    self.assertEqual(lines[-1]["steps_completed"], 3)  # 结束事件记录步数应为 3
                    if enc == "raw_rgb224":  # 若开启了帧落盘
                        self.assertEqual(len(list((Path(tmp) / "frames").glob("*.jpg"))), 9)  # 3 步×3 路相机应保存 9 张 JPEG

    def test_timeout_triggers_fail_closed_estop(self) -> None:  # 测试推理读取超时触发故障闭合急停
        api = load_safety_api(allow_fallback=True)  # 加载安全接口
        with _BackgroundMockServer(token="tok-slow", latency_ms=400.0) as srv:  # 模拟 400ms 慢响应服务
            with tempfile.TemporaryDirectory() as tmp:  # 创建临时日志目录
                executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 构建 dry_run 模拟执行器
                cfg = ClientConfig(  # 配置极短读取超时阈值
                    state_format="eef20d",
                    server_url=srv.url,  # 指向慢响应模拟服务
                    token="tok-slow",  # 匹配鉴权令牌
                    mode="dry_run",  # 演练模式
                    steps=5,  # 计划运行 5 步（预期第 1 步即急停）
                    read_timeout_s=0.08,  # 80ms 读取超时远小于 400ms 服务端延迟
                    max_consecutive_timeouts=1,  # 连续超时 1 次即锁存急停
                    log_dir=tmp,  # 保存日志以核对 estop 事件
                    install_signal_handlers=False,  # 禁用信号接管
                )
                summary = SyncInferenceClient(cfg, camera_rig=MockCameraRig(), executor=executor, safety_api=api).run()  # 运行客户端触发超时急停
                self.assertTrue(summary.estopped)  # 汇总结果应标记急停
                self.assertTrue(executor.is_estopped)  # 执行器内部急停锁应置位
                assert summary.stop_reason is not None  # 停机原因不得为空
                self.assertIn("network_timeout_or_disconnect", summary.stop_reason)  # 停机原因应指明网络超时或断连
                assert summary.log_path is not None  # 日志文件应已生成
                events = [json.loads(line)["event"] for line in summary.log_path.read_text(encoding="utf-8").splitlines()]  # 提取所有日志事件名
                self.assertIn("estop", events)  # 日志中必须显式记录 estop 事件

    def test_wrong_token_and_camera_failure_trigger_estop(self) -> None:  # 测试鉴权失败与相机采集故障均触发急停
        api = load_safety_api(allow_fallback=True)  # 加载安全接口
        with _BackgroundMockServer(token="tok-correct") as srv:  # 启动需要 tok-correct 的模拟服务
            exec1 = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 第一组执行器用于错误令牌测试
            s1 = SyncInferenceClient(  # 使用错误令牌发起闭环运行
                ClientConfig(state_format="eef20d", server_url=srv.url, token="tok-wrong", steps=3, install_signal_handlers=False),  # 传入不匹配令牌
                camera_rig=MockCameraRig(),  # 正常模拟相机
                executor=exec1,  # 绑定第一组执行器
                safety_api=api,  # 传入安全接口
            ).run()  # 启动并等待鉴权拒绝终止
            self.assertTrue(s1.estopped)  # 鉴权失败应触发急停
            self.assertTrue(exec1.is_estopped)  # 执行器应进入急停态
            self.assertEqual(s1.steps_completed, 0)  # 启动失败前完成步数应为 0

            exec2 = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 第二组执行器用于相机故障测试
            s2 = SyncInferenceClient(  # 在第 2 步注入相机采集异常
                ClientConfig(state_format="eef20d", server_url=srv.url, token="tok-correct", steps=4, install_signal_handlers=False),  # 使用正确令牌计划 4 步
                camera_rig=MockCameraRig(fail_on_step=2),  # 第 2 次采集时抛出 CameraCaptureError
                executor=exec2,  # 绑定第二组执行器
                safety_api=api,  # 传入安全接口
            ).run()  # 启动并等待第 2 步故障急停
            self.assertEqual(s2.steps_completed, 1)  # 仅第 1 步应成功完成
            self.assertTrue(s2.estopped)  # 第 2 步采图失败应触发急停
            self.assertTrue(exec2.is_estopped)  # 执行器应置为急停状态
            assert s2.stop_reason is not None  # 停机原因应非空
            self.assertIn("camera_capture_failed", s2.stop_reason)  # 停机原因应包含相机采集失败标识

    def test_heartbeat_watchdog_triggers_estop_on_server_drop(self) -> None:  # 测试后台心跳看门狗在服务端掉线后触发急停
        api = load_safety_api(allow_fallback=True)  # 加载安全接口
        srv = _BackgroundMockServer(token="tok-hb", latency_ms=2.0)  # 创建可手动中途停止的模拟服务
        srv.start()  # 显式启动服务以便在回调内断电
        try:  # 用 finally 兜底回收服务线程
            executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 构建模拟执行器
            orig_exec = executor.execute_chunk  # 保存原始 execute_chunk 方法引用

            def _slow_exec(chunk_input, k_exec=10, hz=10.0):  # 包装执行方法：第 1 步执行后停掉服务端并等待心跳超时
                res = orig_exec(chunk_input, k_exec=k_exec, hz=hz)  # 先正常执行当前动作块
                if chunk_input.frame_seq == 1:  # 在第 1 帧完成后模拟服务端宕机
                    srv.stop()  # 关闭后台 HTTP 服务
                    time.sleep(0.25)  # 停留 250ms 让后台心跳看门狗检出断连
                return res  # 返回原执行报告

            executor.execute_chunk = _slow_exec  # 替换执行器方法注入掉线场景
            summary = SyncInferenceClient(  # 以高频短超时心跳启动客户端
                ClientConfig(  # 配置客户端心跳参数
                    state_format="eef20d",
                    server_url=srv.url,  # 指向将被关闭的模拟服务
                    token="tok-hb",  # 匹配鉴权令牌
                    steps=5,  # 计划运行 5 步
                    heartbeat_interval_s=0.05,  # 每 50ms 发送一次 /health 心跳
                    health_timeout_s=0.1,  # 心跳请求超时阈值 100ms
                    max_consecutive_timeouts=1,  # 单次心跳失败即触发急停
                    install_signal_handlers=False,  # 禁用信号接管
                ),
                camera_rig=MockCameraRig(),  # 模拟相机采集
                executor=executor,  # 绑定注入断连钩子的执行器
                safety_api=api,  # 传入安全接口
            ).run()  # 执行直至看门狗触发急停
            self.assertTrue(summary.estopped)  # 客户端应因心跳中断进入急停
            self.assertTrue(executor.is_estopped)  # 执行器急停状态应为 True
            self.assertLess(summary.steps_completed, 5)  # 应在完成全部 5 步前被中止
        finally:  # 无论断言成败均确保服务端停机
            srv.stop()  # 幂等停止模拟服务

    def test_real_robot_safety_c1_integration_dry_run_step_confirm_and_estop(self) -> None:  # 验证对接真实 robot_safety C1 契约的各类模式
        """Cross-directory integration against the real ``robot_safety`` C1 safety contract."""
        api = load_safety_api(allow_fallback=False)  # 强制加载真实 robot_safety 模块（禁止回退存根）
        self.assertTrue(api.is_real_safety)  # 断言当前使用的是真实安全库
        self.assertEqual(api.backend_name, "robot_safety")  # 断言后端名称为 robot_safety

        with _BackgroundMockServer(token="tok-rs", latency_ms=2.0) as srv:  # 启动正常模拟推理服务
            with tempfile.TemporaryDirectory() as tmp:  # 为 dry_run 日志创建临时目录
                executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 构建真实 C1 的 dry_run 执行器
                summary = SyncInferenceClient(  # 运行 2 步 dry_run 闭环
                    ClientConfig(  # 配置演练参数
                        state_format="eef20d",
                        server_url=srv.url, token="tok-rs", mode="dry_run", steps=2, k_exec=10, hz=10.0,  # 2 步×10 拍@10Hz
                        log_dir=tmp, install_signal_handlers=False,  # 记录日志且不抢占信号
                    ),
                    camera_rig=MockCameraRig(),  # 模拟相机
                    executor=executor,  # 真实安全执行器（Mock 机器人后端）
                    safety_api=api,  # 真实安全 API
                ).run()  # 执行闭环
                self.assertEqual(summary.steps_completed, 2)  # 应完成 2 步
                self.assertFalse(summary.estopped)  # 不应急停
                assert summary.log_path is not None  # 日志路径应非空
                records = [json.loads(line) for line in summary.log_path.read_text(encoding="utf-8").splitlines()]  # 解析全部 JSONL 日志行
                self.assertEqual(records[0]["safety_backend"], "robot_safety")  # 会话头应标注真实安全后端
                step_recs = [r for r in records if r["event"] == "step"]  # 筛选出 step 事件记录
                self.assertEqual(len(step_recs), 2)  # 应包含 2 条 step 记录
                for sr in step_recs:  # 逐条核对演练报告
                    self.assertEqual(sr["safety_report"]["published_steps"], 0)  # dry_run 模式下真实发布步数必须为 0
                    self.assertEqual(sr["safety_report"]["executed_steps"], 10)  # 模拟校验通过的执行拍数应为 10

            prompts: list[str] = []  # 收集 step_confirm 人工确认提示语

            def _approve_first_two(prompt: str) -> bool:  # 模拟操作员仅放行前两次确认，第三次拒绝
                prompts.append(prompt)  # 记录收到的确认提示文本
                return len(prompts) <= 2  # 第 1、2 次返回 True，第 3 次返回 False 中止后续拍

            exec_sc = build_safety_executor(  # 构建绑定人工确认回调的 step_confirm 执行器
                api, mode="step_confirm", use_mock_robot=True, install_signal_handlers=False, confirm_fn=_approve_first_two  # 仅允许前 2 拍
            )
            summary_sc = SyncInferenceClient(  # 运行 1 步 k_exec=5 的逐拍确认闭环
                ClientConfig(state_format="eef20d", server_url=srv.url, token="tok-rs", mode="step_confirm", steps=1, k_exec=5, hz=10.0, install_signal_handlers=False),  # 预期在第 3 拍被拒
                camera_rig=MockCameraRig(),  # 模拟相机
                executor=exec_sc,  # 逐拍确认执行器
                safety_api=api,  # 真实安全 API
            ).run()  # 运行闭环
            self.assertEqual(summary_sc.steps_completed, 1)  # 当前 chunk 完成部分拍并正常返回 1 步
            self.assertEqual(len(prompts), 3)  # 应恰好弹出 3 次确认（前两次通过，第三次拒绝中止）

        with _BackgroundMockServer(token="tok-rs-slow", latency_ms=350.0) as slow_srv:  # 启动慢响应服务测试真实 C1 急停
            exec_to = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 创建真实安全执行器
            summary_to = SyncInferenceClient(  # 配置 60ms 读取超时触发急停
                ClientConfig(  # 客户端配置
                    state_format="eef20d",
                    server_url=slow_srv.url, token="tok-rs-slow", mode="dry_run", steps=3,  # 连接慢服务
                    read_timeout_s=0.06, max_consecutive_timeouts=1, install_signal_handlers=False,  # 超时 1 次即急停
                ),
                camera_rig=MockCameraRig(),  # 模拟相机
                executor=exec_to,  # 真实执行器
                safety_api=api,  # 真实安全 API
            ).run()  # 运行并触发超时
            self.assertTrue(summary_to.estopped)  # 汇总应为急停
            self.assertTrue(exec_to.is_estopped)  # 真实执行器应锁存急停
            assert exec_to.estop_reason is not None  # 急停原因应非空
            self.assertIn("network_timeout_or_disconnect", exec_to.estop_reason)  # 急停原因应记录网络超时/断连

    def test_calibrated_model_enforces_exact_state_dimension(self) -> None:  # 测试已标定服务端严格校验精确状态维度
        with _BackgroundMockServer(  # 启动期望 32 维状态、输出 20 维动作的标定模拟服务
            token="tok-cal", action_dim=20, has_norm_stats=True, action_semantics="canonical_e_star_20d"  # 默认 expected_state_dim=32
        ) as srv:
            wire_bad = encode_infer_request(_make_sample_request(state=np.zeros(20, dtype=np.float32)))  # 构造维度不足的 20 维请求
            wire_ok = encode_infer_request(_make_sample_request(state=np.zeros(32, dtype=np.float32)))  # 构造匹配期望的 32 维请求
            headers = {"Authorization": "Bearer tok-cal", "Content-Type": CONTENT_TYPE_INFER}  # 通用鉴权与内容类型头
            with httpx.Client(timeout=2.0, trust_env=False) as hc:  # 发起直连 HTTP 测试
                self.assertEqual(hc.post(f"{srv.url}/infer", content=wire_bad, headers=headers).status_code, 400)  # 20 维与期望 32 维不符应返回 400
                r_ok = hc.post(f"{srv.url}/infer", content=wire_ok, headers=headers)  # 发送合法 32 维请求
                self.assertEqual(r_ok.status_code, 200)  # 应返回 200 OK
                resp = decode_infer_response(r_ok.content)  # 解码二进制响应体
                self.assertTrue(resp.has_norm_stats)  # 响应应保留 has_norm_stats=True
                self.assertEqual(resp.action_semantics, "canonical_e_star_20d")  # 响应应保留规范动作语义标签
                self.assertEqual(resp.chunk.shape, (50, 20))  # 输出动作块形状应为 (50, 20)

    def test_robot_table_config_is_distinct_from_capture_calibration(self) -> None:
        from inference.configs.loader import load_robot_table_calibration
        from policy_contract import CANONICAL_TABLE_STATE_FORMAT
        from embodiment_specs import DEFAULT_BASE_LINK

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.json"
            record = {
                "schema": "autolife_table_v1", "base_link": DEFAULT_BASE_LINK, "translation_unit": "m",
                "axes": ["into_table", "left", "up"],
                "origin_m": [.32, .05, .76], "x_point_m": [.32, .4, .76], "y_point_m": [.02, .05, .76],
            }
            path.write_text(json.dumps(record))
            measured = load_robot_table_calibration(path)
            expected = np.array([[0.,-1.,0.,.32], [1.,0.,0.,.05], [0.,0.,1.,.76], [0.,0.,0.,1.]])
            np.testing.assert_allclose(measured, expected, atol=1e-12, rtol=0)
            matrix_record = {k:v for k,v in record.items() if k not in ("origin_m","x_point_m","y_point_m")}
            path.write_text(json.dumps({**matrix_record, "T_base_from_table": expected.tolist()}))
            np.testing.assert_array_equal(load_robot_table_calibration(path), expected)
            for change in ({"schema":"pika_table_v1"}, {"base_link":"base_link"}, {"translation_unit":"mm"},
                           {"y_point_m": [.32, .6, .76]}, {"y_point_m": [.52, .05, .76]},
                           {"axes":["left","into_table","up"]}, {"T_base_from_table": expected.tolist()},
                           {"T_world_from_table": expected.tolist()}):
                path.write_text(json.dumps({**record, **change}))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_robot_table_calibration(path)
            with self.assertRaisesRegex(ValueError, "T_base_from_table"):
                ClientConfig(token="unit", state_format=CANONICAL_TABLE_STATE_FORMAT).validate()
            flags, _ = parse_client_args(["--state-format", CANONICAL_TABLE_STATE_FORMAT, "--table-calibration", str(path)])
            self.assertEqual(Path(flags.table_calibration), path)

    def test_table_is_the_default_and_missing_calibration_stops_before_hardware(self) -> None:
        from unittest.mock import patch
        from inference.robot import client
        from policy_contract import CANONICAL_TABLE_STATE_FORMAT

        args, _ = parse_client_args([])
        self.assertEqual(args.state_format, CANONICAL_TABLE_STATE_FORMAT)
        self.assertEqual(ClientConfig().state_format, CANONICAL_TABLE_STATE_FORMAT)
        with patch.object(client, "load_safety_api") as api:
            with self.assertRaisesRegex(SystemExit, "table-calibration"):
                client.main(["--mock-camera", "--mock-robot", "--token", "offline"])
            api.assert_not_called()
        with self.assertRaisesRegex(ValueError, "T_base_from_table"):
            ClientConfig(token="offline").validate()

    def test_table_state_uses_measured_robot_table_and_both_wrists(self) -> None:
        from robot_safety.ros2_bridge import make_default_safe_observation
        from embodiment_specs import autolife_wrist_to_canonical
        from se3_math import pose_to_se3

        obs = make_default_safe_observation()
        base_table = np.array([[0., -1., 0., .3], [1., 0., 0., .02], [0., 0., 1., .76], [0., 0., 0., 1.]])
        fmt = "canonical_table_e_star_20d"
        with self.assertRaisesRegex(ValueError, "T_base_from_table"):
            observation_to_state_vector(obs, state_format=fmt)
        state = observation_to_state_vector(obs, state_format=fmt, T_base_from_table=base_table)
        for side, off in (("left", 0), ("right", 10)):
            tip = autolife_wrist_to_canonical(pose_to_se3(*obs.get_arm_pose(side)), side)
            x, y, z = tip[:3, 3]
            np.testing.assert_allclose(state[off:off+3], [y-.02, .3-x, z-.76], atol=1e-6)
        self.assertEqual(state.dtype, np.float32)

    def test_table_encoding_does_not_depend_on_head_feedback(self) -> None:
        from embodiment_specs import get_autolife_T_robot_from_e_star
        from inference.robot import (
            STATE_20D_DIM_NAMES as PKG_DIM_NAMES,
            STATE_20D_SHORT_NAMES as PKG_SHORT_NAMES,
            encode_robot_observation_state_20d as pkg_encode_obs_20d,
        )
        from inference.robot.state_encoder import (
            STATE_20D_DIM_NAMES,
            STATE_20D_SHORT_NAMES,
            encode_robot_observation_state_20d,
        )
        from policy_contract import (
            STATE_20D_SHORT_NAMES as CONTRACT_SHORT_NAMES,
            encode_autolife_state_20d,
        )
        import robot_safety.ros2_bridge as rs_ros
        from se3_math import make_se3

        self.assertIs(STATE_20D_SHORT_NAMES, CONTRACT_SHORT_NAMES)
        self.assertIs(STATE_20D_DIM_NAMES, CONTRACT_SHORT_NAMES)
        self.assertIs(PKG_SHORT_NAMES, CONTRACT_SHORT_NAMES)
        self.assertIs(PKG_DIM_NAMES, CONTRACT_SHORT_NAMES)
        self.assertIs(pkg_encode_obs_20d, encode_robot_observation_state_20d)

        for side in ("left", "right"):
            for ref in ("pad_bbox_center", "pad_area_centroid", "distal_tip"):
                T_re = get_autolife_T_robot_from_e_star(side, reference=ref)
                self.assertEqual(T_re.shape, (4, 4))

        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))
        obs_live = rs_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        self.assertIsNotNone(obs_live.leg_waist_deg)
        self.assertIsNotNone(obs_live.head_pos)
        self.assertIsNotNone(obs_live.head_quat_xyzw)

        vec_rp = encode_robot_observation_state_20d(obs_live, T_base_from_table=_BASE_TABLE)
        self.assertEqual(vec_rp.dtype, np.float64)
        vec_inf = observation_to_state_vector(obs_live, state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE)
        self.assertEqual(vec_inf.shape, (20,))
        self.assertEqual(vec_inf.dtype, np.float32)
        np.testing.assert_allclose(vec_inf, vec_rp, atol=1e-6)


        T_B_wl = make_se3(quat_xyzw_to_rotmat(obs_live.left_quat_xyzw), obs_live.left_pos)
        T_B_wr = make_se3(quat_xyzw_to_rotmat(obs_live.right_quat_xyzw), obs_live.right_pos)
        vec_contract = encode_autolife_state_20d(
            T_B_wl,
            obs_live.left_gripper_01 * 0.090,
            T_B_wr,
            obs_live.right_gripper_01 * 0.090,
            T_base_from_table=_BASE_TABLE,
        )
        np.testing.assert_allclose(vec_rp, vec_contract, atol=1e-12)
        obs_changed = obs_live.copy()
        obs_changed.head_pos = np.array([1.5, -1.2, 0.55])
        obs_changed.head_quat_xyzw = np.array([1.0, 0.0, 0.0, 0.0])
        obs_changed.neck_deg = np.array([15.0, -5.0, 35.0])
        obs_changed.leg_waist_deg = np.array([5.0, 20.0, -15.0, 10.0])
        obs_missing = obs_live.copy()
        obs_missing.head_pos = obs_missing.head_quat_xyzw = None
        obs_missing.neck_deg = obs_missing.leg_waist_deg = None
        for obs in (obs_changed, obs_missing):
            np.testing.assert_array_equal(vec_rp, encode_robot_observation_state_20d(obs, T_base_from_table=_BASE_TABLE))
            np.testing.assert_array_equal(
                vec_inf, observation_to_state_vector(obs, state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE)
            )

        bad_bool_obs = obs_live.copy()
        bad_bool_obs.left_gripper_01 = True  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            encode_robot_observation_state_20d(bad_bool_obs, T_base_from_table=_BASE_TABLE)

    def test_unsupported_state_formats_are_rejected_before_inference(self) -> None:
        from inference.workstation.checkpoint_validator import (
            load_deploy_metadata, validate_canonical_checkpoint_contract,
        )
        from policy_contract import CANONICAL_20D_ACTION_FIELDS, CANONICAL_TABLE_STATE_FORMAT, TABLE_AXES

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            params = dict(ckpt_path=path, has_norm_stats=True, action_dim=20, preprocessor=None, postprocessor=None)
            deploy = {
                **CANONICAL_20D_ACTION_FIELDS, "mode": "umi_ego", "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
                "table_axes": list(TABLE_AXES), "table_fingerprint": "b" * 64,
            }
            validate_canonical_checkpoint_contract(**params, deploy_meta=deploy)
            for corrupt in ({"table_axes": None}, {"table_fingerprint": None}, {"table_fingerprint": "not-a-hash"}):
                with self.subTest(corrupt=corrupt), self.assertRaises(RuntimeError):
                    validate_canonical_checkpoint_contract(**params, deploy_meta={**deploy, **corrupt})
            with self.assertRaisesRegex(RuntimeError, "lacks"):
                validate_canonical_checkpoint_contract(**params, deploy_meta=None)
            for fmt in (None, "", "unknown_e_star_20d"):
                with self.subTest(fmt=fmt), self.assertRaisesRegex(RuntimeError, "expected_state_format"):
                    validate_canonical_checkpoint_contract(**params, deploy_meta={**deploy, "expected_state_format": fmt})
            (path / "autolife_deploy_meta.json").write_text(json.dumps(deploy))
            (path / "pi05_training_meta.json").write_text(json.dumps({**deploy, "expected_state_format": "unknown"}))
            with self.assertRaisesRegex(ValueError, "Conflicting checkpoint"):
                load_deploy_metadata(path)
            cfg = path / "robot.json"
            cfg.write_text(json.dumps({"rollout": {"state_format": "unknown_e_star_20d"}}))
            with self.assertRaises(SystemExit):
                parse_client_args(["--config", str(cfg)])
            with self.assertRaises(ValueError):
                ClientConfig(token="tok", state_format="unknown_e_star_20d").validate()

    def test_calibrated_canonical_e_star_end_to_end_and_state_mismatch_guard(self) -> None:  # 测试标定模型端到端运行及状态格式失配阻断
        api = load_safety_api(allow_fallback=False)  # 强制使用真实 robot_safety 库
        with _BackgroundMockServer(  # 启动期望 20 维规范动作与状态的模拟服务端
            token="tok-ft", action_dim=20, expected_state_dim=20, has_norm_stats=True,
            action_semantics="canonical_e_star_20d", expected_state_format="canonical_table_e_star_20d",
        ) as srv:
            exec_bad = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 错误状态格式组的执行器
            sum_bad = SyncInferenceClient(  # 用未标定 eef20d 请求标定规范模型
                ClientConfig(server_url=srv.url, token="tok-ft", mode="dry_run", state_format="eef20d", steps=2, install_signal_handlers=False),  # 刻意错配 state_format
                camera_rig=MockCameraRig(),  # 模拟相机
                executor=exec_bad,  # 绑定执行器
                safety_api=api,  # 真实安全接口
            ).run()  # 运行并预期在握手门控拦截
            self.assertTrue(sum_bad.estopped)  # 状态格式不匹配必须急停
            self.assertEqual(sum_bad.steps_completed, 0)  # 应阻止执行任何推理步
            self.assertIn("state_format_mismatch", sum_bad.stop_reason or "")  # 停机原因应指明状态格式不匹配

            exec_ok = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 正确状态格式组的执行器
            sum_ok = SyncInferenceClient(  # 使用匹配的 canonical_table_e_star_20d 运行闭环
                ClientConfig(  # 客户端配置
                    server_url=srv.url, token="tok-ft", mode="dry_run", state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE,
                    steps=2, k_exec=3, install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),  # 模拟相机
                executor=exec_ok,  # 绑定执行器
                safety_api=api,  # 真实安全接口
            ).run()  # 执行 2 步闭环
            self.assertFalse(sum_ok.estopped, f"Unexpected estop: {sum_ok.stop_reason}")  # 不应发生意外急停
            self.assertEqual(sum_ok.steps_completed, 2)  # 应完整完成 2 步
            self.assertEqual(sum_ok.action_semantics, "canonical_e_star_20d")  # 动作语义应透传规范 20D 标签
            self.assertEqual(sum_ok.last_chunk_shape, (50, 20))  # 动作块形状应为 (50, 20)

    def test_strict_init_state_ood_guard(self) -> None:
        from inference.robot.safety_adapter import CANONICAL_BIMANUAL_WS_MIN_M, register_calibrated_canonical_adapter  # 规范双臂工作空间下界与适配器注册
        import robot_safety.ros2_bridge as rs_ros  # ROS 观测构造桥接工具

        api = load_safety_api(allow_fallback=False)  # 强制加载真实 robot_safety
        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))  # 读取真机待机位姿 JSON
        obs_standby = rs_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])  # 构造待机态机器人观测
        obs_standby.ts_ns, obs_standby.recv_monotonic_ns = time.time_ns(), time.monotonic_ns()  # 刷新为当前墙钟与单调时钟时间戳防止判陈旧

        baseline = observation_to_state_vector(obs_standby, state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE)
        center = baseline.copy()
        center[10] += 0.1
        q01, q99 = tuple(center - 0.01), tuple(center + 0.01)

        with _BackgroundMockServer(  # 启动带期望格式、标定指纹及状态分位数的模拟服务
            token="tok-ready", action_dim=20, expected_state_dim=20, has_norm_stats=True,  # 20D 标定模型配置
            action_semantics="canonical_e_star_20d", expected_state_format="canonical_table_e_star_20d",
            calibration_fingerprint="237273701ff96cccfe05e6d4", state_q01=q01, state_q99=q99,  # 注入标定指纹与 OOD 分位边界
        ) as srv:
            exec_umi_mismatch = build_safety_executor(  # 构建错配状态格式测试用执行器
                api, mode="dry_run", active_arms=("left", "right"), use_mock_robot=True, install_signal_handlers=False  # 启用双臂 dry_run
            )
            sum_mismatch = SyncInferenceClient(
                ClientConfig(  # 客户端配置
                    server_url=srv.url, token="tok-ready", mode="dry_run",  # 连接地址与模式
                    state_format="eef20d", active_arms=("left", "right"),
                    steps=1, install_signal_handlers=False,  # 计划 1 步（预期握手即拒）
                ),
                camera_rig=MockCameraRig(),  # 模拟相机
                executor=exec_umi_mismatch,  # 绑定执行器
                safety_api=api,  # 真实安全 API
            ).run()  # 运行并触发格式失配保护
            self.assertTrue(sum_mismatch.estopped)  # 必须急停拒绝运行
            self.assertIn("state_format_mismatch", sum_mismatch.stop_reason or "")  # 停机原因应指明格式不匹配

            cfg_rs = api.SafetyConfig(  # 构造 closed_loop_safe 双臂安全配置
                mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),  # 闭环安全模式且双臂受控
                ws_min_m=CANONICAL_BIMANUAL_WS_MIN_M, install_signal_handlers=False,  # 使用规范双臂工作空间下界（米）
            )
            exec_ood = api.SafeMotionExecutor.from_mock(cfg_rs, initial_obs=obs_standby.copy())  # 以待机位姿初始化 Mock 机器人
            register_calibrated_canonical_adapter(exec_ood, api)  # 注册规范 E* 20D 动作适配器
            sum_ood = SyncInferenceClient(
                ClientConfig(  # 客户端配置
                    server_url=srv.url, token="tok-ready", mode="closed_loop_safe",  # 闭环安全模式
                    state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE, active_arms=("left", "right"),  # 格式匹配服务端
                    strict_init_state=True, steps=1, hz=50.0, install_signal_handlers=False,  # 待机态直接送入应触发 OOD 拒绝
                ),
                camera_rig=MockCameraRig(),  # 模拟相机
                executor=exec_ood,  # 待机态执行器
                safety_api=api,  # 真实安全 API
            ).run()  # 运行并预期第 0 步拦停
            self.assertTrue(sum_ood.estopped)  # 初始状态越界必须急停
            self.assertEqual(sum_ood.steps_completed, 0)  # 不得执行任何策略步
            self.assertIn("Initial observation.state OOD", sum_ood.stop_reason or "")  # 停机原因应包含初始状态 OOD 提示
            self.assertEqual(exec_ood.backend.published_eef_commands, [])
            self.assertEqual(exec_ood.backend.published_gripper_commands, [])

            obs_missing = obs_standby.copy()
            obs_missing.neck_deg = obs_missing.head_pos = obs_missing.head_quat_xyzw = obs_missing.leg_waist_deg = None
            exec_missing = api.SafeMotionExecutor.from_mock(cfg_rs, initial_obs=obs_missing)
            register_calibrated_canonical_adapter(exec_missing, api)
            summary = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url, token=srv.token, mode="closed_loop_safe",
                    state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE, active_arms=("left", "right"),
                    strict_init_state=True, steps=1, install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(), executor=exec_missing, safety_api=api,
            ).run()
            self.assertTrue(summary.estopped)
            self.assertIn("Initial observation.state OOD", summary.stop_reason or "")
            self.assertEqual(exec_missing.backend.published_eef_commands, [])
            self.assertEqual(exec_missing.backend.published_gripper_commands, [])

    def test_first_inference_uses_feedback_before_any_motion(self) -> None:
        from inference.configs import DEFAULT_ROBOT_CONFIG_PATH
        from inference.robot.safety_adapter import register_calibrated_canonical_adapter
        from robot_safety.ros2_bridge import combine_feedback_to_observation

        args, _ = parse_client_args(["--config", str(DEFAULT_ROBOT_CONFIG_PATH)])
        api = load_safety_api(allow_fallback=False)
        snapshot = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))
        obs = combine_feedback_to_observation(snapshot["raw_eef_msg"], snapshot["raw_joints_msg"])
        expected = observation_to_state_vector(obs, state_format=args.state_format, T_base_from_table=_BASE_TABLE)
        for mode in ("closed_loop_safe", "dry_run"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, _BackgroundMockServer(
                action_dim=20, expected_state_dim=20, has_norm_stats=True,
                action_semantics="canonical_e_star_20d", expected_state_format=args.state_format,
                state_q01=tuple(expected - 0.001), state_q99=tuple(expected + 0.001),
            ) as srv:
                cfg_rs = api.SafetyConfig(
                    mode=api.ExecutionMode(mode), active_arms=("left", "right"),
                    table_height_m=args.table_height_m, install_signal_handlers=False,
                )
                executor = api.SafeMotionExecutor.from_mock(cfg_rs, initial_obs=obs)
                register_calibrated_canonical_adapter(executor, api)
                infer = srv.engine.infer
                first_requests = []

                def capture_first(req):
                    if req.frame_seq == 1:
                        first_requests.append(req.state.copy())
                        self.assertEqual(executor.backend.published_eef_commands, [])
                        self.assertEqual(executor.backend.published_gripper_commands, [])
                    return infer(req)

                srv.engine.infer = capture_first
                summary = SyncInferenceClient(
                    ClientConfig(
                        server_url=srv.url, token=srv.token, mode=mode, state_format=args.state_format, T_base_from_table=_BASE_TABLE,
                        active_arms=cfg_rs.active_arms, strict_init_state=args.strict_init_state,
                        steps=2, k_exec=2, hz=15.0, log_dir=tmp, install_signal_handlers=False,
                    ),
                    camera_rig=MockCameraRig(), executor=executor, safety_api=api,
                ).run()
                self.assertFalse(summary.estopped, summary.stop_reason)
                self.assertEqual(summary.steps_completed, 2)
                self.assertEqual(len(first_requests), 1)
                np.testing.assert_array_equal(first_requests[0], expected)
                assert summary.log_path is not None
                records = [json.loads(line) for line in summary.log_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(records[1]["state"], [round(float(v), 6) for v in expected])
                if mode == "dry_run":
                    self.assertEqual(executor.backend.published_eef_commands, [])
                    self.assertEqual(executor.backend.published_gripper_commands, [])
                else:
                    self.assertEqual(len(executor.backend.published_eef_commands), 4)
                    self.assertEqual(len(executor.backend.published_gripper_commands), 4)

    def test_p0_01_adapter_rejects_near_collinear_rot6d_zero_publish(self) -> None:
        """P0-01 + P2-09: near-collinear rot6d (±1e-7) must be rejected before ANY Mock publish."""
        from inference.robot import safety_adapter as rs_adapter  # 安全适配器模块（含导出旋转转换符号）
        from inference.workstation.mock_engine import EngineOutput
        from inference.workstation.checkpoint_validator import DEFAULT_PI05_BASE_CHECKPOINT  # 默认 pi0.5 基础权重路径常量
        import robot_safety.ros2_bridge as rs_ros  # MockRobotBackend 所在桥接模块

        for sym in ("quat_xyzw_to_rotmat", "rotmat_to_quat_xyzw", "rotmat_to_rot6d_colmajor", "rot6d_colmajor_to_rotmat"):  # 核对公开旋转工具导出契约
            self.assertIn(sym, rs_adapter.__all__)  # 必须列入模块 __all__
            self.assertTrue(hasattr(rs_adapter, sym))  # 模块属性必须实际存在

        self.assertEqual(DEFAULT_PI05_BASE_CHECKPOINT, str(PI05_BASE_SNAPSHOT))  # 校验默认基础模型快照路径与本测试常量一致

        api = load_safety_api(allow_fallback=False)  # 强制加载真实 robot_safety
        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))  # 读取待机位姿 JSON
        obs_standby = rs_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])  # 构造待机观测
        obs_standby.ts_ns, obs_standby.recv_monotonic_ns = time.time_ns(), time.monotonic_ns()  # 刷新观测时间戳为当前时刻

        base = observation_to_state_vector(obs_standby, state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE).astype(np.float64)
        rotation = rs_adapter.rot6d_colmajor_to_rotmat(base[3:9])
        r6_f32 = rs_adapter.rotmat_to_rot6d_colmajor(rotation)
        self.assertEqual(r6_f32.dtype, np.float32)
        np.testing.assert_allclose(rs_adapter.quat_xyzw_to_rotmat(rs_adapter.rotmat_to_quat_xyzw(rotation)), rotation, atol=1e-12)
        c0, c1 = base[3:6].copy(), base[6:9].copy()

        with _BackgroundMockServer(  # 启动匹配的标定模拟服务
            token="tok-p0-01", action_dim=20, expected_state_dim=20, has_norm_stats=True,  # 20D 标定模型参数
            action_semantics="canonical_e_star_20d", expected_state_format="canonical_table_e_star_20d",
        ) as srv:
            for sign in (+1.0, -1.0):  # 分别构造正向与反向近共线扰动
                perturbed = base.copy()  # 复制基准目标状态
                perturbed[6:9] = c0 + sign * 1e-7 * c1  # 将第二列改为 c0 ± 1e-7*c1 制造退化近共线 rot6d

                with self.assertRaises(ValueError):  # 适配器 rot6d 解码必须拒绝近共线输入
                    rs_adapter.rot6d_colmajor_to_rotmat(perturbed[3:9])  # 触发正交化退化检查
                with self.assertRaises(ValueError):
                    api.raw_module.rot6d_col_major_to_rotmat(perturbed[3:9])

                cfg_rs = api.SafetyConfig(  # 构造闭环安全模式配置
                    mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),  # 闭环安全双臂模式
                    ws_min_m=rs_adapter.CANONICAL_BIMANUAL_WS_MIN_M, install_signal_handlers=False,  # 规范工作空间下界
                )
                mock_backend_direct = rs_ros.MockRobotBackend(initial_obs=obs_standby.copy())
                with api.SafeMotionExecutor(cfg_rs, backend=mock_backend_direct) as exec_direct:
                    rs_adapter.register_calibrated_canonical_adapter(exec_direct, api)
                    step = exec_direct.validate_and_step(
                        obs_standby, raw_action=perturbed, action_semantics="canonical_e_star_20d"
                    )
                    self.assertFalse(step.accepted)
                    self.assertIn("Collinear", step.rejection_reason or "")
                client_cfg = ClientConfig(
                    server_url=srv.url, token="tok-p0-01", mode="closed_loop_safe",  # 连接参数与安全模式
                    state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE, active_arms=("left", "right"),  # 状态格式与活跃臂
                    steps=1, hz=10.0, install_signal_handlers=False,
                )
                chunk = np.tile(perturbed.astype(np.float32), (srv.engine.chunk_size, 1))
                srv.engine.infer = lambda req: EngineOutput(chunk, 0.0, 0.0, 0.0)
                self.assertEqual(len(mock_backend_direct.published_eef_commands), 0)  # 断言 EEF 发布次数严格为 0
                self.assertEqual(len(mock_backend_direct.published_gripper_commands), 0)  # 断言夹爪发布次数严格为 0

                mock_backend_client = rs_ros.MockRobotBackend(initial_obs=obs_standby.copy())  # 创建端到端客户端用的 Mock 后端
                exec_client = api.SafeMotionExecutor(cfg_rs, backend=mock_backend_client)  # 绑定客户端执行器
                rs_adapter.register_calibrated_canonical_adapter(exec_client, api)  # 注册规范适配器
                summary = SyncInferenceClient(client_cfg, camera_rig=MockCameraRig(), executor=exec_client, safety_api=api).run()  # 经完整客户端入口运行
                self.assertIn("Collinear", summary.stop_reason or "")
                self.assertEqual(summary.steps_completed, 0)  # 完成步数必须为 0
                self.assertEqual(len(mock_backend_client.published_eef_commands), 0)  # 端到端路径 EEF 发布次数严格为 0
                self.assertEqual(len(mock_backend_client.published_gripper_commands), 0)  # 端到端路径夹爪发布次数严格为 0

    def test_cowork_p0_p1_regressions(self) -> None:  # 集中回归 P0/P1 关键安全缺陷与严格协议类型检查
        """Regression suite for P0-01..P0-11, P1-04..P1-10, and strict protocol types."""
        import robot_safety.ros2_bridge as rs_ros  # ROS 后端模拟与解析工具
        from inference.robot.camera_image import compute_camera_skew_ms, compute_frame_age_ms  # 帧龄与多相机偏斜计算函数
        from inference.shared.protocol import HealthResponse, validate_action_chunk  # 健康响应模型与动作块校验函数
        from inference.workstation.checkpoint_validator import (  # 权重校验与相机映射工具
            resolve_camera_feature_map,  # 将模型特征名映射到规范相机名
            verify_and_strict_load_pi05_weights,  # 严格校验并加载 pi0.5 权重文件
        )
        from embodiment_specs import get_autolife_T_robot_from_e_star
        from inference.workstation.pi05_engine import PI05InferenceEngine

        api = load_safety_api(allow_fallback=False)  # 强制加载真实 robot_safety

        # P0-01: Subprocess SIGINT/SIGTERM with BOTH robot_safety and Client handlers must NOT deadlock
        # P0-01：同时挂载 robot_safety 与 Client 信号处理器时，连续 SIGTERM 不得死锁且须锁存急停
        repo_paths = [
            str(_EXPERIMENT_ROOT / s) if s else str(_EXPERIMENT_ROOT)
            for s in ("", "core", "embodiment", "policy", "robot_ops")
        ]
        sig_code = (  # 拼接在子进程中执行的信号可重入防死锁脚本
            "import os, signal, sys; "  # 引入进程发信号与模块路径工具
            f"sys.path[:0] = {repo_paths!r}; "  # 注入实验根目录及分类目录路径
            "from inference.robot.safety_adapter import load_safety_api, build_safety_executor; "  # 导入安全适配工厂
            "from inference.robot.client import ClientConfig, SyncInferenceClient; "  # 导入客户端配置与主类
            "from inference.robot.mock_camera import MockCameraRig; "  # 导入模拟相机
            "api = load_safety_api(allow_fallback=False); "  # 加载真实 C1 安全库
            "ex = build_safety_executor(api, mode='dry_run', use_mock_robot=True, install_signal_handlers=True); "  # 启用执行器信号处理器
            f"cl = SyncInferenceClient(ClientConfig(T_base_from_table={_BASE_TABLE.tolist()!r}, token='t', install_signal_handlers=True), "  # 启用客户端链式信号处理器
            "camera_rig=MockCameraRig(), executor=ex, safety_api=api); "  # 完成客户端实例化
            "prev = cl._install_signals(); "  # 叠加安装客户端信号钩子并保存旧处理器
            "os.kill(os.getpid(), signal.SIGTERM); "  # 首次向自身发送 SIGTERM
            "os.kill(os.getpid(), signal.SIGTERM); "  # 再次发送 SIGTERM 验证重复触发不死锁
            "assert ex.is_estopped; "  # 断言执行器已进入急停态
            "assert ex.estop_reason is not None; "  # 断言记录了急停原因
            "cl._restore_signals(prev); ex.close(); print('SIG_OK')"  # 恢复信号处理器、关闭执行器并打印通过标记
        )
        proc = subprocess.run([sys.executable, "-c", sig_code], capture_output=True, text=True, timeout=5.0, check=False)  # 5 秒超时运行子进程防止死锁卡死
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)  # 子进程必须正常退出
        self.assertIn("SIG_OK", proc.stdout)  # 输出须包含信号回归通过标识

        # P0-02 & P0-03 & P1-06
        # P0-02/P0-03/P1-06：空权重目录阻断、非法推理步数拦截与空相机占位过滤
        with tempfile.TemporaryDirectory() as empty_ckpt:  # 创建不含权重文件的空目录
            with self.assertRaises(FileNotFoundError):  # 期望严格权重加载抛出 FileNotFoundError
                verify_and_strict_load_pi05_weights(object(), Path(empty_ckpt))  # 验证不会静默跳过缺失权重
        with self.assertRaises(ValueError):  # 期望负数去噪推理步数抛出 ValueError
            PI05InferenceEngine(checkpoint="/nonexistent", num_inference_steps=-1)  # 触发参数合法性校验
        cam_map = resolve_camera_feature_map([  # 解析包含占位空相机的模型特征列表
            "observation.images.left_wrist_0_rgb",  # 左腕 RGB 特征
            "observation.images.right_wrist_0_rgb",  # 右腕 RGB 特征
            "observation.images.empty_camera_0",  # 应被忽略的空相机占位特征
        ])
        self.assertEqual(  # 断言映射表仅保留真实存在的双腕相机
            cam_map,  # 实际解析结果
            {"left_wrist": "observation.images.left_wrist_0_rgb", "right_wrist": "observation.images.right_wrist_0_rgb"},  # 期望双腕映射
        )
        self.assertNotIn("head", cam_map)  # 断言空占位相机未被误映射为头部相机

        # P0-04: Fingertip table penetration and bimanual collision rejected
        # P0-04：拦截指尖穿透桌面高度与双臂末端过近碰撞风险
        ex_tbl = build_safety_executor(  # 构建桌面高度设为 0.920 m 的双臂安全执行器
            api, mode="dry_run", active_arms=("left", "right"), table_height_m=0.920, use_mock_robot=True, install_signal_handlers=False  # 演练模式 Mock 后端
        )
        obs_pitched = rs_ros.make_default_safe_observation()  # 构造默认安全位姿观测
        obs_pitched.left_pos, obs_pitched.right_pos = np.array([0.30, 0.20, 0.99]), np.array([0.30, -0.20, 0.99])  # 腕部高度 0.99 m（高于桌面 70 mm）
        obs_pitched.right_quat_xyzw = Rotation.from_euler("xyz", [-90.0, 35.0, 0.0], degrees=True).as_quat()  # 设置右腕俯仰姿态使指尖下探
        T_re_r = get_autolife_T_robot_from_e_star("right")  # 读取右腕到规范指尖 E* 的偏移外参
        # 若 +35° 俯仰未穿破 0.920 m 桌面，则改为 -35° 俯仰确保指尖低于桌面
        if float((obs_pitched.right_pos + Rotation.from_quat(obs_pitched.right_quat_xyzw).as_matrix() @ T_re_r[:3, 3])[2]) >= 0.920:
            obs_pitched.right_quat_xyzw = Rotation.from_euler("xyz", [-90.0, -35.0, 0.0], degrees=True).as_quat()  # 反转俯仰角使指尖下穿桌面
        res_tip = ex_tbl.validate_and_step(  # 执行单步安全校验
            obs_pitched,  # 当前腕部高于桌面但指尖穿桌的观测
            target_poses={"left": (obs_pitched.left_pos, obs_pitched.left_quat_xyzw), "right": (obs_pitched.right_pos, obs_pitched.right_quat_xyzw)},  # 保持原地目标
            target_grippers_01={"left": 0.8, "right": 0.8},  # 夹爪开度目标
        )
        self.assertFalse(res_tip.accepted)  # 安全护栏必须拒绝指尖穿桌动作
        self.assertIn("fingertip Z=", res_tip.rejection_reason or "")  # 拒绝理由应包含指尖 Z 高度告警
        ex_tbl.close()  # 释放执行器资源

        ex_col = build_safety_executor(  # 构建用于双臂自碰撞检测的安全执行器
            api, mode="dry_run", active_arms=("left", "right"), table_height_m=0.920, use_mock_robot=True, install_signal_handlers=False  # 启用双臂
        )
        obs_col = rs_ros.make_default_safe_observation()  # 初始化默认安全观测
        obs_col.left_pos, obs_col.right_pos = np.array([0.30, 0.005, 1.05]), np.array([0.30, -0.005, 1.05])  # 左右腕仅相距 10 mm
        res_col = ex_col.validate_and_step(  # 提交双臂向中线重合点移动的目标
            obs_col,  # 近距观测
            target_poses={"left": (np.array([0.30, 0.0, 1.05]), obs_col.left_quat_xyzw), "right": (np.array([0.30, 0.0, 1.05]), obs_col.right_quat_xyzw)},  # 目标重合引发碰撞
            target_grippers_01={"left": 0.8, "right": 0.8},  # 夹爪目标
        )
        self.assertFalse(res_col.accepted)  # 必须拒绝双臂碰撞目标
        self.assertIn("collision", (res_col.rejection_reason or "").lower())  # 拒绝理由应包含 collision
        ex_col.close()  # 关闭执行器

        # P0-05 & P2: Per-step contract mismatch rejected + strict protocol types
        # P0-05 与 P2：严格拒绝字符串布尔/数字等弱类型字段，并拦截推理途中模型契约突变
        with self.assertRaises(ProtocolError):  # ready 字段传字符串 "false" 必须报 ProtocolError
            HealthResponse.from_dict({  # 构造含错误布尔类型的健康检查字典
                "protocol_version": PROTOCOL_VERSION, "status": "ok", "ready": "false", "busy": False,  # ready 刻意写成字符串
                "model_id": "m", "chunk_size": 50, "action_dim": 20, "expected_state_dim": 20,  # 基础维度元数据
                "has_norm_stats": True, "action_semantics": "canonical_e_star_20d", "server_ts_ns": time.time_ns(),  # 语义与时间戳
            })
        with self.assertRaises(ProtocolError):  # 动作块包含 bool 或字符串元素时必须报错
            # 刻意传入非法混合类型二维列表（忽略静态类型检查）
            validate_action_chunk([[True, "1.23"]])  # type: ignore[list-item]

        def _mismatch_handler(request: httpx.Request) -> httpx.Response:  # MockTransport：握手返回 model_A，推理时突变为 model_B
            if request.url.path == "/health":  # 健康握手阶段返回 32D 未标定模型契约
                return httpx.Response(  # 构造 HTTP 200 健康响应
                    200,  # 状态码 200
                    json=HealthResponse(  # 声明 model_A 元信息
                        status="ok", ready=True, busy=False, model_id="model_A", checkpoint="ckpt_A",  # 初始模型标识
                        device="cpu", dtype="float32", chunk_size=50, action_dim=32, expected_state_dim=32,  # 初始 32D 契约
                        has_norm_stats=False, action_semantics="base_uncalibrated_test", warmup_done=True,  # 无统计未标定语义
                        requests_served=0, server_ts_ns=time.time_ns(),  # 请求计数与时间戳
                    ).to_dict(),  # 序列化为 JSON 字典
                )
            req_dec = decode_infer_request(request.content)  # 解码 /infer 请求体以回填 ID 与帧号
            resp = InferResponse(  # 构造与握手契约完全不一致的响应（20D model_B）
                request_id=req_dec.request_id, frame_seq=req_dec.frame_seq, server_ts_ns=time.time_ns(),  # 保持会话标识一致
                chunk=np.zeros((50, 20), dtype=np.float32), infer_ms=1.0, decode_ms=0.1,  # 维度突变至 20
                has_norm_stats=True, action_semantics="canonical_e_star_20d", model_id="model_B",  # 语义与模型 ID 均突变
            )
            return httpx.Response(200, content=encode_infer_response(resp))  # 返回二进制编码后的突变响应

        hc_mis = httpx.Client(transport=httpx.MockTransport(_mismatch_handler))  # 使用内存 MockTransport 挂载篡改服务端
        ex_mis = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 创建 dry_run 执行器
        sum_mis = SyncInferenceClient(  # 运行客户端验证每步契约复核门控
            ClientConfig(state_format="eef20d", server_url="http://mock", token="tok", mode="dry_run", steps=1, install_signal_handlers=False),  # 计划 1 步
            camera_rig=MockCameraRig(), executor=ex_mis, safety_api=api, http_client=hc_mis,  # 注入模拟 HTTP 客户端
        ).run()  # 执行并预期因契约漂移急停
        self.assertTrue(sum_mis.estopped)  # 契约突变必须急停
        self.assertEqual(sum_mis.steps_completed, 0)  # 不得接受突变模型返回的动作
        self.assertIn("model_contract_mismatch", sum_mis.stop_reason or "")  # 停机原因应指明模型契约不匹配
        hc_mis.close()  # 关闭 HTTP 客户端

        # P0-07, P0-08, P0-11: Simulated-clock watchdog gap, STEP_CONFIRM expired anchor, mid-publish E-Stop
        # P0-07/P0-08/P0-11：仿真时钟验证看门狗超时、确认期间锚点过期及发布途中急停
        sim_ns = [1_000_000_000_000]  # 可控仿真单调时钟起始值（纳秒）
        mono_fn = lambda: sim_ns[0]  # 注入执行器的单调时钟读取闭包
        wall_fn = lambda: 1_700_000_000_000_000_000 + (sim_ns[0] - 1_000_000_000_000)  # 与单调时钟同步推进的墙钟闭包
        cfg_wd = api.SafetyConfig(mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",), command_timeout_s=1.0, install_signal_handlers=False)  # 1 秒指令看门狗超时
        b_wd = rs_ros.MockRobotBackend(read_only=False, wall_ns_fn=wall_fn, monotonic_ns_fn=mono_fn)  # 绑定可写 Mock 后端与仿真时钟
        ex_wd = api.SafeMotionExecutor(cfg_wd, backend=b_wd, monotonic_ns_fn=mono_fn, wall_ns_fn=wall_fn, sleep_fn=lambda _: None)  # 免真实休眠执行器
        obs0 = ex_wd.read_observation()  # 读取初始观测
        self.assertTrue(ex_wd.validate_and_step(obs0, delta_poses={"right": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))}, target_grippers_01={"right": 0.8}).published)  # 首次发布成功喂狗
        sim_ns[0] += 1_300_000_000  # 将仿真时钟拨快 1.3 秒制造看门狗超时空窗
        rep_wd = ex_wd.execute_chunk(  # 尝试继续执行新动作块
            api.ActionChunkInput(frame_seq=1, anchor_obs=ex_wd.read_observation(), raw_chunk=np.zeros((10, 32)), action_semantics="base_uncalibrated_test"),  # 零增量测试块
            k_exec=1, hz=10.0,  # 单拍测试
        )
        self.assertTrue(rep_wd.estopped)  # 看门狗超时必须触发急停
        self.assertEqual(rep_wd.published_steps, 0)  # 超时后不得再发布任何指令
        ex_wd.close()  # 释放看门狗测试执行器

        sim_sc = [2_000_000_000_000]  # STEP_CONFIRM 锚点过期测试用仿真时钟起点（纳秒）
        m_sc = lambda: sim_sc[0]  # 仿真单调时钟函数
        w_sc = lambda: 1_700_000_000_000_000_000 + (sim_sc[0] - 2_000_000_000_000)  # 同步墙钟函数
        cfg_sc = api.SafetyConfig(mode=api.ExecutionMode.STEP_CONFIRM, active_arms=("right",), anchor_max_age_s=3.0, install_signal_handlers=False)  # 锚点最大寿命 3 秒
        b_sc = rs_ros.MockRobotBackend(read_only=False, wall_ns_fn=w_sc, monotonic_ns_fn=m_sc)  # 可写 Mock 后端

        def _slow_confirm(_p: str) -> bool:  # 模拟操作员犹豫 4 秒后才点击确认
            sim_sc[0] += 4_000_000_000  # 将仿真时钟拨快 4 秒超出 anchor_max_age_s=3.0
            return True  # 返回同意以测试下发前的过期复核

        ex_sc = api.SafeMotionExecutor(cfg_sc, backend=b_sc, confirm_fn=_slow_confirm, monotonic_ns_fn=m_sc, wall_ns_fn=w_sc)  # 构造慢确认执行器
        rep_sc = ex_sc.execute_chunk(  # 发起单拍确认执行
            api.ActionChunkInput(frame_seq=1, anchor_obs=ex_sc.read_observation(), raw_chunk=np.zeros((5, 32)), action_semantics="base_uncalibrated_test"),  # 动作块输入
            k_exec=1, hz=10.0,  # 仅试执行 1 拍
        )
        self.assertEqual(rep_sc.published_steps, 0)  # 锚点过期后即使同意也不得下发
        self.assertIn("Anchor expired", rep_sc.abort_reason or "")  # 中止原因须指明锚点已过期
        ex_sc.close()  # 释放执行器

        cfg_mid = api.SafetyConfig(mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",), install_signal_handlers=False)  # 部分发布急停测试配置
        b_mid = rs_ros.MockRobotBackend(read_only=False)  # 可写 Mock 后端
        ex_mid = api.SafeMotionExecutor(cfg_mid, backend=b_mid)  # 创建执行器
        orig_pub_eef = b_mid.publish_eef_pose  # 保存原始 EEF 发布函数

        def _eef_then_sig(payload):  # 模拟 EEF 刚发出后瞬间收到 SIGINT 急停信号
            orig_pub_eef(payload)  # 先完成末端位姿发布
            ex_mid.request_estop_from_signal("signal:SIGINT")  # 立刻在夹爪发布前触发异步急停锁

        # 替换后端方法注入发布间隙急停（忽略方法赋值类型检查）
        b_mid.publish_eef_pose = _eef_then_sig  # type: ignore[method-assign]
        res_mid = ex_mid.validate_and_step(  # 执行含 EEF 与夹爪双通道的单步发布
            ex_mid.read_observation(),  # 当前观测
            delta_poses={"right": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))},  # 右臂零增量
            target_grippers_01={"right": 0.75},  # 预期被急停拦下的夹爪目标
        )
        self.assertFalse(res_mid.accepted)  # 整体单步应标记未完全接受
        self.assertTrue(res_mid.eef_published)  # EEF 在信号到达前已完成发布
        self.assertFalse(res_mid.gripper_published)  # 夹爪必须在急停后立即阻断未发
        self.assertTrue(res_mid.partial_publish)  # 结果须显式标注部分发布风险状态
        self.assertEqual(len(b_mid.published_gripper_commands), 0)  # 后端记录的夹爪指令数必须为 0
        ex_mid.close()  # 关闭执行器

        # P0-09: Camera future ts rejected, mixed clock skew preserved, stale health_check rejected
        # P0-09：拒绝未来相机时间戳、保留混用时钟源的大偏斜值、拒绝过期的相机健康检查
        now_w, now_m = time.time_ns(), time.monotonic_ns()  # 采集当前墙钟与单调时钟参考值
        with self.assertRaises(CameraCaptureError):  # 超前当前时刻 20 秒的未来帧必须报错
            compute_frame_age_ms(now_w + 20_000_000_000, now_w, now_m)  # 传入未来 20s 墙钟时间戳
        mixed_skew = compute_camera_skew_ms({"head": now_w - 10_000_000, "left_wrist": now_m - 220_000_000}, ages_ms=[10.0, 220.0])  # 混合墙钟与单调时钟但已提供帧龄
        self.assertGreaterEqual(mixed_skew, 200.0)  # 偏斜计算应回退到帧龄差保留 ≥200ms 真实失步
        with self.assertRaises(CameraCaptureError):  # health_check 遇到超龄帧必须抛异常
            MockCameraRig(synthetic_age_ms=500.0).health_check(max_frame_age_ms=100.0)  # 500ms 超过 100ms 阈值

        # P0-10: ROS communication_lost rejected + frozen-timestamp 250 mm jump trips E-Stop
        # P0-10：拒绝通信丢失标记的关节反馈，并拦截时间戳冻结条件下的 250 mm 瞬移跳变
        bad_jnt = {"left_gripper_state": {"position": [100.0], "communication_lost": [True]}, "right_gripper_state": {"position": [100.0], "communication_lost": [False]}}  # 左夹爪标记 communication_lost=True
        with self.assertRaises(ValueError):  # 解析器必须拒绝掉线传感器报文
            rs_ros.parse_joints_status_payload(bad_jnt)  # 触发通信丢失检查
        g_jump = api.raw_module.SafetyGuard(api.SafetyConfig(mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",), install_signal_handlers=False))  # 构造独立安全守卫
        o_j1 = rs_ros.make_default_safe_observation()  # 生成首帧正常观测
        o_j1.source_eef_ts_s = 1000.0  # 固定源端 EEF 时间戳为 1000.0 s
        self.assertIsNone(g_jump.check_runtime_kinematic_fuses(o_j1))  # 首帧建立基线不应触发熔断
        o_j2 = o_j1.copy()  # 复制相同源时间戳（模拟时间戳冻结）
        o_j2.right_pos = o_j1.right_pos + np.array([0.25, 0.0, 0.0])  # 在 X 方向注入 250 mm 突变跳变
        self.assertIsNotNone(g_jump.check_runtime_kinematic_fuses(o_j2))  # 运动学熔断器必须报警返回故障理由
        self.assertTrue(g_jump.is_estopped)  # 安全守卫必须立即锁存急停
        g_jump.close()  # 释放守卫资源

        # P1-05 & P1-07: Operator decline counts 0 steps & strict_init_state fails when quantiles missing
        # P1-05/P1-07：操作员拒批时完成步数计 0；缺失分位数统计时 strict_init_state 必须拒绝启动
        with _BackgroundMockServer(token="tok-dec", has_norm_stats=False) as srv_dec, tempfile.TemporaryDirectory() as tmp:  # 启动无归一化分位数的模拟服务
            ex_dec = build_safety_executor(  # 构建始终返回 False 的拒批执行器
                api, mode="step_confirm", use_mock_robot=True, install_signal_handlers=False, confirm_fn=lambda _p: False  # 拒绝所有人工确认
            )
            sum_dec = SyncInferenceClient(  # 在 step_confirm 下验证首拍拒批不虚报步数
                ClientConfig(state_format="eef20d", server_url=srv_dec.url, token="tok-dec", mode="step_confirm", steps=3, k_exec=2, log_dir=Path(tmp), install_signal_handlers=False),  # 计划 3 步
                camera_rig=MockCameraRig(), executor=ex_dec, safety_api=api,  # 模拟相机与拒批执行器
            ).run()  # 执行闭环
            self.assertEqual(sum_dec.steps_completed, 0)  # 首拍被拒时完成步数必须为 0
            self.assertIsNotNone(sum_dec.stop_reason)
            log_end = json.loads((Path(tmp) / "session.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(log_end["event"], "session_end")
            self.assertEqual(log_end["steps_completed"], sum_dec.steps_completed)  # 须记录终止原因

            ex_nq = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)  # 构建缺分位测试用执行器
            sum_nq = SyncInferenceClient(  # 开启 strict_init_state 但服务端无 q01/q99
                ClientConfig(state_format="eef20d", server_url=srv_dec.url, token="tok-dec", mode="dry_run", strict_init_state=True, steps=1, install_signal_handlers=False),  # 强制要求初始状态分布校验
                camera_rig=MockCameraRig(), executor=ex_nq, safety_api=api,  # 模拟相机与执行器
            ).run()  # 执行并预期在启动前拦截
            self.assertTrue(sum_nq.estopped)  # 缺分位数必须故障闭合急停
            self.assertIn("strict-init-state requires", sum_nq.stop_reason or "")  # 报错信息应指明缺少所需分位数

    def test_inference_wrist_step_defaults_and_override(self) -> None:
        from inference.configs import DEFAULT_ROBOT_CONFIG_PATH
        from inference.robot.safety_fallback import FallbackSafetyConfig

        config = ["--config", str(DEFAULT_ROBOT_CONFIG_PATH)]
        self.assertEqual(parse_client_args([])[0].max_step_m, 0.025)
        self.assertEqual(parse_client_args(config)[0].max_step_m, 0.025)
        self.assertEqual(ClientConfig().max_step_m, 0.025)
        self.assertEqual(FallbackSafetyConfig().max_step_m, 0.025)
        args, _ = parse_client_args([*config, "--max-step-m", "0.012"])
        self.assertEqual(args.max_step_m, 0.012)

        api = load_safety_api(allow_fallback=False)
        self.assertEqual(api.SafetyConfig().max_step_m, 0.015)
        with self.assertRaises(ValueError):
            build_safety_executor(api, mode="dry_run", max_step_m=0.05)
        for overrides, expected in (({}, 0.025), ({"max_step_m": args.max_step_m}, 0.012)):
            with build_safety_executor(api, mode="dry_run", install_signal_handlers=False, **overrides) as ex:
                obs = ex.read_observation()
                step = ex.validate_and_step(
                    obs, target_poses={"right": (obs.right_pos + [0.03, 0, 0], obs.right_quat_xyzw)}
                )
                self.assertTrue(step.accepted and step.right.pos_step_clamped)
                self.assertAlmostEqual(float(np.linalg.norm(step.right.clamped_delta_pos)), expected)
                self.assertFalse(step.published)

    def test_rollout_rotation_limit_and_cli_override(self) -> None:
        from inference.configs import DEFAULT_ROBOT_CONFIG_PATH

        config = ["--config", str(DEFAULT_ROBOT_CONFIG_PATH)]
        args, _ = parse_client_args(config)
        self.assertEqual((args.hz, args.max_step_m, args.max_rot_deg, args.max_gripper_step_01),
                         (10.0, 0.025, 6.5, 0.15))
        self.assertEqual(parse_client_args([*config, "--max-rot-deg", "3"])[0].max_rot_deg, 3.0)
        api = load_safety_api(allow_fallback=False)
        with build_safety_executor(api, mode="dry_run", max_rot_deg=args.max_rot_deg,
                                   install_signal_handlers=False) as ex:
            obs = ex.read_observation()
            for angle, expected in ((6.0, 6.0), (8.0, 6.5)):
                q = (Rotation.from_quat(obs.right_quat_xyzw) * Rotation.from_euler("x", angle, degrees=True)).as_quat()
                step = ex.validate_and_step(obs, target_poses={"right": (obs.right_pos, q)})
                self.assertTrue(step.accepted)
                self.assertAlmostEqual(step.right.clamped_rot_deg, expected, places=5)
                self.assertFalse(step.published)

    def test_larger_rotation_still_rejects_six_degree_anchor_drift(self) -> None:
        api = load_safety_api(allow_fallback=False)
        with build_safety_executor(api, mode="closed_loop_safe", use_mock_robot=True,
                                   max_rot_deg=6.5, install_signal_handlers=False) as ex:
            obs = ex.read_observation()
            anchor = obs.copy()
            q = Rotation.from_quat(obs.right_quat_xyzw) * Rotation.from_euler("x", 6, degrees=True)
            anchor.right_quat_xyzw = q.as_quat()
            step = ex.validate_and_step(
                obs, anchor_obs=anchor, target_poses={"right": (obs.right_pos, obs.right_quat_xyzw)},
            )
            self.assertFalse(step.accepted)
            self.assertIn("drifted from anchor", step.rejection_reason)
            self.assertFalse(ex.backend.published_eef_commands)
            self.assertFalse(ex.backend.published_gripper_commands)
            self.assertEqual(ex.config.max_anchor_rot_drift_deg, 5.0)
            self.assertEqual(ex.config.base_test_session_max_rot_deg, 5.0)
            self.assertEqual(ex.config.max_measured_eef_rot_vel_dps, 90.0)

    def test_rotation_speed_budget_also_applies_without_coupled_steps(self) -> None:
        from inference.robot.safety_adapter import register_calibrated_canonical_adapter
        from se3_math import rotmat_to_rot6d_col_major

        api = load_safety_api(allow_fallback=False)
        with build_safety_executor(api, mode="dry_run", active_arms=("left", "right"),
                                   max_rot_deg=6.5, install_signal_handlers=False) as ex:
            self.assertTrue(register_calibrated_canonical_adapter(ex, api, couple_step_limits=False))
            action = np.array([[0., 0., 0., 1., 0., 0., 0., 1., 0., 0.087] * 2])
            action[0, 3:9] = rotmat_to_rot6d_col_major(Rotation.from_euler("x", 6, degrees=True).as_matrix())
            request = api.ActionChunkInput(1, ex.read_observation(), action, "canonical_e_star_20d")
            report = ex.execute_chunk(request, k_exec=1, hz=20.)
            self.assertEqual(report.executed_steps, 1)
            self.assertAlmostEqual(report.steps[0].left.clamped_rot_deg, 4.5, places=5)
            self.assertEqual(report.published_steps, 0)

    def test_inference_step_does_not_relax_feedback_guards(self) -> None:
        from robot_safety import KinematicFuseMonitor

        api = load_safety_api(allow_fallback=False)
        with build_safety_executor(api, mode="closed_loop_safe", use_mock_robot=True, install_signal_handlers=False) as ex:
            cfg = ex.config
            self.assertEqual(cfg.ws_entry_tol_m, 0.015)
            self.assertEqual(cfg.max_anchor_drift_m, 0.015)
            self.assertEqual(cfg.max_rot_deg, 5.0)
            self.assertEqual(cfg.max_gripper_step_01, 0.15)
            obs = ex.read_observation()
            anchor = obs.copy()
            anchor.right_pos[0] += 0.020
            step = ex.validate_and_step(
                obs, anchor_obs=anchor,
                target_poses={"right": (obs.right_pos.copy(), obs.right_quat_xyzw.copy())},
            )
            self.assertFalse(step.accepted)
            self.assertIn("drifted from anchor", step.rejection_reason)
            self.assertFalse(ex.backend.published_eef_commands)

            fuse = KinematicFuseMonitor()
            history = dict(last_pos={}, last_quat={}, last_step_p={}, last_step_r={})
            self.assertIsNone(fuse.check(obs, cfg, **history))
            jumped = obs.copy()
            jumped.right_pos[0] += 0.050
            self.assertIn("Feedback Position Jump", fuse.check(jumped, cfg, **history))

    def test_yaml_hyperparameter_configs_and_cli_override(self) -> None:  # 测试默认 YAML 超参配置文件加载、CLI 覆盖与拼写错误拦截
        from inference.configs import DEFAULT_ROBOT_CONFIG_PATH, DEFAULT_WORKSTATION_CONFIG_PATH  # 导入双端默认 YAML 配置路径

        ws_args, ws_cfg = parse_server_args(["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH)])  # 仅传配置文件解析工作站参数
        self.assertEqual(ws_cfg, DEFAULT_WORKSTATION_CONFIG_PATH.resolve())  # 应返回解析后的绝对配置路径
        self.assertEqual(ws_args.dtype, "bfloat16")  # 默认推理精度应为 bfloat16
        self.assertEqual(ws_args.num_inference_steps, 10)  # 默认流匹配去噪步数应为 10
        self.assertEqual(ws_args.port, 8080)  # 默认监听端口应为 8080

        ws_ovr, _ = parse_server_args(["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH), "--num-inference-steps", "6", "--port", "8081"])  # CLI 显式覆盖步数与端口
        self.assertEqual(ws_ovr.num_inference_steps, 6)  # 推理步数应被 CLI 覆盖为 6
        self.assertEqual(ws_ovr.port, 8081)  # 端口应被 CLI 覆盖为 8081

        rb_args, rb_cfg = parse_client_args(["--config", str(DEFAULT_ROBOT_CONFIG_PATH)])  # 仅传配置文件解析机载端参数
        self.assertEqual(rb_cfg, DEFAULT_ROBOT_CONFIG_PATH.resolve())  # 校验解析后的配置文件路径
        self.assertEqual(rb_args.k_exec, 8)  # 默认单块执行动作拍数 k_exec=8
        self.assertEqual(rb_args.hz, 10.0)  # 默认控制频率 10.0 Hz
        self.assertEqual(rb_args.state_format, "canonical_table_e_star_20d")
        self.assertEqual(rb_args.init_state_ood_limit, 1.15)
        self.assertTrue(rb_args.strict_init_state)  # 默认启用严格初始状态 OOD 校验
        self.assertEqual(rb_args.active_arms, "left,right")  # 默认双臂均启用
        self.assertEqual(rb_args.ws_min_m, "0.06,-0.6,0.45")  # 默认工作空间最小边界坐标（米）
        self.assertEqual(rb_args.command_timeout_s, 4.0)  # 默认指令超时时间为 4.0 秒

        rb_ovr, _ = parse_client_args([  # 使用 CLI 参数覆盖机载 YAML 的多项默认值
            "--config", str(DEFAULT_ROBOT_CONFIG_PATH),  # 基础配置文件
            "--mode", "step_confirm",  # 覆盖为逐拍确认模式
            "--table-calibration", "measured-table.json",
            "--init-state-ood-limit", "1.1",
            "--k-exec", "6",  # 覆盖单块执行拍数为 6
            "--no-strict-init-state",  # 显式关闭严格初始状态检查
        ])
        self.assertEqual(rb_ovr.mode, "step_confirm")  # 校验执行模式覆盖结果
        self.assertEqual(rb_ovr.state_format, "canonical_table_e_star_20d")
        self.assertEqual(rb_ovr.table_calibration, Path("measured-table.json"))
        self.assertEqual(rb_ovr.init_state_ood_limit, 1.1)
        self.assertEqual(rb_ovr.k_exec, 6)  # 校验 k_exec 覆盖结果
        self.assertFalse(rb_ovr.strict_init_state)  # 校验布尔开关已关闭

        with self.assertRaises(SystemExit):
            parse_client_args(["--config", str(DEFAULT_ROBOT_CONFIG_PATH), "--state-format", "unknown_20d"])

        with tempfile.TemporaryDirectory() as tmp:  # 测试未知 YAML 键名被严格拒绝
            bad_yaml = Path(tmp) / "typo.yaml"  # 临时拼写错误配置文件路径
            bad_yaml.write_text("rollout:\n  k_exe: 8\n", encoding="utf-8")  # 故意将 k_exec 拼错为 k_exe
            with self.assertRaises(ValueError):  # 解析器应拒绝未知字段防止静默失效
                parse_client_args(["--config", str(bad_yaml)])  # 触发未知键校验异常

    def test_p1_1_post_infer_disconnect_no_transparent_retry_immediate_estop(self) -> None:  # 回归测试 P1-1：POST /infer 断连禁止透明重发并立即急停
        """P1-1: POST /infer must never transparently retry on disconnect; first drop triggers immediate E-Stop with 0 publishes."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # 使用标准库 HTTP 服务精确控制断开连接时机
        import robot_safety.ros2_bridge as rs_ros  # 导入可观测发布次数的 MockRobotBackend
        from inference.robot.http_transport import C2HttpTransport, HttpTransportError  # 导入底层传输层以直测 _send_stdlib
        from inference.shared.response_codec import HealthResponse  # 导入健康响应数据类

        state = {"health_hits": 0, "infer_hits": 0}  # 记录服务端实际收到的 /health 与 /infer 命中次数
        state_lock = threading.Lock()  # 保护跨线程计数器并发安全
        token = "tok-p1-1"  # 测试用 Bearer 令牌

        class _DropFirstInferHandler(BaseHTTPRequestHandler):  # 自定义处理器：首次 POST /infer 读完请求体后直接掐断连接
            protocol_version = "HTTP/1.1"  # 启用 HTTP/1.1 keep-alive 以覆盖复用连接断连场景

            # 静默屏蔽标准库默认请求访问日志（保留 noqa 忽略 format 参数名遮蔽告警）
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return  # 测试过程中不输出标准错误日志

            def do_GET(self) -> None:  # 处理健康探测 GET /health
                if self.path != "/health":  # 其余未知路径返回 404
                    self.send_response(404)  # 发送 404 状态行
                    self.send_header("Content-Length", "0")  # 空响应体长度
                    self.end_headers()  # 结束响应头
                    return  # 提前结束请求处理
                with state_lock:  # 原子递增 /health 命中计数
                    state["health_hits"] += 1  # 累计一次健康检查
                health = HealthResponse(  # 构造模拟健康响应对象
                    protocol_version=PROTOCOL_VERSION,  # 协议版本号
                    status="ok",  # 服务状态正常
                    ready=True,  # 已就绪
                    busy=False,  # 当前空闲
                    model_id="mock-pi05",  # 模拟模型 ID
                    checkpoint="mock",  # 模拟权重路径
                    device="cpu",  # 模拟设备名
                    dtype="float32",  # 模拟精度
                    chunk_size=10,  # 动作块步数 10
                    action_dim=7,  # 动作维度 7
                    expected_state_dim=20,  # 期望状态维度 20
                    has_norm_stats=False,  # 无归一化统计
                    action_semantics="base_uncalibrated_test",  # 测试动作语义
                    warmup_done=True,  # 已预热
                    requests_served=0,  # 累计服务计数
                    server_ts_ns=time.time_ns(),  # 当前纳秒时间戳
                )
                body = json.dumps(health.to_dict()).encode("utf-8")  # 序列化健康响应为 UTF-8 JSON 字节
                self.send_response(200)  # 返回 HTTP 200
                self.send_header("Content-Type", "application/json")  # 设置 JSON 内容类型
                self.send_header("Content-Length", str(len(body)))  # 声明精确字节长度维持 keep-alive
                self.end_headers()  # 结束响应头
                self.wfile.write(body)  # 写入响应体
                self.wfile.flush()  # 立即刷新套接字缓冲

            def do_POST(self) -> None:  # 处理推理请求 POST /infer
                length = int(self.headers.get("Content-Length", "0"))  # 读取请求体声明长度
                raw_body = self.rfile.read(length) if length > 0 else b""  # 完整读出请求体模拟服务端已接收副作用
                with state_lock:  # 加锁读取并递增 /infer 命中次数
                    state["infer_hits"] += 1  # 记录服务端实际收到的推理请求数
                    hit = state["infer_hits"]  # 取出当前是第几次命中
                if hit == 1:  # 第 1 次命中时主动断开不回包
                    # Drop connection after reading full POST /infer body without sending any response
                    # 完整读取 POST /infer 请求体后不发送任何响应直接断开连接
                    self.close_connection = True  # 通知基类结束当前连接关闭套接字
                    return  # 不回写任何 HTTP 状态行直接返回
                req = decode_infer_request(raw_body)  # 非首次请求正常解码载荷（正常路径不应被重发走到这里）
                chunk = np.zeros((10, 7), dtype=np.float32)  # 构造 10x7 全零动作块
                chunk[:, 6] = 0.5  # 将夹爪维度置为 0.5
                resp = InferResponse(  # 封装模拟推理响应
                    request_id=req.request_id,  # 回显请求 ID
                    frame_seq=req.frame_seq,  # 回显帧序号
                    server_ts_ns=time.time_ns(),  # 当前时间戳
                    chunk=chunk,  # 模拟动作块
                    infer_ms=1.0,  # 模拟推理耗时（毫秒）
                    decode_ms=0.1,  # 模拟解码耗时（毫秒）
                    has_norm_stats=False,  # 无统计量
                    action_semantics="base_uncalibrated_test",  # 未标定测试语义
                    model_id="mock-pi05",  # 模型 ID
                )
                body = encode_infer_response(resp)  # 编码响应封包
                self.send_response(200)  # 返回 HTTP 200
                self.send_header("Content-Type", "application/json")  # 设置内容类型头
                self.send_header("Content-Length", str(len(body)))  # 设置响应长度头
                self.end_headers()  # 结束响应头
                self.wfile.write(body)  # 发送响应体
                self.wfile.flush()  # 刷新输出缓冲

        port = _find_free_port()  # 申请本地空闲端口
        httpd = ThreadingHTTPServer(("127.0.0.1", port), _DropFirstInferHandler)  # 启动多线程标准库 HTTP 服务
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)  # 守护线程高频率轮询停机标记
        thread.start()  # 启动 HTTP 服务线程
        try:  # 用 finally 确保服务关闭与线程回收
            url = f"http://127.0.0.1:{port}"  # 拼接本地测试服务 URL
            api = load_safety_api(allow_fallback=False)  # 强制加载真实 robot_safety
            cfg_rs = api.SafetyConfig(  # 构造逐拍确认模式安全配置
                mode=api.ExecutionMode.STEP_CONFIRM,  # 人工确认模式
                active_arms=("right",),  # 仅启用右臂
                install_signal_handlers=False,  # 禁用信号接管
            )
            mock_backend = rs_ros.MockRobotBackend()  # 创建可核对下发指令数的 Mock 后端
            executor = api.SafeMotionExecutor(cfg_rs, backend=mock_backend, confirm_fn=lambda _p: True)  # 自动放行确认以隔离传输层行为

            client_cfg = ClientConfig(  # 配置同步推理客户端
                server_url=url,  # 指向掐断连接的服务端
                token=token,  # 匹配鉴权令牌
                mode="step_confirm",  # 逐拍确认模式
                state_format="eef20d",  # 基座系 20D 状态
                active_arms=("right",),  # 右臂活跃
                steps=2,  # 计划运行 2 步
                k_exec=1,  # 每步执行 1 拍
                hz=10.0,  # 控制频率 10 Hz
                max_consecutive_timeouts=1,  # 首次断连即触发急停
                install_signal_handlers=False,  # 禁用信号接管
            )
            summary = SyncInferenceClient(  # 运行客户端验证首包断连不重试
                client_cfg,  # 客户端配置
                camera_rig=MockCameraRig(),  # 模拟相机
                executor=executor,  # 绑定 Mock 执行器
                safety_api=api,  # 真实安全接口
            ).run()  # 执行闭环

            self.assertEqual(state["health_hits"], 1)  # 仅发起 1 次健康握手
            self.assertEqual(state["infer_hits"], 1)  # POST /infer 必须只命中 1 次（禁止透明重发）
            self.assertTrue(summary.estopped)  # 首次断连必须立刻急停
            self.assertTrue(executor.is_estopped)  # 执行器急停锁必须置位
            self.assertIn("network_timeout_or_disconnect", summary.stop_reason or "")  # 停机原因应含断连标识
            self.assertEqual(summary.steps_completed, 0)  # 完成步数必须为 0
            self.assertEqual(len(mock_backend.published_eef_commands), 0)  # EEF 发布数必须为 0
            self.assertEqual(len(mock_backend.published_gripper_commands), 0)  # 夹爪发布数必须为 0

            # Direct _send_stdlib guard: even if caller forces retry_stale_keepalive=True on POST, attempts == 1
            # 直接校验 _send_stdlib：即使调用方强制开启 retry_stale_keepalive=True，POST 也绝不允许重试第 2 次
            with state_lock:  # 重置 /infer 命中计数
                state["infer_hits"] = 0  # 清零计数器
            transport = C2HttpTransport(server_url=url, token=token)  # 实例化底层 HTTP 传输对象
            try:  # 确保传输连接在断言后关闭
                transport.check_health()  # establishes reusable keep-alive connection（建立可复用的 keep-alive 连接）
                with self.assertRaises(HttpTransportError):  # 服务端掐断后应直接抛出传输异常
                    transport._send_stdlib(  # 直接调用 stdlib 发送函数测试内部硬护栏
                        "POST",  # 非幂等 POST 方法
                        "/infer",  # 推理路径
                        headers={**transport.auth_headers, "Content-Type": CONTENT_TYPE_INFER},  # 携带鉴权与内容类型头
                        body=b"ping",  # 占位请求体
                        read_timeout_s=1.0,  # 读取超时 1 秒
                        retry_stale_keepalive=True,  # 刻意强传允许陈旧连接重试标记
                    )
                self.assertEqual(state["infer_hits"], 1)  # 断言服务端仍只收到 1 次请求（硬护栏生效）
            finally:  # 无论成功或失败均释放底层连接
                transport.close()  # 关闭 HTTP 传输连接
        finally:  # 关闭测试用标准库服务
            httpd.shutdown()  # 停止 serve_forever 循环
            httpd.server_close()  # 关闭监听套接字
            thread.join(timeout=2.0)  # 等待服务线程退出

    def test_p1_3_sync_to_310_rejects_root_symlink_and_bare_system_dirs(self) -> None:  # 回归测试 P1-3：sync_to_310.sh 拒绝危险路径与逃逸软链
        """P1-3: sync_to_310.sh must reject symlinks resolving to '/' or bare system top-level dirs with exit code 2."""
        import os  # 仅本用例需要创建符号链接

        sync_script = _EXPERIMENT_ROOT / "scripts" / "sync_to_310.sh"  # 目标同步脚本路径
        with tempfile.TemporaryDirectory() as tmp:  # 创建临时测试沙箱目录
            link_root = Path(tmp) / "symlink_to_root"  # 指向根目录的恶意软链路径
            os.symlink("/", link_root)  # 创建软链 -> /
            link_tmp = Path(tmp) / "symlink_to_tmp"  # 指向 /tmp 的危险软链路径
            os.symlink("/tmp", link_tmp)  # 创建软链 -> /tmp

            for extra_args in (  # 枚举所有必须以退出码 2 拒绝的危险 CLI 参数组合
                ["--local-dest", str(link_root), "--dry-run"],  # 演练模式指向根目录软链
                ["--local-dest", str(link_root)],  # 非演练模式指向根目录软链
                ["--local-dest", str(link_tmp), "--dry-run"],  # 指向系统 /tmp 软链
                ["--local-dest", "/bin", "--dry-run"],  # 裸系统目录 /bin（含 usrmerge）
                ["--local-dest", "/sbin", "--dry-run"],  # 裸系统目录 /sbin
                ["--local-dest", "/lib", "--dry-run"],  # 裸系统目录 /lib
                ["--local-dest", "/lib64", "--dry-run"],  # 裸系统目录 /lib64
                ["--local-dest", "/usr/bin", "--dry-run"],  # 系统二进制目录 /usr/bin
                ["--dir", "/tmp/..", "--dry-run"],  # 含 .. 解析为根目录的 --dir 参数
                ["--dir", "/etc", "--dry-run"],  # 系统配置目录 /etc
                ["--dir", "/bin", "--dry-run"],  # 系统目录 /bin
            ):
                proc = subprocess.run(  # 以 bash 子进程执行同步脚本
                    ["bash", str(sync_script), *extra_args],  # 拼接脚本路径与危险参数
                    cwd=str(_EXPERIMENT_ROOT),  # 在实验根目录运行
                    capture_output=True,  # 捕获标准输出与标准错误
                    text=True,  # 按文本解码输出
                )
                self.assertEqual(  # 断言脚本以退出码 2 安全拒绝
                    proc.returncode,  # 实际退出码
                    2,  # 期望退出码 2（非法危险参数）
                    f"Expected exit code 2 for args={extra_args}, got {proc.returncode}: {proc.stderr}",  # 失败诊断信息
                )

            # Symlinked managed subdir escaping target root must fail closed with exit code 2 and zero writes/deletes
            # 受管子目录若是逃逸目标根的符号链接，必须以退出码 2 故障闭合且零写入/零删除
            neighbor = Path(tmp) / "neighbor_precious"  # 模拟目标根目录外需要保护的邻近目录
            (neighbor / "tests").mkdir(parents=True)  # 创建邻近子目录
            keep_file = neighbor / "tests" / "keep"  # 哨兵文件：用于检验是否被 rsync --delete 误删
            keep_file.write_text("DO_NOT_DELETE", encoding="utf-8")  # 写入哨兵文本内容
            for bad_sub in ("robot_safety", "inference"):  # 分别测试两个受管同步子目录
                staging = Path(tmp) / f"staging_link_{bad_sub}"  # 构造独立的伪目标根目录
                staging.mkdir(parents=True)  # 创建暂存目录
                os.symlink(neighbor, staging / bad_sub)  # 将受管子目录软链到邻近重要目录
                for dry_flag in (["--dry-run"], []):  # 同时检验演练模式与实际执行模式
                    proc = subprocess.run(  # 调用同步脚本
                        ["bash", str(sync_script), "--local-dest", str(staging), *dry_flag],  # 传入含逃逸软链的目标根目录
                        cwd=str(_EXPERIMENT_ROOT),  # 实验根目录工作目录
                        capture_output=True,  # 捕获输出
                        text=True,  # 文本模式
                    )
                    self.assertEqual(  # 断言两种模式均以退出码 2 拦截
                        proc.returncode,  # 实际退出码
                        2,  # 期望退出码 2
                        f"Expected exit 2 for symlinked {bad_sub} ({dry_flag}), got {proc.returncode}: {proc.stderr}",  # 诊断信息
                    )
                self.assertTrue(keep_file.is_file(), f"{bad_sub} symlink allowed deleting neighbor/tests/keep")  # 哨兵文件必须完好未被删除
                self.assertFalse((neighbor / "safe_executor.py").exists(), f"{bad_sub} symlink wrote into neighbor")  # 不得向邻近目录写入任何文件

    def test_injected_http_exception_mapping(self) -> None:
        from inference.robot.http_transport import C2HttpTransport, HttpTimeoutError, HttpTransportError

        client = Mock()
        transport = C2HttpTransport(server_url="http://localhost", token="test", http_client=client)
        for error, expected in (
            (TimeoutError(), HttpTimeoutError), (httpx.ReadTimeout("timeout"), HttpTimeoutError),
            (OSError(), HttpTransportError), (httpx.ConnectError("connect"), HttpTransportError),
            (ValueError(), ValueError),
        ):
            with self.subTest(error=type(error).__name__):
                client.get.side_effect = error
                with self.assertRaises(expected) as caught:
                    transport.check_health()
                self.assertIs(type(caught.exception), expected)

    def test_virtual_head_extrinsic_checks_focal_length_without_lut(self) -> None:
        import yaml
        from virtual_camera import head_camera_extrinsic, load_virtual_camera_config

        cfg = yaml.safe_load((_EXPERIMENT_ROOT / "config/virtual_camera.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "virtual_camera.yaml"
            cfg["virtual_camera_layer"]["head"].update(focal_policy="explicit", explicit_fx=0)
            path.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "focal lengths"):
                head_camera_extrinsic(load_virtual_camera_config(path), "autolife_real")

    def test_sync_to_310_invalid_path_cannot_select_neighbor(self) -> None:
        script = _EXPERIMENT_ROOT / "scripts" / "sync_to_310.sh"
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            regular = parent / "regular"
            regular.touch()
            neighbor = parent / "existing"
            marker = neighbor / "stage_5" / "keep"
            marker.parent.mkdir(parents=True)
            marker.write_text("keep")
            for target in (str(regular / ".." / neighbor.name), f"{neighbor}\n"):
                for flags in (["--dry-run"], []):
                    with self.subTest(target=target, flags=flags):
                        result = subprocess.run(
                            ["bash", str(script), "--local-dest", target, *flags], capture_output=True, text=True,
                        )
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertNotIn("Would remove", result.stdout)
                        self.assertEqual(marker.read_text(), "keep")
                        self.assertEqual(list(neighbor.iterdir()), [marker.parent])

    def test_p1_4_invalid_gripper_feedback_and_adapter_rot6d_object_dtype(self) -> None:
        import robot_safety  # 导入 C1 安全包主模块核对 rot6d 解码行为一致
        import robot_safety.ros2_bridge as rs_ros  # ROS 观测构造与 Mock 后端
        from inference.robot import safety_adapter as rs_adapter  # 机载安全适配器

        api = load_safety_api(allow_fallback=False)
        cfg = api.SafetyConfig(
            mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
            ws_min_m=rs_adapter.CANONICAL_BIMANUAL_WS_MIN_M, install_signal_handlers=False,
        )
        for bad_value in (False, "0.5", 1.5, -0.1):
            with self.subTest(bad_value=bad_value):
                obs = rs_ros.make_default_safe_observation()
                obs.left_gripper_01 = bad_value
                with api.SafeMotionExecutor.from_mock(cfg, initial_obs=obs) as executor:
                    with self.assertRaises(ValueError):
                        executor.read_observation()
                    self.assertEqual(executor.backend.published_eef_commands, [])
                    self.assertEqual(executor.backend.published_gripper_commands, [])

        obj_rot6d = np.array([1, 0, 0, 0, 1, 0], dtype=object)  # 构造看似合法但 dtype 为 object 的数组
        with self.assertRaises(ValueError):  # C1 主包函数必须拒绝 object dtype
            robot_safety.rot6d_col_major_to_rotmat(obj_rot6d)  # 触发 dtype 校验
        with self.assertRaises(ValueError):  # 机载适配器函数也必须同步拒绝 object dtype
            rs_adapter.rot6d_colmajor_to_rotmat(obj_rot6d)  # 触发 dtype 校验

    def test_table_state_is_preserved_across_rollout_steps_without_head_fk(self) -> None:
        import robot_safety.ros2_bridge as rs_ros  # ROS 模拟观测模块
        from inference.robot.ood_gates import check_health_contract  # 握手契约 OOD 门控校验函数
        from inference.robot.safety_adapter import CANONICAL_BIMANUAL_WS_MIN_M, register_calibrated_canonical_adapter  # 双臂工作空间下界与适配器注册
        from inference.shared.response_codec import HealthResponse  # 健康响应数据对象
        from policy_contract import encode_autolife_state_20d
        from se3_math.se3_transform import make_se3

        obs0 = rs_ros.make_default_safe_observation()
        obs0.head_pos = None  # 清空头部位置
        obs0.head_quat_xyzw = None  # 清空头部姿态
        obs0.neck_deg = None  # 清空颈部关节角
        obs0.leg_waist_deg = None  # 清空腿腰关节角
        obs0.left_gripper_01 = 0.92  # 设置左夹爪初值
        obs0.right_gripper_01 = 0.88  # 设置右夹爪初值

        v0 = observation_to_state_vector(obs0, T_base_from_table=_BASE_TABLE)
        self.assertEqual(v0.shape, (20,))  # 输出维度应为 20
        self.assertEqual(v0.dtype, np.float32)  # 输出类型应为 float32
        self.assertGreater(np.linalg.norm(v0[:3]), 0.01)
        self.assertGreater(np.linalg.norm(v0[10:13]), 0.01)
        self.assertAlmostEqual(float(v0[9]), 0.92 * 0.090, places=6)  # 左夹爪物理米值（0.0828 m）应落在索引 9
        self.assertAlmostEqual(float(v0[19]), 0.88 * 0.090, places=6)  # 右夹爪物理米值（0.0792 m）应落在索引 19

        obs1 = obs0.copy()  # 复制构造 t=1 移动后观测
        obs1.left_pos = obs0.left_pos + np.array([0.03, -0.02, 0.01])  # 左臂基座系位移（米）
        obs1.right_pos = obs0.right_pos + np.array([-0.01, 0.025, -0.015])  # 右臂基座系位移（米）
        obs1.left_gripper_01 = 0.45  # 左夹爪 C1 行程闭合至 0.45
        obs1.right_gripper_01 = 0.60  # 右夹爪 C1 行程闭合至 0.60
        v1 = observation_to_state_vector(obs1, T_base_from_table=_BASE_TABLE)
        np.testing.assert_allclose(v1[:3] - v0[:3], obs1.left_pos - obs0.left_pos, atol=1e-6)
        np.testing.assert_allclose(v1[10:13] - v0[10:13], obs1.right_pos - obs0.right_pos, atol=1e-6)
        expected_v1 = encode_autolife_state_20d(
            make_se3(quat_xyzw_to_rotmat(obs1.left_quat_xyzw), obs1.left_pos),  # 当前左腕 T_B_wl
            obs1.left_gripper_01 * 0.090,  # 当前左夹爪 1:1 物理米开度
            make_se3(quat_xyzw_to_rotmat(obs1.right_quat_xyzw), obs1.right_pos),  # 当前右腕 T_B_wr
            obs1.right_gripper_01 * 0.090,  # 当前右夹爪 1:1 物理米开度
            T_base_from_table=_BASE_TABLE,
        ).astype(np.float32)  # 转为 float32 以便与推理端输出对齐
        np.testing.assert_allclose(v1, expected_v1, atol=1e-6)  # 推理端编码应与参考实现误差≤1e-6

        h_cal = HealthResponse(  # 构造未锁定特定格式名的 20D 标定模型健康响应
            status="ok", ready=True, busy=False, model_id="m", checkpoint="c", device="cpu", dtype="float32",  # 服务与设备元信息
            chunk_size=50, action_dim=20, expected_state_dim=20, has_norm_stats=True,  # 20D 标定模型维度
            action_semantics="canonical_e_star_20d", warmup_done=True, requests_served=0,  # 规范动作语义
            server_ts_ns=time.time_ns(), expected_state_format=None,  # 服务端未显式指定唯一状态格式
        )
        self.assertIsNotNone(check_health_contract(
            h_cal, ClientConfig(token="tok", state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE)
        ))
        gate_fail = check_health_contract(h_cal, ClientConfig(token="tok", state_format="eef20d"))  # 用基座系格式执行握手校验
        self.assertIsNotNone(gate_fail)  # 必须被契约门控拒绝
        assert gate_fail is not None and gate_fail.detail is not None  # 断言错误详情非空
        self.assertIn("canonical_table_e_star_20d", gate_fail.detail)

        api = load_safety_api(allow_fallback=False)  # 强制加载真实 robot_safety
        q01, q99 = tuple(v0 - 0.1), tuple(v0 + 0.1)
        with _BackgroundMockServer(  # 启动期望 canonical_table_e_star_20d 的模拟服务
            token="tok-both-loop", action_dim=20, expected_state_dim=20, has_norm_stats=True,  # 20D 标定参数
            action_semantics="canonical_e_star_20d", expected_state_format="canonical_table_e_star_20d",
            state_q01=q01, state_q99=q99,  # 宽松 OOD 边界
        ) as srv:
            from inference.workstation.mock_engine import EngineOutput  # 导入引擎输出容器

            def _move_infer(_req):  # 自定义推理钩子：双臂分别沿 X/Y 缓步平移
                chunk = np.zeros((50, 20), dtype=np.float32)  # 初始化 50x20 动作块
                for k in range(50):  # 填充每拍增量目标
                    dx = min(0.008 * (k + 1), 0.012)  # 限幅最大 12 mm 位移保证通过单步安全门控
                    chunk[k, 0:3] = [dx, 0.0, 0.0]  # 左臂沿 +X 移动
                    chunk[k, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # 左臂单位旋转 rot6d
                    chunk[k, 9] = 0.0765  # 左夹爪目标物理开度 76.5 mm
                    chunk[k, 10:13] = [0.0, dx, 0.0]  # 右臂沿 +Y 移动
                    chunk[k, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # 右臂单位旋转 rot6d
                    chunk[k, 19] = 0.0720  # 右夹爪目标物理开度 72.0 mm
                return EngineOutput(chunk=chunk, preprocess_ms=0.1, infer_ms=1.0, postprocess_ms=0.1)  # 返回构造的动作块与耗时

            # 覆盖模拟引擎 infer 方法以注入非零位移（忽略方法赋值类型检查）
            srv.engine.infer = _move_infer  # type: ignore[method-assign]

            with tempfile.TemporaryDirectory() as tmp:  # 临时保存日志核对每步实际发送的状态向量
                cfg_rs = api.SafetyConfig(  # 闭环安全双臂配置
                    mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),  # 双臂闭环安全
                    ws_min_m=CANONICAL_BIMANUAL_WS_MIN_M, install_signal_handlers=False,  # 规范工作空间下界
                )
                exec_both = api.SafeMotionExecutor.from_mock(cfg_rs, initial_obs=obs0.copy())  # 以无头部位姿观测初始化机器人
                register_calibrated_canonical_adapter(exec_both, api)  # 注册规范适配器
                summary = SyncInferenceClient(
                    ClientConfig(  # 客户端配置
                        server_url=srv.url, token="tok-both-loop", mode="closed_loop_safe",  # 连接与安全模式
                        state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE, active_arms=("left", "right"),
                        strict_init_state=True, steps=2, k_exec=2, hz=20.0,
                        log_dir=tmp, install_signal_handlers=False,  # 记录日志
                    ),
                    camera_rig=MockCameraRig(),  # 模拟相机
                    executor=exec_both,  # Mock 执行器
                    safety_api=api,  # 真实安全 API
                ).run()  # 执行 2 步闭环
                self.assertFalse(summary.estopped, f"Unexpected estop: {summary.stop_reason}")  # 不应发生急停
                self.assertEqual(summary.steps_completed, 2)  # 应完成 2 步
                assert summary.log_path is not None  # 日志文件应存在
                step_recs = [  # 过滤提取全部 step 日志事件
                    json.loads(line)  # 解析 JSON 行
                    for line in summary.log_path.read_text(encoding="utf-8").splitlines()  # 按行读取日志
                    if json.loads(line)["event"] == "step"  # 仅保留 step 事件
                ]
                self.assertEqual(len(step_recs), 2)  # 应恰好有 2 步记录
                s1 = np.asarray(step_recs[0]["state"], dtype=np.float32)  # 第 1 步发往服务端的状态
                s2 = np.asarray(step_recs[1]["state"], dtype=np.float32)  # 第 2 步发往服务端的状态
                np.testing.assert_allclose(s1, v0, atol=1e-6)
                self.assertGreater(float(np.linalg.norm(s2[:3] - s1[:3])), 0.005)
                self.assertGreater(float(np.linalg.norm(s2[10:13] - s1[10:13])), 0.005)
                np.testing.assert_allclose(s1[3:9], s2[3:9], atol=1e-6)
                np.testing.assert_allclose(s1[13:19], s2[13:19], atol=1e-6)

    def test_table_rollout_with_right_hand_motion_keeps_left_pose(self) -> None:
        import robot_safety.ros2_bridge as rs_ros  # ROS 模拟观测模块
        from inference.robot.safety_adapter import CANONICAL_BIMANUAL_WS_MIN_M, register_calibrated_canonical_adapter  # 双臂工作空间下界与适配器注册
        from inference.workstation.mock_engine import EngineOutput  # 模拟引擎输出容器
        from policy_contract import encode_autolife_state_20d
        from se3_math.se3_transform import make_se3

        obs0 = rs_ros.make_default_safe_observation()  # 生成默认安全观测
        obs0.head_pos = None  # 清空头部位置
        obs0.head_quat_xyzw = None  # 清空头部四元数
        obs0.neck_deg = None  # 清空颈部关节角
        obs0.leg_waist_deg = None  # 清空腿腰关节角
        obs0.left_gripper_01 = 0.90  # 左夹爪归一化开度
        obs0.right_gripper_01 = 0.85  # 右夹爪归一化开度

        v0 = observation_to_state_vector(obs0, T_base_from_table=_BASE_TABLE)
        shifted = obs0.copy()
        shifted.left_pos = obs0.left_pos + np.array([0.05, 0.05, 0.05])
        v_shifted = observation_to_state_vector(shifted, T_base_from_table=_BASE_TABLE)
        np.testing.assert_allclose(v_shifted[:3] - v0[:3], 0.05, atol=1e-6)
        np.testing.assert_array_equal(v_shifted[3:], v0[3:])
        expected_v0 = encode_autolife_state_20d(
            make_se3(quat_xyzw_to_rotmat(obs0.left_quat_xyzw), obs0.left_pos),  # 左腕 T_B_wl
            obs0.left_gripper_01 * 0.090,  # 左夹爪 1:1 物理米开度
            make_se3(quat_xyzw_to_rotmat(obs0.right_quat_xyzw), obs0.right_pos),  # 右腕 T_B_wr
            obs0.right_gripper_01 * 0.090,  # 右夹爪 1:1 物理米开度
            T_base_from_table=_BASE_TABLE,
        ).astype(np.float32)
        np.testing.assert_allclose(v0, expected_v0, atol=1e-6)  # 推理端与参考实现误差须≤1e-6

        api = load_safety_api(allow_fallback=False)  # 强制加载真实 robot_safety
        q01, q99 = tuple(v0 - 0.1), tuple(v0 + 0.1)
        with _BackgroundMockServer(
            token="tok-right-loop", action_dim=20, expected_state_dim=20, has_norm_stats=True,  # 20D 标定模型参数
            action_semantics="canonical_e_star_20d", expected_state_format="canonical_table_e_star_20d",
            state_q01=q01, state_q99=q99,  # 注入分位边界
        ) as srv:
            def _move_right_only(_req):  # 自定义模拟引擎输出：保持左臂不动，仅令右臂沿 +X 微移
                chunk = np.zeros((50, 20), dtype=np.float32)  # 初始化 50x20 动作块
                for k in range(50):  # 填充各拍目标动作
                    dx = min(0.006 * (k + 1), 0.012)  # 限制最大步幅 12 mm
                    chunk[k, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # 左臂单位旋转 rot6d（平移保持 0）
                    chunk[k, 9] = 0.0792  # 左夹爪目标物理开度 79.2 mm
                    chunk[k, 10:13] = [dx, 0.0, 0.0]  # 右臂沿 +X 方向平移
                    chunk[k, 13:19] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # 右臂单位旋转 rot6d
                    chunk[k, 19] = 0.0720  # 右夹爪目标物理开度 72.0 mm
                return EngineOutput(chunk=chunk, preprocess_ms=0.1, infer_ms=1.0, postprocess_ms=0.1)  # 返回动作块与耗时

            # 替换模拟引擎 infer 注入仅右臂运动轨迹（忽略方法赋值类型检查）
            srv.engine.infer = _move_right_only  # type: ignore[method-assign]

            with tempfile.TemporaryDirectory() as tmp:  # 临时目录记录每步遥测日志
                cfg_rs = api.SafetyConfig(  # 构造双臂闭环安全配置
                    mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),  # 双臂闭环安全模式
                    ws_min_m=CANONICAL_BIMANUAL_WS_MIN_M, install_signal_handlers=False,  # 规范双臂工作空间下界
                )
                exec_right = api.SafeMotionExecutor.from_mock(cfg_rs, initial_obs=obs0.copy())  # 以无头部位姿观测启动 Mock 执行器
                register_calibrated_canonical_adapter(exec_right, api)  # 注册规范适配器
                summary = SyncInferenceClient(
                    ClientConfig(  # 客户端配置
                        server_url=srv.url, token="tok-right-loop", mode="closed_loop_safe",  # 连接与闭环安全模式
                        state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE, active_arms=("left", "right"),
                        strict_init_state=True, steps=2, k_exec=2, hz=20.0,
                        log_dir=tmp, install_signal_handlers=False,  # 输出日志
                    ),
                    camera_rig=MockCameraRig(),  # 模拟三路相机
                    executor=exec_right,  # 绑定 Mock 执行器
                    safety_api=api,  # 真实安全 API
                ).run()  # 执行 2 步闭环
                self.assertFalse(summary.estopped, f"Unexpected estop: {summary.stop_reason}")  # 不应触发急停
                self.assertEqual(summary.steps_completed, 2)  # 应顺利完成 2 步
                assert summary.log_path is not None  # 日志文件必须存在
                step_recs = [  # 提取所有 step 日志记录
                    json.loads(line)  # 解析 JSON 行
                    for line in summary.log_path.read_text(encoding="utf-8").splitlines()  # 遍历日志文件各行
                    if json.loads(line)["event"] == "step"  # 筛选 step 事件
                ]
                self.assertEqual(len(step_recs), 2)  # 应恰好包含 2 步记录
                s1 = np.asarray(step_recs[0]["state"], dtype=np.float32)  # 第 1 步状态向量
                s2 = np.asarray(step_recs[1]["state"], dtype=np.float32)  # 第 2 步状态向量
                np.testing.assert_allclose(s1, v0, atol=1e-6)
                np.testing.assert_array_equal(s2[:9], s1[:9])
                self.assertGreater(float(np.linalg.norm(s2[10:13] - s1[10:13])), 0.005)

    def test_embodiment_live_ba_head_extrinsic_and_virtual_camera_integration(self) -> None:
        from gripper_mapping import build_gripper_mapper, load_gripper_config
        from inference.configs import DEFAULT_ROBOT_CONFIG_PATH
        from inference.robot.shm_camera import VirtualizingCameraRig
        from embodiment_specs import AUTOLIFE_T_HEAD_LINK_TO_OPTICAL, compute_autolife_head_link_pose
        from se3_math import make_se3
        import robot_safety.ros2_bridge as rs_ros
        from virtual_camera import build_virtual_camera_rig, load_virtual_camera_config

        rb_args, _ = parse_client_args(["--config", str(DEFAULT_ROBOT_CONFIG_PATH)])
        self.assertAlmostEqual(float(rb_args.table_height_m), 0.76, places=6)
        self.assertTrue(rb_args.virtual_camera)

        # 2) live_ba 外参在 ROS head_pos 路径与 neck+leg_waist 解析 FK 路径下严格一致，且与 urdf_cad 相差 ~48.96mm
        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))
        obs_live = rs_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        emb_cfg = load_virtual_camera_config()
        T_head = make_se3(quat_xyzw_to_rotmat(obs_live.head_quat_xyzw), obs_live.head_pos)
        T_head_fk = compute_autolife_head_link_pose(obs_live.neck_deg, leg_waist_deg=obs_live.leg_waist_deg)
        live = emb_cfg.autolife_extrinsics_presets["live_ba"]["head"].T_parent_from_optical
        for calibration in (live, AUTOLIFE_T_HEAD_LINK_TO_OPTICAL):
            pos_diff_mm = float(np.linalg.norm((T_head @ calibration)[:3, 3] - (T_head_fk @ calibration)[:3, 3]) * 1000.0)
            self.assertLess(pos_diff_mm, 0.2)
        shift_mm = float(np.linalg.norm(live[:3, 3] - AUTOLIFE_T_HEAD_LINK_TO_OPTICAL[:3, 3]) * 1000.0)
        self.assertAlmostEqual(shift_mm, 48.96, delta=1.5)

        grip_cfg = load_gripper_config()
        vc_rig = VirtualizingCameraRig(MockCameraRig(native_width=640, native_height=480), build_virtual_camera_rig(emb_cfg))
        api = load_safety_api(allow_fallback=False)
        with _BackgroundMockServer(
            token="tok-vc",
            action_dim=20,
            expected_state_dim=20,
            has_norm_stats=True,
            action_semantics="canonical_e_star_20d",
            expected_state_format="canonical_table_e_star_20d",
        ) as srv, tempfile.TemporaryDirectory() as tmp:
            exec_vc = build_safety_executor(
                api,
                mode="dry_run",
                active_arms=("left", "right"),
                table_height_m=0.76,
                use_mock_robot=True,
                install_signal_handlers=False,
                gripper_mapper=build_gripper_mapper(grip_cfg).autolife,
            )
            cfg_vc = ClientConfig(
                server_url=srv.url,
                token="tok-vc",
                mode="dry_run",
                state_format="canonical_table_e_star_20d", T_base_from_table=_BASE_TABLE,
                active_arms=("left", "right"),
                virtual_camera=True,
                steps=2,
                k_exec=2,
                log_dir=tmp,
                install_signal_handlers=False,
            )
            sum_vc = SyncInferenceClient(cfg_vc, camera_rig=vc_rig, executor=exec_vc, safety_api=api).run()
            self.assertFalse(sum_vc.estopped, f"Unexpected estop: {sum_vc.stop_reason}")
            self.assertEqual(sum_vc.steps_completed, 2)
            assert sum_vc.log_path is not None
            start_rec = json.loads(sum_vc.log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(start_rec["state_format"], "canonical_table_e_star_20d")
            self.assertTrue(start_rec["virtual_camera"])

        # 4) 安全红线：即便被 VirtualizingCameraRig 包装，真机非 dry_run 模式依然严禁绑定底层 MockCameraRig
        class _FakeLiveBackend:
            is_read_only = False
            is_mock = False

        class _FakeLiveExec:
            config = None
            backend = _FakeLiveBackend()

        with self.assertRaisesRegex(ValueError, "MockCameraRig"):
            SyncInferenceClient(
                ClientConfig(
                    T_base_from_table=_BASE_TABLE,
                    server_url="http://127.0.0.1:8080",
                    token="tok",
                    mode="closed_loop_safe",
                    virtual_camera=True,
                ),
                camera_rig=VirtualizingCameraRig(MockCameraRig(), build_virtual_camera_rig(emb_cfg)),
                executor=_FakeLiveExec(),
                safety_api=api,
            )

        with self.assertRaisesRegex(ValueError, "virtual_camera"):
            SyncInferenceClient(
                ClientConfig(T_base_from_table=_BASE_TABLE, token="tok", mode="dry_run", virtual_camera=True, install_signal_handlers=False),
                camera_rig=MockCameraRig(),
                executor=build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False),
                safety_api=api,
            )

        mock_base = MockCameraRig(native_width=640, native_height=480, fail_on_step=1)
        vc_probe = VirtualizingCameraRig(mock_base, build_virtual_camera_rig(emb_cfg))
        hc_info = vc_probe.health_check()
        self.assertTrue(hc_info["virtual_camera"])
        self.assertEqual(mock_base._step, 0)

        # 运行期分辨率突变必须抛出 CameraCaptureError 以触发 Fail-Closed 急停
        bad_res_mock = MockCameraRig(native_width=1280, native_height=720)
        vc_bad_res = VirtualizingCameraRig(bad_res_mock, build_virtual_camera_rig(emb_cfg))
        with self.assertRaises(CameraCaptureError):
            vc_bad_res.capture()

        from dataclasses import replace as dc_replace
        emb_distal = dc_replace(emb_cfg, gripper_reference="distal_tip")
        rig_pad = build_virtual_camera_rig(emb_cfg, profile="autolife_real")
        rig_distal = build_virtual_camera_rig(emb_distal, profile="autolife_real")
        self.assertAlmostEqual(
            float(np.linalg.norm(
                rig_distal.views["right_wrist"].T_parent_from_c_star[:3, 3]
                - rig_pad.views["right_wrist"].T_parent_from_c_star[:3, 3]
            )) * 1000.0,
            12.50,
            delta=0.1,
        )

        # 6) 回归：缩窄自定义夹爪上界 (0.070m < 0.0967m) 不被默认上界托底放水，且同路径覆写 YAML 自动刷新缓存
        from inference.robot.state_encoder import resolve_autolife_gripper_bounds_m
        with tempfile.TemporaryDirectory() as tmp_g:
            g_yaml = Path(tmp_g) / "narrow_grip.yaml"
            g_yaml.write_text(
                "pika:\n  gripper: {min_open_m: 0.0, max_open_m: 0.070}\n"
                "autolife:\n  gripper:\n    motor_min_deg: 0.0\n    motor_max_deg: 360.0\n"
                "    encoder_overshoot_tol_deg: 5.0\n    calibration_knots_deg_m: [[0.0, 0.060], [360.0, 0.0]]\n",
                encoding="utf-8",
            )
            from gripper_mapping import parse_gripper_m
            bounds = resolve_autolife_gripper_bounds_m(embodiment_config_path=g_yaml)
            self.assertEqual(bounds, (0.0, 0.060, 0.070))
            with self.assertRaises(ValueError):
                parse_gripper_m(0.085, "left_gripper", max_open_m=bounds[2], clip=False)
            # 同路径原地覆写更大上界后立即生效，不读陈旧缓存
            g_yaml.write_text(
                "pika:\n  gripper: {min_open_m: 0.0, max_open_m: 0.105}\n"
                "autolife:\n  gripper:\n    motor_min_deg: 0.0\n    motor_max_deg: 360.0\n"
                "    encoder_overshoot_tol_deg: 5.0\n    calibration_knots_deg_m: [[0.0, 0.095], [360.0, 0.005]]\n",
                encoding="utf-8",
            )
            self.assertEqual(resolve_autolife_gripper_bounds_m(embodiment_config_path=g_yaml), (0.005, 0.095, 0.105))

        # 7) 回归：空串或纯空白 embodiment_config_path 必须与 None 一致回退默认配置，不得误解析为 CWD
        from inference.robot.state_encoder import (
            load_runtime_gripper_config,
            load_runtime_virtual_camera_config,
            normalize_optional_config_path,
        )
        self.assertIsNone(normalize_optional_config_path(""))
        self.assertIsNone(normalize_optional_config_path("   "))
        default_bounds = resolve_autolife_gripper_bounds_m(embodiment_config_path=None)
        self.assertEqual(resolve_autolife_gripper_bounds_m(embodiment_config_path=""), default_bounds)
        self.assertEqual(resolve_autolife_gripper_bounds_m(embodiment_config_path="   "), default_bounds)
        self.assertEqual(
            load_runtime_gripper_config("   ").pika_gripper.max_open_m,
            load_runtime_gripper_config(None).pika_gripper.max_open_m,
        )
        self.assertEqual(
            load_runtime_virtual_camera_config("   ").source_path,
            load_runtime_virtual_camera_config(None).source_path,
        )
        np.testing.assert_array_equal(
            load_runtime_virtual_camera_config("   ").autolife_extrinsics_presets["live_ba"]["head"].T_parent_from_optical,
            load_runtime_virtual_camera_config(None).autolife_extrinsics_presets["live_ba"]["head"].T_parent_from_optical,
        )



if __name__ == "__main__":  # 允许以脚本方式直接运行本测试文件
    unittest.main()  # 触发 unittest 自动发现并执行所有测试类
