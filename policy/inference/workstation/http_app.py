"""工作站端 ``aiohttp.web`` HTTP C2 服务端封装：Bearer 鉴权、单卡并发推理锁与健康检查。"""

from __future__ import annotations  # 延迟求值类型注解以支持前向引用与新式联合类型

import asyncio  # 引入异步事件循环、锁与任务屏蔽机制
from concurrent.futures import ThreadPoolExecutor  # 引入单线程执行器隔离同步阻塞 GPU 推理
import logging  # 引入标准日志记录推理异常
import secrets  # 引入密码学安全随机数生成服务实例代际 ID
import time  # 引入墙钟纳秒时间与单调高精度计时器
from typing import Any  # 引入 Any 标注回调与动态参数类型

from aiohttp import web  # 引入 aiohttp Web 服务框架与 HTTP 响应对象

from inference.shared.frame_header import MAX_PAYLOAD_BYTES, PROTOCOL_VERSION, ProtocolError, verify_bearer_token  # 导入协议上限、版本号、异常与常量时间鉴权函数
from inference.shared.request_codec import decode_infer_request  # 导入二进制/JSON 推理请求解码器
from inference.shared.response_codec import HealthResponse, InferResponse, encode_infer_response, make_error_payload  # 导入响应载体、编码器与统一错误体构造函数
from inference.workstation.mock_engine import EngineOutput, InferenceEngine  # 导入推理输出载体与引擎协议接口
from policy_contract import CANONICAL_TABLE_STATE_FORMAT, EXPECTED_ACTION_SEMANTICS, STATE_20D_NAMES

_LOGGER = logging.getLogger("inference.server")  # 获取推理服务端统一命名日志器


class InferenceServerApp:  # 封装 aiohttp 推理服务路由、鉴权与单卡并发互斥锁
    """``aiohttp.web`` 推理服务端封装：常量时间鉴权、单卡串行互斥与 429 背压保护。"""

    def __init__(self, engine: InferenceEngine, *, token: str, max_wait_ms: float = 0.0) -> None:  # 初始化服务端依赖、鉴权令牌与等待上限
        if not token or not token.strip():  # 拒绝空或纯空白令牌以防鉴权失效
            raise ValueError("Server Bearer token must be non-empty")  # 令牌无效时立即 fail-fast 报错
        self.engine = engine  # 保存遵循 InferenceEngine 协议的推理引擎实例
        self.token = token  # 保存服务端校验用的 Bearer 鉴权令牌
        self.max_wait_s = max(0.0, float(max_wait_ms) / 1000.0)  # 将最大排队等待时间由 ms 转为非负秒数
        self._infer_lock = asyncio.Lock()  # 异步互斥锁，保证单张 GPU 同时只执行一次推理
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pi05-gpu")  # 单工作线程专用于 GPU 调用，防止阻塞事件循环及并发访问 CUDA 上下文
        self._busy = False  # 当前是否有推理任务在飞的实时状态标记
        self._ready = False  # 模型是否完成启动预热且可接收推理请求
        self._requests_served = 0  # 已成功完成推理的累计请求数
        self._server_generation_id = secrets.token_hex(8)  # 生成 16 位十六进制进程代际 ID，供客户端识别服务端重启

    def build_app(self) -> web.Application:  # 组装路由、请求体限制与生命周期钩子并返回 aiohttp 应用
        app = web.Application(client_max_size=MAX_PAYLOAD_BYTES + 4096)  # 框架层放宽 4KB 余量以便 handler 精准返回业务 413 JSON 错误
        app.router.add_get("/health", self.handle_health)  # 注册 GET /health 健康检查路由
        app.router.add_post("/infer", self.handle_infer)  # 注册 POST /infer 推理路由
        app.on_startup.append(self._on_startup)  # 挂载启动阶段预热钩子
        app.on_cleanup.append(self._on_cleanup)  # 挂载退出阶段资源回收钩子
        return app  # 返回构建完成的 Web 应用实例

    async def _on_startup(self, _app: web.Application) -> None:  # 服务启动钩子：在独立线程完成模型预热
        loop = asyncio.get_running_loop()  # 获取当前运行中的异步事件循环
        if not self.engine.warmup_done:  # 仅当引擎尚未预热时触发一次预热
            await loop.run_in_executor(self._executor, self.engine.warmup)  # 在专属 GPU 线程执行预热，避免阻塞启动流程
        self._ready = True  # 预热成功后开放服务就绪状态

    async def _on_cleanup(self, _app: web.Application) -> None:  # 服务退出钩子：关闭就绪标志并释放引擎与线程池
        self._ready = False  # 先置为未就绪，避免清理期间对外宣称可用
        loop = asyncio.get_running_loop()  # 获取当前事件循环用于调度线程清理
        try:  # 确保无论引擎 close 是否抛异常都关闭线程池
            await loop.run_in_executor(self._executor, self.engine.close)  # 在 GPU 线程安全卸载模型与缓存
        finally:  # 无条件回收执行器线程
            self._executor.shutdown(wait=True, cancel_futures=False)  # 等待在飞任务收尾后关闭线程池

    def _check_auth(self, request: web.Request) -> web.Response | None:  # 校验 HTTP Authorization 头中的 Bearer 令牌
        if not verify_bearer_token(request.headers.get("Authorization"), self.token):  # 调用常量时间比较防时序侧信道攻击
            return web.json_response(  # 鉴权失败返回 HTTP 401 JSON 错误响应
                make_error_payload("Unauthorized: invalid or missing Bearer token", code="unauthorized"),  # 构造统一错误载荷
                status=401,  # 设置 HTTP 状态码为未授权
            )
        return None  # 鉴权通过返回 None 表示可继续处理

    async def handle_health(self, request: web.Request) -> web.Response:  # 处理健康检查请求并返回引擎元数据快照
        auth_err = self._check_auth(request)  # 先执行 Bearer 鉴权校验
        if auth_err is not None:  # 若鉴权未通过则直接短路返回 401
            return auth_err  # 返回错误响应
        health = HealthResponse(  # 组装当前服务与引擎运行元数据
            status="ok" if self._ready else "warming_up",  # 根据预热状态报告 ok 或 warming_up
            ready=self._ready,  # 当前是否可接收 /infer 请求
            busy=self._busy,  # 当前 GPU 是否正在执行推理
            model_id=self.engine.model_id,  # 引擎对外模型 ID
            checkpoint=self.engine.checkpoint,  # 权重目录或 URI
            device=self.engine.device,  # 运行设备名称
            dtype=self.engine.dtype,  # 推理数值精度
            chunk_size=self.engine.chunk_size,  # 动作块长度
            action_dim=self.engine.action_dim,  # 动作维度
            expected_state_dim=self.engine.expected_state_dim,  # 期望输入状态维度
            has_norm_stats=self.engine.has_norm_stats,  # 是否具备归一化统计量
            action_semantics=self.engine.action_semantics,  # 动作空间语义标签
            warmup_done=self.engine.warmup_done,  # 预热是否已完成
            requests_served=self._requests_served,  # 累计成功推理请求数
            server_ts_ns=time.time_ns(),  # 当前服务端墙钟时间戳（ns）
            expected_state_format=getattr(self.engine, "expected_state_format", None),  # 兼容可选状态格式属性
            calibration_fingerprint=getattr(self.engine, "calibration_fingerprint", None),  # 兼容可选标定指纹属性
            state_q01=getattr(self.engine, "state_q01", None),  # 兼容可选状态 1% 分位数
            state_q99=getattr(self.engine, "state_q99", None),  # 兼容可选状态 99% 分位数
            num_inference_steps=getattr(self.engine, "num_inference_steps", None),  # 兼容可选去噪推理步数
            server_generation_id=self._server_generation_id,  # 本进程唯一代际 ID，辅助客户端检测重启
            rtc_enabled=getattr(self.engine, "rtc_enabled", False),
        )
        return web.json_response(health.to_dict(), status=200)  # 序列化健康快照并返回 HTTP 200

    async def handle_infer(self, request: web.Request) -> web.Response:  # 处理单帧推理请求：鉴权、限流解码、互斥推理与响应编码
        t_start = time.perf_counter()  # 记录服务端收到请求的单调时间（s）
        auth_err = self._check_auth(request)  # 执行 Bearer 鉴权
        if auth_err is not None:  # 鉴权失败直接返回 401
            return auth_err  # 短路返回未授权响应
        if not self._ready:  # 模型尚未预热就绪时拒绝推理
            return web.json_response(make_error_payload("Model is still warming up", code="not_ready"), status=503)  # 返回 HTTP 503 服务暂不可用

        content_length = request.content_length  # 读取 HTTP Content-Length 请求头（分块传输时可能为 None）
        if content_length is not None and content_length > MAX_PAYLOAD_BYTES:  # 提前按头字段拦截超限请求体，避免无谓读取内存
            return web.json_response(  # 返回 HTTP 413 载荷过大错误
                make_error_payload(f"Payload size {content_length} exceeds limit {MAX_PAYLOAD_BYTES}", code="payload_too_large"),  # 附带实际大小与上限信息
                status=413,  # 设置 HTTP 状态码为 Payload Too Large
            )
        try:  # 安全读取完整请求体，防范分块传输突破 Content-Length 检查
            raw_body = await request.read()  # 异步接收完整原始请求字节
        except web.HTTPRequestEntityTooLarge:  # 捕获 aiohttp 触发的体积超限异常
            return web.json_response(  # 转为统一格式 HTTP 413 JSON 错误
                make_error_payload(f"Payload exceeds max limit {MAX_PAYLOAD_BYTES}", code="payload_too_large"),  # 提示超过最大字节上限
                status=413,  # 设置 HTTP 状态码为 413
            )

        try:  # 解码并校验推理请求帧头、图像及状态张量
            infer_req = decode_infer_request(raw_body)  # 将原始字节解码为 InferRequest
            rtc_requested = infer_req.rtc_prefix is not None
            if rtc_requested:
                if getattr(self.engine, "rtc_enabled", False) is not True:
                    raise ProtocolError("RTC prefix supplied but RTC is disabled")
                if (
                    self.engine.action_semantics != EXPECTED_ACTION_SEMANTICS
                    or self.engine.has_norm_stats is not True
                    or self.engine.action_dim != infer_req.rtc_prefix.shape[1]
                    or self.engine.expected_state_dim != len(STATE_20D_NAMES)
                    or getattr(self.engine, "expected_state_format", None) != CANONICAL_TABLE_STATE_FORMAT
                    or infer_req.state.size != self.engine.expected_state_dim
                ):
                    raise ProtocolError("RTC requires calibrated canonical 20D actions and table-frame state")
                if infer_req.rtc_prefix.shape[0] > self.engine.chunk_size:
                    raise ProtocolError("RTC prefix exceeds the model chunk size")
        except ProtocolError as exc:  # 捕获协议或载荷校验失败
            return web.json_response(make_error_payload(str(exc), code="invalid_request"), status=exc.status_code)  # 按异常自带 HTTP 状态码返回错误

        acquired = False  # 记录当前协程是否成功持有推理互斥锁
        if self.max_wait_s <= 0.0:  # 默认 fail-fast 模式：忙时立即退回 429
            if self._infer_lock.locked():  # 检查互斥锁是否已被占用
                return web.json_response(  # 返回 HTTP 429 背压响应提示客户端稍后重试
                    make_error_payload("GPU inference engine is busy; retry after current step completes", code="server_busy"),  # 告知 GPU 忙状态
                    status=429,  # 设置 HTTP 状态码为 Too Many Requests
                )
            await self._infer_lock.acquire()  # 立即获取推理互斥锁（单事件循环下检查后无 await 切出）
            acquired = True  # 标记锁已成功获取
        else:  # 允许短暂排队的背压模式
            try:  # 在 max_wait_s 超时窗内等待锁释放
                await asyncio.wait_for(self._infer_lock.acquire(), timeout=self.max_wait_s)  # 限时等待获取 GPU 互斥锁
                acquired = True  # 标记锁已成功获取
            except asyncio.TimeoutError:  # 等待超时仍未抢到锁则拒绝请求
                return web.json_response(  # 返回 HTTP 429 避免请求堆积放大延迟
                    make_error_payload(f"GPU inference engine busy for > {self.max_wait_s * 1000.0:.1f} ms", code="server_busy"),  # 附带实际等待阈值（ms）
                    status=429,  # 设置 HTTP 状态码为 429
                )

        self._busy = True  # 置位忙标记供 /health 观测
        loop = asyncio.get_running_loop()  # 获取当前事件循环用于提交线程任务
        worker_fut = loop.run_in_executor(self._executor, self.engine.infer, infer_req)  # 将同步 GPU 推理投递至单工作线程

        def _release_on_done(_fut: Any) -> None:  # 线程任务真实完成后再释放锁，防止客户端断连取消导致并发踩踏 GPU
            self._busy = False  # 清除忙状态标记
            if acquired and self._infer_lock.locked():  # 仅在当前请求确实持锁且锁仍被占用时释放
                self._infer_lock.release()  # 释放推理互斥锁以允许下一帧进入

        worker_fut.add_done_callback(_release_on_done)  # 绑定回调确保无论正常结束、异常或外层取消都按真实执行结束释锁
        try:  # 等待推理结果并屏蔽外层协程取消对底层任务的影响
            out: EngineOutput = await asyncio.shield(worker_fut)  # 即使 HTTP 断开也保护底层 GPU 调用不被提前释放锁
            rtc_applied = getattr(out, "rtc_applied", False)
            if rtc_applied is not rtc_requested:
                raise RuntimeError(f"Engine rtc_applied must be {rtc_requested} for this request")
            self._requests_served += 1  # 仅在成功产出结果后递增服务计数
        except ProtocolError as exc:  # 引擎内部抛出的协议/维度错误
            return web.json_response(make_error_payload(str(exc), code="invalid_request"), status=exc.status_code)  # 按异常状态码回传客户端
        except asyncio.CancelledError:  # 外层请求被取消时透传取消信号（锁由 done_callback 负责延后释放）
            raise  # 原样向上抛出 CancelledError
        except Exception as exc:  # 捕获未预期的推理异常
            _LOGGER.exception("Inference failed for frame_seq=%s", infer_req.frame_seq)  # 记录完整堆栈及出错帧序号
            return web.json_response(  # 返回 HTTP 500 内部错误响应
                make_error_payload(f"Internal inference error: {exc}", code="inference_error"),  # 附带异常摘要信息
                status=500,  # 设置 HTTP 状态码为 Internal Server Error
            )

        resp = InferResponse(  # 组装完整推理响应对象
            protocol_version=PROTOCOL_VERSION,  # 当前通信协议版本号
            request_id=infer_req.request_id,  # 回传请求 ID 供客户端配对
            frame_seq=infer_req.frame_seq,  # 回传图像帧序号
            server_ts_ns=time.time_ns(),  # 响应生成时的服务端墙钟时间戳（ns）
            chunk=out.chunk,  # 预测动作块数组
            infer_ms=out.infer_ms,  # 核心前向推理耗时（ms）
            decode_ms=infer_req.decode_ms,  # 请求解码耗时（ms）
            preprocess_ms=out.preprocess_ms,  # 引擎预处理耗时（ms）
            postprocess_ms=out.postprocess_ms,  # 引擎后处理耗时（ms）
            server_total_ms=(time.perf_counter() - t_start) * 1000.0,  # 服务端端到端总耗时（ms）
            has_norm_stats=self.engine.has_norm_stats,  # 是否带标定反归一化统计量
            action_semantics=self.engine.action_semantics,  # 动作块语义标签
            model_id=self.engine.model_id,  # 实际执行推理的模型 ID
            device=self.engine.device,  # 实际执行设备名称
            dtype=self.engine.dtype,  # 实际执行计算精度
            server_generation_id=self._server_generation_id,  # 回传服务端代际 ID 便于检测重启换模型
            rtc_applied=rtc_applied,
        )
        return web.Response(body=encode_infer_response(resp), status=200, content_type="application/json")  # 编码响应体并以 application/json 返回 200


__all__ = ["InferenceServerApp"]  # 显式导出本模块唯一公共服务端类
