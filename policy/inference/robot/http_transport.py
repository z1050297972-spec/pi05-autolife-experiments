"""零 aiohttp 标准库 HTTP C2 客户端传输封装（支持 ``GET /health`` 与二进制 ``POST /infer``）。

默认仅依赖 Python 标准库 ``http.client`` / ``urllib.parse``（天然绕过 ``HTTP_PROXY`` / Clash 代理，
支持 HTTP/1.1 长连接复用与分离式 connect/write/read 超时）；同时允许单测注入兼容 ``.get()`` /
``.post()`` 的自定义 ``http_client``（如 ``httpx.Client(transport=httpx.MockTransport(...))``）。
"""

# 启用注解延迟求值，支持前向引用与联合类型语法
from __future__ import annotations

# 导入标准库 HTTP/1.1 客户端（绕过环境变量代理）
import http.client
# 导入 json 解析 /health 响应载荷
import json
# 导入 sys 按需查询已加载的可选 httpx 模块
import sys
# 导入线程锁保护共享 HTTP 长连接
import threading
# 导入 time 计算推理请求往返时延 RTT
import time
# 导入 Any 标注注入的自定义 HTTP 客户端
from typing import Any
# 导入 urlsplit 解析服务端 scheme、host、port 与路径前缀
from urllib.parse import urlsplit

# 导入协议内容类型、异常类与 Bearer 鉴权请求头构造函数
from inference.shared.frame_header import CONTENT_TYPE_INFER, ProtocolError, make_auth_headers
# 导入推理请求数据结构与二进制编码函数
from inference.shared.request_codec import InferRequest, encode_infer_request
# 导入健康检查/推理响应数据结构与解码校验函数
from inference.shared.response_codec import HealthResponse, InferResponse, decode_infer_response


# 定义 HTTP 传输层通用失败异常（断连、重置或底层 I/O 错误）
class HttpTransportError(RuntimeError):
    """HTTP 传输层连接断开、重置或底层 I/O 失败。"""


# 定义 HTTP 超时异常（继承传输异常，便于上层区分超时重试策略）
class HttpTimeoutError(HttpTransportError):
    """HTTP 连接、写入或读取超时。"""


def _is_httpx_error(exc: BaseException, error_name: str) -> bool:
    # 仅识别调用方已加载的可选客户端，机载标准库路径不导入 httpx。
    error_type = getattr(sys.modules.get("httpx"), error_name, None)
    return error_type is not None and isinstance(exc, error_type)


# 同步 HTTP C2 传输客户端，负责工作站与机器人端间的长连接通信
class C2HttpTransport:
    """工作站 ↔ AutoLife 310 同步 HTTP C2 传输客户端（零 aiohttp / 零代理干扰）。"""

    # 初始化服务端连接参数、分阶段超时与可选注入客户端
    def __init__(
        self,  # 当前传输客户端实例
        *,  # 强制所有构造参数以关键字形式传入
        server_url: str,  # 推理服务端基础 URL
        token: str,  # Bearer 鉴权令牌
        connect_timeout_s: float = 1.5,  # TCP 建连超时（秒）
        read_timeout_s: float = 3.0,  # /infer 响应读取超时（秒）
        write_timeout_s: float = 2.0,  # HTTP 请求体写入超时（秒）
        health_timeout_s: float = 1.0,  # /health 探测读取超时（秒）
        http_client: Any | None = None,  # 可选测试注入客户端（兼容 .get/.post）
    ) -> None:
        self._base_url = server_url.rstrip("/")  # 规范化去除末尾斜杠，便于拼接子路径
        parsed = urlsplit(self._base_url)  # 拆分协议、主机、端口与基础路径
        # 仅允许 http/https 协议且必须包含有效主机名
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            # 抛出非法服务端 URL 异常
            raise ValueError(f"Invalid server_url {server_url!r}; expected http(s)://host[:port]")
        self._scheme = parsed.scheme  # 记录传输协议（http 或 https）
        self._host = parsed.hostname  # 记录目标主机名或 IP
        self._port = parsed.port or (443 if self._scheme == "https" else 80)  # 未显式指定端口时按协议取默认端口
        self._base_path = parsed.path.rstrip("/")  # 保存基础路径前缀（去除末尾斜杠）
        self._auth_headers = make_auth_headers(token)  # 预构造 Bearer 鉴权请求头字典
        self._connect_timeout_s = float(connect_timeout_s)  # 保存建连超时（秒）
        self._read_timeout_s = float(read_timeout_s)  # 保存 /infer 读取超时（秒）
        self._write_timeout_s = float(write_timeout_s)  # 保存请求写入超时（秒）
        self._health_timeout_s = float(health_timeout_s)  # 保存 /health 读取超时（秒）
        self._injected_client = http_client  # 保存可选测试替身客户端
        self._lock = threading.Lock()  # 互斥锁，串行化对复用 HTTPConnection 的访问
        self._conn: http.client.HTTPConnection | None = None  # 延迟创建的 HTTP/1.1 长连接对象

    # 只读属性：返回规范化后的服务端基础 URL
    @property
    def base_url(self) -> str:  # 暴露只读服务端基础地址
        return self._base_url  # 返回去除末尾斜杠的基础地址

    # 只读属性：返回鉴权请求头的浅拷贝，防止外部误改内部状态
    @property
    def auth_headers(self) -> dict[str, str]:  # 暴露鉴权请求头副本
        return dict(self._auth_headers)  # 返回副本隔离外部变异

    # 在已持有 _lock 的前提下安全关闭并清空当前底层连接
    def _close_conn_locked(self) -> None:
        # 仅当存在活动连接句柄时执行关闭
        if self._conn is not None:
            # 吞掉关闭时的残留 socket 异常，保证状态复位不中断
            try:
                self._conn.close()  # 关闭底层 TCP socket
            except Exception:
                pass  # 忽略关闭阶段的非致命错误
            self._conn = None  # 清空句柄以便下次请求重新建连

    # 在已持有 _lock 的前提下确保存在已连接的 HTTP(S)Connection
    def _ensure_conn_locked(self) -> http.client.HTTPConnection:
        # 首次调用或连接已重置时按协议实例化连接对象
        if self._conn is None:
            # HTTPS 协议使用 TLS 连接类
            if self._scheme == "https":
                # 构造带建连超时的 HTTPS 连接实例
                self._conn = http.client.HTTPSConnection(self._host, self._port, timeout=self._connect_timeout_s)
            # HTTP 协议使用明文连接类
            else:
                # 构造带建连超时的 HTTP 连接实例
                self._conn = http.client.HTTPConnection(self._host, self._port, timeout=self._connect_timeout_s)
        # 若底层 socket 尚未建立，则使用建连超时显式发起 TCP 握手
        if self._conn.sock is None:
            self._conn.timeout = self._connect_timeout_s  # 确保 connect 阶段应用建连超时
            self._conn.connect()  # 立即建立 TCP/TLS 连接
        # 返回就绪的连接对象
        return self._conn

    # 通过标准库 http.client 发送单次请求，支持幂等 GET 的陈旧长连接一次重连
    def _send_stdlib(
        self,  # 当前传输客户端实例
        method: str,  # HTTP 方法（如 GET / POST）
        subpath: str,  # 相对服务端的子路径（如 /health）
        *,  # 强制后续参数使用关键字传入
        headers: dict[str, str],  # 请求头字典
        body: bytes | None,  # 可选二进制请求体
        read_timeout_s: float,  # 本次请求响应读取超时（秒）
        retry_stale_keepalive: bool = False,  # 是否允许在复用连接断开时重试一次
    ) -> tuple[int, bytes]:
        # 拼接完整请求路径（基础路径前缀 + 接口子路径）
        path = f"{self._base_path}{subpath}"
        # 仅幂等 GET 在开启 retry_stale_keepalive 时允许最多尝试 2 次，POST 不盲目重发
        attempts = 2 if (retry_stale_keepalive and method.upper() == "GET") else 1
        # 加锁保护长连接读写周期
        with self._lock:
            # 按允许次数执行请求尝试
            for attempt in range(attempts):
                # 记录本次是否复用了此前已建立的 socket（用于判断是否陈旧 keep-alive 断连）
                reused = self._conn is not None and self._conn.sock is not None
                # 捕获超时与网络异常并统一转译为传输层异常类型
                try:
                    # 获取或新建已连接的 HTTPConnection
                    conn = self._ensure_conn_locked()
                    # 发送请求前将 socket 超时切换为写入超时
                    if conn.sock is not None:
                        conn.sock.settimeout(self._write_timeout_s)  # 应用写入阶段超时
                    # 发送 HTTP 请求行、请求头及可选请求体
                    conn.request(method, path, body=body, headers=headers)
                    # 等待响应前将 socket 超时切换为读取超时
                    if conn.sock is not None:
                        conn.sock.settimeout(read_timeout_s)  # 应用读取阶段超时
                    # 读取 HTTP 响应头
                    resp = conn.getresponse()
                    # 完整读取响应体字节流
                    raw = resp.read()
                    # 将响应状态码转为整数
                    status = int(resp.status)
                    # 若服务端声明将关闭连接，则主动丢弃避免下次复用失败
                    if resp.will_close:
                        self._close_conn_locked()  # 主动清理半关闭连接
                    # 返回 (HTTP 状态码, 原始响应字节)
                    return status, raw
                # 任意阶段发生超时均关闭当前连接并抛出 HttpTimeoutError
                except TimeoutError as exc:
                    self._close_conn_locked()  # 丢弃状态不确定的超时连接
                    raise HttpTimeoutError(f"HTTP {method} {path} timed out: {exc}") from exc  # 包装为超时异常
                # 复用长连接遭遇对端关闭、管道破裂或连接重置时按条件重连一次
                except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError) as exc:
                    self._close_conn_locked()  # 先关闭失效连接
                    # 若为复用连接且仍有重试额度，则立即进入下一轮重建连接
                    if reused and attempt + 1 < attempts:
                        continue  # 陈旧 keep-alive 断连仅重试一次
                    # 否则视为真实断连并抛出传输异常
                    raise HttpTransportError(f"HTTP {method} {path} connection dropped: {exc}") from exc
                # 其余 OS 级网络错或 HTTP 协议解析错统一关闭连接并抛出传输异常
                except (OSError, http.client.HTTPException) as exc:
                    self._close_conn_locked()  # 清理异常连接避免污染后续请求
                    raise HttpTransportError(f"HTTP {method} {path} transport error: {exc}") from exc
        # 理论上不会落到这里，作为防御性兜底抛出传输失败
        raise HttpTransportError(f"HTTP {method} {path} failed after retries")

    # 通过测试注入的兼容客户端发送请求并统一异常映射
    def _send_injected(
        self,  # 当前传输客户端实例
        method: str,  # HTTP 方法（GET 或 POST）
        subpath: str,  # 相对基础地址的子路径
        *,  # 强制后续参数使用关键字传入
        headers: dict[str, str],  # 请求头字典
        body: bytes | None,  # 可选二进制请求体
        read_timeout_s: float,  # 读取超时（秒，GET 时透传给注入客户端）
    ) -> tuple[int, bytes]:
        # 拼接完整目标 URL
        url = f"{self._base_url}{subpath}"
        # 调用注入客户端并把其超时/传输异常映射到统一异常层级
        try:
            # GET 请求携带鉴权头与超时参数
            if method == "GET":
                resp = self._injected_client.get(url, headers=headers, timeout=read_timeout_s)  # 发起注入 GET 请求
            # 非 GET（即 POST）以原始二进制 content 发送请求体
            else:
                resp = self._injected_client.post(url, content=body, headers=headers)  # 发起注入 POST 请求
        # 捕获并分类注入客户端异常
        except Exception as exc:
            # 超时类异常统一转为 HttpTimeoutError
            if isinstance(exc, TimeoutError) or _is_httpx_error(exc, "TimeoutException"):
                raise HttpTimeoutError(f"HTTP {method} {url} timed out: {exc}") from exc  # 包装超时错误
            # 传输类异常统一转为 HttpTransportError
            if isinstance(exc, OSError) or _is_httpx_error(exc, "TransportError"):
                raise HttpTransportError(f"HTTP {method} {url} transport error: {exc}") from exc  # 包装传输错误
            # 未知编程错误原样重新抛出，避免掩盖单测缺陷
            raise
        # 返回规范化的 (状态码, 响应字节) 元组
        return int(resp.status_code), bytes(resp.content)

    # 统一请求分发入口：优先使用测试注入客户端，否则走标准库长连接通道
    def _request(
        self,  # 当前传输客户端实例
        method: str,  # HTTP 方法
        subpath: str,  # 接口子路径
        *,  # 强制后续参数使用关键字传入
        headers: dict[str, str],  # 请求头字典
        body: bytes | None,  # 可选请求体字节
        read_timeout_s: float,  # 读取超时（秒）
        retry_stale_keepalive: bool = False,  # 是否允许重试陈旧 keep-alive 连接
    ) -> tuple[int, bytes]:
        # 存在注入客户端时路由到测试替身路径
        if self._injected_client is not None:
            # 调用注入客户端适配器（保持原接口调用方式）
            return self._send_injected(method, subpath, headers=headers, body=body, read_timeout_s=read_timeout_s)
        # 默认走零依赖标准库 http.client 路径
        return self._send_stdlib(
            method,  # 透传 HTTP 方法
            subpath,  # 透传子路径
            headers=headers,  # 透传请求头
            body=body,  # 透传请求体
            read_timeout_s=read_timeout_s,  # 透传读取超时
            retry_stale_keepalive=retry_stale_keepalive,  # 透传陈旧连接重试开关
        )

    # 查询服务端健康接口并严格验证鉴权与就绪状态
    def check_health(self) -> HealthResponse:
        """带 Bearer 鉴权查询 ``GET /health`` 并校验服务就绪。"""
        # 发送带鉴权的幂等 GET /health，允许复用连接断连后重连一次
        status, raw = self._request(
            "GET",  # 使用幂等 GET 方法探测
            "/health",  # 健康检查接口路径
            headers=self._auth_headers,  # 附带 Bearer token 请求头
            body=None,  # GET 无请求体
            read_timeout_s=self._health_timeout_s,  # 使用专用健康检查超时
            retry_stale_keepalive=True,  # 允许陈旧长连接自动重连重试一次
        )
        # 401 单独提示令牌被拒，便于快速定位鉴权配置错误
        if status == 401:
            raise ProtocolError("Server rejected Bearer token (HTTP 401)", status_code=401)  # 抛出 401 协议异常
        # 其他非 200 状态码截取前 200 字符报错
        if status != 200:
            text = raw.decode("utf-8", errors="replace")[:200]  # 容错解码并截断错误响应体
            raise ProtocolError(f"Health check failed with HTTP {status}: {text}", status_code=status)  # 抛出非 200 异常
        # 解析 JSON 载荷为字典
        try:
            payload = json.loads(raw.decode("utf-8"))  # 严格按 UTF-8 解码后反序列化 JSON
        # 捕获解码或 JSON 格式错误并转为 ProtocolError
        except Exception as exc:
            raise ProtocolError(f"Invalid /health JSON response: {exc}") from exc  # 抛出无效 JSON 协议异常
        # 将字典解析为强类型 HealthResponse
        health = HealthResponse.from_dict(payload)
        # 仅当 ready=True 且 status=="ok" 时才视为服务端可安全接收推理请求
        if not health.ready or health.status != "ok":
            # 抛出 503 服务未就绪异常
            raise ProtocolError(
                # 格式化服务端未就绪状态详情
                f"Inference server is not ready: status={health.status!r}, ready={health.ready}",
                status_code=503,  # 按语义标记为 503 Service Unavailable
            )
        # 返回通过校验的健康响应对象
        return health

    # 编码并发送二进制推理请求，校验响应帧序号与请求 ID 后返回结果与 RTT
    def request_inference(self, req: InferRequest) -> tuple[InferResponse, float, int]:
        """序列化 ``req`` 并 POST 到 ``/infer``，校验返回 chunk；返回 ``(响应, RTT ms, 负载字节数)``。"""
        # 将观测图像与状态编码为紧凑二进制请求帧
        payload = encode_infer_request(req)
        # 合并鉴权头与二进制协议 Content-Type
        headers = {**self._auth_headers, "Content-Type": CONTENT_TYPE_INFER}
        # 记录单调高精度请求发送起点时间
        t0 = time.perf_counter()
        # 发送非幂等 POST /infer 请求（禁止陈旧连接自动重发）
        status, raw = self._request(
            "POST",  # 使用 POST 提交观测载荷
            "/infer",  # 推理接口路径
            headers=headers,  # 附带鉴权头与协议 Content-Type
            body=payload,  # 传入二进制编码请求体
            read_timeout_s=self._read_timeout_s,  # 使用推理响应读取超时
            retry_stale_keepalive=False,  # 推理请求禁用静默重发以避免重复触发
        )
        # 计算端到端请求往返时延 RTT（单位：毫秒）
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        # 非 200 响应截取前 300 字符作为错误摘要抛出 ProtocolError
        if status != 200:
            text = raw.decode("utf-8", errors="replace")[:300]  # 容错解码并截断异常正文
            raise ProtocolError(f"Server /infer returned HTTP {status}: {text}", status_code=status)  # 抛出推理接口异常
        # 解码二进制响应并强校验 request_id 与 frame_seq 与请求一一对应，防止错帧
        infer_resp = decode_infer_response(
            raw,  # 原始响应字节流
            expected_request_id=req.request_id,  # 期望匹配的请求唯一 ID
            expected_frame_seq=req.frame_seq,  # 期望匹配的观测帧序号
        )
        # 返回 (推理响应, 往返时延 ms, 上行载荷字节数)
        return infer_resp, rtt_ms, len(payload)

    # 线程安全地关闭底层复用 HTTP 连接
    def close(self) -> None:
        # 获取连接锁确保不与在途请求并发关闭 socket
        with self._lock:
            self._close_conn_locked()  # 关闭并清空连接句柄


# 显式导出传输客户端及两类传输层异常
__all__ = ["C2HttpTransport", "HttpTimeoutError", "HttpTransportError"]
