"""后台 Wi-Fi 心跳看门狗：周期性 ``GET /health``，连续失败即触发 Fail-Closed 急停（零 aiohttp）。"""

# 启用注解延迟求值，支持现代化类型标注写法
from __future__ import annotations

# 导入标准库日志模块记录心跳失败告警
import logging
# 导入线程与事件原语驱动后台守护探测循环
import threading
# 导入回调类型标注
from typing import Callable

# 导入零 aiohttp 的标准库 HTTP 传输封装用于心跳探测
from inference.robot.http_transport import C2HttpTransport

# 获取推理客户端命名空间日志器
_LOGGER = logging.getLogger("inference.client")


# 后台心跳看门狗类，用于链路中断时主动触发急停
class HeartbeatWatchdog:
    """守护线程定期探测 ``/health``；连续 ``max_failures`` 次失败后回调 ``on_failure(reason)`` 并退出。"""

    # 初始化看门狗连接参数、周期、阈值与失联回调（全关键字参数）
    def __init__(
        self,  # 当前看门狗实例
        *,  # 强制后续配置项以关键字参数传入
        server_url: str,  # 推理服务端基础 URL
        token: str,  # Bearer 鉴权令牌
        interval_s: float,  # 心跳探测间隔（秒）
        timeout_s: float,  # 单次心跳请求各阶段超时（秒）
        max_failures: int,  # 触发失联回调前的连续失败次数上限
        on_failure: Callable[[str], None],  # 连续失败达到阈值时的急停回调函数
    ) -> None:
        self._server_url = server_url.rstrip("/")  # 规范化去除服务端地址末尾斜杠
        self._token = token  # 保存 Bearer 鉴权令牌
        self._interval_s = max(0.05, float(interval_s))  # 下限钳制为 50ms，避免空转打满 CPU/网络
        self._timeout_s = max(0.1, float(timeout_s))  # 下限钳制为 100ms，避免无效瞬时超时
        self._max_failures = max(1, int(max_failures))  # 至少允许 1 次失败阈值
        self._on_failure = on_failure  # 保存 Fail-Closed 失联回调
        self._stop_event = threading.Event()  # 创建停止信号事件，支持无延迟唤醒退出
        self._thread: threading.Thread | None = None  # 后台守护线程句柄，未启动时为 None

    # 启动后台心跳探测守护线程（幂等）
    def start(self) -> None:
        # 已启动时直接返回，防止重复拉起多个探测线程
        if self._thread is not None:
            return  # 保持单线程运行不变式
        # 创建命名为 pi05-heartbeat 的守护线程，避免阻塞主进程退出
        self._thread = threading.Thread(target=self._run, name="pi05-heartbeat", daemon=True)
        # 启动线程开始周期性健康检查
        self._thread.start()

    # 请求停止后台心跳线程并等待其回收
    def stop(self) -> None:
        # 置位停止事件以打断 wait 休眠
        self._stop_event.set()
        # 若线程已启动则有限时 join 回收资源
        if self._thread is not None:
            # 等待时间在单次超时基础上预留 0.5s 余量（至少 1.0s）
            self._thread.join(timeout=max(1.0, self._timeout_s + 0.5))
            # 清空线程句柄，允许后续重新启动
            self._thread = None

    # 后台守护线程主循环：独立持有传输实例以保证线程安全
    def _run(self) -> None:
        # 初始化连续心跳失败计数
        failures = 0
        # 为心跳线程创建独立的 C2HttpTransport，避免与主推理线程争用连接锁
        transport = C2HttpTransport(
            server_url=self._server_url,  # 传入目标服务端地址
            token=self._token,  # 传入鉴权令牌
            connect_timeout_s=self._timeout_s,  # 建连超时复用探测超时
            read_timeout_s=self._timeout_s,  # 读取超时复用探测超时
            write_timeout_s=self._timeout_s,  # 写入超时复用探测超时
            health_timeout_s=self._timeout_s,  # /health 专用超时复用探测超时
        )
        # 使用 try/finally 确保线程无论何种路径退出都关闭底层 socket
        try:
            # 按周期等待停止事件；未被置位则执行一次健康探测
            while not self._stop_event.wait(self._interval_s):
                # 捕获所有心跳探测异常并按连续失败次数处理
                try:
                    # 发起带鉴权的 GET /health 探活
                    transport.check_health()
                    # 一旦探测成功即清零连续失败计数
                    failures = 0
                # 任意网络、超时或协议异常均计为一次心跳失败
                except Exception as exc:
                    # 累加连续失败次数
                    failures += 1
                    # 记录本次失败进度与具体异常信息
                    _LOGGER.warning("Heartbeat failure %d/%d: %s", failures, self._max_failures, exc)
                    # 达到最大允许连续失败次数时触发 Fail-Closed 回调并结束线程
                    if failures >= self._max_failures:
                        # 回传含异常类型与详情的失联原因字符串
                        self._on_failure(f"wifi_heartbeat_lost:{type(exc).__name__}:{exc}")
                        # 触发急停后立即退出循环，避免重复回调
                        return
        # 退出前无条件释放心跳专用 HTTP 连接
        finally:
            # 关闭底层连接句柄
            transport.close()


# 显式导出心跳看门狗类
__all__ = ["HeartbeatWatchdog"]
