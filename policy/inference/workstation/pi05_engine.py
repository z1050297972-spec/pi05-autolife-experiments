"""工作站端 RTX 3090 本地离线 π0.5 GPU 推理引擎（``strict=True`` 权重加载与 float32 反归一化）。"""

from __future__ import annotations  # 延迟求值类型注解以支持前向引用与联合类型语法

import os  # 引入 os 模块在导入推理依赖前强制设置离线环境变量

os.environ["HF_HUB_OFFLINE"] = "1"  # 禁止 HuggingFace Hub 发起任何联网请求，保证纯离线启动
os.environ["TRANSFORMERS_OFFLINE"] = "1"  # 禁止 Transformers 在线拉取配置或分词器文件

import logging  # 引入日志模块输出模型加载、预热与权重校验信息
from pathlib import Path  # 引入 Path 安全处理本地 checkpoint 目录路径
import time  # 引入高精度单调计时器与墙钟纳秒时间戳
from typing import Any  # 引入 Any 标注延迟导入的 torch 张量与动态字典

import numpy as np  # 引入 NumPy 处理状态数组、动作块与有限值校验

from inference.shared.frame_header import (
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,  # 导入共享协议常量、语义枚举与异常类型
    CAMERA_NAMES,  # 固定相机名称集合（用于构造预热虚拟输入）
    VALID_ACTION_SEMANTICS,  # 允许的动作空间语义白名单
    ActionSemantics,  # 动作语义字面量类型注解
    ProtocolError,  # 协议/输入维度校验异常，对应 HTTP 4xx
)
from inference.shared.request_codec import InferRequest  # 导入反序列化后的单帧推理请求结构
from inference.workstation.checkpoint_validator import (  # 导入本地 checkpoint 校验、元数据解析与权重加载工具
    DEFAULT_PI05_BASE_CHECKPOINT,  # 默认本地缓存的 pi05_base 快照目录
    detect_has_norm_stats,  # 检测前后处理器中是否真实包含归一化统计量
    extract_state_quantiles,  # 从预处理器提取状态 1%/99% 分位数用于越界保护
    inspect_processor_has_step,  # 检查处理器 JSON 中是否包含指定处理步骤
    load_deploy_metadata,  # 读取可选的部署元数据、状态格式与标定指纹
    resolve_camera_feature_map,  # 建立逻辑相机名到模型图像特征键的映射
    validate_canonical_checkpoint_contract,  # 校验 canonical_e_star_20d 模型契约完整性
    verify_and_strict_load_pi05_weights,  # 校验并按 strict=True 加载本地权重张量
)
from policy_contract import EXPECTED_ACTION_SEMANTICS, validate_canonical_20d_deploy
from se3_math import as_finite_float, as_positive_int
from inference.workstation.mock_engine import EngineOutput  # 复用统一的推理输出数据载体

_LOGGER = logging.getLogger("inference.server")  # 获取推理服务端统一日志记录器


class PI05InferenceEngine:  # 基于本地离线权重与 GPU 的 π0.5 真机推理引擎实现
    """基于本地离线 LeRobot 权重的真机 GPU π0.5 推理引擎。"""

    def __init__(  # 初始化离线 π0.5 模型、严格权重加载与前后处理器
        self,
        *,  # 强制后续配置以关键字参数传递，防止误传顺序
        checkpoint: str = DEFAULT_PI05_BASE_CHECKPOINT,  # 本地 checkpoint 路径，默认指向缓存基座快照
        model_id: str | None = None,  # 可选的对外模型标识；为空时自动从路径推断
        device: str = "cuda:0",  # 目标 PyTorch 设备（支持多卡 A/B 测试）
        dtype: str = "bfloat16",  # 模型推理精度，仅允许 bfloat16 或 float32
        num_inference_steps: int = 10,  # 流匹配去噪采样步数，范围 [1, 100]
        action_semantics: ActionSemantics | None = None,  # 可选强制覆盖的动作语义标识
        camera_key_map: dict[str, str] | None = None,  # 可选的显式相机特征键映射覆盖表
        rtc_enabled: bool = False,
        model_log_dir: str | Path | None = None,
    ) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"  # 实例化时再次确保 HF 离线开关生效（防止运行期被改写）
        os.environ["TRANSFORMERS_OFFLINE"] = "1"  # 实例化时再次确保 Transformers 离线开关生效

        if not isinstance(rtc_enabled, bool):
            raise ValueError("rtc_enabled must be a boolean")
        self.rtc_enabled = rtc_enabled
        if isinstance(num_inference_steps, bool) or not isinstance(num_inference_steps, int):  # 排除 bool（int 子类）与非整数步数
            raise ValueError(f"num_inference_steps must be an int, got {num_inference_steps!r}")  # 非法类型立即报错
        if not (1 <= num_inference_steps <= 100):  # 限制去噪步数在合理计算预算区间 [1, 100]
            raise ValueError(f"num_inference_steps must be in [1, 100], got {num_inference_steps}")  # 越界立即拒绝初始化

        import torch  # 延迟导入 torch，保证纯 CPU 模块与协议测试零重依赖
        from lerobot.configs.policies import PreTrainedConfig  # 延迟导入 LeRobot 策略配置基类
        from lerobot.policies.factory import make_pre_post_processors  # 延迟导入前后处理器工厂函数
        from lerobot.policies.pi05 import PI05Policy  # 延迟导入 π0.5 策略网络实现
        from lerobot.utils.constants import ACTION, OBS_STATE  # 延迟导入动作与本体状态标准特征键常量

        self._torch = torch  # 缓存 torch 模块引用供推理与显存清理复用
        self._state_key = OBS_STATE  # 缓存标准本体状态特征键名称

        ckpt_path = Path(checkpoint).expanduser()  # 展开用户目录（~）构造权重路径对象
        if not ckpt_path.exists():  # 纯离线模式下本地目录必须真实存在
            raise FileNotFoundError(f"Local checkpoint path does not exist (HF_HUB_OFFLINE=1): {ckpt_path}")  # 找不到权重立即中止
        if device.startswith("cuda") and not torch.cuda.is_available():  # 请求 CUDA 时校验 GPU 运行环境可用
            raise RuntimeError(f"Requested CUDA device {device!r} but CUDA is not available")  # 缺少 CUDA 时显式报错
        if dtype not in ("bfloat16", "float32"):  # 白名单校验数值精度，避免隐式回退或报错滞后
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'bfloat16' or 'float32'")  # 不支持精度时抛错

        self.checkpoint = str(ckpt_path.resolve())  # 规范化为绝对真实路径并对外上报
        self.device = device  # 保存目标推理设备字符串
        self.dtype = dtype  # 保存推理数值精度字符串
        self.num_inference_steps = int(num_inference_steps)  # 保存流匹配去噪步数
        self.model_id = model_id or self._infer_model_id(ckpt_path)  # 优先采用显式 model_id，否则由路径推断
        deploy_meta, self.expected_state_format, self.calibration_fingerprint = load_deploy_metadata(ckpt_path)
        if self.rtc_enabled:
            if deploy_meta is None:
                raise RuntimeError("RTC requires autolife_deploy_meta.json")
            validate_canonical_20d_deploy(deploy_meta)
            if not isinstance(self.calibration_fingerprint, str) or not self.calibration_fingerprint.strip():
                raise RuntimeError("RTC requires a calibration_fingerprint")

        _LOGGER.info(  # 输出离线配置加载参数便于现场排障
            "Loading offline pi0.5 config from %s (device=%s, dtype=%s, steps=%d)",  # 日志格式串
            self.checkpoint, device, dtype, self.num_inference_steps,  # 路径、设备、精度与去噪步数
        )
        config = PreTrainedConfig.from_pretrained(self.checkpoint, local_files_only=True)  # 仅从本地文件反序列化策略配置
        config.dtype = dtype  # 覆盖配置精度（如用 bfloat16 覆盖基座默认的 float32）
        config.device = device  # 绑定目标计算设备
        config.num_inference_steps = self.num_inference_steps  # 注入本次服务配置的去噪步数
        if self.rtc_enabled and config.use_relative_actions:
            raise RuntimeError("RTC canonical actions require use_relative_actions=false")
        config.use_relative_actions = False  # 禁用内部相对动作转换，确保输出语义与外层控制契约一致
        config.rtc_config = None  # 以本次服务配置为准，不能由 checkpoint 隐式开启。
        config.validate_features()  # 校验输入输出特征定义完整性
        if self.rtc_enabled:
            if as_positive_int(deploy_meta.get("chunk_size"), "chunk_size") != config.chunk_size:
                raise RuntimeError("RTC checkpoint chunk_size does not match deployment metadata")
            if (config.input_features[OBS_STATE].shape != (deploy_meta["state_dim"],)
                    or config.output_features[ACTION].shape != (deploy_meta["action_dim"],)):
                raise RuntimeError("RTC model state_dim or action_dim does not match deployment metadata")

        self.policy = PI05Policy(config)  # 构建未加载权重的 π0.5 策略网络骨架
        loaded_tensors = verify_and_strict_load_pi05_weights(self.policy, ckpt_path)  # 校验并用 strict=True 载入全部权重张量
        self.policy.to(device=device)  # 将策略参数与缓冲区迁移至目标设备
        self.policy.eval()  # 切换为评估模式（关闭 dropout 等训练态行为）
        _LOGGER.info("Strictly verified & loaded %d weight tensors from %s", loaded_tensors, ckpt_path)  # 记录已校验加载的张量总数

        pre_overrides: dict[str, Any] = {}  # 预处理器步骤覆写配置字典
        post_overrides: dict[str, Any] = {}  # 后处理器步骤覆写配置字典
        if inspect_processor_has_step(ckpt_path, "policy_preprocessor.json", "device_processor"):  # 若预处理器含设备迁移步骤则指向目标 GPU
            pre_overrides["device_processor"] = {"device": device}  # 确保预处理输出张量落在推理设备上
        if inspect_processor_has_step(ckpt_path, "policy_postprocessor.json", "device_processor"):  # 若后处理器含设备迁移步骤则拉回 CPU
            post_overrides["device_processor"] = {"device": "cpu"}  # 在 CPU 上执行 float32 反归一化与转 NumPy

        has_local_processors = (ckpt_path / "policy_preprocessor.json").is_file() and (  # 判断本地目录是否成对提供前后处理器配置
            ckpt_path / "policy_postprocessor.json"  # 检查后处理器配置文件是否存在
        ).is_file()  # 必须两者均为普通文件
        if has_local_processors:  # 存在本地处理器配置时从 checkpoint 恢复（含标定统计量）
            self.preprocessor, self.postprocessor = make_pre_post_processors(  # 按本地配置构建并应用设备覆写
                policy_cfg=self.policy.config,  # 传入策略特征配置
                pretrained_path=self.checkpoint,  # 指定本地权重与统计量目录
                preprocessor_overrides=pre_overrides,  # 传入预处理器覆写项
                postprocessor_overrides=post_overrides,  # 传入后处理器覆写项
            )
        else:  # 缺失本地处理器文件时回退至默认无标定处理器
            self.preprocessor, self.postprocessor = make_pre_post_processors(  # 构造不含 pretrained 统计量的基础处理器
                policy_cfg=self.policy.config, pretrained_path=None  # 显式传 None 防止隐式联网加载
            )

        self.has_norm_stats = detect_has_norm_stats(self.preprocessor, self.postprocessor)  # 探测处理器是否真实携带归一化统计量
        self.chunk_size = int(self.policy.config.chunk_size)  # 读取单次预测的动作块时间步长度
        self.action_dim = int(self.policy.config.output_features[ACTION].shape[0])  # 读取模型输出动作向量维度
        self.expected_state_dim = int(self.policy.config.input_features[OBS_STATE].shape[0])  # 读取模型期望的本体状态维度
        self.max_state_dim = int(getattr(self.policy.config, "max_state_dim", self.expected_state_dim))  # 读取状态填充上限，缺省等于期望维度

        if action_semantics is not None:  # 优先采用用户显式指定的动作语义
            if action_semantics not in VALID_ACTION_SEMANTICS:  # 校验显式语义值是否在协议白名单内
                raise ValueError(f"Invalid action_semantics: {action_semantics!r}")  # 非法语义值立即拒绝
            self.action_semantics = action_semantics  # 保存显式动作语义
        elif not self.has_norm_stats:  # 无标定统计量时一律降级标注为未标定测试语义
            self.action_semantics = "base_uncalibrated_test"  # 防止客户端误把未反归一化输出发给真机执行
        elif self.action_dim == 20:  # 20 维标定输出默认识别为双臂规范位姿+夹爪动作空间
            self.action_semantics = EXPECTED_ACTION_SEMANTICS  # 设置规范 20D 动作语义
        elif self.action_dim == 7:  # 7 维标定输出默认识别为单臂末端增量动作空间
            self.action_semantics = "delta_eef_7d"  # 设置 7D 增量末端语义
        else:  # 其余未知动作维度保守回退至测试语义
            self.action_semantics = "base_uncalibrated_test"  # 避免客户端误解释未约定维度

        self.camera_feature_map = resolve_camera_feature_map(  # 解析逻辑相机名到策略图像输入键的映射关系
            list(self.policy.config.image_features.keys()), explicit_map=camera_key_map  # 传入模型图像特征键与可选显式映射
        )
        self.warmup_done = False  # 初始化预热标志为未完成
        self.state_q01, self.state_q99 = (  # 仅在有标定统计量时提取状态 1% 与 99% 分位数
            extract_state_quantiles(self.preprocessor) if self.has_norm_stats else (None, None)  # 无统计量时置空
        )

        if self.rtc_enabled and self.action_semantics != EXPECTED_ACTION_SEMANTICS:
            raise RuntimeError(f"RTC requires a calibrated {EXPECTED_ACTION_SEMANTICS} checkpoint")
        if self.action_semantics == EXPECTED_ACTION_SEMANTICS:  # 若声明为真机 20D 规范语义，强制执行契约校验
            validate_canonical_checkpoint_contract(  # 校验证书/标定统计/动作维度/处理器一致性
                ckpt_path=ckpt_path,  # 本地 checkpoint 路径
                has_norm_stats=self.has_norm_stats,  # 是否具备归一化统计量
                action_dim=self.action_dim,  # 模型输出动作维度
                preprocessor=self.preprocessor,  # 预处理器实例
                postprocessor=self.postprocessor,  # 后处理器实例
                deploy_meta=deploy_meta,  # 已读取的部署元数据
            )

        if self.rtc_enabled:
            self._init_rtc()

        from inference.workstation.model_log import ModelLogger
        self._model_log = ModelLogger(model_log_dir) if model_log_dir is not None else None

        _LOGGER.info(  # 打印模型加载摘要供运维核对设备、维度、标定与相机映射
            "Loaded %s | device=%s dtype=%s chunk=(%d,%d) state_dim=%d "  # 摘要模板前半段
            "has_norm_stats=%s action_semantics=%s cameras=%s rtc_enabled=%s",
            self.model_id, self.device, self.dtype, self.chunk_size, self.action_dim,  # 模型标识、设备、精度与动作块形状
            self.expected_state_dim, self.has_norm_stats, self.action_semantics, self.camera_feature_map,  # 状态维度、标定状态、语义与相机键映射
            self.rtc_enabled,
        )

    def _init_rtc(self) -> None:
        from lerobot.configs import FeatureType, NormalizationMode
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
        from lerobot.rollout.inference.rtc import supports_rtc_inference
        from lerobot.utils.constants import ACTION

        if not supports_rtc_inference(self.policy):
            raise RuntimeError("Loaded policy does not support RTC")
        normalizers = [s for s in self.preprocessor.steps if isinstance(s, NormalizerProcessorStep)]
        inverses = [s for s in self.postprocessor.steps if isinstance(s, UnnormalizerProcessorStep)]
        if len(normalizers) != 1 or len(inverses) != 1:
            raise RuntimeError("RTC requires one action normalization and inverse pair")
        self._rtc_normalizer, inverse = normalizers[0], inverses[0]
        mode = self._rtc_normalizer.norm_map.get(FeatureType.ACTION)
        keys = {
            NormalizationMode.QUANTILES: ("q01", "q99"),
            NormalizationMode.QUANTILE10: ("q10", "q90"),
            NormalizationMode.MIN_MAX: ("min", "max"),
            NormalizationMode.MEAN_STD: ("mean", "std"),
        }.get(mode)
        if not keys or inverse.norm_map.get(FeatureType.ACTION) != mode:
            raise RuntimeError("RTC requires matching non-identity action normalization")
        # 分位数相等时，LeRobot 用 eps 作为物理动作与 RTC 前缀之间的缩放分母。
        limits = np.finfo(np.float32)
        try:
            pre_eps, post_eps = (
                as_finite_float(step.eps, "eps", min_val=limits.smallest_subnormal, max_val=limits.max)
                for step in (self._rtc_normalizer, inverse)
            )
        except ValueError as exc:
            raise RuntimeError(f"Invalid RTC normalization eps: {exc}") from exc
        if pre_eps != post_eps:
            raise RuntimeError(f"Mismatched RTC normalization eps: {pre_eps} != {post_eps}")
        before, after = self._rtc_normalizer.state_dict(), inverse.state_dict()
        for key in keys:
            name = f"{ACTION}.{key}"
            stat = before.get(name)
            if (stat is None or stat.shape != (self.action_dim,) or not self._torch.isfinite(stat).all()
                    or name not in after or not self._torch.equal(stat, after[name])):
                raise RuntimeError(f"Invalid or mismatched RTC normalization statistics for {name}")
        self.policy.config.rtc_config = RTCConfig(enabled=True)
        self.policy.init_rtc_processor()
        if self.policy.rtc_processor is None:
            raise RuntimeError("LeRobot did not initialize the RTC processor")

    @staticmethod  # 静态辅助方法，不依赖引擎实例状态
    def _infer_model_id(ckpt_path: Path) -> str:  # 从 HuggingFace 缓存目录名或文件夹名推断 model_id
        for part in ckpt_path.parts:  # 逐级扫描路径组件
            if part.startswith("models--"):  # 匹配 HF 缓存约定前缀 models--org--repo
                return part[len("models--") :].replace("--", "/")  # 剥离前缀并将 -- 还原为 org/repo 形式
        return ckpt_path.name  # 非 HF 缓存路径时退回使用末级目录名

    def _cuda_sync(self) -> None:  # 在 CUDA 设备上强制同步流，保证推理计时准确不含异步排队误差
        if self.device.startswith("cuda"):  # 仅在 CUDA 设备下调用同步避免 CPU 模式报错
            self._torch.cuda.synchronize(self.device)  # 等待指定 GPU 上全部内核执行完毕

    def _prepare_state(self, state: np.ndarray) -> np.ndarray:
        arr = np.asarray(state, dtype=np.float32)  # 统一转为 float32 数组视图
        if self.has_norm_stats:  # 已标定模型要求状态维度与训练统计严格一致
            if arr.shape[0] != self.expected_state_dim:  # 维度不匹配时阻断推理防止错位归一化
                raise ProtocolError(  # 抛出协议错误（HTTP 4xx）
                    f"Calibrated model expects state dim {self.expected_state_dim}, got {arr.shape[0]}"  # 报告期望与实际维度
                )
            return arr.copy()
        if arr.shape[0] > self.max_state_dim:  # 未标定基座模式下拒绝超过上限的状态维度
            raise ProtocolError(f"State dim {arr.shape[0]} exceeds max_state_dim {self.max_state_dim}")  # 抛出协议错误
        clipped = np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)  # 无标定时保守裁剪到 [-1, 1] 防止极端值发散
        if clipped.shape[0] < self.expected_state_dim:  # 实收维度不足期望维度时右侧零填充对齐
            padded = np.zeros((self.expected_state_dim,), dtype=np.float32)  # 分配目标长度零向量
            padded[: clipped.shape[0]] = clipped  # 将有效状态写入前段分量
            clipped = padded  # 替换为填充后的状态向量
        return clipped

    def _build_observation(self, req: InferRequest) -> dict[str, Any]:
        from lerobot.policies.utils import prepare_observation_for_inference

        # LeRobot 按键名中的 image 识别图像；显式映射允许模型使用别的特征名。
        raw = {f"image.{cam}": req.images[cam] for cam in self.camera_feature_map}
        raw[self._state_key] = self._prepare_state(req.state)
        obs = prepare_observation_for_inference(raw, self._torch.device("cpu"), req.task)
        return {
            self._state_key: obs[self._state_key],
            "task": obs["task"],
            **{feature: obs[f"image.{cam}"] for cam, feature in self.camera_feature_map.items()},
        }

    def infer(self, req: InferRequest) -> EngineOutput:  # 执行预处理、GPU 推理与 float32 后处理并统计各阶段耗时
        if not self.rtc_enabled and (req.rtc_prefix is not None or req.rtc_delay):
            raise ProtocolError("RTC is not enabled on this server")
        torch = self._torch  # 取出缓存的 torch 模块引用
        t0 = time.perf_counter()  # 记录预处理计时起点（s）
        rtc_kwargs = {}
        if self.rtc_enabled:
            req.validate()
        if req.rtc_prefix is not None:
            from lerobot.processor import TransitionKey, create_transition

            if len(req.rtc_prefix) > self.chunk_size:
                raise ProtocolError(f"rtc_prefix exceeds model chunk_size={self.chunk_size}")
            transition = create_transition(action=torch.from_numpy(req.rtc_prefix.copy()))
            normalized = self._rtc_normalizer(transition)[TransitionKey.ACTION]
            if not torch.isfinite(normalized).all():
                raise ProtocolError("Non-finite RTC prefix after action normalization")
            rtc_kwargs = {
                "prev_chunk_left_over": normalized.to(self.device),
                "inference_delay": req.rtc_delay,
                "execution_horizon": len(req.rtc_prefix),
            }
        batch = {}
        actions = chunk_np = None
        stage = "preprocess"
        try:
            batch = self.preprocessor(self._build_observation(req))  # 构建观测并经预处理器执行归一化、批化与上卡
            t_pre = (time.perf_counter() - t0) * 1000.0  # 计算预处理耗时（ms）

            self._cuda_sync()  # 推理计时前同步 CUDA，排除预处理异步核干扰
            t1 = time.perf_counter()  # 记录前向推理计时起点（s）
            # RTC 在去噪时局部启用 autograd，inference_mode 会阻断引导梯度。
            stage = "policy"
            with torch.no_grad() if rtc_kwargs else torch.inference_mode():
                actions = self.policy.predict_action_chunk(batch, **rtc_kwargs)
            self._cuda_sync()  # 推理结束后同步 CUDA 以测得真实 GPU 执行时间
            t_inf = (time.perf_counter() - t1) * 1000.0  # 计算纯前向推理耗时（ms）

            stage = "postprocess"
            t2 = time.perf_counter()  # 记录后处理计时起点（s）
            actions_f32 = actions.to(dtype=torch.float32) if isinstance(actions, torch.Tensor) else actions  # 先升至 float32 再反归一化以防 bfloat16 精度损失
            if self.has_norm_stats:  # 已标定模型必须经过 postprocessor 执行反归一化
                actions_out = self.postprocessor(actions_f32)  # 调用后处理器还原物理/规范动作尺度
            else:  # 未标定基座跳过无意义反归一化，仅拉回 CPU float32
                actions_out = actions_f32.detach().to(device="cpu", dtype=torch.float32)  # 脱离计算图并迁回 CPU

            chunk_np = (  # 将输出张量或数组统一转化为 CPU float32 NumPy 数组
                actions_out.detach().to(device="cpu", dtype=torch.float32).numpy()  # Torch 张量转 CPU float32 ndarray
                if isinstance(actions_out, torch.Tensor)  # 判断后处理输出是否为张量
                else np.asarray(actions_out, dtype=np.float32)  # 非张量时直接按 float32 视图/转换
            )
            if chunk_np.ndim == 3 and chunk_np.shape[0] == 1:  # 若携带单样本 batch 维 (1, T, D) 则压缩为 (T, D)
                chunk_np = chunk_np[0]  # 去除首维得到二维动作块
            if chunk_np.ndim != 2:  # 强制校验动作块必须为二维 (chunk_size, action_dim)
                raise RuntimeError(f"Unexpected model output chunk shape: {chunk_np.shape}")  # 形状异常立即报错
            if not np.all(np.isfinite(chunk_np)):  # 拦截任何 NaN/Inf 防止异常指令流向真机控制器
                raise RuntimeError("Model produced NaN or Inf values in action chunk")  # 发现非有限值立即 fail-fast
            t_post = (time.perf_counter() - t2) * 1000.0  # 计算后处理耗时（ms）
            stage = None
        finally:
            if self._model_log is not None:
                try:
                    self._model_log.record(req, batch, rtc_kwargs, actions, chunk_np, failed_stage=stage)
                except Exception:
                    _LOGGER.exception("Could not enqueue model record %s", req.request_id)
        return EngineOutput(
            chunk=np.ascontiguousarray(chunk_np, dtype=np.float32),
            preprocess_ms=t_pre, infer_ms=t_inf, postprocess_ms=t_post, rtc_applied=bool(rtc_kwargs),
        )

    def warmup(self) -> float:  # 执行一次全零虚拟前向推理以触发 CUDA/cuDNN 内核初始化与显存预分配
        _LOGGER.info("Running 1 dummy warmup pass on %s...", self.device)  # 记录预热启动日志
        t0 = time.perf_counter()  # 记录预热总计时起点（s）
        zero_img = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)  # 构造 224x224x3 全零 uint8 占位图像
        dummy_req = InferRequest(  # 组装预热用虚拟推理请求
            request_id="warmup-0",  # 固定预热请求 ID
            frame_seq=0,  # 虚拟帧序号设为 0
            client_ts_ns=time.time_ns(),  # 当前墙钟纳秒时间戳
            image_encoding="raw_rgb224",  # 标记为未压缩 224x224 RGB 图像
            task="warmup",  # 占位语言任务文本
            state=np.zeros((self.expected_state_dim,), dtype=np.float32),  # 全零状态向量对齐模型期望维度
            images={cam: zero_img for cam in CAMERA_NAMES},  # 为所有协议相机填充同一张零图
        )
        self.policy.reset()  # 预热前重置策略内部缓存/队列状态
        out = self.infer(dummy_req)  # 运行一次完整推理链路以预热核函数
        self.policy.reset()  # 预热后再次重置，避免虚拟帧污染首帧真机推理
        self.warmup_done = True  # 置位预热完成标志
        elapsed_ms = (time.perf_counter() - t0) * 1000.0  # 计算预热总耗时（ms）
        _LOGGER.info("Warmup complete in %.1f ms (infer=%.1f ms, chunk=%s)", elapsed_ms, out.infer_ms, tuple(out.chunk.shape))  # 输出预热耗时与动作块形状
        return elapsed_ms  # 返回预热总耗时（ms）

    def close(self) -> None:  # 卸载策略与处理器引用并释放 PyTorch CUDA 显存缓存
        if self._model_log is not None:
            self._model_log.close()
        for attr in ("policy", "preprocessor", "postprocessor", "_rtc_normalizer"):
            if hasattr(self, attr):  # 兼容初始化中途失败时属性尚不存在的情况
                delattr(self, attr)  # 删除引用以促发垃圾回收
        if self.device.startswith("cuda") and self._torch.cuda.is_available():  # 仅在 CUDA 可用时清理缓存池
            self._torch.cuda.empty_cache()  # 归还未占用显存块给 CUDA 驱动


__all__ = ["PI05InferenceEngine"]  # 显式导出本模块公共 GPU 推理引擎类
