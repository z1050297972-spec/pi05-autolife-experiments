"""工作站端 checkpoint 校验、相机特征键映射、归一化统计量提取与 20D 部署契约校验。"""

from __future__ import annotations  # 延迟解析类型注解以支持现代联合类型语法

import json  # 读取 processor 配置与部署元数据 JSON 文件
from pathlib import Path  # 使用面向对象路径拼接与文件存在性检查
from typing import Any  # 兼容动态加载的 LeRobot 策略与处理器对象类型

import numpy as np  # 校验归一化分位数的数值有限性与形状一致性

from inference.shared.frame_header import CAMERA_NAMES
from policy_contract import (
    validate_table_state_metadata,
    VALID_STATE_MODES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_GRIPPER_UNIT,
    EXPECTED_ROTATION_6D_ORDER,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)
from train import DEFAULT_PI05_BASE_SNAPSHOT

DEFAULT_PI05_BASE_CHECKPOINT = str(DEFAULT_PI05_BASE_SNAPSHOT)



# 解析逗号分隔的相机特征映射参数（如 head=key1,left_wrist=key2）
def parse_camera_key_map(spec: str | None) -> dict[str, str]:
    """解析 ``--camera-key-map head=key1,left_wrist=key2,right_wrist=key3``。"""
    if not spec:  # 未指定映射参数时返回空字典以启用自动匹配
        return {}  # 返回空映射
    mapping: dict[str, str] = {}  # 保存解析后的相机名 -> 模型特征键字典
    for item in spec.split(","):  # 按逗号逐项切分映射条目
        item = item.strip()  # 去除条目首尾空白
        if not item:  # 跳过因多余逗号产生的空条目
            continue  # 继续下一项
        if "=" not in item:  # 每项必须满足 cam=feature_key 键值对格式
            raise ValueError(f"Invalid camera key map entry {item!r}; expected cam=feature_key")  # 抛出格式错误
        cam, feat_key = (p.strip() for p in item.split("=", 1))  # 仅按首个等号切分以兼容键名内含等号
        if cam not in CAMERA_NAMES or not feat_key:  # 要求相机名在协议集合内且特征键非空
            raise ValueError(  # 抛出非法映射条目错误
                f"Camera map key must be one of {CAMERA_NAMES} with non-empty feature key, got {item!r}"  # 列出合法相机名集合与问题条目
            )
        mapping[cam] = feat_key  # 写入已校验的相机映射项
    return mapping  # 返回解析结果字典


# 将协议相机名映射到模型真实图像特征键，并显式剔除 empty_camera_* 占位槽
def resolve_camera_feature_map(
    image_feature_keys: list[str],  # 模型配置声明的全部图像特征键列表
    explicit_map: dict[str, str] | None = None,  # 用户显式传入的覆盖映射字典
) -> dict[str, str]:
    """将协议相机名映射到模型 ``observation.images.*`` 特征键，显式跳过 ``empty_camera_*``。"""
    real_image_keys = [k for k in image_feature_keys if "empty_camera" not in k.lower()]  # 过滤掉模型占用的空相机槽位
    if not real_image_keys:  # 至少需要存在一个真实图像特征键
        raise ValueError(f"Model declares no real non-empty image features: {image_feature_keys}")  # 报告无可用相机特征

    if explicit_map:  # 若用户显式指定映射则执行严格双射校验
        seen_dests: set[str] = set()  # 记录已绑定的模型特征键以防多相机冲突
        resolved: dict[str, str] = {}  # 保存校验通过的最终映射
        for cam, key in explicit_map.items():  # 逐项核对显式映射合法性
            if "empty_camera" in key.lower():  # 禁止把真实相机绑到占位空槽
                raise ValueError(f"Explicit camera_key_map cannot map camera {cam!r} to empty slot {key!r}")  # 拒绝映射到空槽
            if key not in real_image_keys:  # 目标特征键必须实际存在于模型配置中
                raise ValueError(  # 报告未知目标特征键
                    f"Explicit camera_key_map entry {cam}={key!r} is not in real model image_features {real_image_keys}"  # 展示非法项与可选列表
                )
            if key in seen_dests:  # 防止多个协议相机复用同一模型特征键
                raise ValueError(f"Duplicate destination feature key {key!r} in camera_key_map")  # 报告重复映射目标
            seen_dests.add(key)  # 登记已占用的特征键
            resolved[cam] = key  # 写入确认映射
        missing_real = [k for k in real_image_keys if k not in seen_dests]  # 检查是否遗漏了模型的真实图像输入
        if missing_real:  # 显式映射必须完整覆盖全部真实特征键
            raise ValueError(  # 报告缺失覆盖的键
                f"Explicit camera_key_map did not cover all real model image features; missing={missing_real}"  # 列出未映射键
            )
        return resolved  # 返回经严格校验的显式映射

    pi05_defaults = {  # 标准 pi0.5 三路相机默认特征键契约
        "head": HEAD_CAM_KEY,  # 头部相机默认特征键
        "left_wrist": LEFT_WRIST_CAM_KEY,  # 左腕相机默认特征键
        "right_wrist": RIGHT_WRIST_CAM_KEY,  # 右腕相机默认特征键
    }
    if all(k in real_image_keys for k in pi05_defaults.values()):  # 全部默认键均存在时直接采用精确契约映射
        return dict(pi05_defaults)  # 返回副本防止调用方就地修改

    resolved = {}  # 启发式回退匹配结果字典
    remaining = list(real_image_keys)  # 待分配的真实特征键池

    # 从剩余键中弹出首个命中任意关键词的键（忽略大小写）
    def _pop_match(keywords: tuple[str, ...]) -> str | None:
        for key in list(remaining):  # 遍历快照以安全移除元素
            low = key.lower()  # 转小写以执行大小写无关匹配
            if any(kw in low for kw in keywords):  # 命中任一候选子串即判定匹配
                remaining.remove(key)  # 从待分配池移除防止重复分配
                return key  # 返回命中的特征键
        return None  # 无匹配项时返回 None

    if left_key := _pop_match(("left_wrist", "wrist_l", "hand_left", "left")):  # 优先匹配左腕关键词
        resolved["left_wrist"] = left_key  # 绑定左腕相机键
    if right_key := _pop_match(("right_wrist", "wrist_r", "hand_right", "right", "image2")):  # 次优匹配右腕关键词
        resolved["right_wrist"] = right_key  # 绑定右腕相机键
    if head_key := _pop_match(("base_0", "head", "high", "top", "front", "ego", "image")):  # 最后匹配头部/主视角关键词
        resolved["head"] = head_key  # 绑定头部相机键
    for cam in CAMERA_NAMES:  # 将仍未分配的剩余真实键按固定相机顺序补位
        if cam not in resolved and remaining:  # 仅在当前相机空缺且仍有键可用时填充
            resolved[cam] = remaining.pop(0)  # 弹出首个未分配键绑定

    if not resolved or set(resolved.values()) != set(real_image_keys):  # 确保启发式结果非空且完整覆盖所有真实键
        raise ValueError(  # 无法无歧义覆盖时报错要求显式传参
            f"Could not map protocol cameras {CAMERA_NAMES} cleanly onto real features {real_image_keys}"  # 输出相机名与真实特征键
        )
    return resolved  # 返回最终启发式映射


# 检查 checkpoint 目录中指定处理器 JSON 配置是否注册了给定步骤名
def inspect_processor_has_step(checkpoint_dir: Path, filename: str, step_name: str) -> bool:
    cfg_path = checkpoint_dir / filename  # 拼出处理器配置文件路径
    if not cfg_path.is_file():  # 文件不存在时直接视为未包含该步骤
        return False  # 返回 False
    try:  # 容错读取可能缺失字段或格式损坏的 JSON
        data = json.loads(cfg_path.read_text(encoding="utf-8"))  # 读取并解析处理器配置 JSON
        return any(isinstance(step, dict) and step.get("registry_name") == step_name for step in data.get("steps", []))  # 判断步骤注册名是否命中
    except Exception:  # 解析失败时保守返回 False 而非中断上层探测
        return False  # 返回 False


# 检测预处理器与后处理器是否同时持有非空的 state 与 action 归一化统计量
def detect_has_norm_stats(preprocessor: Any, postprocessor: Any) -> bool:
    """检测前后处理器是否同时带有真实的 ``observation.state`` 与 ``action`` 归一化统计量。"""
    has_state_stats = False  # 标记是否发现有效 observation.state 统计量
    has_action_stats = False  # 标记是否发现有效 action 统计量
    for step in getattr(preprocessor, "steps", []):  # 遍历预处理器流水线全部步骤
        features = getattr(step, "features", None)  # 获取步骤作用的特征映射表
        tensor_stats = getattr(step, "_tensor_stats", None)  # 获取步骤缓存的张量归一化统计字典
        if isinstance(features, dict) and isinstance(tensor_stats, dict):  # 仅检查具备特征与统计字典的步骤
            if "observation.state" in features and bool(tensor_stats.get("observation.state")):  # 确认包含非空状态统计量
                has_state_stats = True  # 置位状态统计量存在标记
    for step in getattr(postprocessor, "steps", []):  # 遍历后处理器流水线全部步骤
        features = getattr(step, "features", None)  # 获取步骤作用的特征映射表
        tensor_stats = getattr(step, "_tensor_stats", None)  # 获取步骤缓存的张量归一化统计字典
        if isinstance(tensor_stats, dict):  # 部分后处理步骤可能不显式声明 features 字典
            if bool(tensor_stats.get("action")) and (  # 要求 action 统计量非空
                not isinstance(features, dict) or not features or "action" in features  # 且 features 为空/缺失或显式包含 action
            ):
                has_action_stats = True  # 置位动作统计量存在标记
    return has_state_stats and has_action_stats  # 两者同时具备才算拥有完整归一化统计量


# 从 LeRobot 预处理器中提取 observation.state 的 (q01, q99) 分位数元组
def extract_state_quantiles(
    preprocessor: Any,  # LeRobot 预处理器流水线对象
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    """从 LeRobot 预处理器提取 ``observation.state`` 的 ``(q01, q99)`` 分位数。"""
    for step in getattr(preprocessor, "steps", []):  # 顺序查找携带状态分位数的步骤
        tensor_stats = getattr(step, "_tensor_stats", None)  # 读取内部统计量字典
        if not isinstance(tensor_stats, dict):  # 无字典则跳过当前步骤
            continue  # 继续下一步
        st = tensor_stats.get("observation.state")  # 取出 observation.state 统计条目
        if not isinstance(st, dict):  # 统计条目缺失或类型不符时跳过
            continue  # 继续下一步
        q01_t, q99_t = st.get("q01"), st.get("q99")  # 提取第 1 与第 99 百分位张量/序列
        if q01_t is None or q99_t is None:  # 任一分位数缺失则继续搜索后续步骤
            continue  # 继续下一步
        try:  # 安全转换张量或序列为一维 NumPy 浮点数组
            q01_arr = (  # 提取并展平 q01 分位数向量
                q01_t.detach().cpu().to(dtype=q01_t.dtype).float().numpy().reshape(-1)  # torch 张量转 CPU float32 一维数组
                if hasattr(q01_t, "detach")  # 通过是否存在 detach 方法区分 torch 张量
                else np.asarray(q01_t, dtype=np.float64).reshape(-1)  # 非张量按 NumPy float64 一维数组转换
            )
            q99_arr = (  # 提取并展平 q99 分位数向量
                q99_t.detach().cpu().to(dtype=q99_t.dtype).float().numpy().reshape(-1)  # torch 张量转 CPU float32 一维数组
                if hasattr(q99_t, "detach")  # 通过是否存在 detach 方法区分 torch 张量
                else np.asarray(q99_t, dtype=np.float64).reshape(-1)  # 非张量按 NumPy float64 一维数组转换
            )
            if (  # 校验两端分位数非空、维度一致且全部为有限值
                q01_arr.size > 0  # 分位数向量长度必须大于 0
                and q01_arr.shape == q99_arr.shape  # q01 与 q99 维度必须完全对齐
                and np.all(np.isfinite(q01_arr))  # q01 不得含 NaN/Inf
                and np.all(np.isfinite(q99_arr))  # q99 不得含 NaN/Inf
            ):
                return tuple(float(v) for v in q01_arr.tolist()), tuple(float(v) for v in q99_arr.tolist())  # 转为不可变浮点元组返回
        except Exception:  # 单步转换异常时不中断遍历，继续检查后续步骤
            continue  # 继续下一步
    return None, None  # 未找到有效分位数时返回 (None, None)


# 以 strict=True 严格校验并加载 model.safetensors 权重，返回加载的张量个数
def verify_and_strict_load_pi05_weights(policy: Any, ckpt_path: Path) -> int:
    """严格校验并 ``strict=True`` 加载 ``model.safetensors``，杜绝 LeRobot 静默吞错。"""
    weights_file = ckpt_path / "model.safetensors"  # 定位 checkpoint 权重文件
    if not weights_file.is_file() or weights_file.stat().st_size == 0:  # 确保权重文件存在且字节数非零
        raise FileNotFoundError(  # 抛出文件缺失或为空异常
            f"Checkpoint directory is missing a non-empty model.safetensors file: {weights_file}"  # 报告缺失路径
        )
    from safetensors.torch import load_file  # 延迟导入 safetensors 以隔离工作站依赖

    original_sd = load_file(str(weights_file))  # 从 safetensors 加载原始权重字典
    if not original_sd:  # 拒绝零张量的空权重文件
        raise RuntimeError(f"Checkpoint model.safetensors contains zero tensors: {weights_file}")  # 抛出空权重错误
    fixed_sd = policy._fix_pytorch_state_dict_keys(original_sd, policy.config)  # 复用 LeRobot 键名兼容性修复逻辑
    remapped_sd = {(k if k.startswith("model.") else f"model.{k}"): v for k, v in fixed_sd.items()}  # 统一补齐 model. 顶层前缀
    if hasattr(policy, "_prepare_pretrained_state_dict"):  # 兼容新版策略类预留的权重预处理钩子
        remapped_sd = policy._prepare_pretrained_state_dict(remapped_sd)  # 调用钩子进一步映射键名
    policy.load_state_dict(remapped_sd, strict=True)  # 强制严格匹配加载，杜绝缺键或多余键被吞错
    return len(remapped_sd)  # 返回实际加载的权重张量计数


# 断言前后处理器均未启用相对/绝对动作变换步骤，避免对 20D 局部增量二次变换
def assert_relative_actions_disabled(preprocessor: Any, postprocessor: Any) -> None:
    """确保前后处理器均未启用相对动作变换（20D 动作本身已是 SE(3) 局部增量）。"""
    for label, pipe in (("preprocessor", preprocessor), ("postprocessor", postprocessor)):  # 同时巡检预处理器与后处理器
        for step in getattr(pipe, "steps", []):  # 遍历流水线内全部步骤
            name = type(step).__name__  # 获取步骤类名
            if name in ("RelativeActionsProcessorStep", "AbsoluteActionsProcessorStep") and bool(  # 检查是否命中动作坐标变换步骤
                getattr(step, "enabled", False)  # 且其 enabled 开关处于开启状态
            ):
                raise RuntimeError(  # 拒绝加载避免双重相对变换导致动作语义崩坏
                    f"Refusing {EXPECTED_ACTION_SEMANTICS} checkpoint with enabled {name} in {label} "  # 指明违规步骤与所在管线
                    "(canonical 20D actions are already SE(3) local deltas)."  # 说明 20D 动作本身已是 SE(3) 局部增量
                )


def load_deploy_metadata(ckpt_path: Path) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """以部署文件为准，拒绝同目录下训练与部署的状态声明冲突。"""
    deploy_path = ckpt_path / "autolife_deploy_meta.json"
    if not deploy_path.is_file():
        return None, None, None
    deploy = json.loads(deploy_path.read_text(encoding="utf-8"))
    if not isinstance(deploy, dict):
        raise ValueError(f"Expected a metadata object in {deploy_path}")
    training_path = ckpt_path / "pi05_training_meta.json"
    if training_path.is_file():
        training = json.loads(training_path.read_text(encoding="utf-8"))
        for key in ("mode", "expected_state_format", "table_axes", "table_fingerprint", "calibration_fingerprint"):
            if not isinstance(training, dict) or training.get(key) != deploy.get(key):
                raise ValueError(f"Conflicting checkpoint {key} in {training_path} and {deploy_path}")
    return deploy, deploy.get("expected_state_format"), deploy.get("calibration_fingerprint")


def checkpoint_metadata_matches_contract(meta: dict[str, Any]) -> bool:
    try:
        validate_table_state_metadata(meta)
    except ValueError:
        return False
    return (
        meta.get("mode") in VALID_STATE_MODES
        and meta.get("action_semantics") == EXPECTED_ACTION_SEMANTICS
        and meta.get("action_chunk_representation") == EXPECTED_ACTION_CHUNK_REPRESENTATION
        and meta.get("rotation_6d_order") == EXPECTED_ROTATION_6D_ORDER
        and meta.get("gripper_unit") == EXPECTED_GRIPPER_UNIT
    )


# 校验 canonical_e_star_20d 部署契约（统计量、20 维、关闭相对变换与元数据一致）
def validate_canonical_checkpoint_contract(
    *,  # 强制全部参数以关键字形式传递，避免位置误传
    ckpt_path: Path,  # checkpoint 目录路径（用于错误提示）
    has_norm_stats: bool,  # 是否具备完整的 state/action 归一化统计量
    action_dim: int,  # 模型输出动作向量维度
    preprocessor: Any,  # 预处理器对象
    postprocessor: Any,  # 后处理器对象
    deploy_meta: dict[str, Any] | None,  # 从 autolife_deploy_meta.json 加载的字典
) -> None:
    """校验 ``canonical_e_star_20d`` 20D 部署契约与相对动作关闭红线。"""
    if not has_norm_stats or action_dim != 20:  # 20D 契约强依赖真实归一化统计量与 20 维动作空间
        raise RuntimeError(  # 不满足前提直接阻断启动
            f"{EXPECTED_ACTION_SEMANTICS} requires calibrated norm stats and action_dim=20 "  # 提示契约硬性前提
            f"(got has_norm_stats={has_norm_stats}, action_dim={action_dim})."  # 打印实际检测值
        )
    assert_relative_actions_disabled(preprocessor, postprocessor)  # 确保前后处理器均未开启相对/绝对动作变换
    if deploy_meta is None:
        raise RuntimeError(f"{EXPECTED_ACTION_SEMANTICS} checkpoint lacks autolife_deploy_meta.json: {ckpt_path}")
    if not checkpoint_metadata_matches_contract(deploy_meta):
        raise RuntimeError(f"Invalid canonical 20D metadata (mode, expected_state_format or action fields): {deploy_meta}")


__all__ = [  # 显式声明模块对外导出的公共常量与函数
    "DEFAULT_PI05_BASE_CHECKPOINT",  # 默认 pi0.5 基础权重路径常量
    "checkpoint_metadata_matches_contract",
    "assert_relative_actions_disabled",  # 相对动作变换关闭断言函数
    "detect_has_norm_stats",  # 归一化统计量存在性检测函数
    "extract_state_quantiles",  # 状态分位数 (q01, q99) 提取函数
    "inspect_processor_has_step",  # 处理器步骤配置探测函数
    "load_deploy_metadata",  # 部署/训练元数据读取函数
    "parse_camera_key_map",  # 相机映射参数解析函数
    "resolve_camera_feature_map",  # 协议相机名到模型特征键解析函数
    "validate_canonical_checkpoint_contract",  # 20D 部署契约校验函数
    "verify_and_strict_load_pi05_weights",  # 严格模式权重校验加载函数
]
