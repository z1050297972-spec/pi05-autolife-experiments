"""``verification`` —— 验证与报告基础路径及 ASCII / 有限 JSON 清洗工具。"""

from __future__ import annotations  # 启用延迟类型注解求值

from verification.ascii_json import assert_pure_ascii, sanitize_finite_json  # 导出纯 ASCII 断言与有限 JSON 清洗工具
from verification.external_isolation import (  # 从外部安全包隔离加载器导入公开接口
    DEFAULT_ROBOT_SAFETY_PATH,  # 默认机载安全包入口路径（robot_safety/safe_executor.py）
    load_safety_submodule,  # 在隔离环境中加载外部安全子模块的函数
    validate_safety_package_path,  # 校验外部或本地安全包目录结构的函数
)
from verification.paths import (  # 从路径单一真源模块重导出项目及外部依赖路径
    ARTIFACTS_ROOT,  # 验证产物根目录（artifacts/verification）
    ASSETS_DIR,  # 静态输入资产根目录（assets）
    AUTOLIFE_310_DIR,  # AutoLife 310 实机资产子目录
    EXP_ROOT,  # 实验仓库根目录
    HANDEYE_YAML,  # 手眼标定外参 YAML 文件路径
    LIVE_SNAPSHOT_EEF_JSON,  # 实机末端位姿快照 JSON 路径
    LIVE_SNAPSHOT_JOINTS_JSON,  # 实机关节角快照 JSON 路径
    PI05_BASE_SNAPSHOT,  # 本地缓存的 pi0.5 基础模型快照目录
    PIKA_EXPORTER,  # 外部 Pika 转 LeRobot pi0.5 导出脚本路径
    ROLLOUT_INIT_POSE_JSON,  # 实机 rollout 初始姿态 JSON 路径
    STAGE_1_FILTER_PLAN_JSON,  # Stage 1 episode0 过滤计划 JSON 路径
    URDF_PATH,  # AutoLife S2 机器人 URDF 模型文件路径
    VERIFICATION_DIR,  # verification 模块根目录
    artifacts_dir,  # 生成指定阶段产物子目录路径的辅助函数
)

__all__ = [  # 声明 verification 包对外导出的全部符号
    "ARTIFACTS_ROOT",  # 导出验证产物根目录常量
    "ASSETS_DIR",  # 导出静态资产根目录常量
    "AUTOLIFE_310_DIR",  # 导出 AutoLife 310 资产目录常量
    "DEFAULT_ROBOT_SAFETY_PATH",  # 导出默认安全包入口路径常量
    "EXP_ROOT",  # 导出实验根目录常量
    "HANDEYE_YAML",  # 导出手眼标定 YAML 路径常量
    "LIVE_SNAPSHOT_EEF_JSON",  # 导出实机末端位姿快照路径常量
    "LIVE_SNAPSHOT_JOINTS_JSON",  # 导出实机关节快照路径常量
    "PI05_BASE_SNAPSHOT",  # 导出 pi0.5 基础快照路径常量
    "PIKA_EXPORTER",  # 导出 Pika 数据导出脚本路径常量
    "ROLLOUT_INIT_POSE_JSON",  # 导出 rollout 初始姿态路径常量
    "STAGE_1_FILTER_PLAN_JSON",  # 导出 Stage 1 过滤计划路径常量
    "URDF_PATH",  # 导出机器人 URDF 路径常量
    "VERIFICATION_DIR",  # 导出 verification 目录常量
    "artifacts_dir",  # 导出阶段产物目录构造函数
    "assert_pure_ascii",  # 导出纯 ASCII 字符串断言函数
    "load_safety_submodule",  # 导出隔离加载安全子模块函数
    "sanitize_finite_json",  # 导出严格有限 JSON 清洗函数
    "validate_safety_package_path",  # 导出安全包路径校验函数
]
