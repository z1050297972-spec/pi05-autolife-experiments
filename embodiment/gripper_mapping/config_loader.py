"""``config/gripper_mapping.yaml``（及等价 JSON）解析器与双端夹爪量程/标定类型化结构。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
from typing import Any, Mapping

from se3_math.piecewise_linear import MonotonicPiecewiseLinear1D
from se3_math.validators import as_finite_float, bound_scalar

EXP_ROOT: Path = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)
DEFAULT_GRIPPER_CONFIG_PATH: Path = EXP_ROOT / "config" / "gripper_mapping.yaml"


@dataclass(frozen=True)
class PikaGripperConfig:
    min_open_m: float
    max_open_m: float

    def __post_init__(self) -> None:
        lo = as_finite_float(self.min_open_m, "pika.gripper.min_open_m", min_val=0.0)
        hi = as_finite_float(self.max_open_m, "pika.gripper.max_open_m")
        if hi <= lo:
            raise ValueError(f"pika.gripper.max_open_m ({hi}) must be > min_open_m ({lo}).")
        object.__setattr__(self, "min_open_m", lo)
        object.__setattr__(self, "max_open_m", hi)

    @property
    def span_m(self) -> float:
        return self.max_open_m - self.min_open_m


@dataclass(frozen=True)
class AutolifeGripperConfig:
    motor_min_deg: float
    motor_max_deg: float
    encoder_overshoot_tol_deg: float
    calibration_knots_deg_m: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        lo = as_finite_float(self.motor_min_deg, "autolife.gripper.motor_min_deg")
        hi = as_finite_float(self.motor_max_deg, "autolife.gripper.motor_max_deg")
        if hi <= lo:
            raise ValueError(f"autolife.gripper.motor_max_deg ({hi}) must be > motor_min_deg ({lo}).")
        tol = bound_scalar(self.encoder_overshoot_tol_deg, 0.0, 30.0, name="autolife.gripper.encoder_overshoot_tol_deg")
        object.__setattr__(self, "motor_min_deg", lo)
        object.__setattr__(self, "motor_max_deg", hi)
        object.__setattr__(self, "encoder_overshoot_tol_deg", tol)
        object.__setattr__(self, "calibration_knots_deg_m", self.curve.knots)

    @cached_property
    def curve(self) -> MonotonicPiecewiseLinear1D:
        # 曲线包含 NumPy 查表缓存，不应随 asdict 写回配置。
        curve = MonotonicPiecewiseLinear1D.from_knots(
            self.calibration_knots_deg_m, name="autolife.gripper.calibration_knots_deg_m",
            x_bounds=(self.motor_min_deg, self.motor_max_deg), min_y=0.0,
        )
        if not curve.decreasing:
            raise ValueError("calibration_knots_deg_m requires strictly increasing motor_deg and decreasing opening_m.")
        return curve

    @property
    def min_open_m(self) -> float:
        return self.curve.y_min

    @property
    def max_open_m(self) -> float:
        return self.curve.y_max

    @property
    def span_m(self) -> float:
        return self.max_open_m - self.min_open_m


@dataclass(frozen=True)
class GripperMappingConfig:
    source_path: Path
    pika_gripper: PikaGripperConfig
    autolife_gripper: AutolifeGripperConfig


def parse_pika_gripper(raw: Mapping[str, Any]) -> PikaGripperConfig:
    if not isinstance(raw, Mapping):
        raise ValueError(f"pika.gripper must be a mapping, got {type(raw).__name__}.")
    return PikaGripperConfig(min_open_m=raw["min_open_m"], max_open_m=raw["max_open_m"])


def parse_autolife_gripper(raw: Mapping[str, Any]) -> AutolifeGripperConfig:
    if not isinstance(raw, Mapping):
        raise ValueError(f"autolife.gripper must be a mapping, got {type(raw).__name__}.")
    return AutolifeGripperConfig(
        motor_min_deg=raw["motor_min_deg"],
        motor_max_deg=raw["motor_max_deg"],
        encoder_overshoot_tol_deg=raw["encoder_overshoot_tol_deg"],
        calibration_knots_deg_m=raw["calibration_knots_deg_m"],
    )


def _read_yaml_or_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Gripper config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    elif path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported config extension {path.suffix!r}; expected .yaml/.yml/.json.")
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping in {path}.")
    return data


def has_gripper_sections(raw: Mapping[str, Any]) -> bool:
    """判断原始配置字典是否包含双端夹爪量程与标定配置段。"""
    pika = raw.get("pika")
    auto = raw.get("autolife")
    return isinstance(pika, Mapping) and "gripper" in pika and isinstance(auto, Mapping) and "gripper" in auto


def parse_gripper_config_mapping(raw: Mapping[str, Any], *, source_path: Path) -> GripperMappingConfig:
    """从已解析字典构建并严格校验 ``GripperMappingConfig``。"""
    pika_gripper = parse_pika_gripper(raw["pika"]["gripper"])
    autolife_gripper = parse_autolife_gripper(raw["autolife"]["gripper"])
    return GripperMappingConfig(
        source_path=source_path,
        pika_gripper=pika_gripper,
        autolife_gripper=autolife_gripper,
    )


def load_gripper_config(
    config_path: Path | str = DEFAULT_GRIPPER_CONFIG_PATH,
) -> GripperMappingConfig:
    """加载并严格校验 ``config/gripper_mapping.yaml``（或传入配置目录中的 ``gripper_mapping.yaml``）。"""
    path = Path(config_path).expanduser().resolve()
    if path.is_dir():
        path = (path / "gripper_mapping.yaml").resolve()
    raw = _read_yaml_or_json(path)
    return parse_gripper_config_mapping(raw, source_path=path)


__all__ = [
    "AutolifeGripperConfig",
    "DEFAULT_GRIPPER_CONFIG_PATH",
    "GripperMappingConfig",
    "PikaGripperConfig",
    "has_gripper_sections",
    "load_gripper_config",
    "parse_autolife_gripper",
    "parse_gripper_config_mapping",
    "parse_pika_gripper",
]
