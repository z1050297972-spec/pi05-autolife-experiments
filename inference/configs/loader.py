"""Zero-ML YAML/JSON hyperparameter loader for workstation server & AutoLife 310 client.

Precedence rule (strict):
    Explicit CLI flags  >  --config YAML/JSON file  >  argparse code defaults

Any unknown key in the YAML/JSON file raises ``ValueError`` fail-fast so typos
(e.g. ``k_exe`` instead of ``k_exec``) can never be silently ignored on a live robot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

CONFIGS_DIR = Path(__file__).resolve().parent
DEFAULT_WORKSTATION_CONFIG_PATH = CONFIGS_DIR / "workstation_pi05.yaml"
DEFAULT_ROBOT_CONFIG_PATH = CONFIGS_DIR / "robot_autolife_umi_ego.yaml"


def _load_raw_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Inference config file does not exist: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                f"PyYAML is required to load {path.name}; install PyYAML or use a .json config file."
            ) from exc
        data = yaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported config extension {suffix!r}; expected .yaml, .yml, or .json")
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Config root in {path} must be a mapping/object, got {type(data).__name__}")
    return dict(data)


def _flatten_config(
    raw: Mapping[str, Any],
    *,
    section_keys: frozenset[str],
    preserve_dict_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Flatten top-level organizational sections (e.g. ``model``, ``rollout``, ``safety``)."""
    flat: dict[str, Any] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            raise ValueError(f"Config keys must be strings, got {k!r}")
        if k in section_keys and isinstance(v, Mapping):
            for sk, sv in v.items():
                if not isinstance(sk, str):
                    raise ValueError(f"Config key inside section {k!r} must be string, got {sk!r}")
                if sk in flat:
                    raise ValueError(f"Duplicate config key {sk!r} across sections")
                flat[sk] = sv
        else:
            if k in flat:
                raise ValueError(f"Duplicate config key {k!r}")
            if isinstance(v, Mapping) and k not in preserve_dict_keys:
                raise ValueError(
                    f"Unexpected nested mapping for key {k!r}; expected a scalar/list or one of sections {sorted(section_keys)}"
                )
            flat[k] = v
    return flat


def _coerce_value_for_parser(
    key: str,
    val: Any,
    *,
    csv_list_keys: frozenset[str],
    kv_map_keys: frozenset[str],
) -> Any:
    if val is None:
        return None
    if key in csv_list_keys and isinstance(val, (list, tuple)):
        return ",".join(str(x) for x in val)
    if key in kv_map_keys and isinstance(val, Mapping):
        return ",".join(f"{k}={v}" for k, v in val.items())
    return val


def load_flat_config(
    config_path: str | Path,
    *,
    allowed_keys: set[str] | frozenset[str],
    section_keys: frozenset[str] = frozenset(),
    csv_list_keys: frozenset[str] = frozenset(),
    kv_map_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Load, flatten, validate, and coerce an inference hyperparameter file."""
    path = Path(config_path).expanduser().resolve()
    raw = _load_raw_mapping(path)
    flat = _flatten_config(
        raw,
        section_keys=section_keys,
        preserve_dict_keys=kv_map_keys,
    )
    unknown = sorted(k for k in flat if k not in allowed_keys)
    if unknown:
        raise ValueError(
            f"Unknown hyperparameter key(s) in {path.name}: {unknown}. "
            f"Allowed keys: {sorted(allowed_keys)}"
        )
    out: dict[str, Any] = {}
    for k, v in flat.items():
        coerced = _coerce_value_for_parser(
            k, v, csv_list_keys=csv_list_keys, kv_map_keys=kv_map_keys
        )
        out[k] = coerced
    return out


def extract_config_path_from_argv(argv: Sequence[str] | None) -> str | None:
    """Pre-scan ``argv`` for ``--config <path>`` or ``--config=<path>`` without triggering --help."""
    if not argv:
        return None
    items = list(argv)
    for idx, tok in enumerate(items):
        if tok == "--config" and idx + 1 < len(items):
            return items[idx + 1]
        if tok.startswith("--config="):
            return tok.split("=", 1)[1]
    return None


def apply_config_defaults_to_parser(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None,
    *,
    section_keys: frozenset[str] = frozenset(),
    csv_list_keys: frozenset[str] = frozenset(),
    kv_map_keys: frozenset[str] = frozenset(),
) -> Path | None:
    """If ``--config`` is given in ``argv``, load it and apply values as parser defaults.

    Because ``parser.set_defaults(...)`` runs before ``parser.parse_args(argv)``, any flag
    passed explicitly on the command line overrides the config file automatically.
    """
    cfg_raw = extract_config_path_from_argv(argv)
    if not cfg_raw:
        return None
    allowed = {
        a.dest
        for a in parser._actions
        if a.dest and a.dest not in ("help", "config")
    }
    defaults = load_flat_config(
        cfg_raw,
        allowed_keys=allowed,
        section_keys=section_keys,
        csv_list_keys=csv_list_keys,
        kv_map_keys=kv_map_keys,
    )
    # Only set non-None entries if they override a non-None default intentionally;
    # keep explicit nulls for Optional fields cleanly.
    parser.set_defaults(**defaults)
    return Path(cfg_raw).expanduser().resolve()
