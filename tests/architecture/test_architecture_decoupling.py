"""Automated architecture decoupling, single-source-of-truth, and 310 onboard runtime guardrails."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

TOP_LEVEL_PACKAGES: tuple[str, ...] = (
    "se3_math",
    "rigid_body",
    "relative_pose",
    "robot_kinematics",
    "embodiment_specs",
    "device_connect",
    "virtual_camera",
    "gripper_mapping",
    "spatial_calibration",
    "policy_contract",
    "robot_safety",
    "inference",
    "robot_posture",
    "data_pipeline",
    "train",
    "verification",
    "studio",
)
TOP_LEVEL_PACKAGE_SET: frozenset[str] = frozenset(TOP_LEVEL_PACKAGES)
OPTIONAL_PACKAGES: frozenset[str] = frozenset({"studio"})

CATEGORY_PACKAGES: dict[str, tuple[str, ...]] = {
    "core": (
        "se3_math",
        "rigid_body",
        "relative_pose",
        "robot_kinematics",
        "spatial_calibration",
    ),
    "embodiment": (
        "embodiment_specs",
        "virtual_camera",
        "gripper_mapping",
        "device_connect",
    ),
    "policy": (
        "policy_contract",
        "data_pipeline",
        "train",
        "inference",
    ),
    "robot_ops": (
        "robot_safety",
        "robot_posture",
        "verification",
    ),
}

PACKAGE_REL_DIRS: dict[str, str] = {
    **{
        pkg: f"{cat}/{pkg}"
        for cat, pkgs in CATEGORY_PACKAGES.items()
        for pkg in pkgs
    },
    "studio": "studio",
}

ALLOWED_UPSTREAM_DEPS: dict[str, frozenset[str]] = {
    "se3_math": frozenset(),
    "rigid_body": frozenset({"se3_math"}),
    "relative_pose": frozenset({"se3_math", "rigid_body"}),
    "robot_kinematics": frozenset({"se3_math", "rigid_body"}),
    "embodiment_specs": frozenset({"se3_math", "rigid_body"}),
    "device_connect": frozenset({"se3_math", "embodiment_specs"}),
    "virtual_camera": frozenset({"se3_math", "rigid_body", "embodiment_specs"}),
    "gripper_mapping": frozenset({"se3_math", "embodiment_specs", "device_connect"}),
    "spatial_calibration": frozenset({"se3_math", "embodiment_specs", "device_connect"}),
    "policy_contract": frozenset(
        {"se3_math", "rigid_body", "relative_pose", "embodiment_specs", "gripper_mapping"}
    ),
    "robot_safety": frozenset(
        {
            "se3_math",
            "rigid_body",
            "relative_pose",
            "embodiment_specs",
            "device_connect",
            "gripper_mapping",
            "policy_contract",
        }
    ),
    "inference": frozenset(
        {
            "se3_math",
            "rigid_body",
            "relative_pose",
            "embodiment_specs",
            "device_connect",
            "virtual_camera",
            "gripper_mapping",
            "policy_contract",
            "robot_safety",
            "train",
        }
    ),
    "robot_posture": frozenset(
        {
            "se3_math",
            "rigid_body",
            "relative_pose",
            "robot_kinematics",
            "embodiment_specs",
            "device_connect",
            "virtual_camera",
            "gripper_mapping",
            "policy_contract",
            "robot_safety",
            "inference",
        }
    ),
    "data_pipeline": frozenset(
        {
            "se3_math",
            "rigid_body",
            "relative_pose",
            "spatial_calibration",
            "embodiment_specs",
            "virtual_camera",
            "gripper_mapping",
            "policy_contract",
        }
    ),
    "train": frozenset({"se3_math", "relative_pose", "gripper_mapping", "policy_contract"}),
    "verification": TOP_LEVEL_PACKAGE_SET - frozenset({"verification", "studio"}),
    "studio": frozenset(),
}

SKIP_WALK_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".wt",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "target",
        "dist",
        "artifacts",
        ".venv",
        "venv",
    }
)


@dataclass(frozen=True)
class ImportRef:
    rel_file: str
    lineno: int
    target_pkg: str
    full_module: str
    is_top_level: bool


def _package_is_present(pkg: str) -> bool:
    return (REPO_ROOT / PACKAGE_REL_DIRS[pkg]).is_dir()


def _iter_package_py_files(pkg: str) -> list[Path]:
    pkg_dir = REPO_ROOT / PACKAGE_REL_DIRS[pkg]
    if pkg in OPTIONAL_PACKAGES and not pkg_dir.is_dir():
        return []
    assert pkg_dir.is_dir(), f"Missing package directory for {pkg}: {PACKAGE_REL_DIRS[pkg]}"
    found: list[Path] = []
    for root, dirs, files in os.walk(pkg_dir, followlinks=False):
        root_path = Path(root)
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in SKIP_WALK_DIRS and not (root_path / d).is_symlink()
        )
        for fname in sorted(files):
            if fname.endswith(".py"):
                fpath = root_path / fname
                if not fpath.is_symlink():
                    found.append(fpath)
    return found


def _all_production_py_files() -> dict[str, list[Path]]:
    return {pkg: _iter_package_py_files(pkg) for pkg in TOP_LEVEL_PACKAGES}


def _resolve_relative_module(
    file_path: Path, own_pkg: str, level: int, module: str | None
) -> str:
    pkg_parent = (REPO_ROOT / PACKAGE_REL_DIRS[own_pkg]).parent
    rel_parts = list(file_path.relative_to(pkg_parent).parts)
    if rel_parts[-1] == "__init__.py":
        pkg_parts = rel_parts[:-1]
    else:
        pkg_parts = rel_parts[:-1]
    if level > len(pkg_parts):
        raise AssertionError(
            f"{file_path.relative_to(REPO_ROOT).as_posix()}: relative import level={level} "
            f"escapes package hierarchy {pkg_parts}"
        )
    anchor = pkg_parts[: len(pkg_parts) - level + 1]
    if module:
        anchor.extend(module.split("."))
    return ".".join(anchor)


def _extract_file_imports(
    file_path: Path, own_pkg: str, *, include_intra_package: bool = False
) -> list[ImportRef]:
    rel_file = file_path.relative_to(REPO_ROOT).as_posix()
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=rel_file)
    refs: list[ImportRef] = []

    def _accept(top: str) -> bool:
        return top in TOP_LEVEL_PACKAGE_SET and (include_intra_package or top != own_pkg)

    def _visit(node: ast.AST, *, in_func: bool) -> None:
        next_in_func = in_func or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if _accept(top):
                    refs.append(
                        ImportRef(
                            rel_file=rel_file,
                            lineno=node.lineno,
                            target_pkg=top,
                            full_module=alias.name,
                            is_top_level=not next_in_func,
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base_mod = _resolve_relative_module(file_path, own_pkg, node.level, node.module)
                candidates = [base_mod] if base_mod else []
            else:
                candidates = [node.module] if node.module else []
            for mod_name in candidates:
                top = mod_name.split(".")[0]
                if _accept(top):
                    refs.append(
                        ImportRef(
                            rel_file=rel_file,
                            lineno=node.lineno,
                            target_pkg=top,
                            full_module=mod_name,
                            is_top_level=not next_in_func,
                        )
                    )
        elif isinstance(node, ast.Call):
            callee_name = None
            if isinstance(node.func, ast.Name):
                callee_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                callee_name = node.func.attr
            if (
                callee_name in {"import_module", "__import__"}
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                dyn_mod = node.args[0].value.lstrip(".")
                top = dyn_mod.split(".")[0]
                if _accept(top):
                    refs.append(
                        ImportRef(
                            rel_file=rel_file,
                            lineno=node.lineno,
                            target_pkg=top,
                            full_module=dyn_mod,
                            is_top_level=not next_in_func,
                        )
                    )

        for child in ast.iter_child_nodes(node):
            _visit(child, in_func=next_in_func)

    _visit(tree, in_func=False)
    return refs


def _find_graph_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    state: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def _dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            st = state.get(nxt, 0)
            if st == 0:
                _dfs(nxt)
            elif st == 1:
                idx = stack.index(nxt)
                cycles.append([*stack[idx:], nxt])
        stack.pop()
        state[node] = 2

    for pkg in sorted(graph):
        if state.get(pkg, 0) == 0:
            _dfs(pkg)
    return cycles


# ---------------------------------------------------------------------------
# Gate 1: 17-package 4-layer strict DAG & fine-grained onboard sub-boundaries
# ---------------------------------------------------------------------------


def test_gate1_all_17_packages_exist_and_have_whitelist() -> None:
    assert len(TOP_LEVEL_PACKAGES) == 17
    assert set(ALLOWED_UPSTREAM_DEPS) == TOP_LEVEL_PACKAGE_SET
    for pkg, files in _all_production_py_files().items():
        if pkg in OPTIONAL_PACKAGES and not _package_is_present(pkg):
            continue
        assert files, f"Package {pkg!r} contains zero production .py files"


def test_gate1_dependency_graph_is_strict_acyclic_dag() -> None:
    whitelist_graph = {pkg: set(deps) for pkg, deps in ALLOWED_UPSTREAM_DEPS.items()}
    assert _find_graph_cycles(whitelist_graph) == []

    actual_graph: dict[str, set[str]] = {pkg: set() for pkg in TOP_LEVEL_PACKAGES}
    for pkg, files in _all_production_py_files().items():
        for fpath in files:
            for ref in _extract_file_imports(fpath, pkg):
                actual_graph[pkg].add(ref.target_pkg)

    cycles = _find_graph_cycles(actual_graph)
    assert cycles == [], f"Cross-package import cycles detected: {cycles}"


@pytest.mark.parametrize("pkg", TOP_LEVEL_PACKAGES)
def test_gate1_package_upstream_whitelist_and_existing_submodules(pkg: str) -> None:
    allowed = ALLOWED_UPSTREAM_DEPS[pkg]
    violations: list[str] = []
    missing_submodules: list[str] = []

    for fpath in _iter_package_py_files(pkg):
        for ref in _extract_file_imports(fpath, pkg, include_intra_package=True):
            if ref.target_pkg != pkg and ref.target_pkg not in allowed:
                violations.append(
                    f"{ref.rel_file}:{ref.lineno} imports {ref.full_module!r} "
                    f"(package {ref.target_pkg!r} not in allowed upstream {sorted(allowed)})"
                )
            parts = ref.full_module.split(".")
            if len(parts) >= 2:
                target_pkg_dir = REPO_ROOT / PACKAGE_REL_DIRS[parts[0]]
                sub_parts = parts[1:]
                mod_file = target_pkg_dir.joinpath(*sub_parts[:-1], f"{sub_parts[-1]}.py")
                pkg_init = target_pkg_dir.joinpath(*sub_parts, "__init__.py")
                if not (mod_file.is_file() or pkg_init.is_file()):
                    missing_submodules.append(
                        f"{ref.rel_file}:{ref.lineno} imports non-existent submodule {ref.full_module!r}"
                    )

    assert not violations, f"Illegal upstream dependencies in {pkg}:\n" + "\n".join(violations)
    assert not missing_submodules, (
        f"Stale/non-existent submodule imports in {pkg}:\n" + "\n".join(missing_submodules)
    )


def test_gate1_fine_grained_subpackage_boundaries() -> None:
    # 1. gripper_mapping core 3 files: strictly {"se3_math", "embodiment_specs"}, zero device_connect
    gm_core_allowed = {"se3_math", "embodiment_specs"}
    gm_dir = REPO_ROOT / PACKAGE_REL_DIRS["gripper_mapping"]
    for name in ("__init__.py", "config_loader.py", "mapper.py"):
        fpath = gm_dir / name
        assert fpath.is_file(), f"Missing {PACKAGE_REL_DIRS['gripper_mapping']}/{name}"
        bad = [
            f"{r.rel_file}:{r.lineno} -> {r.full_module}"
            for r in _extract_file_imports(fpath, "gripper_mapping")
            if r.target_pkg not in gm_core_allowed
        ]
        assert not bad, f"gripper_mapping core file {name} violated {gm_core_allowed}: {bad}"

    # 2. spatial_calibration core 4 files: strictly {"se3_math"}
    sc_core_allowed = {"se3_math"}
    sc_dir = REPO_ROOT / PACKAGE_REL_DIRS["spatial_calibration"]
    for name in ("__init__.py", "pivot_solver.py", "handeye_axxb.py", "pose_capture_io.py"):
        fpath = sc_dir / name
        assert fpath.is_file(), f"Missing {PACKAGE_REL_DIRS['spatial_calibration']}/{name}"
        bad = [
            f"{r.rel_file}:{r.lineno} -> {r.full_module}"
            for r in _extract_file_imports(fpath, "spatial_calibration")
            if r.target_pkg not in sc_core_allowed
        ]
        assert not bad, f"spatial_calibration core file {name} violated {sc_core_allowed}: {bad}"

    # 3. inference onboard subset: strictly forbidden to depend on offline/workstation packages
    inf_onboard_forbidden = {
        "train",
        "robot_kinematics",
        "spatial_calibration",
        "robot_posture",
        "data_pipeline",
        "verification",
        "studio",
    }
    inf_dir = REPO_ROOT / PACKAGE_REL_DIRS["inference"]
    inf_onboard_files = [inf_dir / "__init__.py"]
    for sub in ("configs", "shared", "robot"):
        sub_dir = inf_dir / sub
        assert sub_dir.is_dir(), f"Missing {PACKAGE_REL_DIRS['inference']}/{sub}"
        inf_onboard_files.extend(sorted(sub_dir.rglob("*.py")))
    inf_bad: list[str] = []
    for fpath in inf_onboard_files:
        for r in _extract_file_imports(fpath, "inference"):
            if r.target_pkg in inf_onboard_forbidden:
                inf_bad.append(f"{r.rel_file}:{r.lineno} -> {r.full_module}")
    assert not inf_bad, f"Onboard inference files imported forbidden offline packages:\n" + "\n".join(inf_bad)

    # 4. robot_posture onboard files: zero module-top-level import of robot_kinematics
    rp_offline_only = {"rerun_preview.py", "rollout_init_pose.py"}
    rp_top_bad: list[str] = []
    for fpath in _iter_package_py_files("robot_posture"):
        if fpath.name in rp_offline_only:
            continue
        for r in _extract_file_imports(fpath, "robot_posture"):
            if r.target_pkg == "robot_kinematics" and r.is_top_level:
                rp_top_bad.append(f"{r.rel_file}:{r.lineno} -> {r.full_module}")
    assert not rp_top_bad, (
        "Onboard robot_posture files must not import robot_kinematics at module top level:\n"
        + "\n".join(rp_top_bad)
    )

    # 5. Zero reverse dependencies onto verification or studio from any other package
    reverse_bad: list[str] = []
    for pkg in TOP_LEVEL_PACKAGES:
        if pkg in {"verification", "studio"}:
            continue
        for fpath in _iter_package_py_files(pkg):
            for r in _extract_file_imports(fpath, pkg):
                if r.target_pkg in {"verification", "studio"}:
                    reverse_bad.append(f"{r.rel_file}:{r.lineno} -> {r.full_module}")
    assert not reverse_bad, "Illegal reverse dependencies on verification/studio:\n" + "\n".join(reverse_bad)


# ---------------------------------------------------------------------------
# Gate 2: L0 pure operators 100% zero hardware identity & domain pollution
# ---------------------------------------------------------------------------

L0_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    *(
        (
            token,
            re.compile(
                rf"(?:(?<![A-Za-z0-9])|(?<=[a-z])(?=[A-Z])){re.escape(token)}(?:(?![A-Za-z0-9])|(?=[A-Z]))",
                re.IGNORECASE,
            ),
        )
        for token in (
            "pika",
            "autolife",
            "lerobot",
            "umi_ego",
            "robotobservation",
            "link_zero_point",
            "link_camera",
        )
    ),
    ("camera/color", re.compile(r"camera/color", re.IGNORECASE)),
    ("0.0967", re.compile(r"(?<![0-9.])0\.0967(?![0-9])")),
    ("0.0900", re.compile(r"(?<![0-9.])0\.0900(?![0-9])")),
)


L0_FORBIDDEN_THIRD_PARTY_IMPORTS: frozenset[str] = frozenset(
    {
        "yaml",
        "rclpy",
        "torch",
        "lerobot",
        "scipy",
        "cv2",
        "rerun",
        "pyarrow",
        "safetensors",
        "aiohttp",
    }
)


def test_gate2_l0_pure_operator_zero_hardware_pollution() -> None:
    l0_files: list[Path] = []
    for pkg in ("se3_math", "rigid_body", "relative_pose", "robot_kinematics"):
        l0_files.extend(_iter_package_py_files(pkg))
    sc_dir = REPO_ROOT / PACKAGE_REL_DIRS["spatial_calibration"]
    for name in ("__init__.py", "pivot_solver.py", "handeye_axxb.py", "pose_capture_io.py"):
        fpath = sc_dir / name
        assert fpath.is_file(), f"Missing L0 solver file {PACKAGE_REL_DIRS['spatial_calibration']}/{name}"
        l0_files.append(fpath)

    violations: list[str] = []
    for fpath in l0_files:
        rel = fpath.relative_to(REPO_ROOT).as_posix()
        text = fpath.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for label, pat in L0_FORBIDDEN_PATTERNS:
                if pat.search(line):
                    violations.append(f"{rel}:{lineno} matched forbidden L0 token {label!r}: {line.strip()}")
        tree = ast.parse(text, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in L0_FORBIDDEN_THIRD_PARTY_IMPORTS:
                        violations.append(f"{rel}:{node.lineno} imports forbidden L0 dependency {alias.name!r}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in L0_FORBIDDEN_THIRD_PARTY_IMPORTS:
                    violations.append(f"{rel}:{node.lineno} imports forbidden L0 dependency {node.module!r}")

    assert not violations, "L0 hardware/business/dependency pollution detected:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# Gate 3: Anti-reinvention AST guard & single hardware data source of truth
# ---------------------------------------------------------------------------

VALIDATOR_ONLY_FUNCTIONS: frozenset[str] = frozenset(
    {
        "reject_booleans",
        "as_strict_bool",
        "_strict_bool",
        "_as_strict_bool",
        "_strict_pos_int",
        "_as_strict_int",
        "_req_strict_int",
        "_req_finite_float",
        "_as_strict_float_array",
        "_parse_finite_vec",
        "_parse_numeric_vector",
        "_frozen_vec",
        "_freeze",
        "_bound",
        "bound_scalar",
    }
)

ROTMAT_ONLY_FUNCTIONS: frozenset[str] = frozenset(
    {
        "project_to_so3",
        "_project_so3",
        "slerp_rotmat",
        "_slerp_rotmat",
    }
)


def test_gate3_no_reinvented_validator_or_so3_functions() -> None:
    violations: list[str] = []
    validator_defs_found: set[str] = set()
    rotmat_defs_found: set[str] = set()

    for files in _all_production_py_files().values():
        for fpath in files:
            rel = fpath.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if node.name in VALIDATOR_ONLY_FUNCTIONS:
                        if rel == "core/se3_math/validators.py":
                            validator_defs_found.add(node.name)
                        else:
                            violations.append(
                                f"{rel}:{node.lineno} defines forbidden duplicate validator {node.name!r} "
                                "(must reuse se3_math.validators)"
                            )
                    if node.name in ROTMAT_ONLY_FUNCTIONS:
                        if rel == "core/se3_math/rotation_matrix.py":
                            rotmat_defs_found.add(node.name)
                        else:
                            violations.append(
                                f"{rel}:{node.lineno} defines forbidden duplicate SO(3) primitive {node.name!r} "
                                "(must reuse se3_math.rotation_matrix)"
                            )

    assert {"reject_booleans", "as_strict_bool", "bound_scalar"} <= validator_defs_found
    assert {"project_to_so3", "slerp_rotmat"} <= rotmat_defs_found
    assert not violations, "Reinvented helper functions detected:\n" + "\n".join(violations)


def _iter_production_py_and_config_yaml() -> list[Path]:
    targets: list[Path] = []
    for files in _all_production_py_files().values():
        targets.extend(files)
    config_dir = REPO_ROOT / "config"
    targets.extend(sorted(config_dir.glob("*.yaml")))
    targets.extend(sorted(config_dir.glob("*.yml")))
    return targets


def _py_has_autolife_gripper_calibration_constants(tree: ast.AST, raw_text: str) -> bool:
    has_150 = False
    has_525 = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if math.isclose(val, 150.0, rel_tol=0.0, abs_tol=1e-9):
                has_150 = True
            if math.isclose(val, 0.0525, rel_tol=0.0, abs_tol=1e-9) or math.isclose(val, 5.25, rel_tol=0.0, abs_tol=1e-9):
                has_525 = True
    if has_150 and has_525:
        return True
    return bool(re.search(r"[\[\(]\s*150(?:\.0*)?\s*,\s*(?:0\.0525|5\.25)\s*[\]\)]", raw_text))


def test_gate3_single_source_fingertip_translation() -> None:
    fingertip_hits = {
        fpath.relative_to(REPO_ROOT).as_posix()
        for fpath in _iter_production_py_and_config_yaml()
        if "0.229074" in fpath.read_text(encoding="utf-8")
    }
    assert fingertip_hits == {"embodiment/embodiment_specs/autolife.py"}, (
        f"0.229074 must appear exclusively in embodiment/embodiment_specs/autolife.py, got {sorted(fingertip_hits)}"
    )


def test_gate3_single_source_head_fk_root_joint() -> None:
    head_fk_root_hits = {
        fpath.relative_to(REPO_ROOT).as_posix()
        for fpath in _iter_production_py_and_config_yaml()
        if "Joint_Ground_Vehicle_Base" in fpath.read_text(encoding="utf-8")
    }
    assert head_fk_root_hits == {"embodiment/embodiment_specs/autolife.py"}, (
        "Joint_Ground_Vehicle_Base must appear exclusively in embodiment/embodiment_specs/autolife.py, "
        f"got {sorted(head_fk_root_hits)}"
    )


def test_gate3_single_source_autolife_gripper_calibration_knots() -> None:
    gripper_knot_hits: set[str] = set()
    yaml_150_re = re.compile(r"(?<![0-9.])150(?:\.0*)?(?![0-9])")
    yaml_525_re = re.compile(r"(?<![0-9.])(?:0\.0525|5\.25)(?![0-9])")

    for fpath in _iter_production_py_and_config_yaml():
        rel = fpath.relative_to(REPO_ROOT).as_posix()
        text = fpath.read_text(encoding="utf-8")
        if fpath.suffix == ".py":
            tree = ast.parse(text, filename=rel)
            if _py_has_autolife_gripper_calibration_constants(tree, text):
                gripper_knot_hits.add(rel)
        else:
            if yaml_150_re.search(text) and yaml_525_re.search(text):
                gripper_knot_hits.add(rel)

    assert gripper_knot_hits == {"config/gripper_mapping.yaml", "embodiment/gripper_mapping/mapper.py"}, (
        "AutoLife 4-point gripper calibration (150 paired with 0.0525/5.25) must appear exclusively in "
        f"config/gripper_mapping.yaml and embodiment/gripper_mapping/mapper.py, got {sorted(gripper_knot_hits)}"
    )


# ---------------------------------------------------------------------------
# Gate 4: Repository YAML centralization & legacy key removal
# ---------------------------------------------------------------------------

EXPECTED_MANAGED_YAML_FILES: frozenset[str] = frozenset(
    {
        "config/gripper_mapping.yaml",
        "config/robot_autolife_umi_ego.yaml",
        "config/robot_posture.yaml",
        "config/virtual_camera.yaml",
        "config/workstation_pi05.yaml",
    }
)


def _collect_yaml_keys(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            _collect_yaml_keys(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_yaml_keys(item, out)


def test_gate4_centralized_yaml_configs_and_clean_keys() -> None:
    found_yamls: set[str] = set()
    for root, dirs, files in os.walk(REPO_ROOT, followlinks=False):
        root_path = Path(root)
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in SKIP_WALK_DIRS and not (root_path / d).is_symlink()
        )
        for fname in files:
            if fname.endswith((".yaml", ".yml")):
                fpath = root_path / fname
                if not fpath.is_symlink():
                    found_yamls.add(fpath.relative_to(REPO_ROOT).as_posix())

    assert found_yamls == EXPECTED_MANAGED_YAML_FILES, (
        f"Managed YAML files mismatch:\n  expected={sorted(EXPECTED_MANAGED_YAML_FILES)}\n  found={sorted(found_yamls)}"
    )

    vc_path = REPO_ROOT / "config" / "virtual_camera.yaml"
    vc_text = vc_path.read_text(encoding="utf-8")
    vc_keys: set[str] = set()
    _collect_yaml_keys(yaml.safe_load(vc_text), vc_keys)
    assert "canonical_fingertip_in_wrist" not in vc_text
    assert "canonical_fingertip_in_wrist" not in vc_keys

    rp_path = REPO_ROOT / "config" / "robot_posture.yaml"
    rp_text = rp_path.read_text(encoding="utf-8")
    rp_keys: set[str] = set()
    _collect_yaml_keys(yaml.safe_load(rp_text), rp_keys)
    assert "head_fk_chain_to_head_link" not in rp_text
    assert "head_fk_chain_to_head_link" not in rp_keys


# ---------------------------------------------------------------------------
# Gate 5: AutoLife 310 onboard sync & isolated subprocess zero heavy imports
# ---------------------------------------------------------------------------

ONBOARD_IMPORT_TARGETS: tuple[str, ...] = (
    "se3_math",
    "rigid_body",
    "relative_pose",
    "embodiment_specs",
    "policy_contract",
    "virtual_camera",
    "gripper_mapping",
    "device_connect",
    "robot_safety",
    "robot_posture",
    "inference.robot",
)

FORBIDDEN_ONBOARD_SYS_MODULES: tuple[str, ...] = (
    "torch",
    "lerobot",
    "scipy",
    "cv2",
    "yaml",
    "rclpy",
    "rerun",
    "robot_kinematics",
    "spatial_calibration",
    "data_pipeline",
    "train",
    "verification",
)


def test_gate5_onboard_sync_and_isolated_subprocess_zero_heavy_deps(tmp_path: Path) -> None:
    staging_dir = tmp_path / "autolife_310_staging"
    sync_proc = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "sync_to_310.sh"), "--local-dest", str(staging_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert sync_proc.returncode == 0, (
        f"sync_to_310.sh failed (rc={sync_proc.returncode}):\nSTDOUT:\n{sync_proc.stdout}\nSTDERR:\n{sync_proc.stderr}"
    )

    probe_code = """
import importlib
import json
from pathlib import Path
import sys

staging = Path(sys.argv[1]).resolve()
repo_root = Path(sys.argv[2]).resolve()
targets = json.loads(sys.argv[3])
forbidden = set(json.loads(sys.argv[4]))

cleaned_path = []
for entry in sys.path:
    if not entry:
        resolved = Path.cwd().resolve()
    else:
        resolved = Path(entry).resolve()
    if resolved == repo_root or repo_root in resolved.parents:
        continue
    cleaned_path.append(entry)
sys.path[:] = [str(staging), *[p for p in cleaned_path if Path(p or ".").resolve() != staging]]

loaded_files = {}
all_mod_names = list(targets)
for py_file in sorted(staging.rglob("*.py")):
    rel_parts = py_file.relative_to(staging).with_suffix("").parts
    mod_name = ".".join(rel_parts[:-1]) if rel_parts[-1] == "__init__" else ".".join(rel_parts)
    if mod_name and mod_name not in all_mod_names:
        all_mod_names.append(mod_name)

for mod_name in all_mod_names:
    mod = importlib.import_module(mod_name)
    mod_file = Path(mod.__file__).resolve()
    if not (mod_file == staging or staging in mod_file.parents):
        raise SystemExit(f"Module {mod_name} resolved outside staging dir: {mod_file}")
    loaded_files[mod_name] = str(mod_file.relative_to(staging))

present_roots = {name.split(".")[0] for name in sys.modules}
leaked = sorted(present_roots & forbidden)
if leaked:
    raise SystemExit(f"Forbidden heavy/offline modules loaded into sys.modules: {leaked}")

print(json.dumps({"ok": True, "loaded": loaded_files}))
"""

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "PYTHONSTARTUP"}
    }
    clean_env["PYTHONPATH"] = str(staging_dir)
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"

    probe_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            probe_code,
            str(staging_dir),
            str(REPO_ROOT),
            json.dumps(list(ONBOARD_IMPORT_TARGETS)),
            json.dumps(list(FORBIDDEN_ONBOARD_SYS_MODULES)),
        ],
        cwd=str(staging_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe_proc.returncode == 0, (
        f"Onboard isolated import probe failed (rc={probe_proc.returncode}):\n"
        f"STDOUT:\n{probe_proc.stdout}\nSTDERR:\n{probe_proc.stderr}"
    )
    payload = json.loads(probe_proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert set(ONBOARD_IMPORT_TARGETS) <= set(payload["loaded"])
    assert len(payload["loaded"]) >= 75


# ---------------------------------------------------------------------------
# Gate 6: 4-Category Pure Directory Layout (zero namespace pollution)
# ---------------------------------------------------------------------------


def test_gate6_four_category_directory_layout() -> None:
    categorized_pkgs = {pkg for pkgs in CATEGORY_PACKAGES.values() for pkg in pkgs}
    assert len(categorized_pkgs) == 16
    assert categorized_pkgs | {"studio"} == TOP_LEVEL_PACKAGE_SET
    assert set(PACKAGE_REL_DIRS) == TOP_LEVEL_PACKAGE_SET

    for cat, expected_pkgs in CATEGORY_PACKAGES.items():
        cat_dir = REPO_ROOT / cat
        assert cat_dir.is_dir() and not cat_dir.is_symlink(), f"Missing category directory: {cat}"
        assert not (cat_dir / "__init__.py").exists(), (
            f"Category directory {cat}/ must NOT contain __init__.py"
        )
        stray_py = sorted(p.name for p in cat_dir.glob("*.py"))
        assert stray_py == [], f"Stray .py files directly inside {cat}/: {stray_py}"

        actual_pkg_dirs = {
            p.name
            for p in cat_dir.iterdir()
            if p.is_dir() and p.name not in SKIP_WALK_DIRS
        }
        assert actual_pkg_dirs == set(expected_pkgs), (
            f"Package subdirectories in {cat}/ mismatch: expected={sorted(expected_pkgs)}, got={sorted(actual_pkg_dirs)}"
        )
        for pkg in expected_pkgs:
            assert (cat_dir / pkg / "__init__.py").is_file(), f"Missing {cat}/{pkg}/__init__.py"

    stale_root_pkgs = sorted(
        pkg for pkg in categorized_pkgs if (REPO_ROOT / pkg).exists() or (REPO_ROOT / pkg).is_symlink()
    )
    assert stale_root_pkgs == [], f"Categorized packages must not exist at REPO_ROOT: {stale_root_pkgs}"

    top_init_dirs = {
        p.name
        for p in REPO_ROOT.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (p / "__init__.py").exists()
    }
    assert top_init_dirs <= {"studio", "tests"}, (
        f"No top-level directory besides studio/ and tests/ may have __init__.py at REPO_ROOT, got {sorted(top_init_dirs)}"
    )

    tests_root = REPO_ROOT / "tests"
    docs_root = REPO_ROOT / "docs"
    for cat, expected_pkgs in CATEGORY_PACKAGES.items():
        test_cat_dir = tests_root / cat
        assert test_cat_dir.is_dir() and not test_cat_dir.is_symlink(), (
            f"Missing mirrored test category directory: tests/{cat}"
        )
        assert not (test_cat_dir / "__init__.py").exists(), (
            f"Mirrored test category directory tests/{cat}/ must NOT contain __init__.py"
        )
        stray_test_py = sorted(p.name for p in test_cat_dir.glob("*.py"))
        assert stray_test_py == [], f"Stray .py files directly inside tests/{cat}/: {stray_test_py}"

        actual_test_pkgs = {
            p.name
            for p in test_cat_dir.iterdir()
            if p.is_dir() and p.name not in SKIP_WALK_DIRS
        }
        assert actual_test_pkgs == set(expected_pkgs), (
            f"Test subdirectories in tests/{cat}/ mismatch: "
            f"expected={sorted(expected_pkgs)}, got={sorted(actual_test_pkgs)}"
        )
        for pkg in expected_pkgs:
            assert not (test_cat_dir / pkg / "__init__.py").exists(), (
                f"Test directory tests/{cat}/{pkg}/ must NOT contain __init__.py "
                f"(would shadow production package {pkg!r} under --import-mode=importlib)"
            )
            assert any((test_cat_dir / pkg).glob("test_*.py")), (
                f"Expected at least one test_*.py in tests/{cat}/{pkg}/"
            )

        doc_cat_dir = docs_root / cat
        assert doc_cat_dir.is_dir() and not doc_cat_dir.is_symlink(), (
            f"Missing mirrored docs category directory: docs/{cat}"
        )
        actual_doc_pkgs = {p.stem for p in doc_cat_dir.glob("*.md") if p.is_file()}
        assert actual_doc_pkgs == set(expected_pkgs), (
            f"Module docs in docs/{cat}/ mismatch: "
            f"expected={sorted(expected_pkgs)}, got={sorted(actual_doc_pkgs)}"
        )

    stale_root_tests = sorted(
        pkg for pkg in categorized_pkgs if (tests_root / pkg).exists() or (tests_root / pkg).is_symlink()
    )
    assert stale_root_tests == [], f"Categorized test directories must not exist at tests/: {stale_root_tests}"
    assert (tests_root / "architecture").is_dir()

    stale_root_docs = sorted(
        f"{pkg}.md"
        for pkg in categorized_pkgs
        if (docs_root / f"{pkg}.md").exists() or (docs_root / f"{pkg}.md").is_symlink()
    )
    assert stale_root_docs == [], f"Categorized module docs must not exist at docs/: {stale_root_docs}"
    if _package_is_present("studio"):
        assert (tests_root / "studio").is_dir()
        assert (docs_root / "studio.md").is_file()


# ---------------------------------------------------------------------------
# Anti-False-Green Self-Tests for Guardrail Detectors
# ---------------------------------------------------------------------------


def test_guardrail_detectors_reject_synthetic_violations() -> None:
    assert _find_graph_cycles({"a": {"b"}, "b": {"c"}, "c": {"a"}}) != []
    assert _find_graph_cycles({"a": {"b"}, "b": set()}) == []

    matched_tokens = {
        label
        for sample in (
            "pikaDepthCamera",
            "_PIKA_PIVOT",
            "AutolifeGripper",
            "Link_Camera_Head_Forehead",
            "Link_Zero_Point",
            "RobotObservation",
            "camera/color/left",
            "max_open = 0.0967",
            "max_open = 0.0900",
        )
        for label, pat in L0_FORBIDDEN_PATTERNS
        if pat.search(sample)
    }
    assert {
        "pika",
        "autolife",
        "link_camera",
        "link_zero_point",
        "robotobservation",
        "camera/color",
        "0.0967",
        "0.0900",
    } <= matched_tokens

    benign_math = "c1 = 10.09675 + 0.09005"
    assert not any(pat.search(benign_math) for _, pat in L0_FORBIDDEN_PATTERNS)

    bad_knot_src = "knots = ((0.0, 0.09), (150.0, 0.0525), (360.0, 0.0))\n"
    assert _py_has_autolife_gripper_calibration_constants(ast.parse(bad_knot_src), bad_knot_src)

    benign_help_src = 'PROMPT = ("0.0 0.045 0.0525 0.090", "0 150 360")\n'
    assert not _py_has_autolife_gripper_calibration_constants(ast.parse(benign_help_src), benign_help_src)
