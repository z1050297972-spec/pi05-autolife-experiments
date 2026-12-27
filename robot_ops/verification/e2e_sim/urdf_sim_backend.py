"""实现 ``robot_safety.RobotBackend`` 协议的原子提交 AutoLife 310 全臂 7-DOF IK + 4 连杆夹爪仿真后端。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from embodiment_specs import (
    AUTOLIFE_LEG_WAIST_JOINTS,
    AUTOLIFE_URDF_REL_PATH,
    DEFAULT_ERGONOMIC_NECK_DEG,
    ArmSide,
    VALID_ARM_SIDES,
    make_autolife_gripper_geom_spec_kwargs,
)
from gripper_mapping import (
    AutolifeGripperRangeMapper,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE,
)
from robot_kinematics import (
    Bimanual7DofArmIK,
    Bimanual7DofArmSpec,
    ParallelFourBarGripperKinematics,
    ParallelGripperSpec,
)
from robot_posture.config_loader import DEFAULT_CONTROLLER_MODE, load_controller_ik_spec_kwargs
from robot_safety import (
    ObservationReadError,
    RobotObservation,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
from se3_math import (
    MonotonicPiecewiseLinear1D,
    align_quat_hemisphere,
    as_finite_float,
    as_finite_vec,
    rotmat_to_quat_xyzw,
)
from verification.e2e_sim.sim_clock import (
    VirtualClock,
    pose_to_se3_strict,
    se3_error_tuple,
    validate_se3_matrix,
)
from verification.paths import EXP_ROOT

DEFAULT_URDF: Path = EXP_ROOT / AUTOLIFE_URDF_REL_PATH
DEFAULT_NECK_DEG: tuple[float, float, float] = DEFAULT_ERGONOMIC_NECK_DEG

__all__ = [
    "AutolifeUrdfSimBackend",
    "DEFAULT_NECK_DEG",
    "DEFAULT_URDF",
    "make_autolife_arm_ik",
    "make_autolife_gripper_kinematics",
    "make_autolife_gripper_spec",
]


def make_autolife_arm_ik(
    urdf_path: Path | str = DEFAULT_URDF,
    *,
    neck_deg: Sequence[float] | None = None,
    base_body_joints_deg: Mapping[str, float] | None = None,
    arm_rest_deg: Mapping[str, Sequence[float]] | None = None,
    controller_mode: str = DEFAULT_CONTROLLER_MODE,
) -> Bimanual7DofArmIK:
    """组装 AutoLife 310 硬件规格与通用 ``robot_kinematics.Bimanual7DofArmIK``。"""
    if base_body_joints_deg is not None:
        if not isinstance(base_body_joints_deg, Mapping):
            raise ValueError(
                f"base_body_joints_deg must be a mapping, got {type(base_body_joints_deg).__name__}."
            )
        unknown = set(base_body_joints_deg.keys()) - set(AUTOLIFE_LEG_WAIST_JOINTS)
        if unknown:
            raise ValueError(
                f"base_body_joints_deg only accepts {AUTOLIFE_LEG_WAIST_JOINTS}, got disallowed {sorted(unknown)}."
            )
    kw = load_controller_ik_spec_kwargs(urdf_path, controller_mode=controller_mode)
    return Bimanual7DofArmIK(
        Bimanual7DofArmSpec(**kw),
        neck_deg=DEFAULT_NECK_DEG if neck_deg is None else neck_deg,
        base_body_joints_deg=base_body_joints_deg,
        arm_rest_deg=arm_rest_deg,
    )


def make_autolife_gripper_spec(urdf_path: Path | str = DEFAULT_URDF) -> ParallelGripperSpec:
    """组装 AutoLife 310 平行四连杆夹爪几何规格。"""
    kw = make_autolife_gripper_geom_spec_kwargs(EXP_ROOT)
    kw["urdf_path"] = Path(urdf_path)
    return ParallelGripperSpec(**kw)


def make_autolife_gripper_kinematics(
    urdf_path: Path | str = DEFAULT_URDF,
    *,
    motor_to_gap_curve: MonotonicPiecewiseLinear1D = DEFAULT_AUTOLIFE_MOTOR_TO_OPENING_CURVE,
) -> ParallelFourBarGripperKinematics:
    """组装 AutoLife 310 四连杆夹爪开合运动学。"""
    return ParallelFourBarGripperKinematics(
        make_autolife_gripper_spec(urdf_path),
        motor_to_gap_curve=motor_to_gap_curve,
        urdf_path=urdf_path,
    )


class AutolifeUrdfSimBackend:
    """实现 ``robot_safety.RobotBackend`` 协议的原子发布 AutoLife 310 7-DOF IK + 4 连杆夹爪仿真后端。"""

    def __init__(
        self,
        ik_solver: Bimanual7DofArmIK,
        gripper_kin: ParallelFourBarGripperKinematics,
        *,
        initial_T_wrist: Mapping[ArmSide, np.ndarray],
        initial_gripper_01: Mapping[ArmSide, float],
        initial_q_rad: Mapping[ArmSide, Sequence[float]] | None = None,
        neck_deg: Sequence[float] = DEFAULT_NECK_DEG,
        clock: VirtualClock | None = None,
        gripper_mapper: AutolifeGripperRangeMapper = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
        read_only: bool = False,
        inject_feedback_quat_flip: bool = False,
    ) -> None:
        if not isinstance(read_only, bool) or not isinstance(inject_feedback_quat_flip, bool):
            raise TypeError("read_only and inject_feedback_quat_flip must be strict bool.")
        self._ik = ik_solver
        self._gkin = gripper_kin
        self._neck_deg = as_finite_vec(neck_deg, 3, "neck_deg")
        self._clock = clock or VirtualClock()
        self._gripper_mapper = gripper_mapper
        self._read_only = read_only
        self._inject_flip = inject_feedback_quat_flip
        self._closed = False
        self._read_count = 0

        self._q_rad: dict[ArmSide, np.ndarray] = {}
        self._T_ach: dict[ArmSide, np.ndarray] = {}
        self._quat: dict[ArmSide, np.ndarray] = {}
        self._grip_01: dict[ArmSide, float] = {}
        self._grip_motor_deg: dict[ArmSide, float] = {}
        self._grip_urdf_deg: dict[ArmSide, float] = {}
        self._grip_gap_cm: dict[ArmSide, float] = {}

        if not isinstance(initial_T_wrist, Mapping) or set(initial_T_wrist.keys()) != set(VALID_ARM_SIDES):
            raise ValueError("initial_T_wrist must be a mapping with keys {'left', 'right'}.")
        if not isinstance(initial_gripper_01, Mapping) or set(initial_gripper_01.keys()) != set(VALID_ARM_SIDES):
            raise ValueError("initial_gripper_01 must be a mapping with keys {'left', 'right'}.")
        if initial_q_rad is not None:
            if not isinstance(initial_q_rad, Mapping) or set(initial_q_rad.keys()) != set(VALID_ARM_SIDES):
                raise ValueError("initial_q_rad must be None or a mapping with exact keys {'left', 'right'}.")

        init_ik_rec: dict[str, Any] = {}
        for side in VALID_ARM_SIDES:
            T_init_w = validate_se3_matrix(initial_T_wrist[side], f"initial_T_wrist[{side}]")
            g0 = as_finite_float(initial_gripper_01[side], f"initial_gripper_01[{side}]", min_val=0.0, max_val=1.0)
            lo, hi = self._ik.joint_limits_rad(side)
            if initial_q_rad is not None:
                q0 = as_finite_vec(initial_q_rad[side], 7, f"initial_q_rad[{side}]")
                if np.any(q0 < lo - 1e-6) or np.any(q0 > hi + 1e-6):
                    raise ValueError(f"initial_q_rad[{side}] exceeds effective joint limits.")
                T_ach = self._ik.fk(side, q0)
                pe, re = se3_error_tuple(T_init_w, T_ach)
                if not (math.isfinite(pe) and math.isfinite(re) and pe < 0.1 and re < 0.05):
                    raise ValueError(
                        f"initial_q_rad[{side}] FK diverges from initial_T_wrist[{side}] "
                        f"(pos_err={pe:.4f} mm, rot_err={re:.4f} deg)."
                    )
            else:
                q0, T_ach, pe, re = self._ik.solve_initial(side, T_init_w)
            self._q_rad[side] = q0
            self._T_ach[side] = T_ach
            self._quat[side] = rotmat_to_quat_xyzw(T_ach[:3, :3])
            m_deg = self._gripper_mapper.gripper_01_to_motor_deg(g0, clip=False)
            gap_m = self._gkin.motor_deg_to_gap_m(m_deg, clip=False)
            u_deg = math.degrees(self._gkin.master_angle_rad_for_gap_m(side, gap_m, clip=False))
            gap_cm = gap_m * 100.0
            self._grip_01[side] = g0
            self._grip_motor_deg[side] = m_deg
            self._grip_urdf_deg[side] = u_deg
            self._grip_gap_cm[side] = gap_cm
            init_ik_rec[side] = {
                "pos_err_mm": pe,
                "rot_err_deg": re,
                "max_joint_step_deg": 0.0,
                "joint_step_rad": np.zeros(7, dtype=np.float64),
                "min_limit_margin_deg": float(np.degrees(np.min(np.minimum(q0 - lo, hi - q0)))),
            }

        self._pub_eef: list[dict[str, list[float]]] = []  # 按序记录所有已提交的末端位姿指令
        self._pub_grip: list[dict[str, list[float]]] = []  # 按序记录所有已提交的夹爪指令
        self._frame_states: list[dict[str, Any]] = [self._capture_snapshot(init_ik_rec, step_idx=0)]  # 初始化帧状态轨迹，第 0 项为初态快照
        self._pending_ik: dict[str, Any] | None = None  # 暂存最近一次末端发布的 IK 统计，供紧随夹爪发布回填同一步快照
        self._pending_mono_ns: int | None = None  # 暂存最近一次末端发布的单调时钟时间戳（纳秒）

    @property  # 暴露只读属性供安全执行器检查权限
    def is_read_only(self) -> bool:  # 返回当前后端是否处于只读模式
        return self._read_only  # 返回内部只读标记

    @property
    def gripper_mapper(self) -> AutolifeGripperRangeMapper:
        return self._gripper_mapper

    @property  # 暴露只读属性供验证代码读取已发布末端指令
    def published_eef_commands(self) -> list[dict[str, list[float]]]:  # 返回已提交末端指令列表的浅拷贝视图
        return [dict(c) for c in self._pub_eef]  # 对每条命令 dict 做拷贝防止外部修改列表或顶层键

    @property  # 暴露只读属性供验证代码读取已发布夹爪指令
    def published_gripper_commands(self) -> list[dict[str, list[float]]]:  # 返回已提交夹爪指令列表的浅拷贝视图
        return [dict(c) for c in self._pub_grip]  # 对每条夹爪命令 dict 做拷贝防止外部篡改

    @property  # 暴露帧级快照历史供轨迹分析与可视化读取
    def frame_states(self) -> list[dict[str, Any]]:  # 返回全部帧状态快照列表
        return self._frame_states  # 直接返回内部帧快照列表

    def _capture_snapshot(  # 采集当前双臂与颈部状态快照
        self,  # 当前仿真后端实例
        ik_rec: Mapping[str, Any],  # 该步双臂 IK 误差与关节步长记录
        *,  # 强制后续参数以关键字传入
        step_idx: int,  # 当前快照对应的控制步序号
        mono_ns_override: int | None = None,  # 可选覆写单调时间戳（纳秒），用于夹爪回填时保持步时间不变
    ) -> dict[str, Any]:  # 返回深拷贝后的帧状态快照字典
        snap: dict[str, Any] = {  # 初始化快照顶层元数据
            "step_idx": int(step_idx),  # 记录整数步号
            "mono_ns": int(self._clock.monotonic_ns() if mono_ns_override is None else mono_ns_override),  # 优先使用覆写时间戳，否则读取虚拟单调时钟
            "neck_deg": self._neck_deg.copy(),  # 拷贝颈部三轴角度避免后续引用共享
        }
        for side in VALID_ARM_SIDES:  # 依次拷贝左、右双臂状态及诊断指标
            snap[side] = {  # 组装单臂状态子字典
                "q_rad": self._q_rad[side].copy(),  # 拷贝 7 轴关节角（弧度）
                "T_wrist": self._T_ach[side].copy(),  # 拷贝实际可达腕部 4x4 SE(3) 位姿
                "quat_xyzw": self._quat[side].copy(),  # 拷贝连续对齐的 xyzw 四元数
                "gripper_01": float(self._grip_01[side]),  # 记录归一化夹爪开度 [0, 1]
                "motor_deg": float(self._grip_motor_deg[side]),  # 记录夹爪电机角度（度）
                "urdf_gripper_deg": float(self._grip_urdf_deg[side]),  # 记录 URDF 主主动关节角度（度）
                "gap_cm": float(self._grip_gap_cm[side]),  # 记录指尖开口宽度（厘米）
                "pos_err_mm": float(ik_rec[side]["pos_err_mm"]),  # 记录本步 IK 位置残差（毫米）
                "rot_err_deg": float(ik_rec[side]["rot_err_deg"]),  # 记录本步 IK 姿态残差（度）
                "max_joint_step_deg": float(ik_rec[side]["max_joint_step_deg"]),  # 记录本步最大单关节角变化（度）
                "joint_step_rad": np.asarray(ik_rec[side]["joint_step_rad"], dtype=np.float64).copy(),  # 拷贝各关节绝对步长向量（弧度）
                "min_limit_margin_deg": float(ik_rec[side]["min_limit_margin_deg"]),  # 记录距关节限位最小裕度（度）
            }
        return snap  # 返回完整帧状态快照

    def read_observation(self, timeout_s: float = 1.0) -> RobotObservation:  # 读取当前仿真机器人观测（实现 RobotBackend 协议）
        _ = timeout_s  # 仿真读取无阻塞等待，显式消费超时参数
        if self._closed:  # 若后端已关闭
            raise ObservationReadError("AutolifeUrdfSimBackend is closed.", kind="closed")  # 抛出 closed 类型观测读取异常
        self._read_count += 1  # 递增观测读取计数
        lq, rq = self._quat["left"].copy(), self._quat["right"].copy()  # 拷贝当前左右腕部四元数
        if self._inject_flip and (self._read_count % 2 == 0):  # 若启用翻号注入且为偶数次读取
            lq, rq = -lq, -rq  # 取反双臂四元数（表示同一 SO(3) 姿态的另一半球）
        return RobotObservation(  # 构造并返回标准机器人观测数据对象
            ts_ns=self._clock.wall_ns_now(),  # 填充虚拟墙上时钟时间戳（纳秒）
            left_pos=self._T_ach["left"][:3, 3].copy(),  # 拷贝左腕位置向量（米）
            left_quat_xyzw=lq,  # 填充左腕四元数（可能已注入翻号）
            right_pos=self._T_ach["right"][:3, 3].copy(),  # 拷贝右腕位置向量（米）
            right_quat_xyzw=rq,  # 填充右腕四元数（可能已注入翻号）
            left_gripper_01=float(self._grip_01["left"]),  # 填充左夹爪归一化开度 [0, 1]
            right_gripper_01=float(self._grip_01["right"]),  # 填充右夹爪归一化开度 [0, 1]
            neck_deg=self._neck_deg.copy(),  # 拷贝颈部三轴角度（度）
            left_arm_deg=np.degrees(self._q_rad["left"]).copy(),  # 左臂关节角由弧度转为度并拷贝
            right_arm_deg=np.degrees(self._q_rad["right"]).copy(),  # 右臂关节角由弧度转为度并拷贝
            recv_monotonic_ns=self._clock.monotonic_ns(),  # 填充接收单调时钟时间戳（纳秒）
        )

    def publish_eef_pose(self, payload: Mapping[str, Any]) -> None:  # 校验载荷并原子求解提交双臂末端位姿命令
        if self._read_only:  # 只读模式下禁止任何写指令
            raise PermissionError("AutolifeUrdfSimBackend is read_only; publish_eef_pose forbidden.")  # 抛出权限拒绝异常
        if self._closed:  # 已关闭后端禁止发布
            raise RuntimeError("AutolifeUrdfSimBackend is closed.")  # 抛出运行时错误
        valid = validate_eef_command_payload(payload)  # 严格校验末端位姿命令字段与数值合法性

        # 原子预计算双臂 IK：任一臂异常时绝不部分修改状态或残留已发布记录
        staged_q: dict[ArmSide, np.ndarray] = {}  # 暂存双臂待提交关节角（弧度）
        staged_T: dict[ArmSide, np.ndarray] = {}  # 暂存双臂待提交实际腕部 SE(3)
        staged_quat: dict[ArmSide, np.ndarray] = {}  # 暂存双臂待提交连续对齐四元数
        ik_rec: dict[str, Any] = {}  # 暂存双臂本步 IK 诊断信息
        for side in VALID_ARM_SIDES:  # 先对左、右双臂执行暂存求解
            T_tgt = pose_to_se3_strict(valid[f"pos_{side}_in_robot"], valid[f"quat_{side}_in_robot"])  # 将命令位置与四元数严格还原为目标 SE(3)
            q_prev = self._q_rad[side]  # 以当前关节角作为热启动初值
            q_new, T_ach, pe, re = self._ik.solve_ik(  # 调用阻尼最小二乘 7-DOF 逆运动学求解（关闭姿态与限位惩罚）
                side, T_tgt, q_prev, max_iter=50, damping=0.005, w_posture=0.0, w_limit=0.0  # 最多 50 次迭代、阻尼系数 0.005
            )
            lo, hi = self._ik.joint_limits_rad(side)  # 读取关节限位用于计算裕度
            dq_abs_rad = np.abs(q_new - q_prev)  # 计算本步各关节绝对变化量（弧度）
            q_raw = rotmat_to_quat_xyzw(T_ach[:3, :3])  # 从可达旋转矩阵提取原始 xyzw 四元数
            q_al, _ = align_quat_hemisphere(self._quat[side], q_raw)  # 与上一帧四元数对齐半球符号防止跳变
            staged_q[side] = q_new  # 写入暂存关节角
            staged_T[side] = T_ach  # 写入暂存可达位姿
            staged_quat[side] = q_al  # 写入暂存对齐四元数
            ik_rec[side] = {  # 记录本臂本步 IK 统计指标
                "pos_err_mm": pe,  # IK 位置残差（毫米）
                "rot_err_deg": re,  # IK 旋转残差（度）
                "max_joint_step_deg": float(np.degrees(np.max(dq_abs_rad))),  # 最大单关节角步长（度）
                "joint_step_rad": dq_abs_rad,  # 各关节角绝对步长数组（弧度）
                "min_limit_margin_deg": float(np.degrees(np.min(np.minimum(q_new - lo, hi - q_new)))),  # 距上下限最小角度裕度（度）
            }

        # 双臂全部成功后再原子提交
        for side in VALID_ARM_SIDES:  # 统一提交双臂暂存运动学状态
            self._q_rad[side] = staged_q[side]  # 更新关节角（弧度）
            self._T_ach[side] = staged_T[side]  # 更新实际可达腕部位姿
            self._quat[side] = staged_quat[side]  # 更新半球连续四元数
        self._pub_eef.append(valid)  # 记录已通过并提交的末端位姿指令
        now_mono = int(self._clock.monotonic_ns())  # 采样当前步提交时刻的虚拟单调时间戳（纳秒）
        self._pending_ik = ik_rec  # 缓存 IK 统计以待紧随的夹爪命令回填同一快照
        self._pending_mono_ns = now_mono  # 缓存当前步单调时间戳保证回填不漂移
        self._frame_states.append(  # 追加当前步初始快照（夹爪字段暂沿用前值）
            self._capture_snapshot(ik_rec, step_idx=len(self._pub_eef), mono_ns_override=now_mono)  # 按新命令序号与锁定时间戳采集快照
        )

    def publish_gripper(self, payload: Mapping[str, Any]) -> None:  # 校验载荷并原子更新双臂夹爪仿真状态
        if self._read_only:  # 只读模式下禁止发布夹爪指令
            raise PermissionError("AutolifeUrdfSimBackend is read_only; publish_gripper forbidden.")  # 抛出权限拒绝异常
        if self._closed:  # 已关闭后端禁止发布
            raise RuntimeError("AutolifeUrdfSimBackend is closed.")  # 抛出运行时错误
        valid = validate_gripper_command_payload(payload, gripper_mapper=self._gripper_mapper)  # 校验夹爪电机角命令载荷与映射边界

        staged: dict[ArmSide, tuple[float, float, float, float]] = {}
        for side in VALID_ARM_SIDES:
            key = f"{side}_gripper_target_joints_position"
            if key in valid:
                m_deg = float(valid[key][0])
                g_01 = self._gripper_mapper.motor_deg_to_01(m_deg, encoder_overshoot_tol_deg=0.0)
                gap_m = self._gkin.motor_deg_to_gap_m(m_deg, clip=False)
                u_deg = math.degrees(self._gkin.master_angle_rad_for_gap_m(side, gap_m, clip=False))
                gap_cm = gap_m * 100.0
                staged[side] = (m_deg, g_01, u_deg, gap_cm)

        self._pub_grip.append(valid)  # 全部预计算成功后记录已提交夹爪命令
        for side, (m_deg, g_01, u_deg, gap_cm) in staged.items():  # 原子提交暂存的夹爪状态
            self._grip_motor_deg[side] = m_deg  # 更新电机角度（度）
            self._grip_01[side] = g_01  # 更新归一化开度 [0, 1]
            self._grip_urdf_deg[side] = u_deg  # 更新 URDF 主关节角（度）
            self._grip_gap_cm[side] = gap_cm  # 更新指尖开口宽度（厘米）

        # 仅在紧随 publish_eef_pose 后回填当前步，并清空 _pending_ik 防后续独立调用污染旧快照时间戳；
        # 若在首次 publish_eef_pose 之前调用，则仅同步更新 frame_states[0] 夹爪字段。
        if self._pending_ik is not None and len(self._frame_states) > 1:  # 紧随末端位姿发布时覆盖最新快照夹爪字段
            self._frame_states[-1] = self._capture_snapshot(  # 用缓存的 IK 与锁定时间戳重采末帧快照
                self._pending_ik, step_idx=len(self._pub_eef), mono_ns_override=self._pending_mono_ns  # 维持同一步号与单调时间
            )
            self._pending_ik = None  # 清空待回填 IK 记录防止后续独立夹爪调用误改旧帧
            self._pending_mono_ns = None  # 清空待回填时间戳
        elif len(self._pub_eef) == 0:  # 尚未发布任何末端位姿前收到夹爪命令
            for side in staged:  # 仅同步更新第 0 帧初态快照中被修改侧的夹爪字段
                self._frame_states[0][side]["gripper_01"] = float(self._grip_01[side])  # 同步归一化开度
                self._frame_states[0][side]["motor_deg"] = float(self._grip_motor_deg[side])  # 同步电机角度（度）
                self._frame_states[0][side]["urdf_gripper_deg"] = float(self._grip_urdf_deg[side])  # 同步 URDF 主关节角（度）
                self._frame_states[0][side]["gap_cm"] = float(self._grip_gap_cm[side])  # 同步指尖开口（厘米）

    def close(self) -> None:  # 关闭仿真后端并阻断后续读写操作
        self._closed = True  # 将关闭标志置为真
