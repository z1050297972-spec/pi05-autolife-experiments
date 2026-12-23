# `se3_math`

纯三维刚体数学原语包（零业务耦合，仅依赖 Python 标准库与 `numpy`，随 AutoLife 310 机载同步）。

## 模块划分

| 模块 | 职责 | 核心符号 |
| :--- | :--- | :--- |
| `validators.py` | Fail-closed 数值/形状/类型校验（拒绝 bool、MaskedArray、字符串、复数、非有限值） | `reject_booleans`, `as_finite_float`, `as_finite_int`, `as_finite_vec`, `as_float_array` |
| `rotation_matrix.py` | `SO(3)` 校验、正交度诊断与 `atan2` 满精度单/批量测地角 | `validate_rotation_matrix`, `so3_orthogonality_metrics`, `geodesic_angle_deg`, `geodesic_angle_deg_unchecked`, `geodesic_angle_deg_batch` |
| `euler_rpy.py` | URDF `Rz(yaw) @ Ry(pitch) @ Rx(roll)` 欧拉角互转（含万向锁保护） | `rpy_to_rotmat`, `rotmat_to_rpy_deg` |
| `axis_angle.py` | 罗德里格斯公式与双约定 180° 分支 `SO(3)` 对数映射 | `axis_angle_to_rotmat`, `rotmat_to_rotvec` |
| `quaternion.py` | `[qx, qy, qz, qw]` 运算、SLERP、Shepperd 稳定分解与双零范数边界契约 | `normalize_quat_xyzw`, `normalize_quat_euclidean_xyzw`, `quat_slerp_xyzw`, `quat_xyzw_to_rotmat`, `quat_xyzw_to_rotmat_euclidean`, `rotmat_to_quat_xyzw`, `strict_rotmat_to_quat_xyzw` |
| `rot6d.py` | 列优先 `[r00, r10, r20, r01, r11, r21]` 双阈值尺度无关两遍 Gram-Schmidt | `rotmat_to_rot6d_col_major`, `rot6d_col_major_to_rotmat`, `rot6d_col_major_to_rotmat_batch` |
| `se3_transform.py` | `SE(3)` 轻量/严格构造、解析求逆、9D 编解码与位姿误差 | `make_se3`, `make_validated_se3`, `validate_se3`, `invert_se3`, `invert_validated_se3`, `pose_to_se3`, `se3_to_pose9d_col_major`, `pose9d_col_major_to_se3`, `se3_error`, `delta_se3_from_axis_angle` |

## 关键数学契约

- **四元数双边界**：
  - 机载 C1（`normalize_quat_xyzw`）：按 `max(|q|) < 1e-12` 拒收（接受 `[1e-12, 0, 0, 0]`，拒收 `[6e-13]*4`）。
  - 离线标定（`normalize_quat_euclidean_xyzw`）：按 `||q||_2 <= 1e-12` 拒收（拒收 `[1e-12, 0, 0, 0]`，接受 `[6e-13]*4`）。
- **列优先 6D 旋转**：`[r00, r10, r20, r01, r11, r21]`，支持独立 `norm_eps` 与 `collinear_eps`，还原后要求 `||R^T R - I||_F < 1e-10` 且 `|det(R) - 1| < 1e-10`。
- **180° 轴角对数**：`canonicalize_pi_axis=True` 固定 C1 轴符号，`False` 保持离线标定 `R + I` 最大列范数选轴。
