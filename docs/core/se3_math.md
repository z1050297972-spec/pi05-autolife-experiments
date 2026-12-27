# `se3_math`（[`core/se3_math/`](../../core/se3_math/)）

L0 纯三维刚体几何、严格单调分段线性插值、光学系旋转与全仓唯一数值/类型校验原语包（零硬件身份与业务词汇，仅依赖 Python 标准库与 `numpy`；工作站位于 `core/se3_math/`，随 `scripts/sync_to_310.sh` 整包扁平同步至 AutoLife 310 `se3_math/`）。

## 模块划分

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| `validators.py` | 全仓唯一 Fail-Closed 数值/布尔/正整数/定长数组校验与只读冻结（拒绝 `bool` 冒充数值、`MaskedArray`、复数、NaN/Inf） | `reject_booleans`, `as_strict_bool`, `as_finite_int`, `as_positive_int`, `as_finite_float`, `bound_scalar`, `as_finite_vec`, `as_float_array`, `as_real_numeric_array`, `freeze_array` |
| `piecewise_linear.py` | 全仓唯一严格单调一维分段线性双射曲线（正反插值、容差窗口与 `[0, 1]` 归一化映射） | `MonotonicPiecewiseLinear1D` (`from_knots`, `eval_y`, `eval_x`, `eval_normalized_01`, `eval_x_from_normalized_01`) |
| `optical_frames.py` | OpenCV 光学系 (`+X`右, `+Y`下, `+Z`前) ↔ FLU 基准系 (`+X`前, `+Y`左, `+Z`上) 纯旋转转换 | `R_FLU_FROM_OPTICAL_ZERO`, `optical_angles_to_rotmat`, `rotmat_to_optical_angles_deg` |
| `rotation_matrix.py` | `SO(3)` 严格校验、SVD 最近右手正交投影、最短测地插值与单/批量 `atan2` 测地角 | `validate_rotation_matrix`, `project_to_so3`, `slerp_rotmat`, `so3_orthogonality_metrics`, `geodesic_angle_deg`, `geodesic_angle_deg_unchecked`, `geodesic_angle_deg_batch` |
| `euler_rpy.py` | `Rz(yaw) @ Ry(pitch) @ Rx(roll)` 欧拉角与旋转矩阵互转（含万向锁保护） | `rpy_to_rotmat`, `rpy_to_rotmats`, `rotmat_to_rpy_deg` |
| `axis_angle.py` | 罗德里格斯公式与支持 `canonicalize_pi_axis` $\pi$ 对映轴唯一化的 `SO(3)` 对数映射 | `axis_angle_to_rotmat`, `rotmat_to_rotvec` |
| `quaternion.py` | `[qx, qy, qz, qw]` 规范化（支持 `norm_metric="linf" \| "l2"`）、半球对齐、Hamilton 乘法、SLERP 与旋转矩阵互转 | `normalize_quat_xyzw`, `align_quat_hemisphere`, `quat_geodesic_angle_rad`, `quat_geodesic_angle_deg`, `quat_mul_xyzw`, `quat_slerp_xyzw`, `quat_xyzw_to_rotmat`, `rotmat_to_quat_xyzw`, `rotvec_to_quat_xyzw`, `strict_rotmat_to_quat_xyzw` |
| `rot6d.py` | 列优先 `[r00, r10, r20, r01, r11, r21]` 双阈值尺度无关两遍 Gram-Schmidt 编解码 | `rotmat_to_rot6d_col_major`, `rot6d_col_major_to_rotmat`, `rot6d_col_major_to_rotmat_batch`, `strict_rot6d_col_major_to_rotmat` |
| `se3_transform.py` | `SE(3)` 构造、严格校验、解析求逆、列优先 9D 位姿编解码与位姿误差 | `make_se3`, `make_validated_se3`, `validate_se3`, `invert_se3`, `invert_validated_se3`, `pose_to_se3`, `pose_to_se3_strict`, `se3_to_pose9d_col_major`, `pose9d_col_major_to_se3`, `se3_error`, `delta_se3_from_axis_angle` |

## 关键数学契约

- **四元数双范数零值守卫（`norm_metric`）**：
  - `norm_metric="linf"`（默认）：按无穷范数 `max(|q|) < zero_tol` 拒收，并先按 `max(|q|)` 预缩放避免极端大数平方上溢。
  - `norm_metric="l2"`：按欧氏二范数 `||q||_2 <= zero_tol` 拒收。
- **列优先 6D 旋转**：固定顺序 `[r00, r10, r20, r01, r11, r21]`，支持独立 `norm_eps` 与 `collinear_eps`，还原后满足 `||R^T R - I||_F < 1e-10` 且 `|det(R) - 1| < 1e-10`。
- **$\pi$ 旋转轴唯一化**：`rotmat_to_rotvec(..., canonicalize_pi_axis=True)` 对接近 $180^\circ$ 的对映等价轴固定首个显著非零分量符号，消除数值微扰引起的 $\pm \pi \hat{u}$ 翻转。

## 验证

```bash
bash scripts/run_tests.sh se3_math
```
