# 三维位姿与数值校验

[文档导航](../README.md) · [se3_math 源码](../../core/se3_math/) · [测试](../../tests/core/se3_math/)

本包提供 NumPy 几何算子和校验函数。机载端与工作站使用同一实现。位姿矩阵 $T_{A\leftarrow B}$ 把 B 中的列向量变换到 A，平移放在最后一列。

## 从输入到位姿

- 已有旋转和平移时，`make_validated_se3(R, t)` 检查旋转合法性。来自文件或设备的完整矩阵用 `validate_se3` 检查 4×4 形状、旋转和齐次底行，返回 `float64` 副本。`make_se3` 只做分量的形状和数值检查。
- `quat_xyzw` 的实部在最后。9D 位姿按 `[x, y, z, r00, r10, r20, r01, r11, r21]` 排列。直接对 `R[:, :2]` 做默认行优先展开会打乱顺序。
- `se3_error` 同时返回 `pos_err_m`、`pos_err_mm`、`rot_err_deg`。将角度误差与阈值比较前先核对单位。

按[环境说明](../README.md#环境与入口)设置 `PYTHONPATH` 后，可以用带旋转的样本核对顺序。

```python
import numpy as np
from se3_math import make_validated_se3, pose9d_col_major_to_se3, se3_to_pose9d_col_major

R = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
T = make_validated_se3(R, [0.10, 0.02, 0.30])
v = se3_to_pose9d_col_major(T)
np.testing.assert_allclose(v[3:], [0, 1, 0, -1, 0, 0])
np.testing.assert_allclose(pose9d_col_major_to_se3(v), T)
```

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
| `se3_transform.py` | `SE(3)` 构造、严格校验、解析求逆、列优先 9D 位姿编解码与位姿误差 | `make_se3`, `make_validated_se3`, `mean_se3`, `validate_se3`, `invert_se3`, `invert_validated_se3`, `pose_to_se3`, `pose_to_se3_strict`, `se3_to_pose9d_col_major`, `pose9d_col_major_to_se3`, `se3_error`, `delta_se3_from_axis_angle` |

## 关键数学契约

- `normalize_quat_xyzw` 默认采用 `norm_metric="linf"`，在除以最大绝对分量后再归一化，以避免大数平方溢出。默认模式拒绝最大绝对分量小于 `zero_tol` 的输入。`"l2"` 模式拒绝欧氏范数小于或等于阈值的输入。
- 6D 旋转还原分别检查向量长度和两列的共线性。零向量或共线列不能用作静止旋转，单位旋转应写为 `[1, 0, 0, 0, 1, 0]`。
- 对接近 $180^\circ$ 的旋转，`rotmat_to_rotvec(..., canonicalize_pi_axis=True)` 统一等价旋转轴的符号，便于比较相邻样本。

## 验证

```bash
bash scripts/run_tests.sh se3_math
```
