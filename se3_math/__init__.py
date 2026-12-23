"""``se3_math`` —— 纯三维刚体数学原语包（仅依赖 Python 标准库与 NumPy，随 AutoLife 310 机载同步）。"""

from __future__ import annotations

from se3_math.axis_angle import axis_angle_to_rotmat, rotmat_to_rotvec
from se3_math.euler_rpy import rotmat_to_rpy_deg, rpy_to_rotmat
from se3_math.quaternion import (
    align_quat_hemisphere,
    normalize_quat_euclidean_xyzw,
    normalize_quat_xyzw,
    quat_geodesic_angle_deg,
    quat_geodesic_angle_rad,
    quat_mul_xyzw,
    quat_slerp_xyzw,
    quat_xyzw_to_rotmat,
    quat_xyzw_to_rotmat_euclidean,
    rotmat_to_quat_xyzw,
    rotvec_to_quat_xyzw,
    strict_rotmat_to_quat_xyzw,
)
from se3_math.rot6d import (
    rot6d_col_major_to_rotmat,
    rot6d_col_major_to_rotmat_batch,
    rotmat_to_rot6d_col_major,
)
from se3_math.rotation_matrix import (
    geodesic_angle_deg,
    geodesic_angle_deg_batch,
    geodesic_angle_deg_unchecked,
    so3_orthogonality_metrics,
    validate_rotation_matrix,
)
from se3_math.se3_transform import (
    delta_se3_from_axis_angle,
    invert_se3,
    invert_validated_se3,
    make_se3,
    make_validated_se3,
    pose9d_col_major_to_se3,
    pose_to_se3,
    se3_error,
    se3_to_pose9d_col_major,
    validate_se3,
)
from se3_math.validators import (
    as_finite_float,
    as_finite_int,
    as_finite_vec,
    as_float_array,
    reject_booleans,
)

__all__ = [
    "align_quat_hemisphere",
    "as_finite_float",
    "as_finite_int",
    "as_finite_vec",
    "as_float_array",
    "axis_angle_to_rotmat",
    "delta_se3_from_axis_angle",
    "geodesic_angle_deg",
    "geodesic_angle_deg_batch",
    "geodesic_angle_deg_unchecked",
    "invert_se3",
    "invert_validated_se3",
    "make_se3",
    "make_validated_se3",
    "normalize_quat_euclidean_xyzw",
    "normalize_quat_xyzw",
    "pose9d_col_major_to_se3",
    "pose_to_se3",
    "quat_geodesic_angle_deg",
    "quat_geodesic_angle_rad",
    "quat_mul_xyzw",
    "quat_slerp_xyzw",
    "quat_xyzw_to_rotmat",
    "quat_xyzw_to_rotmat_euclidean",
    "reject_booleans",
    "rot6d_col_major_to_rotmat",
    "rot6d_col_major_to_rotmat_batch",
    "rotmat_to_quat_xyzw",
    "rotmat_to_rot6d_col_major",
    "rotmat_to_rotvec",
    "rotmat_to_rpy_deg",
    "rotvec_to_quat_xyzw",
    "rpy_to_rotmat",
    "se3_error",
    "se3_to_pose9d_col_major",
    "so3_orthogonality_metrics",
    "strict_rotmat_to_quat_xyzw",
    "validate_rotation_matrix",
    "validate_se3",
]
