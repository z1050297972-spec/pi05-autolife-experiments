"""``robot_kinematics`` —— 通用二进制 STL 网格、URDF 运动学树、串联 7-DOF DLS IK 与平行四连杆接触几何（L0 离线算子）。"""

from __future__ import annotations

from robot_kinematics.four_bar_contact import (
    ParallelFourBarGripperKinematics,
    ParallelGripperSpec,
    extract_parallel_gripper_translation_offsets,
)
from robot_kinematics.serial_arm_ik import (
    Bimanual7DofArmIK,
    Bimanual7DofArmSpec,
)
from robot_kinematics.stl_mesh import (
    build_urdf_links_mesh,
    merge_transformed_stl_meshes,
    merge_triangle_meshes,
    read_binary_stl_triangles,
    read_binary_stl_vertices,
    transform_stl_triangles,
)
from robot_kinematics.urdf_loader import (
    JointSpec,
    UrdfKinematics,
    VisualMeshSpec,
    compute_urdf_camera_optical_pose,
    compute_urdf_fk,
    load_urdf_kinematics,
)

__all__ = [
    "Bimanual7DofArmIK",
    "Bimanual7DofArmSpec",
    "JointSpec",
    "ParallelFourBarGripperKinematics",
    "ParallelGripperSpec",
    "UrdfKinematics",
    "VisualMeshSpec",
    "build_urdf_links_mesh",
    "compute_urdf_camera_optical_pose",
    "compute_urdf_fk",
    "extract_parallel_gripper_translation_offsets",
    "load_urdf_kinematics",
    "merge_transformed_stl_meshes",
    "merge_triangle_meshes",
    "read_binary_stl_triangles",
    "read_binary_stl_vertices",
    "transform_stl_triangles",
]
