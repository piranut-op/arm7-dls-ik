"""arm7_kin — forward + inverse kinematics for a 7-DOF redundant arm.

Pure-Python (numpy + urdf_parser_py); no ROS required to import or use the math.

    from arm7_kin import ArmKinematics, ik_solve

    kin = ArmKinematics.from_urdf(open("model/arm.urdf").read(), "base_link", "ee")
    T_des = kin.fk(q)                 # 4x4 base->EE transform
    J, _  = kin.jacobian(q)           # 6xN geometric Jacobian
    q_sol, info = ik_solve(kin, T_des)   # robust DLS IK with random restarts
"""

from arm7_kin.fk import (
    ArmKinematics,
    JOINT_NAMES,
    rotm2axang_vec,
    rot_to_quat,
    quat_to_rot,
    mdh_transform,
    matlab_mdh_table,
    MDH_REV_ROWS,
)
from arm7_kin.ik import ik_update, ik_attempt, ik_solve

__all__ = [
    "ArmKinematics",
    "JOINT_NAMES",
    "rotm2axang_vec",
    "rot_to_quat",
    "quat_to_rot",
    "mdh_transform",
    "matlab_mdh_table",
    "MDH_REV_ROWS",
    "ik_update",
    "ik_attempt",
    "ik_solve",
]
