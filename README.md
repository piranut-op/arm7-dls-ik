# arm7-dls-ik — validated kinematics for a 7-DOF redundant arm

A compact, **dependency-light** (numpy + urdf_parser_py) forward/inverse
kinematics library for a 7-DOF revolute arm, with a **Damped-Least-Squares (DLS)
inverse-kinematics solver** that handles the arm's kinematic redundancy via random
restarts. It runs **without ROS** — the kinematics are built directly from a
committed URDF — and ships with an offline validation suite that checks the math
against a MATLAB reference and against the URDF itself.

This is the kinematics core extracted from my 7-DOF arm thesis workspace, packaged
as a standalone, reproducible library.

```python
from arm7_kin import ArmKinematics, ik_solve
import numpy as np

kin = ArmKinematics.from_urdf(open("model/arm.urdf").read(), "base_link", "ee")

q     = np.array([0.1, -0.3, 0.2, 0.8, -0.4, 0.1, 0.5])
T_des = kin.fk(q)                  # 4x4 base->EE pose
J, _  = kin.jacobian(q)            # 6x7 geometric Jacobian (base frame)

q_sol, info = ik_solve(kin, T_des, q0=None)   # solve from an independent seed
print(info["converged"], info["pos_err"], info["ori_err"])
```

## Why it's interesting

A 7-DOF arm is **redundant**: infinitely many joint configurations reach the same
end-effector pose. That breaks naive IK and makes IK accuracy impossible to judge
by comparing joint angles. This repo addresses both:

- **FK + geometric Jacobian built straight from the URDF** — no hand-derived
  Denavit–Hartenberg constants to drift out of sync with the robot model. Matches
  the URDF (i.e. RViz/Gazebo) to ~1e-16 m.
- **Robust DLS IK** — damped least squares on the 6×7 geometric Jacobian with the
  base-frame axis-angle orientation error, plus adaptive damping, null-space
  joint-centring, a position-first warm-up, and **random restarts**. A single DLS
  pass is a local method (only ~58 % of reachable poses from a fixed seed);
  restarts push that to essentially all reachable poses.
- **Self-validating accuracy test** — because the arm is redundant, IK is measured
  by an **FK round-trip**: sample valid joints → `T_des = FK(q)` (guaranteed
  reachable) → solve IK from an *independent* seed → measure the pose error of
  `FK(q_sol)` vs `T_des`. Any error is an IK fault, never an unreachable target.

## Results (reproducible)

All numbers below are produced by the two scripts in `tools/` on the committed
`model/arm.urdf`. No ROS required.

### Kinematics correctness — `tools/verify_kinematics.py`

| Check | Error |
|---|---|
| FK vs MATLAB `robot_arm_7dof.mlx` | `0` (bit-exact) |
| Geometric Jacobian vs MATLAB | `0` (bit-exact) |
| DLS step vs MATLAB `ik_dls` | `2.1e-14` |
| FK vs URDF (RViz/Gazebo) position | `2.2e-16 m` |
| FK vs URDF orientation | `3.6e-6 °` |
| Jacobian vs finite-difference | `2.4e-7` |

### IK accuracy — `tools/verify_ik_accuracy.py` (n = 2000, 8 restarts, seed 0)

- **Success rate: 98.7 %** (pos < 1e-5 m **and** ori < 1e-4 rad). Raising
  `--restarts` recovers the remaining near-singular edge poses (the thesis figure
  is ~99.7 %).
- **Converged solutions are essentially exact:** position error median ~0.2 nm,
  **max < 10 µm**; orientation error **max < 0.006°**.
- Median solve time ~13 ms per pose (pure-Python numpy, no warm start).

![IK position-error CDF](results/ik_accuracy/ik_error_cdf.png)

![IK position error per sample](results/ik_accuracy/ik_error_vs_sample.png)

![Target workspace](results/ik_accuracy/ik_workspace_scatter.png)

## Quick start

```bash
pip install -r requirements.txt            # numpy, urdf-parser-py (+ matplotlib for plots)

python3 tools/verify_kinematics.py         # FK / Jacobian / DLS step vs MATLAB + URDF
python3 tools/verify_ik_accuracy.py        # full IK accuracy (FK round-trip) + figures
python3 tools/verify_ik_accuracy.py --n 5000 --restarts 16 --plot results/ik_accuracy
```

Or install as a package: `pip install -e .` then `from arm7_kin import ...`.

## How the IK works

`ik_solve` (in `arm7_kin/ik.py`) layers robustness on top of a textbook DLS step:

1. **DLS update** — `dq = Jᵀ (J Jᵀ + λ²I)⁻¹ e`, with the 6-D Cartesian error
   `e = [p_des − p_cur ; axisangle(R_des R_curᵀ)]` in the base frame.
2. **Adaptive damping** — λ shrinks as the error shrinks, so far-from-goal steps
   are stable and near-goal steps are accurate.
3. **Null-space centring** — the redundant DOF is biased toward mid-range joints.
4. **Two-stage attempt** — a position-only warm-up (large basin of attraction)
   lands near the target first, then a full 6-DOF refinement nails orientation.
5. **Random restarts** — seeds from the current pose, the mid-limit pose, then
   random configs within joint limits; returns the best, stops as soon as one
   converges.

The forward kinematics and 6×7 geometric Jacobian live in `arm7_kin/fk.py`
(`ArmKinematics`); the IK imports them and never re-implements FK.

## Repository layout

```
arm7_kin/        the library (no ROS needed to import)
  fk.py          ArmKinematics: FK + geometric Jacobian, from URDF or MATLAB DH
  ik.py          ik_solve / ik_attempt / ik_update: robust DLS IK with restarts
tools/
  verify_kinematics.py     FK / Jacobian / DLS step vs MATLAB + URDF
  verify_ik_accuracy.py    IK FK-round-trip accuracy, CSV + figures
model/
  arm.urdf       committed flattened URDF (the single source of truth)
  xacro/         the original xacro sources (provenance; needs ROS to re-flatten)
reference/
  robot_arm_7dof.mlx       the MATLAB FK/Jacobian/DLS reference
results/ik_accuracy/       validation figures + CSV
```

## Notes

- **Robot model.** 7 revolute joints; `base_link → … → ee` (flange). A fixed
  `pen_tip` link sits 0.15 m past `ee` — pass `tip="pen_tip"` to solve for a
  tool tip instead of the flange. **Joint 6 has tight limits `[-0.489, 0.262]`
  rad**, which is the main source of the hard edge poses.
- **Updating the model.** `model/arm.urdf` was flattened once from `model/xacro/`
  with `xacro` (ROS). If the robot changes, re-flatten and re-run the validators.
- **Quaternions.** `q` and `−q` are the same rotation; compare orientations via
  rotation matrices, not component-wise.

## License

MIT — see [LICENSE](LICENSE).
