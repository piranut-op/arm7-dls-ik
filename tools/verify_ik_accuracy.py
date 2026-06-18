#!/usr/bin/env python3
"""Offline inverse-kinematics accuracy test (FK round-trip).

Proves how accurate `ik_arm_final.ik_solve` is and quantifies its error, for thesis
validation. The arm is 7-DOF redundant, so IK CANNOT be checked by comparing solved
joints to the original joints (many joint sets reach the same pose). Instead we use a
FK round-trip, which is self-validating against the already-proven FK
(see verify_arm_kinematics.py):

    q_true (random, within limits)  ->  T_des = FK(q_true)          # guaranteed reachable
    q_sol  = ik_solve(T_des)        ->  T_ik  = FK(q_sol)
    error  = pose(T_des) vs pose(T_ik)                              # position + orientation

Because every target is the FK of a valid configuration, any failure is an IK fault,
never an unreachable target.

IMPORTANT: the solver is seeded INDEPENDENTLY of q_true (q0=None -> zero/mid-limit +
random restarts). Passing q0=q_true would hand IK the answer and make the test
meaningless.

Run (no ROS needed — only numpy + urdf_parser_py; matplotlib for plots):
    python3 tools/verify_ik_accuracy.py
    python3 tools/verify_ik_accuracy.py --n 2000 --csv /tmp/ik_acc.csv
"""

import argparse, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)                      # repo root (arm7-dls-ik)
sys.path.insert(0, REPO)                          # import arm7_kin
from arm7_kin.fk import ArmKinematics
from arm7_kin.ik import ik_solve


def geo(A, B):
    """Geodesic angle (deg) between two rotation matrices."""
    c = max(-1.0, min(1.0, (np.trace(A @ B.T) - 1) * 0.5))
    return math.degrees(math.acos(c))


def load_kinematics():
    """Build ArmKinematics from the committed flattened URDF (model/arm.urdf).

    No ROS / xacro needed at runtime: the URDF was flattened once from the
    arm_bot xacro and committed under model/. Re-flatten only if the robot
    model changes."""
    urdf_path = os.path.join(REPO, 'model', 'arm.urdf')
    with open(urdf_path) as f:
        urdf_xml = f.read()
    return ArmKinematics.from_urdf(urdf_xml, 'base_link', 'ee')


def pct(a, p):
    return float(np.percentile(a, p)) if len(a) else float('nan')


def run(kin, n, restarts, position_only, seed):
    """FK round-trip over n random configurations. Returns a dict of arrays."""
    rng = np.random.default_rng(seed)
    pos_err = np.empty(n)       # metres
    ori_err = np.empty(n)       # degrees
    solve_ms = np.empty(n)
    converged = np.zeros(n, dtype=bool)
    targets = np.empty((n, 3))  # target XYZ, for the workspace scatter

    pos_tol, ori_tol = 1e-5, 1e-4
    for i in range(n):
        q_true = rng.uniform(kin.q_min, kin.q_max)
        T_des = kin.fk(q_true)
        targets[i] = T_des[:3, 3]

        t0 = time.perf_counter()
        # q0=None on purpose: independent seed, never the answer.
        q_sol, _ = ik_solve(kin, T_des, q0=None, restarts=restarts,
                               position_only=position_only,
                               pos_tol=pos_tol, ori_tol=ori_tol,
                               seed_rng=np.random.default_rng(seed + 1 + i))
        solve_ms[i] = (time.perf_counter() - t0) * 1e3

        T_ik = kin.fk(q_sol)
        pos_err[i] = np.linalg.norm(T_ik[:3, 3] - T_des[:3, 3])
        ori_err[i] = 0.0 if position_only else geo(T_ik[:3, :3], T_des[:3, :3])
        converged[i] = (pos_err[i] < pos_tol and
                        (position_only or math.radians(ori_err[i]) < ori_tol))

        if (i + 1) % max(1, n // 10) == 0:
            print(f'  ... {i + 1}/{n}', flush=True)

    return dict(pos_err=pos_err, ori_err=ori_err, solve_ms=solve_ms,
                converged=converged, targets=targets,
                pos_tol=pos_tol, ori_tol=ori_tol)


def report(r, position_only):
    pe, oe, ms, conv = r['pos_err'], r['ori_err'], r['solve_ms'], r['converged']
    n = len(pe)
    success = 100.0 * conv.sum() / n

    def block(name, a, unit, scale):
        a = a * scale
        print(f'  {name:<22} mean={np.mean(a):9.4f}  median={np.median(a):9.4f}  '
              f'p95={pct(a,95):9.4f}  p99={pct(a,99):9.4f}  max={np.max(a):9.4f}  [{unit}]')

    print('\n' + '=' * 78)
    print(f'IK ACCURACY  (n={n}, 7-DOF arm, FK round-trip, target='
          f'{"position-only [3-DOF]" if position_only else "full pose [6-DOF]"})')
    print('=' * 78)
    print(f'  success rate (pos<1e-5 m & ori<1e-4 rad):  {success:.2f}%  '
          f'({conv.sum()}/{n})')
    print('\n  -- all samples --')
    block('position error', pe, 'mm', 1e3)
    block('position error', pe, 'um', 1e6)
    if not position_only:
        block('orientation error', oe, 'deg', 1.0)
    if conv.any():
        print('\n  -- converged subset (proves converged solutions are exact) --')
        block('position error', pe[conv], 'um', 1e6)
        if not position_only:
            block('orientation error', oe[conv], 'deg', 1.0)
    print('\n  -- solve time --')
    block('per-pose solve', ms, 'ms', 1.0)
    print('=' * 78)
    return success


def write_csv(path, r):
    import csv
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'target_x', 'target_y', 'target_z',
                    'pos_err_m', 'ori_err_deg', 'solve_ms', 'converged'])
        for i in range(len(r['pos_err'])):
            t = r['targets'][i]
            w.writerow([i, t[0], t[1], t[2], r['pos_err'][i], r['ori_err'][i],
                        r['solve_ms'][i], int(r['converged'][i])])
    print(f'  CSV written: {path}')


def make_plots(r, out_dir, position_only, greyscale=False):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:                            # noqa: BLE001
        print(f'  [plots skipped: matplotlib unavailable ({e})]')
        return

    os.makedirs(out_dir, exist_ok=True)

    # Colour palette: greyscale (thesis) or default colour.
    if greyscale:
        C_MAIN, C_MED, C_P99, C_TOL, CMAP = '0.45', '0.0', '0.3', '0.6', 'Greys'
        LS_P99 = '-.'
    else:
        C_MAIN, C_MED, C_P99, C_TOL, CMAP = '#3b75af', 'k', '#c44', 'g', 'viridis'
        LS_P99 = '--'

    def _save(fig, name):
        p = os.path.join(out_dir, name)
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        print(f'  plot written: {p}')

    pe_um = r['pos_err'] * 1e6
    pe_m = r['pos_err']
    oe = r['ori_err']
    pos_tol_um = r['pos_tol'] * 1e6

    # 1) position-error histogram (log-x, um)
    fig, ax = plt.subplots(figsize=(7, 4))
    lo = max(pe_um[pe_um > 0].min(), 1e-3) if np.any(pe_um > 0) else 1e-3
    bins = np.logspace(math.log10(lo), math.log10(max(pe_um.max(), pos_tol_um * 10)), 50)
    ax.hist(pe_um, bins=bins, color=C_MAIN, alpha=0.85)
    ax.set_xscale('log')
    ax.axvline(np.median(pe_um), color=C_MED, ls='--', lw=1, label=f'median={np.median(pe_um):.2f} um')
    ax.axvline(pct(pe_um, 99), color=C_P99, ls=LS_P99, lw=1, label=f'p99={pct(pe_um,99):.2f} um')
    ax.axvline(pos_tol_um, color=C_TOL, ls=':', lw=1.5, label=f'tol={pos_tol_um:.0f} um')
    ax.set(xlabel='position error [um]', ylabel='count', title='IK position error')
    ax.grid(alpha=0.3); ax.legend()
    _save(fig, 'ik_pos_error_hist.png')

    # 2) orientation-error histogram (deg, log-x so the converged mass is visible)
    if not position_only:
        fig, ax = plt.subplots(figsize=(7, 4))
        oe_pos = oe[oe > 0]
        if oe_pos.size:
            lo = max(oe_pos.min(), 1e-6)
            bins = np.logspace(math.log10(lo), math.log10(max(oe.max(), lo * 10)), 50)
            ax.hist(oe_pos, bins=bins, color=C_MAIN, alpha=0.85)
            ax.set_xscale('log')
        else:
            ax.hist(oe, bins=50, color=C_MAIN, alpha=0.85)
        ax.axvline(np.median(oe), color=C_MED, ls='--', lw=1, label=f'median={np.median(oe):.4f} deg')
        ax.axvline(pct(oe, 99), color=C_P99, ls=LS_P99, lw=1, label=f'p99={pct(oe,99):.4f} deg')
        ax.set(xlabel='orientation error [deg]', ylabel='count', title='IK orientation error')
        ax.grid(alpha=0.3, which='both'); ax.legend()
        _save(fig, 'ik_ori_error_hist.png')

    # 3) position-error CDF (the cleanest single accuracy figure)
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.sort(pe_um)
    ys = np.arange(1, len(xs) + 1) / len(xs) * 100.0
    ax.plot(xs, ys, color=C_MAIN if not greyscale else 'black', lw=2)
    ax.set_xscale('log')
    ax.axvline(pos_tol_um, color=C_TOL, ls=':', lw=1.5, label=f'tol={pos_tol_um:.0f} um')
    ax.set(xlabel='position error [um]', ylabel='cumulative %',
           title='IK position-error CDF', ylim=(0, 100))
    ax.grid(alpha=0.3, which='both'); ax.legend()
    _save(fig, 'ik_error_cdf.png')

    # 4) workspace scatter (X-Y), colored by position error
    fig, ax = plt.subplots(figsize=(9, 8))
    t = r['targets']
    c = np.clip(pe_m, 1e-9, None)
    sc = ax.scatter(t[:, 0], t[:, 1], c=c, cmap=CMAP,
                    norm=matplotlib.colors.LogNorm(), s=28, edgecolors='none')
    fig.colorbar(sc, ax=ax, label='position error [m]')
    ax.set(xlabel='x [m]', ylabel='y [m]', title='Target workspace (top-down)')
    ax.set_aspect('equal', adjustable='datalim'); ax.grid(alpha=0.3)
    _save(fig, 'ik_workspace_scatter.png')

    # 5) error vs sample index (per-sample position error)
    fig, ax = plt.subplots(figsize=(10, 4))
    idx = np.arange(len(pe_um))
    ax.scatter(idx, pe_um, s=6, color=C_MAIN, alpha=0.6, edgecolors='none')
    ax.set_yscale('log')
    ax.axhline(np.median(pe_um), color=C_MED, ls='--', lw=1,
               label=f'median={np.median(pe_um):.2f} um')
    ax.axhline(pos_tol_um, color=C_TOL, ls=':', lw=1.5, label=f'tol={pos_tol_um:.0f} um')
    ax.set(xlabel='sample index', ylabel='position error [um]',
           title='IK position error vs sample')
    ax.grid(alpha=0.3, which='both'); ax.legend()
    _save(fig, 'ik_error_vs_sample.png')


def main():
    ap = argparse.ArgumentParser(description='Offline IK accuracy (FK round-trip).')
    ap.add_argument('--n', type=int, default=2000, help='number of random poses')
    ap.add_argument('--restarts', type=int, default=8, help='IK random restarts')
    ap.add_argument('--position-only', action='store_true',
                    help='test the position-only IK path')
    ap.add_argument('--seed', type=int, default=0, help='RNG seed (repeatability)')
    ap.add_argument('--csv', default=None, help='write per-sample CSV to this path')
    ap.add_argument('--plot', default='/tmp', help='directory for PNG plots')
    ap.add_argument('--no-plot', action='store_true', help='skip plots')
    ap.add_argument('--greyscale', action='store_true',
                    help='render plots in greyscale (for thesis figures)')
    ap.add_argument('--min-success', type=float, default=99.0,
                    help='success-rate %% required to exit 0')
    args = ap.parse_args()

    print('Building kinematics from URDF (model/arm.urdf)...', flush=True)
    kin = load_kinematics()
    print(f'Running {args.n} FK round-trip IK solves on the 7-DOF arm '
          f'(target={"position-only [3-DOF]" if args.position_only else "full pose [6-DOF]"}, '
          f'restarts={args.restarts})...', flush=True)

    r = run(kin, args.n, args.restarts, args.position_only, args.seed)
    success = report(r, args.position_only)

    if args.csv:
        write_csv(args.csv, r)
    if not args.no_plot:
        make_plots(r, args.plot, args.position_only, greyscale=args.greyscale)

    conv = r['converged']
    conv_max = float(np.max(r['pos_err'][conv])) if conv.any() else float('inf')
    ok = success >= args.min_success and conv_max < 1e-4
    print(f'\n{"PASS" if ok else "FAIL"}: success={success:.2f}% '
          f'(>= {args.min_success}%), converged-max-pos-err={conv_max*1e6:.3f} um')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
