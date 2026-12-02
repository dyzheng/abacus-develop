#!/usr/bin/env python3
"""M2: LICQ / near-singular Gram stress for the MBIS-DASSP projection.

Two experiments on the real O3 grid (same cube as M1):

Part A -- grid-space affine projection (the form a PW/ABACUS implementation
uses).  Build *overlapping* smooth fragments
    g_A(r) = exp(-|r-R_A|^2 / (2 sigma^2)),  w_A = g_A / sum_B g_B
so that sum_A w_A = 1 exactly.  As sigma grows the fragments overlap and the
Gram  M_ab = int w_a w_b dV  becomes rank-deficient (all w_A -> 1/m).  Compare
the exact solve with a rank-revealing (truncated-SVD) solve for a charge-transfer
target, and show the constraint-merging fix (merge near-identical fragments).

Part B -- end-to-end DASSP in a small real plane-wave basis with the overlapping
W_A, using the plain vs rank-revealing projection inside the Y step.

Why this matters: the DASSP Y step enforces  sum_j mu_j (W_j component) = -c via
M mu = -c.  When the constraint directions are nearly linearly dependent (LICQ
failure), a plain solve amplifies noise and can destroy the density, while the
truncated solve keeps the controllable directions exact and leaves only the
truly infeasible component as a small residual.

Standalone, numpy only.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mbis_dassp_explore import (  # noqa: E402
    Problem, dassp, fixed_point_projector, solve_gram, two_level,
)
from mbis_dassp_real import DEFAULT_CUBE, build_basis  # noqa: E402
from mbis_prototype import coords, read_cube  # noqa: E402


# --------------------------------------------------------------------------- #
# Overlapping smooth fragments on the grid
# --------------------------------------------------------------------------- #
def gaussian_fragments(X, Y, Z, R, sigma):
    """Partition of unity from overlapping Gaussians centred on the atoms."""
    g = []
    for A in range(len(R)):
        d2 = ((X - R[A][0]) ** 2 + (Y - R[A][1]) ** 2 + (Z - R[A][2]) ** 2)
        g.append(np.exp(-d2 / (2.0 * sigma ** 2)))
    S = sum(g)
    return [gi / S for gi in g]


def gram_grid(w, dV):
    """M_ab = int w_a w_b dV from flat grid weights."""
    m = len(w)
    return np.array([[dV * np.sum(w[a] * w[b]) for b in range(m)]
                     for a in range(m)])


# --------------------------------------------------------------------------- #
# Part A: conditioning + projection robustness + merging
# --------------------------------------------------------------------------- #
def part_a():
    origin, dv, n, atoms, rho3 = read_cube(DEFAULT_CUBE)
    dV = abs(np.linalg.det(dv))
    rho = rho3.ravel()
    X, Y, Z = coords(origin, dv, n)
    X, Y, Z = X.ravel(), Y.ravel(), Z.ravel()
    R = [at[1] for at in atoms]

    # Charge-transfer target: move 0.5 e from atom 0 to atom 1 (zero-sum, so the
    # total electron count is preserved).  Group target: move 1 e from {0,1} to 2.
    delta_transfer = np.array([-0.5, 0.5, 0.0])
    delta_group = np.array([-0.5, -0.5, 1.0])

    print("=" * 90)
    print("Part A: grid affine projection, overlapping Gaussian fragments")
    print("target = move 0.5 e between atoms 0 and 1 (zero-sum charge transfer)")
    print("=" * 90)
    rcond = 1e-6
    hdr = (f"{'sigma':>6} {'cond(M)':>9} {'lam_min':>9} "
           f"{'|mu|pln':>9} {'minrho_pln':>11} {'|mu|trc':>9} "
           f"{'res_trc':>9} {'minrho_trc':>11}")
    print(hdr)
    for sigma in (0.8, 1.5, 3.0, 6.0, 12.0, 30.0, 60.0, 100.0):
        w = gaussian_fragments(X, Y, Z, R, sigma)
        M = gram_grid(w, dV)
        ev = np.linalg.eigvalsh(M)
        cond = ev[-1] / max(ev[0], 1e-300)
        Q0 = np.array([dV * np.sum(w[a] * rho) for a in range(len(R))])
        rhs = delta_transfer                              # b - Q0
        mu_p, _ = solve_gram(M, rhs, 0.0)                 # exact/plain
        mu_t = np.linalg.lstsq(M, rhs, rcond=rcond)[0]    # rank-revealing
        rho_p = rho + sum(mu_p[a] * w[a] for a in range(len(R)))
        rho_t = rho + sum(mu_t[a] * w[a] for a in range(len(R)))
        Q_t = np.array([dV * np.sum(w[a] * rho_t) for a in range(len(R))])
        res_t = np.max(np.abs(Q_t - (Q0 + rhs)))
        print(f"{sigma:>6.1f} {cond:>9.1e} {ev[0]:>9.1e} "
              f"{np.max(np.abs(mu_p)):>9.1e} {rho_p.min():>11.2e} "
              f"{np.max(np.abs(mu_t)):>9.1e} {res_t:>9.2e} "
              f"{rho_t.min():>11.2e}")

    # Constraint merging at the worst overlap: merge atoms {0,1}.  The group
    # target (move 1 e from {0,1} to 2) is feasible after merging, while the
    # individual zero-sum transfer is not resolvable at high overlap.
    sigma = 60.0
    w = gaussian_fragments(X, Y, Z, R, sigma)
    M = gram_grid(w, dV)
    Q0 = np.array([dV * np.sum(w[a] * rho) for a in range(len(R))])
    print(f"\nMerging atoms {{0,1}} at sigma={sigma} "
          f"(cond before={np.linalg.cond(M):.2e}):")
    wm = [w[0] + w[1], w[2]]
    Mm = gram_grid(wm, dV)
    Qm0 = np.array([Q0[0] + Q0[1], Q0[2]])
    rhs_m = np.array([delta_group[0] + delta_group[1], delta_group[2]])
    mu_m, _ = solve_gram(Mm, rhs_m, 0.0)
    rho_m = rho + mu_m[0] * wm[0] + mu_m[1] * wm[1]
    Q_m = np.array([dV * np.sum(wm[a] * rho_m) for a in range(2)])
    print(f"  merged cond={np.linalg.cond(Mm):.2e}  "
          f"max|mu|={np.max(np.abs(mu_m)):.2e}  "
          f"|Q-b|={np.max(np.abs(Q_m - (Qm0 + rhs_m))):.2e}")


# --------------------------------------------------------------------------- #
# Part B: end-to-end DASSP with overlapping W in the small basis
# --------------------------------------------------------------------------- #
def part_b():
    origin, dv, n, atoms, rho3 = read_cube(DEFAULT_CUBE)
    dV = abs(np.linalg.det(dv))
    rho = rho3.ravel()
    X, Y, Z = coords(origin, dv, n)
    X, Y, Z = X.ravel(), Y.ravel(), Z.ravel()
    Ne = rho.sum() * dV
    R = [at[1] for at in atoms]
    Zv = [at[0] for at in atoms]

    Phi, ks, omega = build_basis(origin, dv, n, 80)
    nb = Phi.shape[0]
    kin = np.zeros(nb)
    for idx, k in enumerate(ks):
        kin[1 + 2 * idx] = kin[2 + 2 * idx] = 0.5 * np.dot(k, k)
    V = np.zeros_like(X)
    for A in range(len(R)):
        V += -Zv[A] / np.sqrt((X - R[A][0]) ** 2 + (Y - R[A][1]) ** 2
                              + (Z - R[A][2]) ** 2 + 0.25)
    H = np.diag(kin) + dV * (Phi * V) @ Phi.T
    H = 0.5 * (H + H.T)

    p = min(int(round(Ne)), nb - 2)
    U = 0.5
    mu_ref = np.zeros(len(R))
    mu_ref[0] = 0.6
    mu_ref[-1] = -0.6

    print("\n" + "=" * 78)
    print("Part B: end-to-end DASSP with overlapping W (small plane-wave basis)")
    print("=" * 78)
    hdr = (f"{'sigma':>6} {'condM':>9} {'proj':>7} {'conv':>5} {'it':>6} "
           f"{'align':>9} {'feas':>9} {'r1':>9} {'max|mu|':>9}")
    print(hdr)
    for sigma in (1.0, 6.0, 20.0):
        w = gaussian_fragments(X, Y, Z, R, sigma)
        Ws = [dV * (Phi * w[A]) @ Phi.T for A in range(len(R))]
        Ws = [0.5 * (W + W.T) for W in Ws]
        M = np.array([[np.sum(Wi * Wj) for Wj in Ws] for Wi in Ws])
        condM = np.linalg.cond(M)
        prob0 = Problem(H, Ws, np.zeros(len(R)), p, U)
        Yref = fixed_point_projector(prob0, mu_ref)
        b = prob0.Q(Yref)
        prob = Problem(H, Ws, b, p, U)
        for label, rcond in (("plain", 0.0), ("trunc", 1e-6)):
            d = dassp(prob, beta=5.0, maxit=8000, proj_rcond=rcond)
            print(f"{sigma:>6.1f} {condM:>9.2e} {label:>7} "
                  f"{str(d['converged']):>5} {d['iters']:>6d} "
                  f"{d['align']:>9.2e} {d['feas']:>9.2e} {d['r1']:>9.2e} "
                  f"{np.max(np.abs(d['mu'])):>9.2e}")


if __name__ == "__main__":
    part_a()
    part_b()
