#!/usr/bin/env python3
"""M1: DASSP with *real* MBIS constraint matrices from a DFT charge cube.

Pipeline
  1. read a real ABACUS cube (default: the ozone 45^3 molecular density);
  2. solve the MBIS fixed point -> per-atom weights w_A(r) (partition of unity);
  3. build a small orthonormal real plane-wave basis {phi_k} on the same grid and
     project the MBIS weights into it:  (W_A)_ij = int w_A phi_i phi_j  (DASSP
     eq. 2.2).  Because sum_A w_A = 1, the constraint matrices inherit the exact
     partition-of-unity identity  sum_A W_A = S_basis ~ I;
  4. form a KS-like model in that basis (kinetic + softened Coulomb + on-site
     nonlinearity U diag(D)) and run DASSP (single loop) vs the current
     two-level structure (inner SCF + outer FD-Newton) on the SAME real W_A.

The scientific questions for M1:
  * conditioning of the real MBIS Gram M_AB = Tr(W_A W_B) and the cross-fragment
    overlap O_AB = Tr(W_A W_B) (does real fragment overlap make LICQ fail?);
  * the sum-rule consequences: sum_A W_A = I  =>  (i) targets must satisfy
    sum_A b_A = Tr(Y), (ii) the multipliers have a common-shift gauge;
  * whether DASSP remains robust on the real (correlated) response.

This is still standalone (numpy only); the real KS orbital solve and e2e are M3/M4.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mbis_dassp_explore import (  # noqa: E402
    Problem, dassp, fixed_point_projector, two_level,
)
from mbis_prototype import coords, read_cube  # noqa: E402

DEFAULT_CUBE = "tests/integrate/601_NO_TDDFT_O3/OUT.autotest/SPIN1_CHG.cube"


# --------------------------------------------------------------------------- #
# MBIS fixed point on the cube grid (same scheme as tools/mbis_prototype.py)
# --------------------------------------------------------------------------- #
def mbis_weights(rho, X, Y, Z, dV, atom_R, atom_N, maxit=300, damp=0.5,
                 tol=1e-9):
    """Return per-atom weights w_A (flat) and populations N_A."""
    R = [np.asarray(a, dtype=float) for a in atom_R]
    N = [float(a) for a in atom_N]
    zeta = [1.5] * len(R)
    r = [np.sqrt((X - a[0]) ** 2 + (Y - a[1]) ** 2 + (Z - a[2]) ** 2) for a in R]

    def pro_density(Nv, zv, rv):
        return Nv * zv ** 3 / (8 * np.pi) * np.exp(-zv * rv)

    w = [None] * len(R)
    for _ in range(maxit):
        pro = [pro_density(N[i], zeta[i], r[i]) for i in range(len(R))]
        S = sum(pro)
        Nn, zn, res = [], [], 0.0
        for i in range(len(R)):
            # Branch: guard the vacuum where every pro-density underflows.
            w[i] = np.where(S > 1e-30, pro[i] / S, 0.0)
            rhoA = w[i] * rho
            Ni = rhoA.sum() * dV
            mr = (r[i] * rhoA).sum() * dV
            Nn.append(Ni)
            # Branch: keep the previous zeta if the fragment is essentially empty.
            zn.append(3.0 * Ni / mr if (Ni > 1e-12 and mr > 1e-12) else zeta[i])
            res = max(res, abs(Ni - N[i]))
        N = [(1 - damp) * N[i] + damp * Nn[i] for i in range(len(N))]
        zeta = [(1 - damp) * zeta[i] + damp * zn[i] for i in range(len(zeta))]
        # Branch: fixed point reached.
        if res < tol:
            break
    return w, np.array(N), np.array(zeta)


# --------------------------------------------------------------------------- #
# Small real plane-wave basis on the cube grid
# --------------------------------------------------------------------------- #
def build_basis(origin, dv, n, n_target):
    """Real cos/sin plane-wave basis, orthonormal on the uniform grid.

    Returns Phi (n_basis x n_grid) flattened as z-fastest (cube order).
    """
    L = n[:, None] * dv                      # cell vectors (rows)
    omega = abs(np.linalg.det(L))
    B = 2.0 * np.pi * np.linalg.inv(L).T     # reciprocal rows
    X, Y, Z = coords(origin, dv, n)
    X, Y, Z = X.ravel(), Y.ravel(), Z.ravel()

    # Enumerate one representative per +-k pair, ordered by |k|, until the basis
    # (constant + cos + sin for each k) reaches n_target.
    triples = []
    for m1 in range(-8, 9):
        for m2 in range(-8, 9):
            for m3 in range(-8, 9):
                # Branch: canonical half-space removes the +-k duplicates.
                if (m1, m2, m3) == (0, 0, 0):
                    continue
                if not (m1 > 0 or (m1 == 0 and m2 > 0)
                        or (m1 == 0 and m2 == 0 and m3 > 0)):
                    continue
                k = m1 * B[0] + m2 * B[1] + m3 * B[2]
                triples.append((np.dot(k, k), k))
    triples.sort(key=lambda t: t[0])

    phis = [np.full(X.size, 1.0 / np.sqrt(omega))]
    ks = []
    for _, k in triples:
        # Branch: stop once constant + cos/sin of the accepted k fills the basis.
        if len(phis) + 2 > n_target:
            break
        arg = k[0] * X + k[1] * Y + k[2] * Z
        phis.append(np.sqrt(2.0 / omega) * np.cos(arg))
        phis.append(np.sqrt(2.0 / omega) * np.sin(arg))
        ks.append(k)
    Phi = np.array(phis)
    return Phi, ks, omega


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube", default=DEFAULT_CUBE)
    ap.add_argument("--nsmall", type=int, default=80,
                    help="target small-basis size (must exceed the electron count)")
    ap.add_argument("--U", type=float, default=0.15,
                    help="on-site nonlinearity strength in the model")
    ap.add_argument("--beta", type=float, default=5.0,
                    help="DASSP penalty (paper default 20 is too stiff here)")
    ap.add_argument("--maxit", type=int, default=9000)
    a = ap.parse_args()

    origin, dv, n, atoms, rho3 = read_cube(a.cube)
    dV = abs(np.linalg.det(dv))
    rho = rho3.ravel()
    X, Y, Z = coords(origin, dv, n)
    X, Y, Z = X.ravel(), Y.ravel(), Z.ravel()
    Ne = rho.sum() * dV
    R = [at[1] for at in atoms]
    Zv = [at[0] for at in atoms]

    # 1) real MBIS weights (partition of unity).
    w, N, zeta = mbis_weights(rho, X, Y, Z, dV, R, Zv)
    print(f"cube = {a.cube}")
    print(f"grid={n.tolist()}  nat={len(R)}  Ne={Ne:.4f}")
    print("MBIS populations N_A =", np.array2string(N, precision=5))
    print("MBIS zeta_A          =", np.array2string(zeta, precision=4))

    # 2) small orthonormal plane-wave basis + projected constraint matrices.
    Phi, ks, omega = build_basis(origin, dv, n, a.nsmall)
    nsmall = Phi.shape[0]
    kinetic = np.zeros(nsmall)
    for idx, k in enumerate(ks):
        k2 = np.dot(k, k)
        kinetic[1 + 2 * idx] = 0.5 * k2
        kinetic[2 + 2 * idx] = 0.5 * k2

    # model local potential: softened Coulomb from the pseudo charges.
    V = np.zeros_like(X)
    for A in range(len(R)):
        ra = np.sqrt((X - R[A][0]) ** 2 + (Y - R[A][1]) ** 2
                     + (Z - R[A][2]) ** 2 + 0.5 ** 2)
        V += -Zv[A] / ra
    H = np.diag(kinetic) + dV * (Phi * V) @ Phi.T
    H = 0.5 * (H + H.T)

    Ws = [dV * (Phi * w[A]) @ Phi.T for A in range(len(R))]
    Ws = [0.5 * (W + W.T) for W in Ws]

    # 3) structural checks: partition of unity and real Gram conditioning.
    sumW = sum(Ws)
    err_pou = np.linalg.norm(sumW - np.eye(nsmall)) / np.sqrt(nsmall)
    M = np.array([[np.sum(Wi * Wj) for Wj in Ws] for Wi in Ws])
    Mc = M if M.shape[0] == M.shape[1] else M
    evals = np.linalg.eigvalsh(Mc)
    condM = evals[-1] / max(evals[0], 1e-300)
    print(f"small basis: n={nsmall}  k-modes={len(ks)}  Omega={omega:.3f} Bohr^3")
    print(f"partition-of-unity ||sum_A W_A - I||_F/sqrt(n) = {err_pou:.2e}")
    print(f"real Gram M=Tr(W_A W_B): eigenvalues={np.array2string(evals, precision=3)}"
          f"  cond={condM:.3f}")

    # 4) model constrained problem: p occupied spin-orbitals, targets from a
    #    known fixed-multiplier solution (sum rule sum_A b_A = Tr(Y) automatic).
    p = int(round(Ne))
    p = min(p, nsmall - 2)
    mu_ref = np.zeros(len(R))
    mu_ref[0] = 0.6
    mu_ref[-1] = -0.6
    prob0 = Problem(H, Ws, np.zeros(len(R)), p, a.U)
    Yref = fixed_point_projector(prob0, mu_ref)
    b = prob0.Q(Yref)
    prob = Problem(H, Ws, b, p, a.U)
    print(f"model: n={nsmall} p={p} m={len(R)} U={a.U}  "
          f"sum_A b_A={b.sum():.4f} (Tr Y={np.trace(Yref):.4f})")
    print(f"targets b_A = {np.array2string(b, precision=4)}")

    d = dassp(prob, beta=a.beta, maxit=a.maxit)
    t = two_level(prob)
    fref = prob.f(Yref)
    print(f"\n== real MBIS W (O3), DASSP beta={a.beta} vs two-level ==")
    print(f"  {'scheme':<12} {'iters':>6} {'eigh':>7} {'feas':>10} {'align':>10} "
          f"{'r1':>10} {'gap_min':>9} {'f-fref':>11} {'conv':>5}")
    for name, r, ne, gp in (("DASSP", d, d["iters"], d["gap_min"]),
                            ("two-level", t, t["inner_total"], np.nan)):
        print(f"  {name:<12} {r['iters']:>6d} {ne:>7d} {r['feas']:>10.2e} "
              f"{r['align']:>10.2e} {r['r1']:>10.2e} {gp:>9.2e} "
              f"{r['f'] - fref:>11.2e} {str(r['converged']):>5}")

    # Sum-rule gauge: sum_A W_A = I => adding a constant to every multiplier
    # leaves the eigenvectors of F invariant, so mu is fixed only up to a
    # common shift.  Compare the differences (gauge-invariant part).
    def centered(v):
        v = np.asarray(v, dtype=float)
        return v - v.mean()

    print("\n  multiplier gauge (sum_A W_A = I => common shift is free):")
    print(f"    mu_ref (centered)  = {np.array2string(centered(mu_ref), precision=4)}")
    print(f"    DASSP  (centered)  = {np.array2string(centered(d['mu']), precision=4)}")
    print(f"    two-lv (centered)  = {np.array2string(centered(t['mu']), precision=4)}")
    print(f"    two-lv raw shift   = {t['mu'].mean() - mu_ref.mean():+.4f}")


if __name__ == "__main__":
    main()
