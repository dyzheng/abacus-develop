#!/usr/bin/env python3
"""MBIS constrained-DFT exploration: DASSP single-loop prototype (M0).

Standalone, dependency-free (numpy only) reproduction of the DASSP damped
subspace-splitting ADMM of Su, Hu, Liu, Hu (arXiv:2608.05682) on a nonlinear
Kohn-Sham-like matrix model, compared against the *current* two-level
structure used by the MBIS constraint loop (inner SCF + outer multiplier).

Model (n basis functions, p occupied, m linear constraints):

    min   f(Y),  Y = X X^T,  X in St(n,p),  Tr(W_a Y) = b_a
    f(Y) = 0.5 Tr(H Y) + 0.5 U sum_i Y_ii^2        (on-site KS-like term)
    grad f(Y) = H + U diag(Y)                       (density-dependent Fock)

This isolates the algorithmic question (single-loop vs two-level, exact
feasibility, gap sensitivity) from any specific grid/basis build.  The current
ABACUS MBIS loop is the "two-level" reference: for each multiplier mu, an inner
SCF solves Y = projector_p(H + U diag(Y) + sum mu_a W_a); an outer secant /
Newton then drives Tr(W_a Y) -> b_a.

Targets are built from a *known* fixed-multiplier solution mu_ref, so the
constrained problem is feasible by construction, has a KKT point with multiplier
mu_ref, and both schemes can be checked against the same reference.

DASSP (single loop, per iteration k):
    A_k      = Y_k + ((1-delta)/beta) Lambda_k
    X_{k+1}  = principal p-subspace of A_k                  (X step)
    G_k      = grad f(Y_k) + (1-delta) Lambda_k
               + beta (Y_k - X_{k+1} X_{k+1}^T)
    Ghat_k   = Proj_{T_Y}(G_k) = G_k + sum_a muhat_a W_a,
               M muhat = -c,  M_ab = Tr(W_a W_b),  c_a = Tr(W_a G_k)
    Y_{k+1}  = Y_k - eta_k Ghat_k                           (Y step, clipped ABB)
    Lambda   = (1-delta) Lambda_k + tau beta (Y_{k+1}-X_{k+1}X_{k+1}^T)

Reported per run: feasibility r2 = max_a |Tr(W_a Y)-b_a| (DASSP maintains it
exactly), alignment r_align = ||Y - XX^T||_F, and the KKT residual
r1 = ||(I-P) F X||_F with F = grad f(Y) + sum mu_a W_a.  The two-level run
reports the same quantities at its final (mu, Y).

Usage:
    python3 tools/mbis_dassp_explore.py            # gap sweep + two-level table
    python3 tools/mbis_dassp_explore.py --quick    # single hard case
"""
import argparse

import numpy as np


# --------------------------------------------------------------------------- #
# Linear-algebra helpers
# --------------------------------------------------------------------------- #
def principal_subspace(A, p):
    """Orthonormal basis of the p largest eigenvectors of symmetric A."""
    _, V = np.linalg.eigh(A)
    return V[:, A.shape[0] - p:]


def fixed_point_projector(prob, mu, mixing=0.35, maxit=4000, tol=1e-12,
                          return_iters=False):
    """Y = projector_p(H + U diag(Y) + sum mu_a W_a) by density mixing."""
    F0 = prob.H + sum(mu[a] * prob.Ws[a] for a in range(prob.m))
    X = principal_subspace(F0, prob.p)
    P = X @ X.T
    for it in range(maxit):
        F = prob.grad(P) + sum(mu[a] * prob.Ws[a] for a in range(prob.m))
        Xn = principal_subspace(F, prob.p)
        Pn = Xn @ Xn.T
        diff = np.linalg.norm(Pn - P) / prob.n
        P = (1.0 - mixing) * P + mixing * Pn
        if diff < tol:
            return (P, it + 1) if return_iters else P
    return (P, maxit) if return_iters else P


# --------------------------------------------------------------------------- #
# Problem construction
# --------------------------------------------------------------------------- #
class Problem:
    """Matrix constrained-DFT model (see module docstring)."""

    def __init__(self, H, Ws, b, p, U):
        self.H = H
        self.Ws = Ws
        self.b = b
        self.p = p
        self.U = U
        self.n = H.shape[0]
        self.m = len(Ws)

    def f(self, Y):
        return 0.5 * np.sum(self.H * Y) + 0.5 * self.U * np.sum(np.diag(Y) ** 2)

    def grad(self, Y):
        return self.H + self.U * np.diag(np.diag(Y))

    def Q(self, Y):
        return np.array([np.sum(W * Y) for W in self.Ws])

    def gram(self):
        return np.array([[np.sum(Wi * Wj) for Wj in self.Ws] for Wi in self.Ws])


def _orth(rng, n):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q


def make_problem(n=12, p=4, m=2, gap=1e-3, U=0.5, overlap=0.0, seed=0,
                 mu_ref=None):
    """Build a feasible problem with a tunable gap at the p/p+1 boundary.

    overlap in [0,1) makes two constraint directions nearly parallel (a LICQ /
    near-singular Gram-M stress); 0 keeps them independent.
    """
    rng = np.random.default_rng(seed)
    Q = _orth(rng, n)
    ev = np.zeros(n)
    ev[:p] = np.arange(p)                       # occupied block, unit spacing
    ev[p] = (p - 1) + max(gap, 1e-12)           # first virtual: tunable gap
    ev[p + 1:] = ev[p] + np.arange(1, n - p) * 0.7
    H = Q @ np.diag(ev) @ Q.T
    H = 0.5 * (H + H.T)

    # Constraint directions couple to the near-gap pair (columns p-1, p), the
    # subspace where the two-level inner SCF is ill-conditioned.
    c = np.empty((m, n))
    c[0] = Q[:, p - 1] + 0.15 * rng.standard_normal(n)
    if m > 1:
        c[1] = Q[:, p] + 0.15 * rng.standard_normal(n)
        c[1] = overlap * c[0] + np.sqrt(max(1.0 - overlap ** 2, 0.0)) * c[1]
    for j in range(2, m):
        c[j] = rng.standard_normal(n)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    Ws = [np.outer(c[a], c[a]) for a in range(m)]

    if mu_ref is None:
        mu_ref = np.zeros(m)
        mu_ref[0] = 1.0
        if m > 1:
            mu_ref[1] = -1.0
        for j in range(2, m):
            mu_ref[j] = 0.5 * (-1) ** j
    mu_ref = np.asarray(mu_ref, dtype=float)

    # Ground truth: the fixed-multiplier solution; its constraint values are the
    # targets, and mu_ref is the associated KKT multiplier.
    prob0 = Problem(H, Ws, np.zeros(m), p, U)
    Yref = fixed_point_projector(prob0, mu_ref)
    b = prob0.Q(Yref)
    return Problem(H, Ws, b, p, U), Yref, mu_ref


def solve_gram(M, rhs, rcond=0.0):
    """Solve M mu = rhs.

    rcond == 0 keeps the exact solve (lstsq only if M is numerically singular).
    rcond > 0 is a rank-revealing truncated solve: singular values below
    rcond*sigma_max are dropped, which is the correct projection when the
    fragments overlap enough that their constraint directions are nearly
    linearly dependent (LICQ failure).  The dropped directions are exactly the
    ones that cannot be independently controlled.
    """
    if rcond > 0.0:
        return np.linalg.lstsq(M, rhs, rcond=rcond)[0], np.array([])
    try:
        return np.linalg.solve(M, rhs), np.array([])
    except np.linalg.LinAlgError:
        # Branch: numerically singular Gram -> minimum-norm least squares.
        return np.linalg.lstsq(M, rhs, rcond=None)[0], np.array([])


def project_affine(Y, prob, rcond=0.0):
    """Euclidean projection onto {Tr(W_a Y)=b_a} in the W-span direction."""
    c = prob.Q(Y)
    M = prob.gram()
    rhs = prob.b - c
    muhat, _ = solve_gram(M, rhs, rcond)
    out = Y.copy()
    for a, W in enumerate(prob.Ws):
        out = out + muhat[a] * W
    return out


# --------------------------------------------------------------------------- #
# KKT residual (least-squares multiplier consistent with the subspace X)
# --------------------------------------------------------------------------- #
def kkt_residual(prob, Y, X):
    P = X @ X.T
    I = np.eye(prob.n)
    F = prob.grad(Y)
    lhs = (I - P) @ F @ X
    cols = [((I - P) @ W @ X).ravel() for W in prob.Ws]
    Amat = np.column_stack(cols)
    mu, *_ = np.linalg.lstsq(Amat, -lhs.ravel(), rcond=None)
    res = lhs + sum(mu[a] * (I - P) @ prob.Ws[a] @ X for a in range(prob.m))
    return np.linalg.norm(res), mu


# --------------------------------------------------------------------------- #
# DASSP single loop
# --------------------------------------------------------------------------- #
def dassp(prob, beta=20.0, delta=1e-10, tau=0.2, maxit=5000,
          tol_feas=1e-8, tol_align=1e-8, eta_min=1e-6, eta_max=10.0,
          proj_rcond=0.0, verbose=False):
    n, p = prob.n, prob.p
    Y = project_affine(fixed_point_projector(prob, np.zeros(prob.m)), prob,
                       proj_rcond)
    Lam = np.zeros((n, n))

    eta = 1.0 / beta
    bb_toggle = True
    Y_prev = None
    ghat_prev = None
    align = np.inf
    res = {"iters": maxit, "feas": np.inf, "align": np.inf, "r1": np.inf,
           "mu": np.zeros(prob.m), "f": np.inf, "converged": False,
           "gap_min": np.inf, "gap_last": np.inf}

    M = prob.gram()
    for k in range(maxit):
        # X step: principal p-subspace of the ADMM variable A (f enters only
        # through the Y step, so this is a pure diagonalization).  The p/p+1
        # eigenvalue gap of A is the A2 quantity of the DASSP theorem.
        A = Y + ((1.0 - delta) / beta) * Lam
        aev, aV = np.linalg.eigh(A)
        X = aV[:, n - p:]
        P = X @ X.T
        align = np.linalg.norm(Y - P)
        gap = aev[n - p] - aev[n - p - 1] if p < n else np.inf
        res["gap_min"] = min(res["gap_min"], gap)
        res["gap_last"] = gap

        # Y step: projected gradient of the augmented Lagrangian.
        G = prob.grad(Y) + (1.0 - delta) * Lam + beta * (Y - P)
        c = np.array([np.sum(W * G) for W in prob.Ws])
        muhat, _ = solve_gram(M, -c, proj_rcond)
        Ghat = G + sum(muhat[a] * prob.Ws[a] for a in range(prob.m))

        # Clipped alternate Barzilai-Borwein step (paper default).
        if Y_prev is not None and ghat_prev is not None:
            s = Y - Y_prev
            yv = Ghat - ghat_prev
            sy = float(np.sum(s * yv))
            ss = float(np.sum(s * s))
            yy = float(np.sum(yv * yv))
            if sy > 1e-14 and ss > 0.0 and yy > 0.0:
                eta = ss / sy if bb_toggle else sy / yy
                bb_toggle = not bb_toggle
            # Branch: nonpositive curvature -> keep previous eta.
            eta = float(np.clip(eta, eta_min, eta_max))

        Y_prev = Y.copy()
        ghat_prev = Ghat.copy()
        Y = Y - eta * Ghat
        # exact feasibility (roundoff guard; rank-revealing when requested)
        Y = project_affine(Y, prob, proj_rcond)

        Lam = (1.0 - delta) * Lam + tau * beta * (Y - P)

        feas = np.max(np.abs(prob.Q(Y) - prob.b))
        if verbose and (k % 100 == 0):
            print(f"  dassp k={k:4d} align={align:.2e} feas={feas:.2e} "
                  f"eta={eta:.2e} f={prob.f(Y):.8f}")
        if align < tol_align and feas < tol_feas:
            r1, mu = kkt_residual(prob, Y, X)
            res.update(iters=k + 1, feas=feas, align=align, r1=r1, mu=mu,
                       f=prob.f(Y), converged=True)
            return res

    r1, mu = kkt_residual(prob, Y, X)
    res.update(iters=maxit, feas=np.max(np.abs(prob.Q(Y) - prob.b)),
               align=align, r1=r1, mu=mu, f=prob.f(Y), converged=False)
    return res


# --------------------------------------------------------------------------- #
# Two-level reference (current MBIS loop structure)
# --------------------------------------------------------------------------- #
def two_level(prob, max_outer=200, max_inner=4000, tol=1e-8, step_cap=2.0,
              fd_step=1e-5, alpha=1.0):
    mu = np.zeros(prob.m)
    res = {"iters": max_outer, "feas": np.inf, "align": 0.0, "r1": np.inf,
           "mu": mu, "f": np.inf, "converged": False, "inner_total": 0}
    inner_total = 0
    for it in range(max_outer):
        Y, ni = fixed_point_projector(prob, mu, maxit=max_inner,
                                      return_iters=True)
        inner_total += ni
        Q = prob.Q(Y)
        r = Q - prob.b
        feas = np.max(np.abs(r))
        if feas < tol:
            X = principal_subspace(prob.grad(Y) + sum(mu[a] * prob.Ws[a]
                                  for a in range(prob.m)), prob.p)
            r1, _ = kkt_residual(prob, Y, X)
            res.update(iters=it + 1, feas=feas, r1=r1, mu=mu.copy(),
                       f=prob.f(Y), converged=True, inner_total=inner_total)
            return res
        # Finite-difference Jacobian dQ/dmu (m small).
        J = np.zeros((prob.m, prob.m))
        for bb in range(prob.m):
            mup = mu.copy()
            mup[bb] += fd_step
            Yp, nip = fixed_point_projector(prob, mup, maxit=max_inner,
                                            return_iters=True)
            inner_total += nip
            J[:, bb] = (prob.Q(Yp) - Q) / fd_step
        try:
            dmu = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            # Branch: ill-conditioned response -> damped least squares step.
            dmu = np.linalg.lstsq(J, -r, rcond=None)[0]
        # Branch: cap the multiplier move (trust-region surrogate).
        if np.linalg.norm(dmu) > step_cap:
            dmu = dmu / np.linalg.norm(dmu) * step_cap
        mu = mu + alpha * dmu
    Y, _ = fixed_point_projector(prob, mu, maxit=max_inner, return_iters=True)
    res.update(iters=max_outer, feas=np.max(np.abs(prob.Q(Y) - prob.b)),
               mu=mu.copy(), f=prob.f(Y), inner_total=inner_total)
    return res


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_case(prob, Yref, mu_ref, label, inner_cap=4000):
    d = dassp(prob)
    t = two_level(prob, max_inner=inner_cap)
    fref = prob.f(Yref)
    # Fair cost proxy: one n x n symmetric diagonalization per DASSP iteration,
    # vs. one per inner-SCF sweep (incl. the FD-Jacobian probe solves).
    eigh_d = d["iters"]
    eigh_t = t["inner_total"]
    print(f"\n== {label} ==   (reference f={fref:.8f}, mu_ref="
          f"{np.array2string(mu_ref, precision=3)})")
    print(f"  {'scheme':<12} {'iters':>6} {'eigh':>7} {'feas':>10} {'align':>10} "
          f"{'r1':>10} {'f-fref':>12} {'conv':>5}")
    for name, r, ne in (("DASSP", d, eigh_d), ("two-level", t, eigh_t)):
        print(f"  {name:<12} {r['iters']:>6d} {ne:>7d} {r['feas']:>10.2e} "
              f"{r['align']:>10.2e} {r['r1']:>10.2e} {r['f'] - fref:>12.2e} "
              f"{str(r['converged']):>5}")
    # Branch: guard the ratio against a zero-iteration endpoint.
    if eigh_d > 0:
        print(f"  eigensolve ratio (two-level / DASSP) = {eigh_t / eigh_d:.2f}x")
    print(f"  DASSP mu       = {np.array2string(d['mu'], precision=4)}")
    print(f"  two-level mu   = {np.array2string(t['mu'], precision=4)}")
    return d, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stress", action="store_true",
                    help="cap the per-mu inner SCF budget (scf_nmax surrogate)")
    args = ap.parse_args()

    print("DASSP vs two-level, nonlinear on-site model "
          "(U=0.5, n=12, p=4, targets from a fixed-multiplier solution)")
    # Branch: single hard case for quick smoke runs.
    if args.quick:
        prob, Yref, mref = make_problem(gap=1e-6)
        run_case(prob, Yref, mref, "gap=1e-6")
        prob, Yref, mref = make_problem(gap=1e-6, overlap=0.95)
        run_case(prob, Yref, mref, "gap=1e-6, LICQ overlap=0.95")
        return
    # Branch: finite per-mu SCF budget (scf_nmax surrogate) stress mode.
    if args.stress:
        # The real MBIS loop gives each multiplier a finite SCF budget; sweep it
        # and watch how the two-level scheme degrades while DASSP (one
        # diagonalization per step, no converged inner SCF) is unaffected.
        for gap in (1e-3, 1e-6):
            prob, Yref, mref = make_problem(gap=gap)
            for cap in (10, 20, 40):
                run_case(prob, Yref, mref,
                         f"gap={gap:g}, inner_cap={cap}", inner_cap=cap)
        return

    for gap in (1e-1, 1e-3, 1e-6, 1e-9):
        prob, Yref, mref = make_problem(gap=gap)
        run_case(prob, Yref, mref, f"gap={gap:g}")
    print("\n-- LICQ stress (near-parallel constraint directions, gap=1e-6) --")
    for ov in (0.0, 0.9, 0.99):
        prob, Yref, mref = make_problem(gap=1e-6, overlap=ov)
        run_case(prob, Yref, mref, f"overlap={ov:g}")


if __name__ == "__main__":
    main()
