#!/usr/bin/env python3
"""MBIS polarization decomposition for ABACUS charge cubes.

Partitions a real-space charge density into MBIS atomic basins w_A(r) and
decomposes the dipole

    D = sum_A (Z_A - N_A) R_A - sum_A p_A ,   p_A = int w_A rho (r - R_A)

into a monopole term (charge x position) and a basin term (intra-atomic
electronic dipole), per atom.  The partition identity is checked against an
independent D_direct = sum Z R - int rho r.

Periodicity: pass --images >= 1 for a periodic cell.  Then the MBIS pro-density
distances and the basin-dipole displacement (r - R_A) use the periodic
minimum image (nearest lattice image).  With --images 0 (default) positions are
used directly (isolated molecules / large vacuum boxes).  For a periodic cell the
absolute cell dipole is only defined modulo the lattice (Berry phase); compare
neutral-molecule sums, not the raw cell total.

Usage:
    python3 tools/mbis_polarization.py CUBE [--images {0,1}] [--json OUT.json] [--unit debye]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mbis_prototype import read_cube, coords  # noqa: E402

DEBYE_PER_EBOHR = 2.541746


def _atom_geometry(Ri, X, Y, Z, images, cell, inv_cell, origin):
    """Return (r, disp): distance to atom i and the displacement vector (r - R_i).

    For images >= 1 the displacement is the periodic minimum image (wrapped into
    the nearest cell), so r = |disp| is the nearest-image distance.  For
    images == 0 it is the direct displacement.
    """
    if images >= 1:
        G = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)  # Cartesian grid
        F = (G - origin) @ inv_cell                             # grid fractional
        Rf = (Ri - origin) @ inv_cell                           # atom fractional
        dfrac = F - Rf
        dfrac -= np.floor(dfrac + 0.5)                          # wrap to [-0.5, 0.5)
        dvec = (dfrac @ cell).reshape(X.shape + (3,))
    else:
        dvec = np.stack([X - Ri[0], Y - Ri[1], Z - Ri[2]], axis=-1)
    return np.linalg.norm(dvec, axis=-1), dvec


def _pro(Ni, zi, r):
    return Ni * zi ** 3 / (8.0 * np.pi) * np.exp(-zi * r)


def mbis_partition(rho, R, Zv, X, Y, Z, dV, damp=0.5, maxit=300, tol=1e-8,
                   symmetrize=False, images=0, cell=None, origin=None,
                   unwrap=False):
    """Run the MBIS fixed point and return the polarization decomposition."""
    R = [np.asarray(x, dtype=float) for x in R]
    Zv = [float(z) for z in Zv]
    nat = len(R)
    origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    # Per-atom geometry (distance and displacement) is constant across the MBIS
    # iterations, so precompute it once (also enables the periodic minimum image).
    inv_cell = np.linalg.inv(cell) if (images >= 1 and cell is not None) else None
    rlist, displist = [], []
    for i in range(nat):
        rr, dv = _atom_geometry(R[i], X, Y, Z, images, cell, inv_cell, origin)
        rlist.append(rr)
        displist.append(dv)

    N = list(Zv)
    zeta = [1.5] * nat
    dN = float("inf")
    iters = 0
    for iters in range(1, maxit + 1):
        pro = [_pro(N[i], zeta[i], rlist[i]) for i in range(nat)]
        S = sum(pro)
        Nn, zn = [], []
        for i in range(nat):
            w = np.where(S > 1e-30, pro[i] / S, 0.0)
            rhoA = w * rho
            Ni = rhoA.sum() * dV
            mr = (rlist[i] * rhoA).sum() * dV
            Nn.append(Ni)
            zn.append(3.0 * Ni / mr if (Ni > 1e-12 and mr > 1e-12) else zeta[i])
        if symmetrize:
            groups = {}
            for i, z in enumerate(Zv):
                groups.setdefault(z, []).append(i)
            for idx in groups.values():
                nm = sum(Nn[i] for i in idx) / len(idx)
                zm = sum(zn[i] for i in idx) / len(idx)
                for i in idx:
                    Nn[i], zn[i] = nm, zm
        dN = max(abs(Nn[i] - N[i]) for i in range(nat))
        N = [(1.0 - damp) * N[i] + damp * Nn[i] for i in range(nat)]
        zeta = [(1.0 - damp) * zeta[i] + damp * zn[i] for i in range(nat)]
        if dN < tol:
            break

    pro = [_pro(N[i], zeta[i], rlist[i]) for i in range(nat)]
    S = sum(pro)
    valid = S > 1e-30
    sum_w = np.zeros_like(S)
    # Unwrap atoms into a common image (nearest to atom 0) so the molecular
    # dipole is translation-invariant for a single-molecule periodic cube.
    # p_A is min-image invariant, so only the q_A*R_A monopole part needs it.
    Rpos = list(R)
    if unwrap and images >= 1 and cell is not None:
        R0 = R[0]
        Rpos = []
        for i in range(nat):
            fi = np.linalg.solve(cell.T, R[i] - R0)   # fractional displacement
            fi -= np.round(fi)
            Rpos.append(R0 + cell.T @ fi)
    Nfin, p, D_atoms = [], [], []
    for i in range(nat):
        w = np.where(valid, pro[i] / S, 0.0)
        sum_w += w
        rhoA = w * rho
        Ni = rhoA.sum() * dV
        Nfin.append(Ni)
        dvec = displist[i]
        pi = dV * np.array([(dvec[..., 0] * rhoA).sum(),
                            (dvec[..., 1] * rhoA).sum(),
                            (dvec[..., 2] * rhoA).sum()])
        p.append(pi)
        D_atoms.append((Zv[i] - Ni) * Rpos[i] - pi)
    pou = float(np.max(np.abs(sum_w[valid] - 1.0))) if np.any(valid) else 0.0
    unassigned = float(rho[~valid].sum() * dV) if np.any(~valid) else 0.0
    nelec = float(rho.sum() * dV)
    D_part = sum(D_atoms, np.zeros(3))
    D_direct = np.zeros(3)
    for i in range(nat):
        D_direct += Zv[i] * R[i]
    D_direct -= dV * np.array([(rho * X).sum(), (rho * Y).sum(),
                               (rho * Z).sum()])
    return {
        "N": np.asarray(Nfin), "zeta": np.asarray(zeta), "p": p,
        "D_atoms": D_atoms, "D_part": D_part, "D_direct": D_direct,
        "identity_residual": float(np.linalg.norm(D_part - D_direct)),
        "pou_maxdev": pou, "unassigned_electrons": unassigned,
        "sum_N": float(sum(Nfin)), "nelec": nelec, "iterations": iters,
        "dN": float(dN), "images": images, "R_report": Rpos,
    }


def _fmt_vec(v):
    return "[" + " ".join("%+.6e" % x for x in v) + "]"


def build_report(cube, dv, n, part, Zv, volume, unit, images):
    scale = DEBYE_PER_EBOHR if unit == "debye" else 1.0
    unit_label = "Debye" if unit == "debye" else "e*bohr"
    D = part["D_part"]
    lines = []
    lines.append("cube          = %s" % cube)
    lines.append("grid          = %s  dV=%.6e Bohr^3  iters<=%d"
                 % (list(map(int, n)), dv, part["iterations"]))
    closure = part["sum_N"] + part["unassigned_electrons"] - part["nelec"]
    lines.append("N_elec(cube)  = %.6f   sum_A N_A = %.6f   diff = %+.2e"
                 % (part["nelec"], part["sum_N"], closure))
    lines.append("POU  max|sum_A w_A - 1| = %.2e   unassigned_e = %.2e"
                 % (part["pou_maxdev"], part["unassigned_electrons"]))
    frame = ("periodic minimum-image frame (images>=1)" if images >= 1
             else "non-periodic molecular frame")
    lines.append("volume        = %.6f Bohr^3   (%s)" % (volume, frame))
    lines.append("")
    lines.append("%4s %6s %12s %12s %10s %40s %40s %12s %12s"
                 % ("iat", "Zv", "N_A", "q_A", "|R|", "p_a(x,y,z)",
                    "D_a(x,y,z)", "|D_A|", "|P_A|"))
    Rrep = part["R_report"]
    for i in range(len(Rrep)):
        q = Zv[i] - part["N"][i]
        Da = part["D_atoms"][i]
        Pa = Da / volume
        lines.append(
            "%4d %6.2f %12.6f %12.6f %10.4f [%+.4e %+.4e %+.4e] "
            "[%+.4e %+.4e %+.4e] %12.4e %12.4e"
            % (i, Zv[i], part["N"][i], q, np.linalg.norm(Rrep[i]),
               part["p"][i][0] * scale, part["p"][i][1] * scale,
               part["p"][i][2] * scale,
               Da[0] * scale, Da[1] * scale, Da[2] * scale,
               np.linalg.norm(Da) * scale, np.linalg.norm(Pa)))
    lines.append("")
    lines.append("  total D_part   = %s" % _fmt_vec(D * scale))
    lines.append("  total D_direct = %s" % _fmt_vec(part["D_direct"] * scale))
    lines.append("  |D| = %.6e %s = %.6f Debye"
                 % (np.linalg.norm(D) * scale, unit_label,
                    np.linalg.norm(D) * DEBYE_PER_EBOHR))
    lines.append("  identity residual = %.2e" % part["identity_residual"]
                 + "   (e*bohr)")
    if images >= 1:
        lines.append("  note: periodic cell; D_part-vs-D_direct difference is the "
                     "Berry/lattice phase. Compare neutral-molecule sums, not |D_cell|.")
    lines.append("  total P = D/Omega = %s e/bohr^2"
                 % _fmt_vec(D / volume))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="MBIS polarization decomposition")
    ap.add_argument("cube")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--images", type=int, default=0,
                    help="0=direct (non-periodic); >=1=periodic minimum image")
    ap.add_argument("--unwrap", action="store_true",
                    help="unwrap atoms to a common image (single-molecule cubes) so the molecular dipole is translation-invariant")
    ap.add_argument("--maxit", type=int, default=300)
    ap.add_argument("--damp", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--symmetrize", action="store_true")
    ap.add_argument("--unit", choices=("ebohr", "debye"), default="ebohr")
    a = ap.parse_args(argv)

    if not os.path.isfile(a.cube):
        print("error: cube not found: %s" % a.cube, file=sys.stderr)
        return 1
    try:
        origin, dv_cell, n, atoms, rho = read_cube(a.cube)
    except (OSError, ValueError, IndexError) as exc:
        print("error: failed to parse cube %s: %s" % (a.cube, exc),
              file=sys.stderr)
        return 1
    R = [at[1] for at in atoms]
    Zv = [at[0] for at in atoms]
    dV = abs(float(np.linalg.det(dv_cell)))
    volume = dV * float(np.prod(n))
    X, Y, Z = coords(origin, dv_cell, n)
    # Cell lattice vectors (rows) = N_i * voxel_i; only used for --images >= 1.
    cell = np.asarray(n, dtype=float)[:, None] * dv_cell if a.images >= 1 else None
    part = mbis_partition(rho, R, Zv, X, Y, Z, dV, damp=a.damp,
                          maxit=a.maxit, tol=a.tol, symmetrize=a.symmetrize,
                          images=a.images, cell=cell, origin=origin, unwrap=a.unwrap)
    print(build_report(a.cube, dV, n, part, Zv, volume, a.unit, a.images))

    warnings = []
    if abs(part["nelec"] - sum(Zv)) > 1e-4:
        warnings.append("|N_elec - sum Zv| = %.2e (charged cell or "
                        "truncated density)" % abs(part["nelec"] - sum(Zv)))
    if abs(sum(Zv) - part["nelec"]) > 1e-4:
        warnings.append("non-neutral cell: the absolute dipole depends on "
                        "the origin; compare differences")
    if part["pou_maxdev"] > 1e-6:
        warnings.append("POU deviation %.2e: basin assignment unreliable"
                        % part["pou_maxdev"])
    if part["unassigned_electrons"] > 1e-6 * max(part["nelec"], 1.0):
        warnings.append("unassigned electrons %.2e"
                        % part["unassigned_electrons"])
    if part["dN"] >= a.tol and part["iterations"] >= a.maxit:
        warnings.append("MBIS fixed point not converged in %d iters "
                        "(last dN=%.2e)" % (a.maxit, part["dN"]))
    for w in warnings:
        print("warning: %s" % w, file=sys.stderr)

    if a.json_out:
        payload = {
            "cube": a.cube,
            "units": {"dipole": "e*bohr", "polarization": "e/bohr^2"},
            "images": int(a.images), "unwrap": bool(a.unwrap),
            "grid": [int(x) for x in n], "dv": dV, "volume": volume,
            "nelec": part["nelec"], "sum_N": part["sum_N"],
            "sum_N_minus_nelec": part["sum_N"] - part["nelec"],
            "pou_maxdev": part["pou_maxdev"],
            "unassigned_electrons": part["unassigned_electrons"],
            "identity_residual": part["identity_residual"],
            "iterations": part["iterations"],
            "atoms": [{
                "index": i, "z_valence": float(Zv[i]),
                "N": float(part["N"][i]), "q": float(Zv[i] - part["N"][i]),
                "position": [float(x) for x in R[i]],
                "p_basin": [float(x) for x in part["p"][i]],
                "D": [float(x) for x in part["D_atoms"][i]],
                "P": [float(x) for x in (part["D_atoms"][i] / volume)],
                "D_debye": [float(x * DEBYE_PER_EBOHR)
                            for x in part["D_atoms"][i]],
            } for i in range(len(R))],
            "total": {
                "D": [float(x) for x in part["D_part"]],
                "D_debye": [float(x * DEBYE_PER_EBOHR)
                            for x in part["D_part"]],
                "P": [float(x) for x in (part["D_part"] / volume)],
                "D_direct": [float(x) for x in part["D_direct"]],
            },
        }
        with open(a.json_out, "w") as f:
            json.dump(payload, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
