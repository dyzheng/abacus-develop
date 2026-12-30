"""Check the ten static DA and EX benchmark outputs produced by dassp_profiles.py.

    python3 tools/dassp_check.py runs/da_12 runs/ex_12 --csv checked.csv

A solver update and a native SCF iteration are different counts. EX also
evaluates physical densities between updates. The final SCF writes back the
accepted state, so its nearly zero charge change is not the convergence test.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys


def require(condition, message):
    # These are data checks and must stay active under python -O.
    if not condition:
        raise ValueError(message)


def below(value, limit, name):
    require(0 <= value < limit, f"{name} = {value:g}, expected [0, {limit:g})")


def rows(path, width, header=False):
    lines = path.read_text(encoding="utf-8").splitlines()
    # Only the ensemble and occupation tables have a header.
    if header:
        require(lines and len(lines[0].split()) == width, f"bad {path.name} header")
        lines = lines[1:]
    data = [list(map(float, line.split())) for line in lines]
    require(data and all(len(r) == width and all(map(math.isfinite, r)) for r in data),
            f"empty, truncated or nonfinite {path.name}")
    return data


def settings(path):
    pairs = [s.split("#", 1)[0].split(None, 1) for s in path.read_text(encoding="utf-8").splitlines()]
    return {p[0]: p[1].strip() for p in pairs if len(p) == 2}


def number(log, label):
    match = re.search(re.escape(label) + r"\s*=\s*(\S+)", log)
    require(match, f"missing {label} in SCF log")
    return float(match[1])


def magnetic_error(path, log, atoms, collinear):
    """Evaluate the two constrained Fe sites using native, final spin moments."""
    block = log.rsplit("Total Magnetism (uB)", 1)
    require(len(block) == 2, "missing final native moments")
    lines = block[1].splitlines()[2:2 + atoms]
    # Both Fe sites are last in the O-first FeO fixture.
    moments = [list(map(float, line.split()[-3:])) for line in lines[-2:]]
    targets = re.findall(r"\bmag(?:mom)?\s+(.+?)\s+sc\s+([01]\s+[01]\s+[01])",
                         (path / "STRU").read_text(encoding="utf-8"))
    require(len(targets) == len(moments) == 2, "expected two Fe targets and moments")
    errors = []
    for actual, (values, mask) in zip(moments, targets):
        target = list(map(float, values.split()))
        # A scalar mag is the signed z component in these fixtures.
        if len(target) == 1:
            target = [0., 0., target[0]]
        require(len(actual) == len(target) == 3 and all(map(math.isfinite, actual + target)),
                "bad native moment or target")
        enabled = [0, 0, 1] if collinear else map(int, mask.split())
        errors.extend(abs(a - b) for a, b, on in zip(actual, target, enabled) if on)
    return max(errors), len(errors)


def occupations(path, log, pw, collinear, count, partial):
    data = rows(path / "final_occupation.tsv", 6, header=True)
    # PW pairs the two collinear spin channels into one block. LCAO uses
    # the entire density matrix, including states beyond the SCF band count.
    n = number(log, "(NBANDS)" if pw else "(NLOCAL)") * (2 if collinear else 1)
    nk = 1 if count == 44 else 4
    require(n > 0 and n.is_integer() and len(data) == nk * n, "wrong occupation dimensions")
    for i, row in enumerate(data):
        require(tuple(row[:2]) == divmod(i, int(n)) and abs(row[2] - 1 / nk) < 1e-12,
                "incomplete or misweighted k-point block")
        require(all(-1e-12 <= f <= 1 + 1e-12 for f in row[3:]), "occupation outside [0,1]")
    for j in (3, 4, 5):
        below(abs(math.fsum(r[2] * r[j] for r in data) - count), 1e-9, "electron count error")
    require(sum(1e-6 < r[4] < 1 - 1e-6 for r in data) == partial, "fractional count mismatch")


def plane_waves(path, scf, count, refill, physical, ex, moment_limit):
    frames = rows(path / "external.tsv", len(refill))
    require([r[0] for r in frames] == list(range(1, scf - 1)), "PW frame indices")
    require(all(0 <= r[3] < 1e-8 and 0 <= r[4] < 1e-8 for r in frames), "PW frame consistency")
    last = frames[-1]
    below(last[1], 1e-6, "PW orbital residual")
    below(max(abs(a - b) for a, b in zip(last[5:], refill[5:])), 1e-8, "PW field mismatch")
    # EX stores the orbital residual again at the physical audit.
    if ex:
        below(abs(last[1] - physical[11]), 1e-12, "PW audit mismatch")
        below(physical[11], 1e-6, "PW physical residual")
    native, = rows(path / "native.tsv", 6)
    require(native[0] == scf - 1, "PW native writeback index")
    below(abs(native[1] - count), 1e-9, "PW native electron count error")
    below(native[2], 1e-9, "PW native orthogonality")
    below(native[3], 1e-8, "PW native density round trip")
    below(native[4], moment_limit, "PW native magnetic error")
    below(abs(native[5] - refill[2]), 1e-9, "PW native Fermi energy mismatch")
    return physical[11] if ex else last[1]


def physical_frame(path, history, refills, ex, scf):
    """Pair each EX physical evaluation with its preceding trial update."""
    indices = [r[0] for r in refills]
    require(indices == sorted(set(indices)) and indices[-1] == len(history), "refill step indices")
    for row in refills:
        require(row[0].is_integer() and row[0] >= 1, "invalid refill step")
        below(abs(row[1] - history[int(row[0]) - 1][8]), 1e-9, "refill chemical potential mismatch")
    # DA records the physical residuals directly in the update table.
    if not ex:
        require(scf == len(history) + 2 and all(r[1] == r[0] + 1 for r in history), "DA SCF indices")
        below(history[-1][10], 1e-8, "moment round trip")
        return history[-1]
    audits = rows(path / "EXaudit.tsv", 13)
    require([a[0] for a in audits] == indices, "EX audit and refill steps differ")
    require([a[12] for a in audits] == [0] * (len(audits) - 1) + [1], "EX physical audit failed")
    require(all(a[1] == history[int(a[0]) - 1][1] + 1 for a in audits), "misplaced EX audit")
    require(sorted(r[1] for r in history + audits) == list(range(2, scf)), "EX SCF indices")
    final = audits[-1]
    require(final[1] == scf - 1, "missing EX final physical audit")
    below(final[8], 1e-8, "EX physical density round trip")
    below(final[9], 1e-9, "EX axis projection error")
    below(final[10], 1e-9, "EX physical electron count error")
    return final


def check(path):
    path = Path(path)
    (status, wall, user, system), = rows(path / "exit", 4)
    require(status == 0 and min(wall, user, system) >= 0, "unsuccessful process")
    env = json.loads((path / "env.json").read_text(encoding="utf-8"))
    require(env["ABA_ENSEMBLE"] == "1" and env["ENS_EX"] in ("0", "5") and "ENS_FROZEN" not in env,
            "expected a DA or EX fractional-occupation run")
    ex = env["ENS_EX"] == "5"
    out = path / "OUT.autotest"
    inp = settings(out / "INPUT.info")
    require(inp["sc_lambda_strategy"] == "dassp" and inp["sc_mag_switch"] == "1", "wrong SCF strategy")
    pw, collinear = inp["basis_type"] == "pw", inp["nspin"] == "2"
    require(inp["basis_type"] in ("pw", "lcao") and inp["nspin"] in ("2", "4"),
            "unsupported benchmark basis or spin")
    log = (out / "running_scf.log").read_text(encoding="utf-8")
    require("#SCF IS CONVERGED#" in log and "SCF IS NOT CONVERGED" not in log, "SCF not converged")
    energy, = re.findall(r"!FINAL_ETOT_IS\s+(\S+)\s+eV", log)
    require(math.isfinite(float(energy)), "nonfinite final energy")
    steps = list(map(int, re.findall(r"#ELEC ITER#\s+(\d+)", log)))
    scf = len(steps)
    require(steps == list(range(1, scf + 1)) and 2 < scf <= int(inp["scf_nmax"]), "native SCF indices")
    count = number(log, "number of electrons")
    require(count in (32, 44), "unexpected electron count")
    magnetic, ncon = magnetic_error(path, log, 4 if count == 44 else 2, collinear)
    history = rows(path / "ensemble.tsv", 18 if ex else 18 + ncon, header=True)
    updates = len(history)
    require(all(r[0] == i and r[17] in (0, 1) for i, r in enumerate(history, 1)), "update indices or axis")
    require(all(a[1] < b[1] for a, b in zip(history, history[1:])), "unordered SCF steps")
    require(all(0 <= r[9] < 1e-9 and 0 <= r[12] < 1e-8 for r in history), "electron or density drift")
    require(bool(history[0][17]) == ("ENS_AXIS" in env)
            and all(a[17] >= b[17] for a, b in zip(history, history[1:])), "inconsistent spin-axis history")
    release = int(env.get("ENS_RELEASE", "0"))
    # The spinor PW profiles require five unrestricted updates at the end.
    if pw and not collinear:
        require(env.get("ENS_UNLOCK") == "1", "missing PW axis release")
        release = 5
    # The strict LCAO profile uses the configured continuation length.
    if release:
        require(0 < release < updates and any(r[17] for r in history[:-release])
                and not any(r[17] for r in history[-release:]), "axis still active or never released")
    # Check the actual final Hubbard strength after any ramp, including FeO.
    if inp["dft_plus_u"] == "1":
        target = float(inp["hubbard_u"].split()[-1])
        values = re.findall(r"\bU=([0-9.eE+-]+)eV", log)
        require(target == 5 and len(values) >= 5 and all(abs(float(u) - target) < 1e-9 for u in values[-5:]),
                "final Hubbard U is not 5 eV")
        # A ramped PW calculation must have reached the fixed-U phase before certification.
        if "ENS_URAMP" in env:
            end = int(env.get("ENS_HOLD", "140")) + 4 * int(env["ENS_URAMP"]) + 2
            require(scf - 1 > end, "physical audit precedes end of U ramp")
    refills = rows(path / "verify.tsv", 5 + ncon)
    frame = physical_frame(path, history, refills, ex, scf)
    refill = refills[-1]
    # The final SCF must expose the constrained chemical potential in Ry.
    fermi = re.findall(r"^\s*E_Fermi\s+(\S+)", log, flags=re.MULTILINE)
    require(fermi, "missing final Fermi level")
    below(abs(float(fermi[-1]) - refill[2]), 1e-8, "final Fermi level vs refill")
    kkt_limit = min(1e-6, float(env.get("ENS_KKT", "1e-6")))
    moment_limit = min(1e-4, float(inp["sc_thr"]))
    below(frame[2], min(1e-6, float(inp["scf_thr"])), "physical charge change")
    below(frame[5], kkt_limit, "physical KKT")
    split = frame[7] if ex else frame[6]
    below(split, min(1e-6, float(env.get("ENS_SPLIT", "1e-6"))), "split")
    below(history[-1][14], 1e-9, "axis projection error")
    # EX-DASSP also certifies physical stationarity.
    if ex:
        below(frame[6], kkt_limit, "EX stationarity")
    for value in (frame[3], frame[4], magnetic):
        below(value, moment_limit, "physical magnetic error")
    below(abs(frame[3] - frame[4]), 1e-8, "inconsistent physical moments")
    below(abs(frame[4] - magnetic), 1e-8, "native magnetic moment mismatch")
    below(refill[3], 1e-4, "refilled density change")
    below(refill[4], 1e-4, "refilled magnetic error")
    occupations(path, log, pw, collinear, count, history[-1][11])
    orbital = plane_waves(path, scf, count, refill, frame, ex, moment_limit) if pw else ""
    return dict(method="EX" if ex else "DA", updates=updates, scf=scf, energy_eV=energy,
                drho=frame[2], physical_kkt=frame[5], split=split, max_magnetic_error_uB=max(frame[3:5]),
                refill_D=refill[3], refill_M_uB=refill[4], pw_orbital_residual=orbital,
                axis_active_final=int(history[-1][17]), ex_stationarity=frame[6] if ex else "",
                wall_s=wall, cpu_s=round(user + system, 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path, help="Write a new CSV file including failed runs")
    args = parser.parse_args()
    results = []
    for path in args.run_dir:
        try:
            result = check(path)
        except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError) as error:
            print(f"FAIL {path.name}  {error}", file=sys.stderr)
            results.append(dict(run=path.name, status="FAIL"))
            continue
        results.append(dict(run=path.name, status="PASS", **result))
        print(f"PASS {path.name}  updates={result['updates']}  SCF={result['scf']}  "
              f"E={result['energy_eV']} eV  KKT={result['physical_kkt']:.3g}  "
              f"split={result['split']:.3g}  M={result['max_magnetic_error_uB']:.3g}")
    # Exclusive creation prevents an accidental overwrite of the source logs.
    if args.csv:
        try:
            with args.csv.open("x", encoding="utf-8", newline="") as f:
                fields = list(dict.fromkeys(k for row in results for k in row))
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(results)
        except OSError as error:
            parser.error(str(error))
    return int(any(row["status"] == "FAIL" for row in results))


# Allow reuse of check(path) in tests without launching the command line.
if __name__ == "__main__":
    sys.exit(main())
