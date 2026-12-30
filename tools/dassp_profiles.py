"""Prepare or run fractional-occupation DASSP examples with a single ABACUS rank.

    python3 tools/dassp_profiles.py show da e100 --strict
    python3 tools/dassp_profiles.py prepare ex all --work-dir trials
    python3 tools/dassp_profiles.py run ex 12 --work-dir trials --binary build/abacus

Use --repo for a different source checkout or --cases-dir to reuse the output of
dassp_inputs.py. The strict DA profile for e100 releases the spin axis near
convergence. ENS_START is the zero-based history counter used by the solver.
The SCF budget includes initialization and any verification steps. A completed
SCF calculation still needs the residual and energy checks in the test report.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "dassp_profiles.json").read_text(encoding="utf-8"))
CASES = tuple(dict.fromkeys(c for p in CONFIG["da"]["profiles"] for c in p["cases"]))


def profile(method, case, strict=False, scf_nmax=None):
    """Return the entire effective profile, including defaults and spin settings."""
    algorithm = CONFIG[method]
    matches = [p for p in algorithm["profiles"]
               if case in p["cases"] and p.get("strict", False) == strict]
    # Reject duplicated or missing definitions before creating a calculation.
    if len(matches) != 1:
        raise ValueError(f"Expected one profile for {method} {case} (strict={strict})")
    recipe = matches[0]
    env = {**CONFIG["common"], **algorithm["env"], **recipe["env"],
           **CONFIG["case_env"].get(case, {})}
    return {
        "method": method, "case": case, "strict": strict,
        "scf_nmax": scf_nmax or recipe["scf_nmax"],
        "env": {key: str(value) for key, value in env.items()},
    }


def tune(recipe, assignments):
    """Vary only numerical parameters. Preserve the benchmark's acceptance criteria."""
    env = recipe["env"]
    allowed = {"ABA_DASSP_BETA", "ENS_CAP", "ENS_REG", "ENS_ANDERSON", "ENS_START",
               "ENS_ROT", "ENS_SAT", "EX_KE", "EX_RS", "ENS_CLEAR", "ENS_URAMP", "ENS_HOLD"}
    # Only the DA profile uses tau.
    if recipe["method"] == "da":
        allowed.add("ABA_DASSP_TAU")
    for assignment in assignments:
        key, sep, raw = assignment.partition("=")
        # Refuse typos, irrelevant switches and hidden changes to acceptance thresholds.
        if not sep or key not in allowed or key not in env:
            raise ValueError(f"Unsupported tuning option for this profile: {key}")
        value = float(raw)
        integral = key in {"ENS_ANDERSON", "ENS_START", "ENS_CLEAR", "ENS_URAMP", "ENS_HOLD"}
        zero_ok = key in {"ENS_ANDERSON", "ENS_START", "ENS_CLEAR", "ENS_HOLD", "EX_KE"}
        # Use integers for counters so the solver and Hubbard scheduler agree.
        if (not math.isfinite(value) or value < 0 or (not zero_ok and value == 0)
                or (integral and (not value.is_integer() or value > 1000000))):
            raise ValueError(f"Invalid numerical setting: {assignment}")
        env[key] = str(int(value)) if integral else str(value)


def inputs(args):
    # A supplied fixture directory also permits use outside of a source checkout.
    if args.cases_dir:
        return args.cases_dir.resolve(strict=True)
    path = args.work_dir / "inputs"
    # Generate the common inputs only once when several methods share a workspace.
    if not path.exists():
        from dassp_inputs import build_cases
        build_cases(path, pp_orb=args.pp_orb, repo=args.repo)
    # Do not silently reuse an earlier basis directory after a path override.
    elif args.pp_orb and (path / "PP_ORB").resolve() != args.pp_orb.expanduser().resolve():
        raise ValueError("Existing inputs use a different basis directory")
    return path


def input_text(source, scf_nmax):
    """Keep the fixture's physical parameters and relocate its basis files."""
    lines = []
    dirs = {}
    for line in (source / "INPUT").read_text(encoding="utf-8").splitlines():
        key, *values = line.split(None, 1) or [""]
        # Resolve paths relative to the input, including relative PP_ORB links.
        if key in ("pseudo_dir", "orbital_dir"):
            dirs[key] = (source / values[0].strip()).resolve(strict=True)
        # Preserve comments and all unrelated settings. Write the overrides once.
        elif key not in ("sc_lambda_strategy", "scf_nmax"):
            lines.append(line)
    # The ten fixtures use a single shared directory for both sets of files.
    if len(dirs) != 2 or dirs["pseudo_dir"] != dirs["orbital_dir"]:
        raise ValueError(f"Expected a shared pseudopotential and orbital directory in {source}")
    lines.extend(["pseudo_dir PP_ORB", "orbital_dir PP_ORB",
                  f"scf_nmax {scf_nmax}", "sc_lambda_strategy dassp"])
    return "\n".join(lines) + "\n", dirs["pseudo_dir"]


def prepare(work, cases, recipe):
    case = recipe["case"]
    name = f'{recipe["method"]}_{case}' + ("_strict" if recipe["strict"] else "")
    dest, source = work / name, cases / case
    text, basis = input_text(source, recipe["scf_nmax"])
    files = {
        "INPUT": text.encode("utf-8"),
        "STRU": (source / "STRU").read_bytes(),
        "KPT": (source / "KPT").read_bytes(),
        "env.json": (json.dumps(recipe["env"], sort_keys=True, indent=2) + "\n").encode("utf-8"),
    }
    link = dest / "PP_ORB"
    # Reuse a matching prepare-only directory. Never mix outputs from different runs.
    if dest.exists():
        names = {p.name for p in dest.iterdir()}
        # Refuse altered inputs, changed profiles, and existing calculation logs.
        if (names != set(files) | {"PP_ORB"} or link.resolve() != basis or
                any((dest / fn).read_bytes() != data for fn, data in files.items())):
            raise FileExistsError(f"Choose a fresh work directory to preserve {dest}")
        return dest
    dest.mkdir(parents=True)
    link.symlink_to(os.path.relpath(basis, dest.resolve()), target_is_directory=True)
    for fn, data in files.items():
        (dest / fn).write_bytes(data)
    return dest


def completed(dest):
    """Check basic SCF completion before any independent physical audit."""
    log = dest / "OUT.autotest" / "running_scf.log"
    # A stock binary or failed launch can leave an incomplete output directory.
    if not log.is_file():
        return False
    text = log.read_text(encoding="utf-8", errors="replace")
    return ("#SCF IS CONVERGED#" in text and "!FINAL_ETOT_IS" in text
            and all((dest / fn).is_file() and (dest / fn).stat().st_size > 0
                    for fn in ("ensemble.tsv", "verify.tsv")))


def run(binary, dest, env):
    # Many solver flags are enabled by their presence, even when set to zero.
    # Remove ambient overrides and restore only the selected recipe.
    clean = {k: v for k, v in os.environ.items()
             if not k.startswith(("ABA_DASSP_", "ENS_", "EX_"))}
    start = time.monotonic()
    before = os.times()
    with (dest / "out").open("xb") as output:
        job = subprocess.run([binary], cwd=dest, env={**clean, **env},
                             stdout=output, stderr=subprocess.STDOUT, check=False)
    elapsed = time.monotonic() - start
    after = os.times()
    user = after.children_user - before.children_user
    system = after.children_system - before.children_system
    (dest / "exit").write_text(f"{job.returncode} {elapsed:.6f} {user:.6f} {system:.6f}\n",
                               encoding="utf-8")
    success = job.returncode == 0 and completed(dest)
    status = "SCF completed" if success else "SCF incomplete"
    print(f"{dest.name}  {status}  {elapsed:.2f} s", flush=True)
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("show", "prepare", "run"))
    parser.add_argument("method", choices=("da", "ex"))
    parser.add_argument("case", choices=CASES + ("all",))
    parser.add_argument("--set", dest="settings", action="append", default=[], metavar="KEY=VALUE",
                        help="repeat for numerical overrides, e.g. --set ENS_CAP=0.32")
    parser.add_argument("--strict", action="store_true", help="use the axis-release DA recipe for e100")
    parser.add_argument("--scf-nmax", type=int, help="override the total ABACUS SCF iteration limit")
    parser.add_argument("--work-dir", type=Path, help="parent of the method and case directories")
    parser.add_argument("--binary", help="ABACUS executable for run (path or command name)")
    parser.add_argument("--cases-dir", type=Path, help="previously generated cases from dassp_inputs.py")
    parser.add_argument("--repo", type=Path, default=HERE.parent, help="source checkout for input generation")
    parser.add_argument("--pp-orb", type=Path, help="override tests/PP_ORB during input generation")
    args = parser.parse_args()
    # Restrict the extra axis-release profile to the tested method and case.
    if args.strict and (args.method, args.case) != ("da", "e100"):
        parser.error("--strict is available for da e100 only")
    # ABACUS requires a positive upper bound on electronic iterations.
    if args.scf_nmax is not None and args.scf_nmax < 1:
        parser.error("--scf-nmax must be positive")
    selected = CASES if args.case == "all" else (args.case,)
    recipes = [profile(args.method, c, args.strict, args.scf_nmax) for c in selected]
    for recipe in recipes:
        tune(recipe, args.settings)
    # Showing profiles should work without any fixtures, executable or output path.
    if args.action == "show":
        print(json.dumps(recipes, indent=2))
        return 0
    # Require a destination for all filesystem changes.
    if not args.work_dir:
        parser.error("prepare and run require --work-dir")
    # A generated INPUT already selects its pseudopotentials and orbitals.
    if args.cases_dir and args.pp_orb:
        parser.error("--pp-orb is only used when generating new inputs")
    # Resolve the executable before changing the child process's working directory.
    if args.action == "run":
        executable = args.binary and shutil.which(os.path.expanduser(args.binary))
        # Abort before creating any output if the executable is missing.
        if not executable:
            parser.error("run requires an executable --binary")
        binary = str(Path(executable).resolve())
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cases = inputs(args)
    failed = False
    for recipe in recipes:
        dest = prepare(args.work_dir, cases, recipe)
        print(dest, flush=True)
        # Run sequentially so all cases can finish even if one reaches its limit.
        if args.action == "run" and not run(binary, dest, recipe["env"]):
            failed = True
    return int(failed)


# Keep profile lookup importable by validation and reporting scripts.
if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
