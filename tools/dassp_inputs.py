"""Build ten fixed-ion benchmark inputs from ABACUS test files, offline.

Run python3 tools/dassp_inputs.py --cases-dir /tmp/dassp-cases
from a checkout with tests/17_DS_DFTU and tests/PP_ORB. Use --pp-orb
to point to a local directory holding the same four data files.
The runner sets scf_nmax and sc_lambda_strategy for each run.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re


# Reference tree 3986b7496d805d642b390906d6f5d437f68bd0f1, tests/PP_ORB.
PP_SHA256 = {
    "Fe.upf": "b9b7671a2c667a6f87a7228d30fcc205e339b69f5568fe3f3dba567fdce59a19",
    "O.upf": "8e871106df466470da52be4481695062782fb6c774bfd6079f4a2b1ae49a6139",
    "Fe_gga_6au_100Ry_4s2p2d1f.orb": "51cb5d6d4da4d864a8732b64e0203bf92134f8e901f1dd7523e19a9d6ecf7fed",
    "8_O_gga_100Ry_7au_2s2p1d.orb": "332a406a6c832633ceb60ca1dd8d253472addf13b9fb27620edba96e723882e7",
}

# Same tree, tests/17_DS_DFTU. Each digest covers INPUT, STRU and KPT in
# that order, as LF-normalized UTF-8 separated by NUL. The constrained FeO
# variant uses the +U spinor INPUT from 33 and the O-first STRU/KPT from 50.
SOURCE_SHA256 = {
    "12_PW_DS_S2_Z": "4e78f40f6d599e23a911e3976c93e36787e4e0856f041db502ca61f8947769a7",
    "15_PW_DS_S4_Z": "9fa5146a19d5c8da70ac7f93470276be164a1ace4bbe0910672d1579b9d27e1a",
    "16_PW_DS_S4_XY": "4bdcba32427c2a3f52cf7cacc9ece4039edecc709cc060195cb8cfb3ef428a60",
    "18_PW_DFTU_DS_S2_Z": "f39757cdb8dbf3bda82704bb79fb360365d6f775202cc1342f8a95e0e2d2e08b",
    "21_PW_DFTU_DS_S4_Z": "725e2fb8997d1629ca0fba0815fc7186b906b37d22c2c2dfd243afffdfd699b9",
    "26_LCAO_DS_S4_XYZ": "9eeaa8cd8a5729fc7ede96eaf0afa1ee5c4752a3b96686be0932f2255356e593",
    "27_LCAO_DS_S4_Z": "aca3c4379fb170c6b33ee8168701c3ebd841702f9eaf5607b738b32ea61baac0",
    "28_LCAO_DS_S4_XY": "ec855921aaf4fa231cbd1905986877882ea05b59962f4cbe8788a8c6037206b9",
    "50_FeO_O_first_Fe_second": "74b0315cd877bf1b5096b91a7e4e2589e6449eb0f88ec0c14a19711f2ba23662",
}


def verify_pp_orb(pp_orb):
    """Check the byte hashes of the pseudopotentials and orbitals."""
    pp = Path(pp_orb).expanduser().resolve()
    for name, expected in PP_SHA256.items():
        path = pp / name
        # Stop before writing cases if a data file is missing or differs.
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Need {path} from tests/PP_ORB (SHA256 {expected}). Check --pp-orb.")
    return pp


def _source(root, name):
    case = name.split("_")[0]
    template = root / name
    # The original FeO regression input is unconstrained. Reuse only its
    # geometry and Gamma mesh for this constrained noncollinear experiment.
    if case == "50":
        template = root / "33_LCAO_DFTU_DS_S4_Z"
    paths = (template / "INPUT", root / name / "STRU", root / name / "KPT")
    contents = tuple(path.read_text(encoding="utf-8") for path in paths)
    # Verify the source before applying any case-specific modifications.
    if sha256("\0".join(contents).encode()).hexdigest() != SOURCE_SHA256[name]:
        raise ValueError(f"Unexpected {name} benchmark sources at {paths}")
    return contents


def _prepare(case, original):
    text, structure, mesh = original
    # Let the runner select the solver strategy even for case 26.
    text = re.sub(r"(?m)^sc_lambda_strategy[ \t]+\S+\n?", "", text)
    edits = {"pseudo_dir": "../PP_ORB", "orbital_dir": "../PP_ORB"}
    # The five PW inputs already set pw_seed=1. Use a single k-point pool.
    if case in ("12", "15", "16", "18", "21"):
        edits["kpar"] = "1"
    # LCAO uses the same dense diagonalizer for every benchmark solver.
    else:
        edits["ks_solver"] = "scalapack_gvx"
    # This variant changes two settings of the 27_Z input.
    if case == "e100":
        edits.update(ecutwfc="100", mixing_beta="0.2")
    # Initialize opposite high-spin moments of length 4. Only Mz = +/-2
    # is constrained. The Hubbard term acts on Fe 3d, the second species.
    if case == "50":
        edits.update(orbital_corr="-1 2", hubbard_u="0 5")
        for sign in ("", "-"):
            structure = structure.replace(
                f"mag  {sign}2.0",
                f"magmom  {sign}3.4641016151 0.0 {sign}2.0 sc 0 0 1",
            )
        structure = structure.rstrip("\n") + "\n"
        mesh = mesh.rstrip("\n") + "\n"
    for key, value in edits.items():
        text, count = re.subn(rf"(?m)^{key}[ \t]+.*$", f"{key}    {value}", text)
        # Never append an unrecognized setting or create duplicate keywords.
        if count != 1:
            raise ValueError(f"Expected one {key} in case {case}, found {count}")
    return {"INPUT": text, "STRU": structure, "KPT": mesh}


def build_cases(cases_dir, pp_orb=None, repo=None):
    """Populate an empty directory and return its absolute path."""
    repo = Path(repo or Path(__file__).resolve().parents[1]).expanduser().resolve()
    root = repo / "tests" / "17_DS_DFTU"
    pp = verify_pp_orb(pp_orb or repo / "tests" / "PP_ORB")
    sources = {name.split("_")[0]: _source(root, name) for name in SOURCE_SHA256}
    sources["e100"] = sources["27"]
    cases = {case: _prepare(case, data) for case, data in sources.items()}
    dest = Path(cases_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    # Keep old runs intact and prevent accidental writes through old links.
    if any(dest.iterdir()):
        raise FileExistsError(f"Choose an empty --cases-dir, found existing files in {dest}")
    # Use relative INPUT paths even if the data directory contains spaces.
    (dest / "PP_ORB").symlink_to(pp, target_is_directory=True)
    for case, files in cases.items():
        directory = dest / case
        directory.mkdir()
        for filename, data in files.items():
            (directory / filename).write_text(data, encoding="utf-8")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-dir", type=Path, required=True, help="Empty output directory")
    parser.add_argument("--repo", type=Path, help="ABACUS checkout containing tests/17_DS_DFTU")
    parser.add_argument("--pp-orb", type=Path, help="Override the checkout's tests/PP_ORB")
    args = parser.parse_args()
    try:
        dest = build_cases(args.cases_dir, args.pp_orb, args.repo)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Prepared 10 cases under {dest}")


# Expose build_cases for the runner without invoking the CLI on import.
if __name__ == "__main__":
    main()
