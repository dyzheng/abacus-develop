#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


def parse_log(path: Path):
    text = path.read_text(errors="replace")
    etot = re.search(r"!FINAL_ETOT_IS\s+([-0-9.eE+]+)", text)
    drho = [float(x) for x in re.findall(r"Electron density deviation\s+([0-9.eE+-]+)", text)]
    qres = [float(x) for x in re.findall(r"\[dassp-dense\] final lam:.*qres=([0-9.eE+-]+)", text)]
    resid = []
    for line in text.splitlines():
        if line.startswith("[dassp-resid]"):
            row = {"case": path.parent.parent.name if path.parent.name.startswith("OUT.") else path.name}
            for key in ["iter", "drho", "charge", "mx", "my", "mz", "dmr_rho", "qres", "mi_err_max", "density_ok", "constraint_ok"]:
                m = re.search(r"(?:^| )" + key + r"=([-0-9.eE+]+)", line)
                if m:
                    row[key] = m.group(1)
            resid.append(row)
    outer = re.findall(r"\[dassp-outer\] iter=(\d+) drho=([0-9.eE+-]+) qres=([0-9.eE+-]+) density_ok=(\d) constraint_ok=(\d)", text)
    conv = "#SCF IS CONVERGED#" in text
    return {
        "log": str(path),
        "converged": int(conv),
        "niter": len(outer) if outer else len(drho),
        "etot": etot.group(1) if etot else "",
        "drho_min": f"{min(drho):.6e}" if drho else "",
        "drho_last": f"{drho[-1]:.6e}" if drho else "",
        "qres_max": f"{max(qres):.6e}" if qres else "",
        "qres_last": f"{qres[-1]:.6e}" if qres else "",
        "cons_ok": sum(int(x[4]) for x in outer) if outer else "",
        "dens_ok": sum(int(x[3]) for x in outer) if outer else "",
        "resid_rows": len(resid),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    rows = []
    for log in args.logs:
        if log.is_dir():
            log = log / "OUT.autotest" / "running_scf.log"
        if log.exists():
            rows.append(parse_log(log))
    if not rows:
        raise SystemExit("no readable logs")
    fields = list(rows[0].keys())
    writer = csv.DictWriter(__import__("sys").stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
