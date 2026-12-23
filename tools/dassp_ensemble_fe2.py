"""Recreate the Fe2 verification directory from the branch and the saved runs.

Usage from the repository root
    python3 tools/dassp_ensemble_fe2.py path/to/new-directory
    python3 path/to/new-directory/check_results.py
"""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / 'docs/superpowers/specs/dassp-ensemble-fe2'


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'File differs from the tested version: {path}')


def prepare(dest):
    # Check every archive and the original in-tree inputs before writing anything.
    for line in (RECORD / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        checked(RECORD / name, digest)
    with (RECORD / 'inputs.tsv').open() as stream:
        inputs = list(csv.DictReader(stream, delimiter='\t'))
    for row in inputs:
        checked(ROOT / row['upstream_path'], row['sha256'])

    # Never overlay an existing run, even when its name matches a published one.
    dest.mkdir(parents=True, exist_ok=False)
    for name in ('runs-26', 'runs-27', 'runs-28', 'supplement'):
        with tarfile.open(RECORD / (name + '.tar.xz'), 'r:xz') as archive:
            for item in archive:
                rel = Path(item.name)
                # Read regular files only, with relative names inside the new directory.
                if not item.isfile() or rel.is_absolute() or '..' in rel.parts:
                    raise ValueError(item.name)
                path = dest / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as reader, path.open('xb') as writer:
                    shutil.copyfileobj(reader, writer)

    for row in inputs:
        path = dest / 'fecases' / row['local_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / row['upstream_path'], path)
    for src, name in [('summary.csv', 'summary.csv'), ('baseline.csv', 'fecases/baseline.csv'),
                      ('inputs.tsv', 'fecases/manifest.tsv'), ('check_results.py', 'check_results.py'),
                      ('../2026-12-23-dassp-ensemble-fe2.md', 'report.md')]:
        shutil.copyfile(RECORD / src, dest / name)
    print(f'Prepared 30 recorded jobs in {dest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new directory for the saved jobs')
    prepare(parser.parse_args().destination)
