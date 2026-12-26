#!/usr/bin/env python3
"""Portable entry point for the frozen 98.6470336% local-tuning pipeline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'experiments/v2/artifacts'
SOURCES = [ROOT / 'experiments/v2/src', ROOT / 'code/business_entity_resolution/src']


def configure_environment():
    os.environ['ER_ALIASES'] = str(ASSETS / 'aliases_200k.json')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path[:0] = list(map(str, SOURCES))


def verify_files():
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    for relative, expected in manifest['sha256'].items():
        with (ROOT / relative).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'Package file changed or Git LFS pointer found: {relative}')
    print(f"Verified {len(manifest['sha256'])} packaged files.", flush=True)


def infer(arguments):
    verify_files()
    runner = ROOT / 'submissions/run_986470_challenger/infer.py'
    return subprocess.call([sys.executable, str(runner), *arguments], cwd=ROOT)


def build_indexes(arguments):
    from prepare_indexes import main
    verify_files()
    main(arguments)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('command', choices=('verify', 'build-indexes', 'infer'))
    args, remaining = parser.parse_known_args()
    configure_environment()
    if args.command == 'verify':
        if remaining:
            parser.error('verify takes no arguments')
        verify_files()
        return 0
    action = {'build-indexes': build_indexes, 'infer': infer}[args.command]
    return action(remaining)


if __name__ == '__main__':
    raise SystemExit(main())
