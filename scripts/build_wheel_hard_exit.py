"""Build one local wheel and terminate deterministically after pip returns."""
from __future__ import annotations
import os, sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print('usage: build_wheel_hard_exit.py OUTPUT_DIR', file=sys.stderr)
        return 2
    out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
    from pip._internal.cli.main import main as pip_main
    rc=int(pip_main(['wheel','--no-deps','--no-build-isolation','--no-cache-dir','-w',str(out),'.']))
    return rc

if __name__=='__main__':
    code=main()
    try:
        sys.stdout.flush(); sys.stderr.flush()
    finally:
        os._exit(code)
