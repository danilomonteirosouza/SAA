"""CLI module entrypoint with deterministic process termination.

All scientific artifacts are atomically persisted by the pipeline before
``cli.main`` returns.  Some native numerical libraries can keep interpreter
finalization alive after a completed command.  Flush user-visible streams and
exit with the already-computed status code without depending on third-party
``atexit`` handlers.  This applies only to ``python -m saa_xai``; importing the
package is unaffected.
"""
from __future__ import annotations

import os
import sys

from .cli import main


if __name__ == "__main__":
    code = int(main())
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(code)
