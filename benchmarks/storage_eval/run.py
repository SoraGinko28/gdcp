"""CLI entrypoint: `python -m benchmarks.storage_eval.run ...`."""

from __future__ import annotations

import sys

from benchmarks.storage_eval.backend import main


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
