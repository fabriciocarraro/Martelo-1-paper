"""Check the paper's numbers against the per-item results, then rebuild its tables and compare them with the published ones.

    python reproduce.py               # both steps
    python reproduce.py --tables      # only the tables (seconds)
    python reproduce.py --figures     # also draws the figures into out/figures/ (needs matplotlib)

Step 1 (martelo_paper.verify) recomputes, from results/, every value the paper derives from the test items, and stops if
one differs from the value the paper used. Step 2 runs the paper's own table generator on inputs/ and compares each
file it writes, byte for byte, with paper/tables/.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def tables() -> int:
    runpy.run_module("martelo_paper.make_tables", run_name="__main__")
    want = {p.name: p.read_bytes() for p in sorted((ROOT / "paper" / "tables").glob("*.tex"))}
    got = {p.name: p.read_bytes() for p in sorted((ROOT / "out" / "tables").glob("*.tex"))}
    differ = [n for n in want if got.get(n) != want[n]]
    if differ:
        print(f"tables that differ from the paper's: {differ}")
        return 1
    print(f"all {len(want)} tables are identical to the paper's, byte for byte")
    return 0


def main() -> int:
    sys.path.insert(0, str(ROOT))
    args = set(sys.argv[1:])
    status = 0
    if "--tables" not in args:
        from martelo_paper import verify
        print("== recomputing the paper's numbers from the per-item results")
        status |= verify.main()
    print("== rebuilding the paper's tables from inputs/")
    status |= tables()
    if "--figures" in args:
        runpy.run_module("martelo_paper.make_paper_figures", run_name="__main__")
    return status


if __name__ == "__main__":
    sys.exit(main())
