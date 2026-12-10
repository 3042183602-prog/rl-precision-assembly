#!/usr/bin/env python3
"""Dependency-free runner for tests/test_z1_env.py.

pytest is not installed in this venv, so this is the supported runner:

    cd /srv/drone/Desktop/零次方/zerith_h1_mujoco && .venv/bin/python tests/run_checks.py

It discovers every module-level `test_*` function in tests/test_z1_env.py, runs it, prints
PASS/FAIL with the traceback of the first failure, and exits non-zero if anything failed.
The same file also runs under pytest unchanged (plain asserts, no fixtures).
"""
from __future__ import annotations

import importlib.util
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE / "test_z1_env.py"


def load_module():
    spec = importlib.util.spec_from_file_location("test_z1_env", TESTS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    mod = load_module()
    names = sorted(n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n)))
    if not names:
        print("no tests found in", TESTS)
        return 2
    failures = []
    t_all = time.time()
    for name in names:
        t0 = time.time()
        try:
            getattr(mod, name)()
        except Exception:
            failures.append(name)
            print("FAIL  %-52s %6.2fs" % (name, time.time() - t0))
            traceback.print_exc()
        else:
            print("ok    %-52s %6.2fs" % (name, time.time() - t0))
    print("-" * 72)
    print("%d passed, %d failed, %.1f s total"
          % (len(names) - len(failures), len(failures), time.time() - t_all))
    if failures:
        print("failures:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
