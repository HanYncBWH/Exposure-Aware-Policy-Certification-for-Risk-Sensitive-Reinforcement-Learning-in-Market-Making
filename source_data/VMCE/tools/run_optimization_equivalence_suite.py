#!/usr/bin/env python3
"""Run every sequential-vs-parallel optimization smoke and freeze its hashes."""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_trading_analysis.run_trading_analysis import source_tree_hash


def main() -> int:
    scripts = (
        "smoke_parallel_counterfactual.py",
        "smoke_parallel_conditional.py",
        "smoke_parallel_evaluation.py",
        "smoke_parallel_iterative.py",
    )
    rows = []
    started = time.perf_counter()
    for script in scripts:
        trial_started = time.perf_counter()
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / script)],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=900,
        )
        parsed = []
        for line in result.stdout.splitlines():
            if line.strip().startswith("{") and line.strip().endswith("}"):
                parsed.append(ast.literal_eval(line.strip()))
        rows.append(
            {
                "script": script,
                "returncode": result.returncode,
                "passed": result.returncode == 0,
                "semantic_results": parsed,
                "elapsed_seconds": time.perf_counter() - trial_started,
                "stderr_tail": result.stderr.splitlines()[-8:],
            }
        )
        if result.returncode != 0:
            break
    payload = {
        "schema": "abides_fkmm_optimization_equivalence_preflight_v1",
        "source_tree_sha256": source_tree_hash(),
        "all_pass": len(rows) == len(scripts)
        and all(bool(row["passed"]) for row in rows),
        "checks": rows,
        "elapsed_seconds": time.perf_counter() - started,
        "timing_fields_excluded_from_semantic_hashes": True,
        "correctness_rule": (
            "parallel and sequential outputs must have identical target, model, "
            "action, return-sample, transition and dataset semantic hashes"
        ),
    }
    output = (
        ROOT
        / "experiment_trading_analysis"
        / "OPTIMIZATION_EQUIVALENCE_PREFLIGHT.json"
    )
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    # The smoke programs intentionally write isolated scratch artifacts so their
    # byte-level products can be compared.  They are not research evidence and
    # must not leak into the final package.
    base = ROOT / "experiment_trading_analysis"
    for scratch in base.glob("smoke_*"):
        resolved = scratch.resolve()
        if base.resolve() not in resolved.parents:
            raise RuntimeError(f"refusing to clean out-of-scope scratch: {resolved}")
        if scratch.is_dir():
            shutil.rmtree(scratch)
        elif scratch.exists():
            scratch.unlink()
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
