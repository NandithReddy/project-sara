"""Fail if a regenerated result differs from the committed one.

`make reproduce` reruns every eval step from the frozen set and the committed
recogniser caches, then runs this. The README claims those steps reproduce
every published number on any machine; this turns the claim into a check.

Compared against HEAD, so run it on a clean tree (CI always is):

  - every results/*.json, with one exception below
  - results/*.csv, byte for byte
  - README.md, byte for byte (it is generated from the CSVs)

The exception is the p50/p95/p99 of `update_latency_ms` and
`inference_latency_ms`: wall-clock CPU time per detector update and per model
call, which moves with the machine and its load. Their other fields (counts,
the budget, `within_budget`) are still compared, because the <20ms CPU budget is a hard
constraint (ENGINEERING.md section 5) and a runner that breaks it should fail.

Charts are not compared: matplotlib's rasteriser and fonts differ across
platforms, and every number a chart draws is already checked through the CSVs
and results/headline.json.

    uv run python scripts/check_reproduction.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Machine-dependent timings, dropped before comparison.
TIMING_KEYS = ("p50", "p95", "p99")
TIMING_BLOCKS = ("update_latency_ms", "inference_latency_ms")
# readme_numbers.json flattens its values, so the per-block rule above cannot
# reach the one CPU-timing figure it carries. It is the model's own inference
# latency and is never printed in README.md, only recorded here.
FLAT_TIMING_KEYS = ("v11_infer_p50",)


def normalise(value: object) -> object:
    """Drop wall-clock timing fields, anywhere in the document."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in FLAT_TIMING_KEYS:
                continue
            if key in TIMING_BLOCKS and isinstance(item, dict):
                item = {k: v for k, v in item.items() if k not in TIMING_KEYS}
            out[key] = normalise(item)
        return out
    if isinstance(value, list):
        return [normalise(item) for item in value]
    return value


def first_difference(a: object, b: object, path: str = "") -> str | None:
    """Where two JSON values first disagree, for a readable failure."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{path}/{key}: present on one side only"
            found = first_difference(a[key], b[key], f"{path}/{key}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(b)} committed, {len(a)} regenerated"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            found = first_difference(x, y, f"{path}[{i}]")
            if found:
                return found
        return None
    if a != b:
        return f"{path or '/'}: committed {b!r}, regenerated {a!r}"
    return None


def committed(path: str) -> bytes | None:
    result = subprocess.run(
        ["git", "show", f"HEAD:{path}"], cwd=REPO, capture_output=True, check=False
    )
    return result.stdout if result.returncode == 0 else None


def tracked(pattern: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", pattern],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(line for line in out.splitlines() if line)


def compare(path: str) -> str | None:
    """None if the file reproduces, else why not."""
    old = committed(path)
    if old is None:
        return "not committed"
    current = REPO / path
    if not current.exists():
        return "not regenerated"
    new = current.read_bytes()
    if path.endswith(".json"):
        found = first_difference(normalise(json.loads(new)), normalise(json.loads(old)))
        return found
    if new != old:
        old_lines, new_lines = old.decode().splitlines(), new.decode().splitlines()
        for i, (x, y) in enumerate(zip(old_lines, new_lines, strict=False), start=1):
            if x != y:
                return (
                    f"line {i} differs:\n      committed:   {x}\n      regenerated: {y}"
                )
        return f"{len(old_lines)} lines committed, {len(new_lines)} regenerated"
    return None


def main() -> int:
    paths = tracked("results/*.json") + tracked("results/*.csv") + ["README.md"]
    # results/asr/ holds the recogniser and vendor caches: inputs, not outputs.
    paths = [p for p in paths if not p.startswith("results/asr/")]

    failures = 0
    for path in paths:
        problem = compare(path)
        if problem:
            failures += 1
            print(f"  DIFF  {path}\n      {problem}")
        else:
            print(f"  ok    {path}")

    if failures:
        print(f"\n{failures} of {len(paths)} files did not reproduce.")
        return 1
    print(f"\nAll {len(paths)} files reproduce (CPU timing percentiles excluded).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
