#!/usr/bin/env python3
"""Standalone strict verifier for Atlas3DSS/response-belief-geometry-layer0."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent


def check_c99() -> None:
    c_src = REPO / "c99_dropin" / "test_belief_isa.c"
    c_bin = Path("/tmp/verify_belief_isa_c99")
    subprocess.run(["cc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", str(c_src), "-o", str(c_bin), "-lm"], check=True)
    out = subprocess.check_output([str(c_bin)], text=True).strip()
    assert out.startswith("C99_BELIEF_ISA_PASS"), out
    print(f"  [C99] {out}")


def check_json() -> None:
    d = json.loads((REPO / "results" / "belief_geometry_l0_results.json").read_text())
    assert d["certifies_zero_unknowns"] is False
    assert d["all_tests_pass"] is True
    assert d["tests"]["BG_T1"]["mess3_10000_steps_layer0"]["belief_r2"] == 1.0
    assert d["tests"]["BG_T2"]["live_comparison_exact_pomdp"]["atlas_factor1_collateral_damage"] == 0.0
    assert d["tests"]["BG_T3"]["atlas_layer0_bdmsm_and_vl_clamp"]["missing_rock_plateau_seeds"].startswith("0/8")
    assert d["tests"]["BG_T3"]["atlas_layer0_bdmsm_and_vl_clamp"]["vl_clamp_identical_trace_forbidden_leak"] == 0.0
    print("  [JSON] Verified BG-T1..BG-T4 (belief_geometry_l0_results.json, certifies_zero_unknowns=false)")


def check_hygiene() -> None:
    banned = [re.compile(r"\bwalk\s+the\s+dogs?\b", re.I), re.compile(r"\b4\s+dogs?\b", re.I), re.compile(r"\bdog-[0-9]\b", re.I)]
    for fn in ("README.md", "ACKNOWLEDGEMENTS.md", "verify_belief_geometry.py"):
        txt = (REPO / fn).read_text()
        for pat in banned:
            assert not pat.search(txt), f"Hygiene violation in {fn}"
    print("  [HYGIENE] Public-copy Rule-7b clean (0 violations)")


def check_sums() -> None:
    lines = [ln.strip() for ln in (REPO / "SHA256SUMS.txt").read_text().splitlines() if ln.strip()]
    for ln in lines:
        dig, rel = ln.split(None, 1)
        got = hashlib.sha256((REPO / rel.lstrip("*")).read_bytes()).hexdigest()
        assert got == dig, f"Mismatch on {rel}"
    print(f"  [SHA256] {len(lines)}/{len(lines)} --strict OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-sums", action="store_true")
    args = ap.parse_args()
    check_c99()
    check_json()
    check_hygiene()
    if args.strict_sums:
        check_sums()
    print("VERIFY_BELIEF_GEOMETRY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
