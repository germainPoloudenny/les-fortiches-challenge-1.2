"""Check the viewer against the independently exported temporal table."""
import csv
import subprocess
import sys

from run import ROOT, scans


def test_series():
    with (ROOT / "results/temporal/frames.csv").open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["policy"] == "auto"]
    frames = {r["name"]: {"group": r["group"]} for r in rows}
    scans(frames)
    assert len(rows) == len(frames) == 391
    for row in rows:
        rec = frames[row["name"]]["auto"]
        assert len(rec["rows"]) == int(row["lines"])
        assert rec["score"] == (float(row["PSNR"]) if row["PSNR"] else None)
        if row["status"] != "initial":
            assert rec["rows"] == sorted(map(int, row["requests"].split()))
            assert rec["digest"] == row["sha256"]
    assert sum(len(f["auto"]["rows"]) for f in frames.values()) == 31054


def test_cli():
    for args, code in [(["--help"], 0), (["--unknown"], 2)]:
        result = subprocess.run(
            [sys.executable, "-S", str(ROOT / "run.py"), *args], capture_output=True
        )
        assert result.returncode == code
