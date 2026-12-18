"""Cross-check the delivered viewer and source inventory."""
from pathlib import Path
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]


def check_release(case):
    if case == "sources":
        src = ROOT / "src"
        hashes = json.loads((src / "provenance.json").read_text())["sha256"]
        stale = [name for name, digest in hashes.items()
                 if name not in {"Images.zip", "al.png"}
                 and hashlib.sha256((src / name).read_bytes()).hexdigest() != digest]
    else:
        copy = json.loads((ROOT / "app/text.json").read_text(encoding="utf-8"))[case]
        template = (ROOT / "app/template.html").read_text(encoding="utf-8")
        stale = [key for key in copy if re.fullmatch(r"(figure|caption)\d+", key)
                 and not re.search(r"\b" + key + r"\b", template)]
    assert not stale, f"Stale release metadata: {stale}"


def test_release():
    for case in ("en", "fr", "sources"):
        check_release(case)


if __name__ == "__main__":
    check_release(sys.argv[1])
