"""Rebuild the offline SICM viewer from the organizer archive and saved predictions."""

import argparse
import base64
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import webbrowser

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app"


def scans(frames: dict) -> None:
    with (ROOT / "auto.csv").open(newline="", encoding="utf-8") as file:
        for record in csv.DictReader(file):
            policy = record["policy"]
            if policy not in ("auto", "fixed"):
                continue
            frame = frames[record["name"]]
            if policy in frame or frame["group"] != record["group"]:
                raise ValueError(f"Unexpected scan for {record['name']}")
            if record["status"] == "initial":
                rows = list(range(200))
                frame[policy] = dict(rows=rows, first=rows, before=rows, score=None)
                continue
            rows = list(map(int, record["requests"].split()))
            score = float(record["PSNR"]) if record["PSNR"] else None
            if (
                not rows
                or len(set(rows)) != len(rows)
                or len(rows) != int(record["lines"])
                or min(rows) < 0
                or max(rows) >= 200
                or (score is None) != (len(rows) == 200)
            ):
                raise ValueError(f"Invalid line selection for {record['name']}")
            frame[policy] = dict(
                rows=sorted(rows),
                first=rows[:26],
                before=rows[: int(record["baseline"])],
                score=score,
                digest=record["sha256"],
            )
    if len(frames) != 391 or not all(
        "auto" in f and "fixed" in f for f in frames.values()
    ):
        raise ValueError("Incomplete SICM series")


def build(archive: Path, target: Path) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from sicm import inventory, read_image

    inventory(archive)
    with gzip.open(APP / "predictions.json.gz", "rt", encoding="utf-8") as file:
        data = json.load(file)
    scans(data["frames"])
    data["copy"] = json.loads((APP / "text.json").read_text(encoding="utf-8"))
    for name, frame in data["frames"].items():
        image = read_image(archive, name)
        frame["gt"] = base64.b64encode(image.astype("<u2").tobytes()).decode("ascii")
    template = (APP / "template.html").read_text(encoding="utf-8")
    prefix, suffix = template.split("__DATA__")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        page = Path(tmp) / target.name
        with page.open("w", encoding="utf-8") as out:
            out.write(prefix)
            for part in json.JSONEncoder(
                allow_nan=False, separators=(",", ":")
            ).iterencode(data):
                out.write(part.replace("<", r"\u003c"))
            out.write(suffix)
        if target.exists():

            def digest(path):
                with path.open("rb") as f:
                    return hashlib.file_digest(f, "sha256").digest()

            if digest(target) != digest(page):
                raise FileExistsError(f"Choose another --output to preserve {target}")
        else:
            page.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "Images.zip")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/Fill-the-Gaps.html"
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error("Provide the original Images.zip with --archive.")
    if args.output.suffix.lower() != ".html":
        parser.error("--output must be an HTML file.")
    try:
        build(args.archive, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    url = args.output.resolve().as_uri()
    print(url)
    if not args.no_browser:
        webbrowser.open(url)


if __name__ == "__main__":
    main()
