"""Pull just the two files we need out of the Yelp download.

The archive is ~4 GB and the extracted review file is ~5.3 GB, so extracting
everything is wasteful on a machine that is short on disk. This extracts only
business.json and review.json and reports the space situation.
"""
import argparse
import shutil
import sys
import tarfile
from pathlib import Path

WANT = ["yelp_academic_dataset_business.json", "yelp_academic_dataset_review.json"]


def human(n):
    return f"{n / 1e9:.2f} GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", help="path to yelp_dataset.tar / .tgz / .tar.gz / .zip")
    ap.add_argument("--out", required=True, help="empty directory to extract into")
    args = ap.parse_args()

    arc = Path(args.archive).expanduser()
    out = Path(args.out).expanduser()
    if not arc.exists():
        sys.exit(f"archive not found: {arc}")
    out.mkdir(parents=True, exist_ok=True)

    free = shutil.disk_usage(out).free
    print(f"archive: {arc}  ({human(arc.stat().st_size)})")
    print(f"free space at {out}: {human(free)}")

    if arc.suffix == ".zip":
        import zipfile
        with zipfile.ZipFile(arc) as z:
            names = z.namelist()
            picked = [n for n in names if Path(n).name in WANT]
            print("members:", *names, sep="\n  ")
            for n in picked:
                dest = out / Path(n).name
                print(f"extracting {n} -> {dest}")
                with z.open(n) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 22)
    else:
        with tarfile.open(arc) as t:
            members = t.getmembers()
            print("members:", *[f"{m.name} ({human(m.size)})" for m in members], sep="\n  ")
            picked = [m for m in members if Path(m.name).name in WANT]
            need = sum(m.size for m in picked)
            if need > free:
                sys.exit(f"not enough space: need {human(need)}, have {human(free)}")
            for m in picked:
                dest = out / Path(m.name).name
                print(f"extracting {m.name} -> {dest} ({human(m.size)})")
                src = t.extractfile(m)
                if src is None:
                    continue
                with open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 22)

    missing = [w for w in WANT if not (out / w).exists()]
    if missing:
        sys.exit(f"did not find in the archive: {missing}")
    for w in WANT:
        print(f"ok  {out / w}  {human((out / w).stat().st_size)}")
    print(f"\nfree space now: {human(shutil.disk_usage(out).free)}")
    print(f"\nnext:\n  .venv/bin/python src/prepare_data.py --data-dir {out}")


if __name__ == "__main__":
    main()
