"""Extracts clean article text from downloaded Wikipedia dump chunks.

Runs wikiextractor over every .bz2 chunk in data/wikipedia/raw/ (produced by
download_wikipedia.py), writing JSONL shards (one {"id", "title", "text"} per
line) to data/wikipedia/extracted/<chunk-name>/.

Template transclusions are dropped rather than expanded (--no-templates):
each dump chunk only contains a page-ID slice of the encyclopedia, so a
per-chunk template-expansion pass would only see templates whose defining
page happens to fall in that same slice, silently mis-expanding everything
else. Dropping transclusions is fast, consistent across chunks, and avoids
leftover {{...}} markup in the output.

Safe to re-run: chunks whose output directory already exists and is
non-empty are skipped.

Usage:
    python data/extract_wikipedia.py
    python data/extract_wikipedia.py --processes 8
"""
import argparse
import subprocess
import sys
from pathlib import Path


def extract_one(src: Path, out_dir: Path, processes: int) -> str:
    if out_dir.exists() and any(out_dir.iterdir()):
        return f"skip (already extracted): {src.name}"

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "wikiextractor.WikiExtractor",
        str(src),
        "--json",
        "--discard_empty",
        "--no-templates",
        "-b", "100M",
        "--processes", str(processes),
        "-o", str(out_dir),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return f"FAILED: {src.name}: {result.stderr.strip()[-500:]}"
    return f"ok: {src.name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/wikipedia/raw")
    parser.add_argument("--out-dir", default="data/wikipedia/extracted")
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    chunks = sorted(raw_dir.glob("*.bz2"))
    if not chunks:
        print(f"no .bz2 chunks found in {raw_dir}; run download_wikipedia.py first")
        sys.exit(1)

    print(f"chunks to extract: {len(chunks)}")
    failures = []
    for i, src in enumerate(chunks, 1):
        result = extract_one(src, out_dir / src.stem, args.processes)
        print(f"[{i}/{len(chunks)}] {result}")
        if result.startswith("FAILED"):
            failures.append(result)

    if failures:
        print(f"\n{len(failures)} chunk(s) failed:")
        for f in failures:
            print(f"  {f}")
        sys.exit(1)

    print(f"\ndone. extracted output in {out_dir}")


if __name__ == "__main__":
    main()
