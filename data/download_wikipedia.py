"""Downloads the English Wikipedia articles-multistream dump.

Fetches the dump's file manifest and md5sums directly from dumps.wikimedia.org,
then downloads every chunk of the `articlesmultistreamdump` job to
data/wikipedia/raw/, verifying each file's checksum. Safe to re-run: files that
already exist with the correct size and md5 are skipped, so an interrupted run
just picks up where it left off.

Downloads sequentially by default (--concurrency 1): testing showed even 4
concurrent connections got an immediate HTTP 429 from Wikimedia's dumps
mirror, so each chunk is retried with exponential backoff on failure rather
than relying on parallelism for speed.

Usage:
    python data/download_wikipedia.py
    python data/download_wikipedia.py --date 20260801 --concurrency 1
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://dumps.wikimedia.org/enwiki"
USER_AGENT = "wikipedia-corpus-fetcher/1.0 (local ML data pipeline)"
MAX_RETRIES = 6
RETRY_BACKOFF_SECONDS = 20  # multiplied by attempt number: 20s, 40s, 60s, ...


def fetch_json(url: str) -> dict:
    return json.loads(fetch_text(url))


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def latest_dump_date() -> str:
    # dumps.wikimedia.org/enwiki/latest/ redirects don't give a clean date, so
    # instead list the enwiki index and take the newest fully-dated directory.
    text = fetch_text(f"{BASE_URL}/")
    dates = sorted(set(re.findall(r'href="(\d{8})/"', text)))
    if not dates:
        raise RuntimeError("could not determine latest dump date from enwiki index")
    return dates[-1]


def get_chunk_files(date: str) -> list[str]:
    status = fetch_json(f"{BASE_URL}/{date}/dumpstatus.json")
    job = status["jobs"]["articlesmultistreamdump"]
    if job.get("status") != "done":
        raise RuntimeError(f"dump {date} articlesmultistreamdump job is not done yet (status={job.get('status')})")
    return sorted(name for name in job["files"] if "index" not in name)


def get_md5sums(date: str) -> dict[str, str]:
    text = fetch_text(f"{BASE_URL}/{date}/enwiki-{date}-md5sums.txt")
    sums = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            digest, name = parts
            sums[name] = digest
    return sums


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid(path: Path, expected_md5: str | None) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if expected_md5 is None:
        return True
    return md5_of(path) == expected_md5


def download_one(name: str, date: str, out_dir: Path, expected_md5: str | None) -> str:
    dest = out_dir / name
    if is_valid(dest, expected_md5):
        return f"skip (already valid): {name}"

    url = f"{BASE_URL}/{date}/{name}"
    last_err = "unknown error"
    for attempt in range(1, MAX_RETRIES + 1):
        # No -q: wget's own error line (e.g. "ERROR 429: Too Many Requests") is
        # useful for diagnostics on failure; capture_output keeps it off stdout.
        result = subprocess.run(
            # --read-timeout: abort and let our own retry loop handle it if a
            # connection stalls with no data for 60s, instead of wget's 900s default.
            ["wget", "-c", "--read-timeout=60", "--tries=1", "--user-agent", USER_AGENT, "-O", str(dest), url],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and is_valid(dest, expected_md5):
            suffix = f" (attempt {attempt})" if attempt > 1 else ""
            return f"ok: {name}{suffix}"

        stderr_lines = [l for l in result.stderr.splitlines() if l.strip()]
        last_err = stderr_lines[-1].strip() if stderr_lines else f"wget exit {result.returncode}"
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS * attempt)

    return f"FAILED: {name} after {MAX_RETRIES} attempts: {last_err}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=None, help="dump date YYYYMMDD (default: latest available)")
    parser.add_argument("--out-dir", default="data/wikipedia/raw")
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)

    date = args.date or latest_dump_date()
    print(f"dump date: {date}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = get_chunk_files(date)
    print(f"chunk files to download: {len(files)}")

    try:
        md5sums = get_md5sums(date)
    except Exception as e:
        print(f"warning: could not fetch md5sums ({e}); proceeding without checksum verification")
        md5sums = {}

    failures = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(download_one, name, date, out_dir, md5sums.get(name)): name
            for name in files
        }
        done = 0
        for future in as_completed(futures):
            done += 1
            result = future.result()
            print(f"[{done}/{len(files)}] {result}")
            if result.startswith("FAILED"):
                failures.append(result)

    if failures:
        print(f"\n{len(failures)} file(s) failed:")
        for f in failures:
            print(f"  {f}")
        sys.exit(1)

    print(f"\ndone. all {len(files)} chunks present in {out_dir}")


if __name__ == "__main__":
    main()
