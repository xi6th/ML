"""Builds the tokenized training corpus from extracted Wikipedia JSONL shards.

Trains (or reuses) a byte-level BPE tokenizer on a bounded text sample, then
streams every extracted article, tokenizes it, and appends the ids to two
flat binary files (train.bin / val.bin) with an <|endoftext|> separator
between articles. Training scripts read these files back via np.memmap, so
memory use stays flat regardless of corpus size — nothing here ever holds
more than one article's text in memory at a time.

The tokenization pass (the bulk of the runtime) is split across --workers
processes by shard file, each writing its own partial .bin pair; the parts
are concatenated into the final train.bin/val.bin at the end. Concatenation
order doesn't matter for training (batches are sampled from random windows
regardless), and every worker's output already ends on a clean article
boundary (each article's ids are always followed by a complete
<|endoftext|> id), so a raw byte-level concatenation is safe.

Usage:
    python data/prepare_wikipedia.py
    python data/prepare_wikipedia.py --vocab-size 32000 --sample-bytes 2000000000 --workers 8
"""
import argparse
import json
import multiprocessing as mp
import shutil
import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tokenizer import encode, eot_array, load_tokenizer, train_tokenizer, vocab_size as tok_vocab_size


def find_shards(extracted_dir: Path) -> list[Path]:
    return sorted(p for p in extracted_dir.rglob("*") if p.is_file())


def iter_articles(shards: list[Path]) -> Iterator[str]:
    for shard in shards:
        with shard.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                title, body = doc.get("title", ""), doc.get("text", "")
                if not body:
                    continue
                yield f"{title}\n\n{body}" if title else body


def sample_texts(shards: list[Path], byte_cap: int) -> Iterator[str]:
    seen = 0
    for text in iter_articles(shards):
        yield text
        seen += len(text.encode("utf-8"))
        if seen >= byte_cap:
            return


def _process_group(worker_id: int, shards: list[Path], tokenizer_path: str, val_every: int,
                    train_out: str, val_out: str) -> tuple[int, int]:
    tok = load_tokenizer(tokenizer_path)
    eot_arr = eot_array(tok)
    n_articles = 0
    n_tokens = 0
    with open(train_out, "wb") as train_f, open(val_out, "wb") as val_f:
        for i, text in enumerate(iter_articles(shards)):
            ids = encode(text, tok)
            out_f = val_f if (i % val_every == 0) else train_f
            ids.tofile(out_f)
            eot_arr.tofile(out_f)
            n_articles += 1
            n_tokens += len(ids) + 1
            if n_articles % 50_000 == 0:
                print(f"  [worker {worker_id}] {n_articles:,} articles, {n_tokens:,} tokens so far")
    return n_articles, n_tokens


def _concat_and_remove(parts: list[Path], dest: Path):
    with dest.open("wb") as out:
        for p in parts:
            with p.open("rb") as f:
                shutil.copyfileobj(f, out, length=1 << 20)
            p.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted-dir", default="data/wikipedia/extracted")
    parser.add_argument("--tokenizer", default="data/wikipedia/tokenizer.json")
    parser.add_argument("--train-bin", default="data/wikipedia/train.bin")
    parser.add_argument("--val-bin", default="data/wikipedia/val.bin")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--sample-bytes", type=int, default=2_000_000_000)
    parser.add_argument("--val-every", type=int, default=100, help="every Nth article goes to validation")
    parser.add_argument("--force-retrain-tokenizer", action="store_true")
    parser.add_argument("--workers", type=int, default=8, help="parallel processes for the tokenization pass")
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)

    extracted_dir = Path(args.extracted_dir)
    shards = find_shards(extracted_dir)
    if not shards:
        print(f"no extracted shards found under {extracted_dir}; run extract_wikipedia.py first")
        sys.exit(1)
    print(f"found {len(shards)} extracted shard files")

    tokenizer_path = Path(args.tokenizer)
    if tokenizer_path.exists() and not args.force_retrain_tokenizer:
        print(f"loading existing tokenizer from {tokenizer_path}")
        tok = load_tokenizer(str(tokenizer_path))
    else:
        print(f"training tokenizer (vocab_size={args.vocab_size}) on up to {args.sample_bytes:,} bytes of sample text")
        tok = train_tokenizer(
            sample_texts(shards, args.sample_bytes),
            vocab_size=args.vocab_size,
            save_path=str(tokenizer_path),
        )
    print(f"tokenizer vocab size: {tok_vocab_size(tok)}")

    train_path = Path(args.train_bin)
    val_path = Path(args.val_bin)
    train_path.parent.mkdir(parents=True, exist_ok=True)

    n_workers = max(1, args.workers)
    groups = [shards[i::n_workers] for i in range(n_workers)]
    train_parts = [train_path.with_suffix(f".part{i}.bin") for i in range(n_workers)]
    val_parts = [val_path.with_suffix(f".part{i}.bin") for i in range(n_workers)]

    print(f"tokenizing with {n_workers} worker processes...")
    with mp.Pool(n_workers) as pool:
        results = pool.starmap(
            _process_group,
            [
                (i, groups[i], str(tokenizer_path), args.val_every, str(train_parts[i]), str(val_parts[i]))
                for i in range(n_workers)
            ],
        )
    n_articles = sum(r[0] for r in results)
    n_tokens = sum(r[1] for r in results)

    print("concatenating worker outputs...")
    _concat_and_remove(train_parts, train_path)
    _concat_and_remove(val_parts, val_path)

    print(f"done. {n_articles:,} articles, {n_tokens:,} tokens total")
    print(f"train.bin: {train_path.stat().st_size:,} bytes")
    print(f"val.bin:   {val_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
