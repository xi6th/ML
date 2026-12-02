"""Collects labeled (audio, transcript) pairs of your own voice, to train
finetune_whisper.py's personalized speech-to-text adapter for Javis.

Two modes feed the same growing dataset (data/voice_samples.jsonl +
data/voice_samples/*.wav):

- read-aloud: shows you a sentence, you read it aloud -- ground truth text
  is known exactly, so there's nothing to correct.
- dictation: you speak freely, Whisper transcribes it, and you type a
  correction if it got something wrong (or just press Enter to accept it).

Both modes reuse local_llm.py's recording/VAD/ASR machinery directly, so
there's nothing new to install.

Usage:
    python collect_voice_data.py --mode read-aloud --num-sentences 20
    python collect_voice_data.py --mode dictation
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "llm-agents"))
from local_llm import (  # noqa: E402
    Spinner, calibrate_silence_threshold, check_voice_prereqs,
    load_asr_pipeline, record_audio, transcribe,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "transformer-from-scratch" / "data"))
from generate_corpus import make_sentence  # noqa: E402


def next_sample_id(out_dir):
    existing = [int(p.stem) for p in out_dir.glob("*.wav") if p.stem.isdigit()]
    return (max(existing) + 1) if existing else 1


def save_sample(out_dir, manifest_path, sample_id, audio_int16, sample_rate, text, mode, asr_guess=None):
    wav_path = out_dir / f"{sample_id:04d}.wav"
    wavfile.write(wav_path, sample_rate, audio_int16)
    entry = {"id": f"{sample_id:04d}", "audio": str(wav_path), "text": text, "mode": mode}
    if asr_guess is not None:
        entry["asr_guess"] = asr_guess
    with open(manifest_path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return wav_path


def run_read_aloud(out_dir, manifest_path, sample_rate, silence_threshold, max_seconds, num_sentences, seed):
    print(f"(seed: {seed})")
    print(f"Read-aloud mode -- {num_sentences} sentences. Just start reading when you see one; "
          "recording stops automatically when you pause.\n")

    rng = random.Random(seed)
    seen = set()
    sample_id = next_sample_id(out_dir)
    collected = 0

    while collected < num_sentences:
        sentence = make_sentence(rng)
        tries = 0
        while sentence in seen and tries < 50:
            sentence = make_sentence(rng)
            tries += 1
        seen.add(sentence)

        print(f'[{collected + 1}/{num_sentences}] Read this aloud:\n  "{sentence}"')
        audio = record_audio(sample_rate, silence_threshold, max_seconds=max_seconds)
        if audio.size == 0:
            print("(heard nothing, try again)\n")
            continue

        keep = input("keep this take? [Y/n] ").strip().lower()
        if keep == "n":
            print("(discarded, try again)\n")
            continue

        wav_path = save_sample(out_dir, manifest_path, sample_id, audio, sample_rate, sentence, "read-aloud")
        print(f"(saved as {wav_path.name})\n")
        sample_id += 1
        collected += 1

    print(f"Done -- collected {collected} read-aloud samples.")


def run_dictation(out_dir, manifest_path, sample_rate, silence_threshold, max_seconds, asr_model, max_utterances):
    asr_pipe = load_asr_pipeline(asr_model)
    print("Dictation mode -- speak freely, correct the transcription if it's wrong. Ctrl-C to stop.\n")

    sample_id = next_sample_id(out_dir)
    collected = 0
    try:
        while max_utterances is None or collected < max_utterances:
            audio = record_audio(sample_rate, silence_threshold, max_seconds=max_seconds)
            if audio.size == 0:
                continue
            guess = transcribe(asr_pipe, audio, sample_rate)
            if not guess:
                print("(heard nothing, try again)\n")
                continue

            print(f'Whisper heard: "{guess}"')
            correction = input("Press Enter to accept, or type the correction: ").strip()
            text = correction if correction else guess
            asr_guess = guess if correction else None

            wav_path = save_sample(out_dir, manifest_path, sample_id, audio, sample_rate, text, "dictation", asr_guess)
            print(f"(saved as {wav_path.name})\n")
            sample_id += 1
            collected += 1
    except KeyboardInterrupt:
        print()

    print(f"Done -- collected {collected} dictation samples.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["read-aloud", "dictation"], required=True)
    parser.add_argument("--out-dir", default="data/voice_samples")
    parser.add_argument("--manifest", default="data/voice_samples.jsonl")
    parser.add_argument("--num-sentences", type=int, default=20, help="read-aloud only: how many prompts this session")
    parser.add_argument("--max-utterances", type=int, default=None, help="dictation only: optional cap, else Ctrl-C to stop")
    parser.add_argument("--voice-rate", type=int, default=16000)
    parser.add_argument("--max-seconds", type=int, default=15)
    parser.add_argument("--asr-model", default="openai/whisper-base.en", help="dictation only: model used to produce the draft transcription you correct")
    parser.add_argument("--seed", type=int, default=None, help="read-aloud only: defaults to the current time")
    args = parser.parse_args()

    check_voice_prereqs()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)

    silence_threshold = calibrate_silence_threshold(args.voice_rate)
    print(f"(background noise level: {silence_threshold:.0f})\n")

    if args.mode == "read-aloud":
        seed = args.seed if args.seed is not None else int(time.time())
        run_read_aloud(out_dir, manifest_path, args.voice_rate, silence_threshold, args.max_seconds, args.num_sentences, seed)
    else:
        run_dictation(out_dir, manifest_path, args.voice_rate, silence_threshold, args.max_seconds, args.asr_model, args.max_utterances)


if __name__ == "__main__":
    main()
