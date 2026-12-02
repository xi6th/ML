"""Asks a question to a small, free, open-weight instruction-tuned model
running entirely locally via transformers -- no API key, no per-token
billing. Downloads the model from Hugging Face once (free) and then runs
inference on this machine's CPU.

Default model is Qwen2.5-1.5B-Instruct, with the Claude-distilled LoRA
adapter (checkpoints/distill_lora_best) applied by default, since that's
the model this CLI exists to let you test.

Usage:
    python local_llm.py                              # interactive chat with the distilled model
    python local_llm.py "What is the capital of France?"
    python local_llm.py "..." --adapter checkpoints/distill_lora_v1_0.5b  # compare against the old adapter
    python local_llm.py "..." --no-adapter            # plain base model, no distillation
    python local_llm.py "..." --model Qwen/Qwen2.5-0.5B-Instruct --no-adapter  # faster, smaller, no adapter
    python local_llm.py --voice                       # Judy: just start talking, no wake word needed. Speaks in the cloned voice by default.
    python local_llm.py --voice --no-clone-voice       # use the plain, lightweight default voice instead (saves ~4.2GB RAM)

Voice mode uses openai/whisper-base.en (speech-to-text), plus the system's
arecord/aplay (alsa-utils) for audio capture/playback -- no cloud API.
Recording starts and stops automatically via a simple energy-based
voice-activity detector, calibrated to the room's background noise once at
startup. Every utterance it hears is answered directly -- no wake word
needed.

Text-to-speech defaults to Coqui XTTS-v2 (the one dependency this project
adds -- see requirements.txt for the CPU-specific install command), cloning
the voice from DEFAULT_CLONE_VOICE. Non-commercial license (CPML) -- fine
for personal/internal use. Adds ~4.2GB RAM on top of the LLM and Whisper,
and CPU synthesis runs at roughly 3x real-time (a 24s reply takes ~70s to
synthesize) -- replies are spoken sentence-by-sentence as they're ready
rather than all at once, and voice mode defaults to shorter replies
(--max-new-tokens 100) to keep this bearable. Pass --no-clone-voice for the
original lightweight fixed voice (facebook/mms-tts-eng, a few hundred MB,
much faster) if the RAM/latency cost isn't worth it.
"""
import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from peft import PeftModel
from scipy.io import wavfile
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    VitsModel,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    pipeline,
)

ASSISTANT_NAME = "Judy"
DEFAULT_CLONE_VOICE = "/data/Shared/Free1-restore-staging/Project/Business/Habintra/Documents/Welcome to Luminary  (1).mp3"


class Spinner:
    """Simple terminal spinner for waits that otherwise show no progress
    (tokenizer/adapter loading, model.generate()). Left alone during base
    model weight loading, which already gets its own tqdm progress bar from
    transformers -- overlapping the two would just garble the terminal."""

    FRAMES = "|/-\\"

    def __init__(self, message):
        self.message = message
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)

    def _spin(self):
        for frame in itertools.cycle(self.FRAMES):
            if self._stop.is_set():
                break
            sys.stdout.write(f"\r{self.message} {frame}")
            sys.stdout.flush()
            time.sleep(0.1)
        sys.stdout.write("\r" + " " * (len(self.message) + 2) + "\r")
        sys.stdout.flush()

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        self._thread.join()


def load_model(model_name, adapter):
    if adapter is not None:
        meta = json.loads((Path(adapter) / "distill_meta.json").read_text())
        model_name = meta["base_model"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with Spinner("loading tokenizer..."):
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
    if adapter is not None:
        with Spinner("loading adapter..."):
            model = PeftModel.from_pretrained(model, adapter)
    model.train(False)
    return tokenizer, model, device


def generate(tokenizer, model, device, messages, max_new_tokens, temperature):
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)
    with Spinner("thinking..."), torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(response, skip_special_tokens=True)


def check_voice_prereqs():
    missing = [cmd for cmd in ("arecord", "aplay") if shutil.which(cmd) is None]
    if missing:
        raise RuntimeError(
            f"Voice mode requires {' and '.join(missing)} (from alsa-utils) on PATH. "
            "Install with: sudo apt install alsa-utils"
        )


def load_asr_pipeline(model_name, adapter=None):
    with Spinner("loading speech-to-text model..."):
        if adapter is None:
            return pipeline("automatic-speech-recognition", model=model_name)

        meta = json.loads((Path(adapter) / "whisper_meta.json").read_text())
        base_model_name = meta["base_model"]
        processor = WhisperProcessor.from_pretrained(base_model_name)
        base_model = WhisperForConditionalGeneration.from_pretrained(base_model_name, dtype=torch.float32)
        model = PeftModel.from_pretrained(base_model, adapter).merge_and_unload()
        model.train(False)
        return pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
        )


class VitsTTS:
    """Wraps the default fixed-voice TTS model behind the same
    .synthesize(text) -> (pcm16, sample_rate) interface ClonedTTS uses, so
    the rest of this file doesn't need to know which backend is active."""

    def __init__(self, tokenizer, model):
        self.tokenizer = tokenizer
        self.model = model

    def synthesize(self, text):
        inputs = self.tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = self.model(**inputs).waveform.squeeze().numpy()
        sample_rate = self.model.config.sampling_rate
        pcm16 = (np.clip(waveform, -1.0, 1.0) * 32767).astype(np.int16)
        return pcm16, sample_rate


class ClonedTTS:
    """Coqui XTTS-v2 voice cloning: same .synthesize(text) interface as
    VitsTTS, but conditioned on a reference speaker clip instead of using a
    single fixed voice."""

    def __init__(self, tts_api, speaker_wav, language="en"):
        self.tts_api = tts_api
        self.speaker_wav = speaker_wav
        self.language = language

    def synthesize(self, text):
        waveform = self.tts_api.tts(text=text, speaker_wav=self.speaker_wav, language=self.language)
        waveform = np.asarray(waveform, dtype=np.float32)
        sample_rate = self.tts_api.synthesizer.output_sample_rate
        pcm16 = (np.clip(waveform, -1.0, 1.0) * 32767).astype(np.int16)
        return pcm16, sample_rate


def prepare_voice_reference(source_path, cache_dir="data/voice_reference"):
    """Converts a reference audio clip (any format ffmpeg reads) into a
    clean mono 24kHz WAV for XTTS's speaker_wav input, caching the result so
    repeat runs don't reconvert. Reuses ffmpeg, already present on this
    system (confirmed via ffprobe earlier), rather than trusting the TTS
    package's own MP3-loading path."""
    source_path = Path(source_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    wav_path = cache_dir / f"{source_path.stem}.wav"
    if not wav_path.exists():
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(source_path), "-ac", "1", "-ar", "24000", str(wav_path)],
            check=True, capture_output=True,
        )
    return wav_path


def _patch_transformers_for_coqui():
    """coqui-tts (0.27.5) expects transformers.pytorch_utils.isin_mps_friendly,
    an MPS-compatibility helper removed from current transformers (5.14.1) --
    coqui-tts declares only transformers>=4.57 with no upper bound, so pip
    happily installs it alongside a much newer transformers than it was
    built against. Re-adding this one trivial helper (plain torch.isin works
    fine here since this machine has no MPS device anyway) avoids downgrading
    transformers, which the rest of this project depends on and has already
    been validated against."""
    import transformers.pytorch_utils as pu
    if not hasattr(pu, "isin_mps_friendly"):
        pu.isin_mps_friendly = lambda elements, test_elements: torch.isin(elements, test_elements)


def load_tts(model_name, clone_voice=None):
    if clone_voice is None:
        with Spinner("loading text-to-speech model..."):
            tts_tokenizer = AutoTokenizer.from_pretrained(model_name)
            tts_model = VitsModel.from_pretrained(model_name)
            tts_model.train(False)
        return VitsTTS(tts_tokenizer, tts_model)

    with Spinner("loading voice-cloning model (first run downloads several GB)..."):
        os.environ["COQUI_TOS_AGREED"] = "1"  # non-interactive acceptance of the CPML license, since the user already chose this feature knowingly
        _patch_transformers_for_coqui()
        from TTS.api import TTS as CoquiTTS

        speaker_wav = prepare_voice_reference(clone_voice)
        tts_api = CoquiTTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=False)
    return ClonedTTS(tts_api, str(speaker_wav))


def _rms(chunk_bytes):
    samples = np.frombuffer(chunk_bytes, dtype=np.int16)
    if len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def calibrate_silence_threshold(sample_rate, calibrate_seconds=1.0, multiplier=4.0, floor=200.0):
    """Measures a few moments of background noise so the voice-activity
    detector's speech threshold adapts to this room/mic instead of relying
    on one guessed constant that would likely be wrong in many setups."""
    with Spinner("calibrating microphone (stay quiet for a moment)..."):
        result = subprocess.run(
            ["arecord", "-q", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1",
             "-d", str(max(1, round(calibrate_seconds))), "-t", "raw"],
            stdout=subprocess.PIPE, check=True,
        )
    baseline_rms = _rms(result.stdout)
    return max(floor, baseline_rms * multiplier)


def record_audio(sample_rate, silence_threshold, max_seconds=30, chunk_ms=50, prebuffer_ms=300, trailing_silence_ms=1200):
    """Streams raw PCM from arecord and applies a simple energy-based
    voice-activity detector: waits (buffering a short pre-roll) until audio
    crosses silence_threshold, then keeps recording until it sees
    trailing_silence_ms of continuous quiet, or max_seconds is hit as a
    safety cap. Returns a 1-D int16 numpy array (empty if nothing was heard)."""
    chunk_samples = int(sample_rate * chunk_ms / 1000)
    chunk_bytes = chunk_samples * 2  # 16-bit mono
    prebuffer_chunks = max(1, prebuffer_ms // chunk_ms)
    trailing_silence_chunks = max(1, trailing_silence_ms // chunk_ms)
    max_chunks = int(max_seconds * 1000 / chunk_ms)

    proc = subprocess.Popen(
        ["arecord", "-q", "-f", "S16_LE", "-r", str(sample_rate), "-c", "1",
         "-d", str(max(1, round(max_seconds))), "-t", "raw"],
        stdout=subprocess.PIPE,
    )

    prebuffer = deque(maxlen=prebuffer_chunks)
    recorded = []
    speaking = False
    silence_run = 0

    try:
        with Spinner("listening... (recording stops automatically after you pause)"):
            for _ in range(max_chunks):
                chunk = proc.stdout.read(chunk_bytes)
                if not chunk:
                    break
                if len(chunk) % 2:
                    chunk = chunk[:-1]
                rms = _rms(chunk)

                if not speaking:
                    prebuffer.append(chunk)
                    if rms > silence_threshold:
                        speaking = True
                        recorded.extend(prebuffer)
                        silence_run = 0
                else:
                    recorded.append(chunk)
                    if rms > silence_threshold:
                        silence_run = 0
                    else:
                        silence_run += 1
                        if silence_run >= trailing_silence_chunks:
                            break
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

    if not recorded:
        return np.array([], dtype=np.int16)
    return np.frombuffer(b"".join(recorded), dtype=np.int16)


def transcribe(asr_pipe, audio_int16, sample_rate):
    with Spinner("transcribing..."):
        audio = audio_int16.astype(np.float32) / 32768.0
        result = asr_pipe({"raw": audio, "sampling_rate": sample_rate})
    return result["text"].strip()


def speak(tts, text):
    """Synthesizes and plays one sentence at a time instead of the whole
    reply in one call: XTTS-v2 on CPU runs at roughly 3x real-time (a 24s
    reply took 70s to synthesize in testing), so waiting for the entire
    reply before any sound plays makes long replies feel like they've
    hung. Splitting means the first sentence starts playing in a few
    seconds instead of a minute, even though total synthesis time is the
    same either way."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    for sentence in sentences or [text]:
        with Spinner("synthesizing speech..."):
            pcm16, sample_rate = tts.synthesize(sentence)

            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.close()
            wav_path = Path(tmp.name)
            wavfile.write(wav_path, sample_rate, pcm16)

        try:
            subprocess.run(["aplay", "-q", str(wav_path)], check=True)
        finally:
            wav_path.unlink(missing_ok=True)


def _listen_once(asr_pipe, sample_rate, silence_threshold, record_seconds):
    """One VAD-gated record+transcribe cycle. Returns '' if nothing usable
    was heard (silence, or audio too short/quiet to transcribe)."""
    audio = record_audio(sample_rate, silence_threshold, max_seconds=record_seconds)
    if audio.size == 0:
        return ""
    return transcribe(asr_pipe, audio, sample_rate)


def run_voice(tokenizer, model, device, asr_pipe, tts, max_new_tokens, temperature, record_seconds, sample_rate):
    print(f"{ASSISTANT_NAME} -- just start talking, no wake word needed. Say or type 'exit' to leave. Ctrl-C also works.\n")
    silence_threshold = calibrate_silence_threshold(sample_rate)
    print(f"(background noise level: {silence_threshold:.0f} -- recalibrate by restarting if this seems off)\n")

    history = [{"role": "system", "content": f"Your name is {ASSISTANT_NAME}, a helpful local voice assistant."}]
    try:
        while True:
            command_text = _listen_once(asr_pipe, sample_rate, silence_threshold, record_seconds)
            if not command_text:
                continue
            print(f"you said: {command_text}")

            if command_text.strip().lower().rstrip(".!?") in ("exit", "quit"):
                break

            history.append({"role": "user", "content": command_text})
            reply = generate(tokenizer, model, device, history, max_new_tokens, temperature)
            print(reply + "\n")
            history.append({"role": "assistant", "content": reply})
            speak(tts, reply)
    except KeyboardInterrupt:
        print()


def run_interactive(tokenizer, model, device, max_new_tokens, temperature):
    print(f"{ASSISTANT_NAME} -- type 'exit', 'quit', or Ctrl-D to leave. Type 'reset' to clear history.\n")
    system_message = {"role": "system", "content": f"Your name is {ASSISTANT_NAME}, a helpful local assistant."}
    history = [system_message]
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input.lower() == "reset":
            history = [system_message]
            print("(conversation history cleared)\n")
            continue

        history.append({"role": "user", "content": user_input})
        reply = generate(tokenizer, model, device, history, max_new_tokens, temperature)
        print(reply + "\n")
        history.append({"role": "assistant", "content": reply})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", default=None, help="The question/prompt to send to the model. Omit for interactive chat mode.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/distill_lora_best", help="Path to a LoRA adapter directory (default: the Claude-distilled model)")
    parser.add_argument("--no-adapter", action="store_true", help="Use the plain base model with no adapter applied")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max reply length in tokens (default: 300 for typed chat, 100 for voice mode -- shorter replies synthesize much faster, especially with --clone-voice)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--voice", action="store_true", help="Voice assistant mode: speak your question, hear the reply")
    parser.add_argument("--asr-model", default="openai/whisper-base.en", help="Speech-to-text model (voice mode)")
    parser.add_argument("--asr-adapter", default=None, help="Path to a personalized Whisper LoRA adapter from finetune_whisper.py (e.g. checkpoints/whisper_lora_best). Omit to use the plain base ASR model.")
    parser.add_argument("--tts-model", default="facebook/mms-tts-eng", help="Text-to-speech model (voice mode, ignored when --clone-voice is set)")
    parser.add_argument("--clone-voice", default=DEFAULT_CLONE_VOICE, help=f"Path to a reference audio clip; {ASSISTANT_NAME} speaks in a clone of that voice (via Coqui XTTS-v2) instead of the default fixed voice. Non-commercial license (CPML); adds ~4.2GB RAM and slower per-reply synthesis vs. the plain voice.")
    parser.add_argument("--no-clone-voice", action="store_true", help="Use the plain, lightweight default voice instead of the cloned one (saves ~4.2GB RAM)")
    parser.add_argument("--record-seconds", type=int, default=30, help="Safety cap on how long one utterance can run before auto-stopping, in seconds (voice mode)")
    parser.add_argument("--voice-rate", type=int, default=16000, help="Sample rate for recording/transcription (voice mode)")
    args = parser.parse_args()

    if args.max_new_tokens is None:
        args.max_new_tokens = 100 if args.voice else 300

    if args.voice and args.question is not None:
        parser.error("--voice cannot be combined with a question argument")

    if args.voice:
        check_voice_prereqs()  # fail fast, before downloading/loading three models

    load_dotenv()  # picks up HF_TOKEN from .env if present, for faster/unthrottled downloads

    adapter = None if args.no_adapter else args.adapter
    tokenizer, model, device = load_model(args.model, adapter)

    if args.voice:
        asr_pipe = load_asr_pipeline(args.asr_model, args.asr_adapter)
        clone_voice = None if args.no_clone_voice else args.clone_voice
        tts = load_tts(args.tts_model, clone_voice)
        run_voice(
            tokenizer, model, device, asr_pipe, tts,
            args.max_new_tokens, args.temperature, args.record_seconds, args.voice_rate,
        )
    elif args.question is None:
        run_interactive(tokenizer, model, device, args.max_new_tokens, args.temperature)
    else:
        reply = generate(tokenizer, model, device, [{"role": "user", "content": args.question}], args.max_new_tokens, args.temperature)
        print(reply)


if __name__ == "__main__":
    main()
