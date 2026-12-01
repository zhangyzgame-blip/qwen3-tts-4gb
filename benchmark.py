"""Run the three Mandarin samples and save their actual audio and timings."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parent
SAMPLES = (10, 30, 60)
TIMING_MODES = ("cpu", "mixed", "hybrid")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=TIMING_MODES, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--reference", type=Path, default=ROOT / "examples/reference.wav")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", nargs="+", type=int, choices=SAMPLES, default=SAMPLES)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=1, help="Number of passes over the selected samples")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")

    start = perf_counter()
    import soundfile
    from runtime import VoiceRuntime

    output = args.output or ROOT / "outputs" / args.mode
    output.mkdir(parents=True, exist_ok=True)
    mode = {"cpu": "cpu", "mixed": "cuda-graph", "hybrid": "cuda-hybrid"}[args.mode]
    runtime = VoiceRuntime(args.model, args.reference, mode=mode, threads=args.threads)
    if mode == "cpu":
        runtime.synthesize("风停了。", max_new_tokens=8, seed=42)
    print(json.dumps({"event": "ready", "mode": mode, "seconds": perf_counter() - start}), flush=True)
    reference_sha256 = hashlib.sha256(args.reference.read_bytes()).hexdigest()

    for trial in range(1, args.repeat + 1):
        trial_output = output if args.repeat == 1 else output / f"run-{trial:02d}"
        trial_output.mkdir(parents=True, exist_ok=True)
        for target in args.seconds:
            measure_sample(args, runtime, mode, target, trial, trial_output, reference_sha256, soundfile)


def measure_sample(args, runtime, mode, target, trial, output, reference_sha256, soundfile):
    text = (ROOT / "examples" / f"{target}s.txt").read_text(encoding="utf-8").strip()
    cap = {10: 256, 30: 640, 60: 1152}[target]
    print(json.dumps({"event": "start", "target_seconds": target, "mode": mode, "trial": trial}), flush=True)
    result = runtime.synthesize(
        text, seed=42, max_new_tokens=cap, non_streaming_mode=target == 10,
    )
    wav = output / f"{target}s.wav"
    write_start = perf_counter()
    soundfile.write(wav, result.samples, result.sample_rate, subtype="PCM_16")
    record = {
        "target_seconds": target,
        "trial": trial,
        "audio_seconds": result.audio_seconds,
        "synthesis_seconds": result.seconds,
        "generation_seconds": result.generation_seconds,
        "decode_seconds": result.decode_seconds,
        "wav_write_seconds": perf_counter() - write_start,
        "rtf": result.seconds / result.audio_seconds,
        "audio_per_wall": result.audio_seconds / result.seconds,
        "cuda_peak_allocated_mib": result.cuda_peak_allocated_mib,
        "cuda_peak_reserved_mib": result.cuda_peak_reserved_mib,
        "audio_frames": result.audio_frames,
        "ended_with_eos": result.ended_with_eos,
        "mode": mode,
        "threads": args.threads,
        "seed": 42,
        "max_new_tokens": cap,
        "progressive_text": target != 10,
        "condition": "x_vector_only",
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "reference_sha256": reference_sha256,
        "wav_sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
        "torch": version("torch"),
        "transformers": version("transformers"),
        "qwen_tts": version("qwen-tts"),
        "python": ".".join(map(str, sys.version_info[:3])),
    }
    (output / f"{target}s.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
