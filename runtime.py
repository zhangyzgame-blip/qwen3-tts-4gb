"""Load a stock Qwen3-TTS 12Hz 1.7B Base model and synthesize one utterance."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch


BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
MODES = ("cpu", "cuda-graph", "cuda-hybrid")
CUDA_DEVICE = torch.device("cuda:0")


@dataclass(frozen=True)
class SynthesisResult:
    samples: np.ndarray
    sample_rate: int
    seconds: float
    generation_seconds: float
    decode_seconds: float
    cuda_peak_allocated_mib: float | None
    cuda_peak_reserved_mib: float | None
    audio_frames: int
    ended_with_eos: bool

    @property
    def audio_seconds(self) -> float:
        return len(self.samples) / self.sample_rate


class VoiceRuntime:
    """Keep a model and the caller's voice reference ready for serial requests."""

    def __init__(self, model, reference_audio, *, reference_text=None, mode="cuda-graph", language="Auto", threads=6):
        if mode not in MODES:
            raise ValueError(f"Choose one of {', '.join(MODES)}")
        if threads < 1:
            raise ValueError("threads must be positive")
        reference = Path(reference_audio).expanduser().resolve(strict=True)
        if not reference.is_file():
            raise ValueError("Reference audio must be a local file")
        reference_text = reference_text.strip() if reference_text else None
        source = str(model)
        model_directory = Path(source).expanduser()
        local_weights = model_directory.is_dir()
        if local_weights:
            source = str(model_directory.resolve())

        self.mode = mode
        self.language = language
        self.cuda = mode != "cpu"
        self.lock = Lock()
        if self.cuda:
            if not torch.cuda.is_available():
                raise RuntimeError("The selected mode requires a CUDA device")
            with torch.cuda.device(CUDA_DEVICE):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("The selected mode requires BF16 support on CUDA device 0")

        from qwen_tts import Qwen3TTSModel

        torch.set_num_threads(threads)
        self.model = Qwen3TTSModel.from_pretrained(
            source,
            device_map="cpu",
            dtype=torch.bfloat16 if self.cuda else torch.float32,
            attn_implementation="sdpa",
            local_files_only=local_weights,
        )
        config = self.model.model.config
        if (config.tokenizer_type, config.tts_model_size, config.tts_model_type) != (
            "qwen3_tts_tokenizer_12hz", "1b7", "base"
        ):
            raise ValueError("Use the Qwen3-TTS-12Hz-1.7B-Base model")

        if self.cuda:
            from cuda_runtime import ResidentCudaVoice

            runtime = ResidentCudaVoice(
                self.model, reference, reference_text=reference_text,
                x_vector_only_mode=not bool(reference_text),
            )
            with torch.cuda.device(CUDA_DEVICE):
                runtime.warmup()
                if mode == "cuda-hybrid":
                    runtime.enable_hybrid()
            self.prompt = runtime.prompt
        else:
            self.prompt = self.model.create_voice_clone_prompt(
                ref_audio=str(reference), ref_text=reference_text,
                x_vector_only_mode=not bool(reference_text),
            )

    @torch.inference_mode()
    def synthesize(self, text, *, max_new_tokens=None, seed=42, non_streaming_mode=None):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must contain an utterance")
        if max_new_tokens is None:
            max_new_tokens = 3712 if self.mode == "cuda-hybrid" else 512
        if not isinstance(max_new_tokens, int) or max_new_tokens < 2:
            raise ValueError("max_new_tokens must be an integer of at least 2")
        if non_streaming_mode is None:
            non_streaming_mode = self.mode != "cuda-hybrid"

        codec = self.model.model.speech_tokenizer
        talker = self.model.model.talker
        decode_started = None
        audio_frames = None
        ended_with_eos = False

        device_context = torch.cuda.device(CUDA_DEVICE) if self.cuda else nullcontext()
        with self.lock, device_context:
            original_decode = codec.decode
            original_generate = talker.generate

            def measure_decode(codes):
                nonlocal decode_started, audio_frames
                if self.cuda:
                    torch.cuda.synchronize()
                decode_started = perf_counter()
                audio_frames = len(codes[0]["audio_codes"])
                return original_decode(codes)

            def track_eos(**kwargs):
                nonlocal ended_with_eos
                result = original_generate(**kwargs)
                ended_with_eos = result.sequences[0, -1].item() == talker.config.codec_eos_token_id
                return result

            if seed is not None:
                torch.manual_seed(seed)
            if self.cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            codec.decode = measure_decode
            talker.generate = track_eos
            started = perf_counter()
            try:
                waves, sample_rate = self.model.generate_voice_clone(
                    text=text, language=self.language, voice_clone_prompt=self.prompt,
                    non_streaming_mode=non_streaming_mode, max_new_tokens=max_new_tokens,
                )
                if self.cuda:
                    torch.cuda.synchronize()
                finished = perf_counter()
                allocated = torch.cuda.max_memory_allocated() / 2**20 if self.cuda else None
                reserved = torch.cuda.max_memory_reserved() / 2**20 if self.cuda else None
            finally:
                codec.decode = original_decode
                talker.generate = original_generate

        if decode_started is None or audio_frames is None or len(waves) != 1:
            raise RuntimeError("Expected a single decoded waveform")
        return SynthesisResult(
            samples=waves[0], sample_rate=sample_rate, seconds=finished - started,
            generation_seconds=decode_started - started, decode_seconds=finished - decode_started,
            cuda_peak_allocated_mib=allocated, cuda_peak_reserved_mib=reserved,
            audio_frames=audio_frames, ended_with_eos=ended_with_eos,
        )
