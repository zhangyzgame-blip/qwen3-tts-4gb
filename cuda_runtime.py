"""Resident BF16 inference for Qwen3-TTS 12Hz 1.7B Base."""

from __future__ import annotations

import inspect
import logging
from functools import wraps
from textwrap import dedent
from types import MethodType, SimpleNamespace

import torch
from transformers import DynamicCache, StaticCache
from transformers.generation.logits_process import SuppressTokensLogitsProcessor
from transformers.modeling_outputs import BaseModelOutputWithPast


logger = logging.getLogger(__name__)
CUDA = torch.device("cuda:0")
TALKER_LAYERS_DURING_LONG_DECODE = 18
TALKER_LAYERS_BETWEEN_SHORT_REQUESTS = 22
SHORT_DECODE_MAX_FRAMES = 160


def _sample_one_cuda(probs):
    # Use PyTorch's single-draw algorithm with a device-side validity check.
    valid = (probs.max() < float("inf")) & (probs.min() >= 0)
    torch._assert_async(valid & (probs.sum(dim=-1) > 0).all(), "Invalid sampling probabilities")
    race = torch.empty_like(probs).exponential_(1)
    torch.div(probs, race, out=race)
    return race.argmax(dim=-1, keepdim=True)


class _CachedSuppressTokens:
    def __init__(self, processor):
        self.tokens = processor.suppress_tokens
        self.mask = None

    def __call__(self, input_ids, scores):
        vocab_size = scores.shape[-1]
        if self.mask is None or self.mask.shape[0] != vocab_size or self.mask.device != scores.device:
            ids = torch.arange(vocab_size, device=scores.device)
            self.mask = torch.isin(ids, self.tokens.to(scores.device))
        return torch.where(self.mask, -float("inf"), scores)


def _replace_generation_expression(method, original, replacement, **bindings):
    # Keep the upstream generation loop and model forward, replacing only the
    # known expressions that synchronize CUDA on this inference path.
    method = inspect.unwrap(method)
    lines, first_line = inspect.getsourcelines(method)
    source = dedent("".join(lines))
    if source.count(original) != 1:
        raise ValueError(f"Unsupported generation implementation: {method.__qualname__}")
    updated = "\n" * (first_line - 1) + source.replace(original, replacement)
    namespace = {**method.__globals__, **bindings}
    exec(compile(updated, inspect.getfile(method), "exec", dont_inherit=True), namespace)
    return namespace[method.__name__]


def _optimize_talker_frames(talker):
    try:
        # The resident voice always prefills a multi-token prefix. Later
        # frames embed one token, so their cache position need not be read back.
        forward = _replace_generation_expression(
            type(talker).forward,
            "(cache_position is not None and cache_position[0] == 0)",
            "(inputs_embeds.shape[1] > 1)",
        )
        sample = _replace_generation_expression(
            type(talker)._sample,
            "torch.multinomial(probs, num_samples=1)",
            "_sample_one_cuda(probs)",
            _sample_one_cuda=_sample_one_cuda,
        )
    except (OSError, SyntaxError, TypeError, ValueError) as error:
        logger.warning("CUDA frame optimizations unavailable: %s", error)
        return

    get_processors = talker._get_logits_processor

    @wraps(get_processors)
    def get_cached_processors(*args, **kwargs):
        processors = get_processors(*args, **kwargs)
        for index, processor in enumerate(processors):
            if type(processor) is SuppressTokensLogitsProcessor:
                processors[index] = _CachedSuppressTokens(processor)
        return processors

    from transformers.utils import can_return_tuple

    talker.forward = MethodType(can_return_tuple(forward), talker)
    talker._sample = MethodType(sample, talker)
    talker._get_logits_processor = get_cached_processors


class TalkerCache(StaticCache):
    @property
    def is_compileable(self):
        # Keep the generation wrapper's 2D mask for Qwen's position calculation.
        return False


class HybridTalkerCache(DynamicCache):
    """Keep the first six Talker cache layers on CUDA and offload the rest."""

    def __init__(self, config):
        super().__init__(config=config, offloading=True, offload_only_non_sliding=False)
        self.first_offloaded_layer = 6

    def prefetch(self, layer_idx, only_non_sliding=True):
        index = layer_idx % len(self.layers)
        if index >= self.first_offloaded_layer:
            super().prefetch(index, only_non_sliding=False)

    def offload(self, layer_idx, only_non_sliding=True):
        if layer_idx >= self.first_offloaded_layer:
            super().offload(layer_idx, only_non_sliding=False)


def _capture(step):
    stream = torch.cuda.Stream(device=CUDA)
    current = torch.cuda.current_stream(CUDA)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        step()
    current.wait_stream(stream)
    torch.cuda.synchronize(CUDA)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = step()
    current.wait_stream(stream)
    return graph, output


class CodePredictorGraph:
    def __init__(self, predictor, hidden_size):
        self.predictor = predictor
        self.original_generate = predictor.generate
        config = predictor.model.config
        self.groups = config.num_code_groups - 1
        if self.groups != 15:
            raise ValueError("CUDA graph expects the 12 Hz 16-codebook model")
        dtype = predictor.dtype
        self.input = torch.zeros((1, 2, hidden_size), device=CUDA, dtype=dtype)
        self.output = torch.empty((1, self.groups), device=CUDA, dtype=torch.long)
        self.cache = StaticCache(config=config, max_cache_len=self.groups + 1)
        dummy = torch.zeros((1, config.num_key_value_heads, 1, config.head_dim), device=CUDA, dtype=dtype)
        for layer in self.cache.layers:
            layer.lazy_initialization(dummy)
        self.positions = [torch.arange(2, device=CUDA)]
        self.positions.extend(torch.tensor([step + 1], device=CUDA) for step in range(1, self.groups))
        keys = torch.arange(self.groups + 1, device=CUDA)
        self.masks = [
            {"full_attention": (keys <= positions[:, None]).view(1, 1, len(positions), -1)}
            for positions in self.positions
        ]
        self.graph, _ = _capture(self._step)

    def _step(self):
        predictor = self.predictor
        selected = None
        for step, (position, mask) in enumerate(zip(self.positions, self.masks)):
            embedded = self.input if step == 0 else predictor.model.codec_embedding[step - 1](selected)
            state = predictor.model(
                inputs_embeds=predictor.small_to_mtp_projection(embedded),
                attention_mask=mask,
                past_key_values=self.cache,
                cache_position=position,
                use_cache=True,
                output_hidden_states=False,
            )
            scores = predictor.lm_head[step](state.last_hidden_state[:, -1:, :])[:, 0, :].float() / 0.9
            cutoff = scores.topk(50).values[:, -1:]
            probabilities = scores.masked_fill(scores < cutoff, -float("inf")).softmax(dim=-1)
            # The one-sample PyTorch multinomial uses this exponential race.
            race = torch.empty_like(probabilities).exponential_(1)
            selected = (probabilities / race).argmax(dim=-1, keepdim=True)
            self.output[:, step:step + 1].copy_(selected)

    def generate(self, **kwargs):
        embedded = kwargs["inputs_embeds"]
        if (
            embedded.shape != self.input.shape
            or kwargs.get("max_new_tokens") != self.groups
            or kwargs.get("do_sample") is not True
            or kwargs.get("top_p") != 1.0
            or kwargs.get("top_k") != 50
            or kwargs.get("temperature") != 0.9
        ):
            return self.original_generate(**kwargs)
        self.input.copy_(embedded)
        self.graph.replay()
        return SimpleNamespace(sequences=self.output)


class TalkerStepGraph:
    def __init__(self, backbone, original_forward, cached, embedded, position, rope, max_new_tokens):
        prefix = cached.layers[0].keys.shape[2]
        capacity = ((prefix + max_new_tokens + 63) // 64) * 64
        self.cache = TalkerCache(config=backbone.config, max_cache_len=capacity)
        for target, source in zip(self.cache.layers, cached.layers):
            target.lazy_initialization(source.keys)
            target.keys[:, :, :prefix].copy_(source.keys)
            target.values[:, :, :prefix].copy_(source.values)
        self.embedded = embedded.clone()
        self.position = position.clone()
        self.rope = rope.clone()
        self.indices = torch.arange(capacity, device=CUDA)
        self.mask = (self.indices <= self.position[0]).view(1, 1, 1, -1)

        def step():
            return original_forward(
                inputs_embeds=self.embedded,
                attention_mask=self.mask,
                position_ids=self.rope,
                past_key_values=self.cache,
                cache_position=self.position,
                output_hidden_states=False,
                use_cache=True,
            ).last_hidden_state

        self.graph, self.output = _capture(step)

    def replay(self, embedded, position, rope):
        self.embedded.copy_(embedded)
        self.position.copy_(position)
        self.rope.copy_(rope)
        torch.le(self.indices, position[0], out=self.mask.view(-1))
        self.graph.replay()
        # Qwen retains each frame's final hidden state until generation finishes.
        hidden = self.output.clone()
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=self.cache, hidden_states=(hidden,))


class ResidentCudaVoice:
    """Hold the model and reference prompt for serialized voice requests."""

    def __init__(self, model, reference, *, reference_text, x_vector_only_mode):
        self.model = model
        self.core = model.model
        self.talker = self.core.talker
        self.backbone = self.talker.model
        self.codec = self.core.speech_tokenizer
        self.decoder = self.codec.model.decoder
        self.reference = reference
        self.reference_text = reference_text
        self.x_vector_only_mode = x_vector_only_mode
        self.prompt = None
        self._generate_codes = self.core.generate
        self._decode_codes = self.codec.decode
        self._cpu_decoder_forward = self.decoder.pre_transformer.forward
        self._phase_swap_layers = list(self.backbone.layers[TALKER_LAYERS_BETWEEN_SHORT_REQUESTS:])
        self._extra_resident_layers = list(self.backbone.layers[
            TALKER_LAYERS_DURING_LONG_DECODE:TALKER_LAYERS_BETWEEN_SHORT_REQUESTS
        ])
        self._decoder_tail = [self.decoder.pre_transformer, self.decoder.upsample, self.decoder.decoder]

    @torch.inference_mode()
    def warmup(self):
        if len(self.backbone.layers) != 28 or not torch.cuda.is_bf16_supported():
            raise ValueError("CUDA voice requires Qwen3-TTS 1.7B Base and BF16 CUDA")
        for module in (
            *self.backbone.layers[:TALKER_LAYERS_BETWEEN_SHORT_REQUESTS], self.backbone.norm,
            self.backbone.rotary_emb, self.backbone.codec_embedding, self.talker.text_projection,
            self.talker.codec_head, self.talker.code_predictor, self.core.speaker_encoder,
        ):
            module.to(CUDA)

        # Only the selected embedding rows are needed by the GPU text projection.
        embedding = self.backbone.text_embedding
        lookup = embedding.forward
        embedding.forward = lambda tokens: lookup(tokens.to("cpu")).to(CUDA)
        self.decoder.pre_transformer.forward = self._decode_transform_on_cuda

        self.prompt = self.model.create_voice_clone_prompt(
            ref_audio=str(self.reference), ref_text=self.reference_text,
            x_vector_only_mode=self.x_vector_only_mode,
        )
        self.predictor = CodePredictorGraph(self.talker.code_predictor, self.backbone.config.hidden_size)
        self.talker.code_predictor.generate = self.predictor.generate
        self.core.generate = self.generate_codes
        self.codec.decode = self.decode_codes
        _optimize_talker_frames(self.talker)
        self.synthesize(text="你好。", language="Auto", non_streaming_mode=True, max_new_tokens=8, seed=42)

    @torch.inference_mode()
    def enable_hybrid(self):
        self.core.generate = self.generate_codes_hybrid
        self.codec.decode = self.decode_codes_hybrid
        self.core.speaker_encoder.to("cpu")

    def generate_codes_hybrid(self, **kwargs):
        original_forward = self.backbone.forward
        original_generate = self.talker.generate

        @wraps(original_forward)
        def final_hidden_only(*args, **call):
            collect = call.get("output_hidden_states")
            call["output_hidden_states"] = False
            output = original_forward(*args, **call)
            if collect:
                output.hidden_states = (output.last_hidden_state,)
            return output

        @wraps(original_generate)
        def generate_with_offloaded_cache(**call):
            call["past_key_values"] = HybridTalkerCache(self.backbone.config)
            return original_generate(**call)

        try:
            for module in (*self._extra_resident_layers, *self._phase_swap_layers):
                module.to(CUDA)
            self.backbone.forward = final_hidden_only
            self.talker.generate = generate_with_offloaded_cache
            return self._generate_codes(**kwargs)
        finally:
            self.talker.generate = original_generate
            self.backbone.forward = original_forward
            torch.cuda.synchronize(CUDA)
            for module in self._phase_swap_layers:
                module.to("cpu")
            self._make_decoder_room()

    def generate_codes(self, **kwargs):
        original_forward = self.backbone.forward
        step_graph = None

        @wraps(original_forward)
        def graph_forward(*args, **call):
            nonlocal step_graph
            embedded = call["inputs_embeds"]
            cached = call["past_key_values"]
            if embedded.shape[1] != 1 or cached is None or not cached.layers:
                return original_forward(*args, **call)
            if step_graph is None:
                step_graph = TalkerStepGraph(
                    self.backbone, original_forward, cached, embedded, call["cache_position"],
                    call["position_ids"], kwargs["max_new_tokens"],
                )
            return step_graph.replay(embedded, call["cache_position"], call["position_ids"])

        try:
            for module in (*self._extra_resident_layers, *self._phase_swap_layers):
                module.to(CUDA)
            self.backbone.forward = graph_forward
            return self._generate_codes(**kwargs)
        finally:
            self.backbone.forward = original_forward
            torch.cuda.synchronize(CUDA)
            step_graph = None
            for module in self._phase_swap_layers:
                module.to("cpu")
            torch.cuda.empty_cache()

    def decode_codes(self, codes):
        # Short waveforms fit alongside the extra Talker layers. Release them
        # before longer waveforms allocate the codec's larger work buffers.
        if any(item["audio_codes"].shape[0] > SHORT_DECODE_MAX_FRAMES for item in codes):
            self._make_decoder_room()
            return self._decode_on_cuda(codes)
        try:
            return self._decode_on_cuda(codes)
        except torch.cuda.OutOfMemoryError:
            if not any(next(layer.parameters()).is_cuda for layer in self._extra_resident_layers):
                raise
        # Drop the failed decode's traceback and intermediate tensors before retrying.
        self._make_decoder_room()
        return self._decode_on_cuda(codes)

    def _make_decoder_room(self):
        for module in self._extra_resident_layers:
            module.to("cpu")
        torch.cuda.empty_cache()

    def decode_codes_hybrid(self, codes):
        try:
            return self._decode_on_cuda(codes)
        except torch.cuda.OutOfMemoryError:
            logger.warning("CUDA codec exceeded available memory. Decoding the generated codes on CPU.")
        self.decoder.pre_transformer.forward = self._cpu_decoder_forward
        try:
            cpu_codes = [{**item, "audio_codes": item["audio_codes"].cpu()} for item in codes]
            return self._decode_codes(cpu_codes)
        finally:
            self.decoder.pre_transformer.forward = self._decode_transform_on_cuda

    def _decode_transform_on_cuda(self, *, inputs_embeds):
        return self._cpu_decoder_forward(inputs_embeds=inputs_embeds.to(CUDA))

    def _decode_on_cuda(self, codes):
        try:
            for module in self._decoder_tail:
                module.to(CUDA)
            return self._decode_codes(codes)
        finally:
            for module in self._decoder_tail:
                module.to("cpu")
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def synthesize(self, *, text, language, non_streaming_mode, max_new_tokens, seed):
        if seed is not None:
            torch.manual_seed(int(seed))
        return self.model.generate_voice_clone(
            text=text, language=language, voice_clone_prompt=self.prompt,
            non_streaming_mode=non_streaming_mode, max_new_tokens=max_new_tokens,
        )
