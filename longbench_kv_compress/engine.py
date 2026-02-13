import torch
from typing import Dict, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import PreTrainedModel

from config import InferenceConfig
from kv_cache import QuestionAnchoredCache, SinkRecentCache


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    if cos.dim() == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    if cos.dim() == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (t * cos) + (_rotate_half(t) * sin)


class QueryCapturer:
    def __init__(self):
        self.raw_queries: Dict[int, torch.Tensor] = {}
        self.hooks = []

    def register(self, model: PreTrainedModel):
        layers = _get_layers(model)
        for idx, layer in enumerate(layers):
            hook = layer.self_attn.q_proj.register_forward_hook(self._make_hook(idx))
            self.hooks.append(hook)

    def _make_hook(self, layer_idx: int):
        def hook(module, input, output):
            self.raw_queries[layer_idx] = output.detach()
        return hook

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


class RawKeyCapturer:
    def __init__(self):
        self.raw_keys: Dict[int, torch.Tensor] = {}
        self.hooks = []

    def register(self, model: PreTrainedModel):
        layers = _get_layers(model)
        for idx, layer in enumerate(layers):
            hook = layer.self_attn.k_proj.register_forward_hook(self._make_hook(idx))
            self.hooks.append(hook)

    def _make_hook(self, layer_idx: int):
        def hook(module, input, output):
            self.raw_keys[layer_idx] = output.detach()
        return hook

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def get_and_clear(self) -> Dict[int, torch.Tensor]:
        keys = dict(self.raw_keys)
        self.raw_keys.clear()
        return keys


def _get_layers(model: PreTrainedModel):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(f"Unsupported model architecture: {type(model)}")


class ChunkedInferenceEngine:
    @staticmethod
    def _resolve_attn_implementation() -> str:
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except ImportError:
            print("flash-attn not found, falling back to sdpa")
            return "sdpa"

    def __init__(self, config: InferenceConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = getattr(torch, config.dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        attn_impl = self._resolve_attn_implementation()
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=self.dtype,
            attn_implementation=attn_impl,
            device_map={"": self.device},
            trust_remote_code=True,
        )
        print(f"Attention implementation: {attn_impl}")
        self.model.eval()

        model_cfg = self.model.config
        self.num_heads = model_cfg.num_attention_heads
        self.num_kv_heads = getattr(
            model_cfg, "num_key_value_heads", self.num_heads
        )
        self.head_dim = model_cfg.hidden_size // self.num_heads
        self.rotary_emb = self._get_rotary_emb()

    def _get_rotary_emb(self) -> torch.nn.Module:
        if hasattr(self.model, "model") and hasattr(self.model.model, "rotary_emb"):
            return self.model.model.rotary_emb
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "rotary_emb"):
            return self.model.transformer.rotary_emb
        raise ValueError(f"Cannot find rotary_emb in {type(self.model)}")

    def _store_raw_keys(
        self, cache: QuestionAnchoredCache, raw_keys: Dict[int, torch.Tensor],
    ):
        for layer_idx, raw_k in raw_keys.items():
            bsz, seq_len, _ = raw_k.shape
            raw_k = raw_k.view(
                bsz, seq_len, self.num_kv_heads, self.head_dim,
            ).transpose(1, 2)
            cache.store_raw_keys(layer_idx, raw_k)

    def _reapply_rope(self, cache: QuestionAnchoredCache, new_seq_len: int):
        new_pos_ids = torch.arange(
            new_seq_len, device=self.device,
        ).unsqueeze(0)

        for layer_idx in range(len(cache.raw_key_cache)):
            raw_k = cache.raw_key_cache[layer_idx]
            cos, sin = self.rotary_emb(raw_k, position_ids=new_pos_ids)
            rotated_k = _apply_rotary_pos_emb(raw_k, cos, sin)
            _, v = cache._get_kv(layer_idx)
            cache._set_kv(layer_idx, rotated_k, v)

    def _reshape_q(self, raw_queries: Dict[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        reshaped = {}
        for layer_idx, raw_q in raw_queries.items():
            bsz, seq_len, _ = raw_q.shape
            reshaped[layer_idx] = raw_q.view(
                bsz, seq_len, self.num_heads, self.head_dim,
            ).transpose(1, 2)
        return reshaped

    @torch.no_grad()
    def generate(
        self,
        question_prefix: str,
        context_body: str,
        question_suffix: str,
        question_text: str = "",
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, dict]:
        if self.config.cache_type == "sink_recent":
            return self.generate_sink_recent(
                question_prefix, context_body, question_suffix,
                question_text, max_new_tokens,
            )

        max_new_tokens = max_new_tokens or self.config.max_new_tokens

        prefix_ids = self.tokenizer(
            question_prefix, return_tensors="pt", add_special_tokens=True,
        ).input_ids.to(self.device)

        context_ids = self.tokenizer(
            context_body, return_tensors="pt", add_special_tokens=False,
        ).input_ids.to(self.device)

        suffix_ids = self.tokenizer(
            question_suffix, return_tensors="pt", add_special_tokens=False,
        ).input_ids.to(self.device)

        prefix_len = prefix_ids.shape[1]

        cache = QuestionAnchoredCache(
            question_length=prefix_len,
            max_cache_size=self.config.max_cache_size,
            compression_ratio=self.config.compression_ratio,
            scoring_strategy=self.config.scoring_strategy,
        )

        k_capturer = RawKeyCapturer()
        k_capturer.register(self.model)

        q_capturer = QueryCapturer()
        q_capturer.register(self.model)

        # ── Step 1: Encode prefix (question + instruction) ──
        prefix_pos = torch.arange(prefix_len, device=self.device).unsqueeze(0)

        outputs = self.model(
            prefix_ids,
            position_ids=prefix_pos,
            past_key_values=cache,
            use_cache=True,
        )

        raw_keys = k_capturer.get_and_clear()
        self._store_raw_keys(cache, raw_keys)
        for layer_idx, raw_k in raw_keys.items():
            bsz, seq_len, _ = raw_k.shape
            k = raw_k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos, sin = self.rotary_emb(k, position_ids=prefix_pos)
            k_roped = _apply_rotary_pos_emb(k, cos, sin)
            cache.set_question_keys(layer_idx, k_roped)

        for layer_idx, raw_q in q_capturer.raw_queries.items():
            bsz, seq_len, _ = raw_q.shape
            q = raw_q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            cos, sin = self.rotary_emb(q, position_ids=prefix_pos)
            q_roped = _apply_rotary_pos_emb(q, cos, sin)
            cache.set_question_queries(layer_idx, q_roped)
        q_capturer.raw_queries.clear()
        current_pos = prefix_len

        # ── Step 2: Stream context chunks ──
        total_ctx_tokens = context_ids.shape[1]
        chunk_size = self.config.chunk_size

        for start in range(0, total_ctx_tokens, chunk_size):
            end = min(start + chunk_size, total_ctx_tokens)
            chunk = context_ids[:, start:end]
            chunk_len = chunk.shape[1]

            position_ids = torch.arange(
                current_pos, current_pos + chunk_len, device=self.device,
            ).unsqueeze(0)

            outputs = self.model(
                chunk,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            )

            raw_chunk_keys = k_capturer.get_and_clear()
            self._store_raw_keys(cache, raw_chunk_keys)

            chunk_queries = self._reshape_q(q_capturer.raw_queries)
            q_capturer.raw_queries.clear()

            # Apply RoPE to chunk queries for scoring
            for layer_idx in chunk_queries:
                cos, sin = self.rotary_emb(chunk_queries[layer_idx], position_ids=position_ids)
                chunk_queries[layer_idx] = _apply_rotary_pos_emb(chunk_queries[layer_idx], cos, sin)

            chunk_keys_reshaped = {}
            for layer_idx, raw_k in raw_chunk_keys.items():
                bsz, seq_len, _ = raw_k.shape
                k = raw_k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                cos, sin = self.rotary_emb(k, position_ids=position_ids)
                chunk_keys_reshaped[layer_idx] = _apply_rotary_pos_emb(k, cos, sin)

            cache.accumulate_context_scores(
                chunk_queries=chunk_queries,
                chunk_keys=chunk_keys_reshaped,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
            )

            current_pos += chunk_len

            if cache.needs_compression():
                new_seq_len = cache.compress(
                    num_kv_heads=self.num_kv_heads,
                    num_heads=self.num_heads,
                )
                if new_seq_len is not None:
                    self._reapply_rope(cache, new_seq_len)
                    current_pos = new_seq_len

        q_capturer.remove()

        # ── Step 3: Encode suffix ──
        suffix_len = suffix_ids.shape[1]
        suffix_pos = torch.arange(
            current_pos, current_pos + suffix_len, device=self.device,
        ).unsqueeze(0)

        outputs = self.model(
            suffix_ids,
            position_ids=suffix_pos,
            past_key_values=cache,
            use_cache=True,
        )

        self._store_raw_keys(cache, k_capturer.get_and_clear())
        current_pos += suffix_len

        # ── Step 4: Autoregressive generation ──
        k_capturer.remove()
        cache.enable_compression(False)

        next_logits = outputs.logits[:, -1, :]
        generated_ids = []

        for _ in range(max_new_tokens):
            if self.config.temperature > 0:
                probs = torch.softmax(
                    next_logits / self.config.temperature, dim=-1,
                )
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            if next_token.item() == self.tokenizer.eos_token_id:
                break

            generated_ids.append(next_token.item())

            position_ids = torch.tensor(
                [[current_pos]], device=self.device,
            )

            outputs = self.model(
                next_token,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            )

            next_logits = outputs.logits[:, -1, :]
            current_pos += 1

        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        stats = cache.get_compression_stats()
        stats["total_context_tokens"] = total_ctx_tokens
        stats["question_tokens"] = prefix_len

        return answer.strip(), stats

    @torch.no_grad()
    def generate_sink_recent(
        self,
        question_prefix: str,
        context_body: str,
        question_suffix: str,
        question_text: str = "",
        max_new_tokens: Optional[int] = None,
    ) -> Tuple[str, dict]:
        max_new_tokens = max_new_tokens or self.config.max_new_tokens

        prefix_ids = self.tokenizer(
            question_prefix, return_tensors="pt", add_special_tokens=True,
        ).input_ids.to(self.device)

        context_ids = self.tokenizer(
            context_body, return_tensors="pt", add_special_tokens=False,
        ).input_ids.to(self.device)

        suffix_ids = self.tokenizer(
            question_suffix, return_tensors="pt", add_special_tokens=False,
        ).input_ids.to(self.device)

        prefix_len = prefix_ids.shape[1]

        cache = SinkRecentCache(
            max_cache_size=self.config.max_cache_size,
            compression_ratio=self.config.compression_ratio,
            scoring_strategy=self.config.scoring_strategy,
            num_sink_tokens=self.config.num_sink_tokens,
            recent_window=self.config.recent_window,
        )

        k_capturer = RawKeyCapturer()
        k_capturer.register(self.model)

        q_capturer = QueryCapturer()
        q_capturer.register(self.model)

        # ── Step 1: Encode question (use_cache=False) ──
        prefix_pos = torch.arange(prefix_len, device=self.device).unsqueeze(0)

        self.model(
            prefix_ids,
            position_ids=prefix_pos,
            use_cache=False,
        )

        raw_keys = k_capturer.get_and_clear()
        for layer_idx, raw_k in raw_keys.items():
            bsz, seq_len, _ = raw_k.shape
            k = raw_k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            cos, sin = self.rotary_emb(k, position_ids=prefix_pos)
            k_roped = _apply_rotary_pos_emb(k, cos, sin)
            cache.set_question_keys(layer_idx, k_roped)

        for layer_idx, raw_q in q_capturer.raw_queries.items():
            bsz, seq_len, _ = raw_q.shape
            q = raw_q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            cos, sin = self.rotary_emb(q, position_ids=prefix_pos)
            q_roped = _apply_rotary_pos_emb(q, cos, sin)
            cache.set_question_queries(layer_idx, q_roped)
        q_capturer.raw_queries.clear()

        # ── Step 2: Stream context chunks (position 0) ──
        current_pos = 0
        total_ctx_tokens = context_ids.shape[1]
        chunk_size = self.config.chunk_size

        for start in range(0, total_ctx_tokens, chunk_size):
            end = min(start + chunk_size, total_ctx_tokens)
            chunk = context_ids[:, start:end]
            chunk_len = chunk.shape[1]

            position_ids = torch.arange(
                current_pos, current_pos + chunk_len, device=self.device,
            ).unsqueeze(0)

            outputs = self.model(
                chunk,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            )

            raw_chunk_keys = k_capturer.get_and_clear()
            self._store_raw_keys(cache, raw_chunk_keys)

            chunk_queries = self._reshape_q(q_capturer.raw_queries)
            q_capturer.raw_queries.clear()

            for layer_idx in chunk_queries:
                cos, sin = self.rotary_emb(chunk_queries[layer_idx], position_ids=position_ids)
                chunk_queries[layer_idx] = _apply_rotary_pos_emb(chunk_queries[layer_idx], cos, sin)

            chunk_keys_reshaped = {}
            for layer_idx, raw_k in raw_chunk_keys.items():
                bsz, seq_len, _ = raw_k.shape
                k = raw_k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                cos, sin = self.rotary_emb(k, position_ids=position_ids)
                chunk_keys_reshaped[layer_idx] = _apply_rotary_pos_emb(k, cos, sin)

            cache.accumulate_context_scores(
                chunk_queries=chunk_queries,
                chunk_keys=chunk_keys_reshaped,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
            )

            current_pos += chunk_len

            if cache.needs_compression():
                new_seq_len = cache.compress(
                    num_kv_heads=self.num_kv_heads,
                    num_heads=self.num_heads,
                )
                if new_seq_len is not None:
                    self._reapply_rope(cache, new_seq_len)
                    current_pos = new_seq_len

        q_capturer.remove()

        # ── Step 3: Re-encode question (append to cache) ──
        question_pos = torch.arange(
            current_pos, current_pos + prefix_len, device=self.device,
        ).unsqueeze(0)

        outputs = self.model(
            prefix_ids,
            position_ids=question_pos,
            past_key_values=cache,
            use_cache=True,
        )

        self._store_raw_keys(cache, k_capturer.get_and_clear())
        current_pos += prefix_len

        # ── Step 4: Encode suffix ──
        suffix_len = suffix_ids.shape[1]
        suffix_pos = torch.arange(
            current_pos, current_pos + suffix_len, device=self.device,
        ).unsqueeze(0)

        outputs = self.model(
            suffix_ids,
            position_ids=suffix_pos,
            past_key_values=cache,
            use_cache=True,
        )

        self._store_raw_keys(cache, k_capturer.get_and_clear())
        current_pos += suffix_len

        # ── Step 5: Autoregressive generation ──
        k_capturer.remove()
        cache.enable_compression(False)

        next_logits = outputs.logits[:, -1, :]
        generated_ids = []

        for _ in range(max_new_tokens):
            if self.config.temperature > 0:
                probs = torch.softmax(
                    next_logits / self.config.temperature, dim=-1,
                )
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = next_logits.argmax(dim=-1, keepdim=True)

            if next_token.item() == self.tokenizer.eos_token_id:
                break

            generated_ids.append(next_token.item())

            position_ids = torch.tensor(
                [[current_pos]], device=self.device,
            )

            outputs = self.model(
                next_token,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            )

            next_logits = outputs.logits[:, -1, :]
            current_pos += 1

        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        stats = cache.get_compression_stats()
        stats["total_context_tokens"] = total_ctx_tokens
        stats["question_tokens"] = prefix_len

        return answer.strip(), stats
