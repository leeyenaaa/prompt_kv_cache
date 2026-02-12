import torch
from typing import Dict, List, Optional
from transformers.cache_utils import DynamicCache


class QuestionAnchoredCache(DynamicCache):

    def __init__(
        self,
        question_length: int,
        max_cache_size: int,
        compression_ratio: float = 0.5,
    ):
        super().__init__()
        self.question_length = question_length
        self.max_cache_size = max_cache_size
        self.compression_ratio = compression_ratio

        # Raw K from question encoding, per layer — scoring anchor.
        # Shape per layer: (B, num_kv_heads, question_length, head_dim)
        self.question_keys: Dict[int, torch.Tensor] = {}

        # Per-context-token importance, accumulated across chunks.
        # Score = Q_context @ K_question (causal-valid direction).
        self.context_importance: Optional[torch.Tensor] = None

        self._compression_enabled = True
        self.num_compressions = 0
        self.raw_key_cache: List[torch.Tensor] = []

    # ── public helpers ─────────────────────────────────────────────────

    def enable_compression(self, enabled: bool = True):
        self._compression_enabled = enabled

    def set_question_keys(self, layer_idx: int, raw_k: torch.Tensor):
        self.question_keys[layer_idx] = raw_k

    def store_raw_keys(self, layer_idx: int, raw_keys: torch.Tensor):
        if layer_idx >= len(self.raw_key_cache):
            self.raw_key_cache.append(raw_keys)
        else:
            self.raw_key_cache[layer_idx] = torch.cat(
                [self.raw_key_cache[layer_idx], raw_keys], dim=2,
            )

    # ── scoring ────────────────────────────────────────────────────────

    def accumulate_context_scores(
        self,
        chunk_queries: Dict[int, torch.Tensor],
        num_kv_heads: int,
        num_heads: int,
    ):
        """Score context chunk Q against question K and accumulate.

        ``chunk_queries``: ``{layer_idx: (B, num_heads, chunk_len, head_dim)}``
        """
        first_q = next(iter(chunk_queries.values()))
        chunk_len = first_q.shape[2]
        device = first_q.device

        chunk_scores = torch.zeros(chunk_len, device=device, dtype=torch.float32)

        for layer_idx, q in chunk_queries.items():
            if layer_idx not in self.question_keys:
                continue

            k_q = self.question_keys[layer_idx]

            if num_kv_heads != num_heads:
                groups = num_heads // num_kv_heads
                k_q = k_q.repeat_interleave(groups, dim=1)

            head_dim = q.shape[-1]
            scores = torch.matmul(q, k_q.transpose(-1, -2)) / (head_dim ** 0.5)
            chunk_scores += scores.float().mean(dim=(0, 1, 3))

        if self.context_importance is None:
            self.context_importance = chunk_scores
        else:
            self.context_importance = torch.cat([self.context_importance, chunk_scores])

    # ── compression ────────────────────────────────────────────────────

    def needs_compression(self) -> bool:
        if not self._compression_enabled:
            return False
        return self.get_seq_length() > self.max_cache_size

    def compress(self, num_kv_heads: int, num_heads: int) -> Optional[int]:
        if not self.needs_compression():
            return None

        seq_len = self.get_seq_length()
        context_len = seq_len - self.question_length
        if context_len <= 0:
            return None

        target_context = int(
            (self.max_cache_size - self.question_length) * self.compression_ratio
        )
        target_context = max(target_context, 1)
        if target_context >= context_len:
            return None

        num_layers = len(self.layers)
        device = self.layers[0].keys.device

        if (
            self.context_importance is not None
            and self.context_importance.shape[0] == context_len
        ):
            _, keep_indices = self.context_importance.topk(target_context)
            keep_indices = keep_indices.sort().values
        else:
            keep_indices = torch.arange(
                context_len - target_context, context_len, device=device,
            )

        ql = self.question_length
        for layer_idx in range(num_layers):
            k = self.layers[layer_idx].keys
            self.layers[layer_idx].keys = torch.cat([
                k[:, :, :ql, :],
                k[:, :, ql:, :][:, :, keep_indices, :],
            ], dim=2)

            v = self.layers[layer_idx].values
            self.layers[layer_idx].values = torch.cat([
                v[:, :, :ql, :],
                v[:, :, ql:, :][:, :, keep_indices, :],
            ], dim=2)

            if layer_idx < len(self.raw_key_cache):
                rk = self.raw_key_cache[layer_idx]
                self.raw_key_cache[layer_idx] = torch.cat([
                    rk[:, :, :ql, :],
                    rk[:, :, ql:, :][:, :, keep_indices, :],
                ], dim=2)

        if self.context_importance is not None:
            self.context_importance = self.context_importance[keep_indices]

        self.num_compressions += 1
        return ql + target_context

    # ── stats ──────────────────────────────────────────────────────────

    def get_compression_stats(self) -> dict:
        return {
            "num_compressions": self.num_compressions,
            "current_cache_length": self.get_seq_length(),
            "question_length": self.question_length,
            "max_cache_size": self.max_cache_size,
        }
