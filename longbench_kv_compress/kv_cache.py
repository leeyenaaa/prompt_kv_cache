import torch
from typing import Dict, List, Optional
from transformers.cache_utils import DynamicCache


class QuestionAnchoredCache(DynamicCache):
    """Question-Anchored KV Cache Compression.

    질문(question) 토큰의 K를 앵커로 고정하고, 컨텍스트 토큰의 Q가
    질문 K에 얼마나 주의(attend)하는지를 기준으로 중요도를 매긴다.
    캐시가 max_cache_size를 초과하면 중요도가 낮은 컨텍스트 토큰을
    제거(evict)하여 캐시를 압축한다.

    ── 핵심 구조 ──
    KV 캐시 = [질문 토큰 (고정)] + [컨텍스트 토큰 (압축 대상)]

    ── 스코어링 ──
    score(context_token_i) = mean over layers, heads, question_positions of
        Q_context[i] · K_question / sqrt(head_dim)
    점수가 높을수록 해당 컨텍스트 토큰이 질문에 더 관련 있다고 판단.

    ── 알려진 한계 ──
    현재 Q_context @ K_question 스코어링은 기능어(a, the, my 등)에 높은 점수를,
    내용어/고유명사(인명, 지명 등)에 낮은 점수를 체계적으로 부여하는 결함이 있다.
    이는 기능어의 Q 벡터가 generic한 방향을 가져 dot product가 "약한 음수"가 되고,
    내용어의 Q 벡터는 specific한 방향을 가져 "강한 음수"가 되기 때문이다.
    → 스코어링 방식의 재설계가 필요한 상태.
    """

    def __init__(
        self,
        question_length: int,
        max_cache_size: int,
        compression_ratio: float = 0.5,
        scoring_strategy: str = "topk",
    ):
        """
        Args:
            question_length: 질문 토큰 수. 캐시 앞부분에 고정되며 압축 대상에서 제외.
            max_cache_size: KV 캐시 최대 크기 (토큰 수). 이를 초과하면 압축 실행.
            compression_ratio: 압축 시 유지할 컨텍스트 비율 (0.5 = 50% 유지).
            scoring_strategy: 토큰 선택 전략.
                "topk" — 점수 높은 토큰 유지 (기본값, 원래 방식).
                "bottomk" — 점수 낮은 토큰 유지 (강한 음수 = 강한 반응).
                "absmax" — |점수| 큰 토큰 유지 (방향 무관, magnitude 기준).
        """
        super().__init__()
        self.question_length = question_length
        self.max_cache_size = max_cache_size
        self.compression_ratio = compression_ratio
        self.scoring_strategy = scoring_strategy

        # 질문 인코딩 시 캡처 후 RoPE가 적용된 K. 스코어링의 앵커로 사용.
        # 레이어별로 저장. Shape: (B, num_kv_heads, question_length, head_dim)
        self.question_keys: Dict[int, torch.Tensor] = {}

        # 질문 인코딩 시 캡처 후 RoPE가 적용된 Q. reverse scoring용.
        # Shape: (B, num_heads, question_length, head_dim)
        self.question_queries: Dict[int, torch.Tensor] = {}

        # 컨텍스트 토큰별 누적 중요도 점수.
        # 각 chunk가 처리될 때마다 Q_context @ K_question 점수가 누적된다.
        # Shape: (context_length_so_far,) — 1D 텐서, 토큰당 스칼라 점수.
        self.context_importance: Optional[torch.Tensor] = None

        # 압축 활성화 플래그. 질문 인코딩 시에는 False로 설정하여 압축 방지.
        self._compression_enabled = True
        # 지금까지 수행된 압축 횟수. 디버깅/통계용.
        self.num_compressions = 0
        # RoPE 적용 전의 raw K 캐시. 압축 후 RoPE를 contiguous position으로
        # 재적용하기 위해 별도 저장. 레이어별 리스트.
        # Shape per layer: (B, num_kv_heads, seq_len, head_dim)
        self.raw_key_cache: List[torch.Tensor] = []

    # ── cache access (transformers 버전 호환) ────────────────────────

    @property
    def _use_layer_api(self) -> bool:
        return hasattr(self, 'layers') and len(self.layers) > 0

    @property
    def _num_layers(self) -> int:
        if self._use_layer_api:
            return len(self.layers)
        return len(self.key_cache)

    def _get_kv(self, layer_idx: int):
        if self._use_layer_api:
            layer = self.layers[layer_idx]
            return layer.keys, layer.values
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def _set_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor):
        if self._use_layer_api:
            self.layers[layer_idx].keys = k
            self.layers[layer_idx].values = v
        else:
            self.key_cache[layer_idx] = k
            self.value_cache[layer_idx] = v

    def _get_device(self) -> torch.device:
        if self._use_layer_api:
            return self.layers[0].keys.device
        return self.key_cache[0].device

    # ── public helpers ─────────────────────────────────────────────────

    def enable_compression(self, enabled: bool = True):
        """압축 활성화/비활성화. 질문 인코딩 중에는 False로 설정."""
        self._compression_enabled = enabled

    def set_question_keys(self, layer_idx: int, raw_k: torch.Tensor):
        self.question_keys[layer_idx] = raw_k

    def set_question_queries(self, layer_idx: int, raw_q: torch.Tensor):
        self.question_queries[layer_idx] = raw_q

    def store_raw_keys(self, layer_idx: int, raw_keys: torch.Tensor):
        """RoPE 적용 전의 raw K를 레이어별로 저장/누적.

        새 레이어면 append, 기존 레이어면 seq 차원(dim=2)으로 concat.
        """
        if layer_idx >= len(self.raw_key_cache):
            self.raw_key_cache.append(raw_keys)
        else:
            self.raw_key_cache[layer_idx] = torch.cat(
                [self.raw_key_cache[layer_idx], raw_keys], dim=2,
            )

    # ── scoring (스코어링) ────────────────────────────────────────────

    def accumulate_context_scores(
        self,
        chunk_queries: Optional[Dict[int, torch.Tensor]] = None,
        chunk_keys: Optional[Dict[int, torch.Tensor]] = None,
        num_kv_heads: int = 0,
        num_heads: int = 0,
    ):
        strategy = self.scoring_strategy
        # attn 계열은 reverse 방향 (Q_question @ K_context) + softmax
        use_reverse = strategy in ("reverse", "attn")
        use_attn_forward = strategy == "attn_forward"
        use_softmax = strategy in ("attn", "attn_forward")

        if use_reverse:
            first_tensor = next(iter(chunk_keys.values()))
            chunk_len = first_tensor.shape[2]
        else:
            first_tensor = next(iter(chunk_queries.values()))
            chunk_len = first_tensor.shape[2]

        device = first_tensor.device
        chunk_scores = torch.zeros(chunk_len, device=device, dtype=torch.float32)

        if use_reverse:
            # Q_question @ K_context: "질문이 컨텍스트를 얼마나 보고 싶은가"
            for layer_idx, k_ctx in chunk_keys.items():
                if layer_idx not in self.question_queries:
                    continue

                q_q = self.question_queries[layer_idx]

                # GQA: K를 Q 헤드 수에 맞게 expand
                if num_kv_heads != num_heads:
                    groups = num_heads // num_kv_heads
                    k_ctx = k_ctx.repeat_interleave(groups, dim=1)

                head_dim = q_q.shape[-1]
                # (B, num_heads, question_len, chunk_len)
                scores = torch.matmul(q_q, k_ctx.transpose(-1, -2)) / (head_dim ** 0.5)

                if use_softmax:
                    # softmax over context positions → 실제 attention 가중치
                    attn_weights = torch.softmax(scores.float(), dim=-1)
                    # 각 context 토큰이 question으로부터 받는 총 attention
                    # sum over question_positions, mean over (batch, heads)
                    chunk_scores += attn_weights.sum(dim=2).mean(dim=(0, 1))
                else:
                    # mean over (batch, heads, question_positions) → (chunk_len,)
                    chunk_scores += scores.float().mean(dim=(0, 1, 2))

        elif use_attn_forward:
            # Q_context @ K_question + softmax over question positions
            # "각 context 토큰이 질문에 얼마나 집중하는가"
            for layer_idx, q in chunk_queries.items():
                if layer_idx not in self.question_keys:
                    continue

                k_q = self.question_keys[layer_idx]

                if num_kv_heads != num_heads:
                    groups = num_heads // num_kv_heads
                    k_q = k_q.repeat_interleave(groups, dim=1)

                head_dim = q.shape[-1]
                # (B, num_heads, chunk_len, question_len)
                scores = torch.matmul(q, k_q.transpose(-1, -2)) / (head_dim ** 0.5)
                # softmax over question positions
                attn_weights = torch.softmax(scores.float(), dim=-1)
                # max attention to any question token → context 토큰의 "최대 관련성"
                max_attn = attn_weights.max(dim=-1).values  # (B, num_heads, chunk_len)
                chunk_scores += max_attn.mean(dim=(0, 1))

        else:
            # Q_context @ K_question: 기존 방식 (topk/bottomk/absmax)
            for layer_idx, q in chunk_queries.items():
                if layer_idx not in self.question_keys:
                    continue

                k_q = self.question_keys[layer_idx]

                if num_kv_heads != num_heads:
                    groups = num_heads // num_kv_heads
                    k_q = k_q.repeat_interleave(groups, dim=1)

                head_dim = q.shape[-1]
                # (B, num_heads, chunk_len, question_len)
                scores = torch.matmul(q, k_q.transpose(-1, -2)) / (head_dim ** 0.5)
                chunk_scores += scores.float().mean(dim=(0, 1, 3))

        if self.context_importance is None:
            self.context_importance = chunk_scores
        else:
            self.context_importance = torch.cat([self.context_importance, chunk_scores])

    # ── compression (압축) ────────────────────────────────────────────

    def needs_compression(self) -> bool:
        """현재 캐시 크기가 max_cache_size를 초과하는지 확인."""
        if not self._compression_enabled:
            return False
        return self.get_seq_length() > self.max_cache_size

    def compress(self, num_kv_heads: int, num_heads: int) -> Optional[int]:
        """중요도 기반으로 컨텍스트 토큰을 evict하여 캐시를 압축.

        압축 과정:
            1. 유지할 컨텍스트 토큰 수 계산:
               target = (max_cache_size - question_length) * compression_ratio
            2. context_importance에서 topk로 유지할 인덱스 선택
               (점수 높은 토큰 = 질문에 더 관련 → 유지)
            3. 모든 레이어의 K, V, raw_K에서 해당 인덱스만 남김
            4. context_importance도 같이 축소

        캐시 구조 (압축 전후):
            압축 전: [질문(ql)] + [컨텍스트(context_len)]
            압축 후: [질문(ql)] + [선택된 컨텍스트(target_context)]

        Args:
            num_kv_heads: KV 헤드 수 (현재 사용하지 않지만 인터페이스 통일용).
            num_heads: Q 헤드 수 (현재 사용하지 않지만 인터페이스 통일용).

        Returns:
            압축 후 새 캐시 길이 (ql + target_context), 또는 압축 불필요 시 None.
        """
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

        num_layers = self._num_layers
        device = self._get_device()

        if (
            self.context_importance is not None
            and self.context_importance.shape[0] == context_len
        ):
            scores = self.context_importance
            if self.scoring_strategy in ("topk", "reverse", "attn", "attn_forward"):
                _, keep_indices = scores.topk(target_context)
            elif self.scoring_strategy == "bottomk":
                _, keep_indices = scores.topk(target_context, largest=False)
            elif self.scoring_strategy == "absmax":
                _, keep_indices = scores.abs().topk(target_context)
            else:
                raise ValueError(f"Unknown scoring_strategy: {self.scoring_strategy}")
            keep_indices = keep_indices.sort().values
        else:
            keep_indices = torch.arange(
                context_len - target_context, context_len, device=device,
            )

        # 모든 레이어에서 질문 토큰은 그대로 유지, 컨텍스트는 선택된 것만 남김
        ql = self.question_length
        for layer_idx in range(num_layers):
            k, v = self._get_kv(layer_idx)
            new_k = torch.cat([
                k[:, :, :ql, :],
                k[:, :, ql:, :][:, :, keep_indices, :],
            ], dim=2)
            new_v = torch.cat([
                v[:, :, :ql, :],
                v[:, :, ql:, :][:, :, keep_indices, :],
            ], dim=2)
            self._set_kv(layer_idx, new_k, new_v)

            if layer_idx < len(self.raw_key_cache):
                rk = self.raw_key_cache[layer_idx]
                self.raw_key_cache[layer_idx] = torch.cat([
                    rk[:, :, :ql, :],
                    rk[:, :, ql:, :][:, :, keep_indices, :],
                ], dim=2)

        # 누적 중요도도 선택된 토큰만 남김 (다음 압축에서 재사용)
        if self.context_importance is not None:
            self.context_importance = self.context_importance[keep_indices]

        self.num_compressions += 1
        return ql + target_context

    # ── stats (통계) ──────────────────────────────────────────────────

    def get_compression_stats(self) -> dict:
        """현재 캐시 상태와 압축 통계 반환. 디버깅/로깅용."""
        return {
            "num_compressions": self.num_compressions,
            "current_cache_length": self.get_seq_length(),
            "question_length": self.question_length,
            "max_cache_size": self.max_cache_size,
        }


class SinkRecentCache(QuestionAnchoredCache):
    """Sink + Top-K + Recent KV Cache Compression.

    Question K/V는 cache에 저장하지 않고 별도로 scoring 앵커로만 사용.
    KV cache에는 context만 저장하며 다음 구조로 압축:
        [Sink (first N)] + [Top-K by question attention] + [Recent (last M)]
    """

    def __init__(
        self,
        max_cache_size: int,
        compression_ratio: float = 0.5,
        scoring_strategy: str = "topk",
        num_sink_tokens: int = 4,
        recent_window: int = 256,
    ):
        super().__init__(
            question_length=0,
            max_cache_size=max_cache_size,
            compression_ratio=compression_ratio,
            scoring_strategy=scoring_strategy,
        )
        self.num_sink_tokens = num_sink_tokens
        self.recent_window = recent_window

    def compress(self, num_kv_heads: int, num_heads: int) -> Optional[int]:
        if not self.needs_compression():
            return None

        seq_len = self.get_seq_length()
        num_layers = self._num_layers
        device = self._get_device()

        sink_end = min(self.num_sink_tokens, seq_len)
        recent_start = max(seq_len - self.recent_window, sink_end)
        mid_len = recent_start - sink_end

        if mid_len <= 0:
            return None

        protected_count = sink_end + (seq_len - recent_start)
        target_context = int(self.max_cache_size * self.compression_ratio)
        target_context = max(target_context, protected_count + 1)

        if target_context >= seq_len:
            return None

        mid_budget = target_context - protected_count
        mid_budget = max(mid_budget, 0)

        if mid_budget >= mid_len:
            return None

        if (
            self.context_importance is not None
            and self.context_importance.shape[0] == seq_len
        ):
            mid_scores = self.context_importance[sink_end:recent_start]

            if self.scoring_strategy in ("topk", "reverse", "attn", "attn_forward"):
                _, keep_mid = mid_scores.topk(mid_budget)
            elif self.scoring_strategy == "bottomk":
                _, keep_mid = mid_scores.topk(mid_budget, largest=False)
            elif self.scoring_strategy == "absmax":
                _, keep_mid = mid_scores.abs().topk(mid_budget)
            else:
                raise ValueError(f"Unknown scoring_strategy: {self.scoring_strategy}")

            keep_mid = keep_mid.sort().values + sink_end
        else:
            keep_mid = torch.arange(
                recent_start - mid_budget, recent_start, device=device,
            )

        sink_indices = torch.arange(sink_end, device=device)
        recent_indices = torch.arange(recent_start, seq_len, device=device)
        keep_indices = torch.cat([sink_indices, keep_mid, recent_indices])

        for layer_idx in range(num_layers):
            k, v = self._get_kv(layer_idx)
            self._set_kv(
                layer_idx,
                k[:, :, keep_indices, :],
                v[:, :, keep_indices, :],
            )

            if layer_idx < len(self.raw_key_cache):
                self.raw_key_cache[layer_idx] = (
                    self.raw_key_cache[layer_idx][:, :, keep_indices, :]
                )

        if self.context_importance is not None:
            self.context_importance = self.context_importance[keep_indices]

        self.num_compressions += 1
        return len(keep_indices)

    def get_compression_stats(self) -> dict:
        return {
            "num_compressions": self.num_compressions,
            "current_cache_length": self.get_seq_length(),
            "max_cache_size": self.max_cache_size,
            "num_sink_tokens": self.num_sink_tokens,
            "recent_window": self.recent_window,
            "cache_type": "sink_recent",
        }
