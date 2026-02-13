# SinkRecentCache: Sink + Top-K + Recent KV Cache Compression

## TL;DR

> **Quick Summary**: Question K/V를 cache 밖에 별도 보관하고, KV cache에는 context만 저장하되
> `[Sink (first N)] + [Top-K by question attention] + [Recent (last M)]` 구조로 압축하는
> 새로운 `SinkRecentCache` 클래스를 구현한다. Generation 시에만 question K/V를 cache 뒤에 append.
>
> **Deliverables**:
> - `config.py`: `cache_type`, `num_sink_tokens`, `recent_window` 필드 추가
> - `kv_cache.py`: `SinkRecentCache` 클래스 추가 (QuestionAnchoredCache 상속)
> - `engine.py`: `generate_sink_recent()` 메서드 + `generate()` dispatch 로직
> - `main.py`: CLI 인자 추가 (`--cache-type`, `--num-sink-tokens`, `--recent-window`)
>
> **Estimated Effort**: Medium
> **Parallel Execution**: YES — Task 1+2 병렬 가능, Task 3은 1+2 완료 후
> **Critical Path**: (Task 1 ∥ Task 2) → Task 3 → Task 4 → Task 5

---

## Context

### Original Request
기존 `QuestionAnchoredCache`는 question을 cache 앞에 고정하고 context를 뒤에서 압축한다.
새로운 접근: question을 cache에서 완전히 분리하여 scoring 앵커로만 사용하고,
cache에는 StreamingLLM의 Attention Sink 개념 + Recent 보호 구간 + 중요도 기반 Top-K를 결합한
`[Sink] [Top-K] [Recent]` 구조로 context만 저장한다.

### Key Design Decisions (사용자 확정)
1. **Question K/V는 cache에 저장하지 않는다** — 별도 저장, scoring 앵커 전용
2. **KV cache = `[Sink] [Top-K by question attention] [Recent]`** — context만
3. **Question 물리적 위치는 cache 뒤** — generation 전에 append
4. **Sink/Recent 크기는 config에서 설정**
5. **기존 QuestionAnchoredCache와 공존** — `cache_type` 인자로 선택

### Generate Flow (5단계)
```
Step 1: Question encode (use_cache=False) → hook으로 Q/K 캡처, scoring 앵커 저장, cache에 안 넣음
Step 2: Context chunks streaming → position 0부터, question 기준 scoring, sink+recent 보호 압축
Step 3: Question 재인코딩 (use_cache=True) → cache 뒤에 append (context를 attend)
Step 4: Suffix 인코딩 → cache에 추가
Step 5: Autoregressive generation
```

### Scoring 설계 결정: Post-RoPE 유지
Question은 position 0..ql-1로, context는 position 0..ctx_len-1로 각각 인코딩되어
position space가 겹친다. 이론적으로 pre-RoPE scoring이 더 적합할 수 있으나,
기존 RoPE scoring 리팩터와의 일관성을 위해 **post-RoPE scoring을 유지**한다.
`accumulate_context_scores()` 호출 전 RoPE 적용 패턴은 기존 `generate()`와 동일.

### 상속 전략: QuestionAnchoredCache 상속
`SinkRecentCache(QuestionAnchoredCache)` with `question_length=0`:
- **재사용**: cache access helpers, scoring (`accumulate_context_scores`), raw key storage, enable_compression
- **오버라이드**: `__init__`, `compress()`, `get_compression_stats()`
- **`needs_compression()`**: 부모의 구현이 `question_length=0`일 때 정확히 맞으므로 오버라이드 불필요

---

## Work Objectives

### Core Objective
Config 인자로 선택 가능한 `SinkRecentCache`를 구현하여, question 분리 + sink/recent 보호 압축을 지원한다.

### Concrete Deliverables
- `config.py`: 3개 필드 추가
- `kv_cache.py`: ~80줄의 `SinkRecentCache` 클래스
- `engine.py`: ~120줄의 `generate_sink_recent()` + dispatch 로직
- `main.py`: 3개 CLI 인자 추가

### Definition of Done
- [ ] `--cache-type sink_recent`로 narrativeqa 1 sample 정상 실행 (압축 발생)
- [ ] `--cache-type question_anchored`로 기존 동작 동일 (regression 없음)
- [ ] 6가지 scoring strategy 모두 sink_recent에서 crash 없음
- [ ] LSP diagnostics clean

### Must Have
- `SinkRecentCache`가 `QuestionAnchoredCache`를 상속하여 scoring 로직 재사용
- `compress()`에서 sink (first N) + recent (last M) 보호, mid에서 Top-K 선택
- `generate_sink_recent()`에서 Step 1은 `use_cache=False`, context position 0부터 시작
- Step 3에서 question 재인코딩 (`use_cache=True`, position = context 뒤)
- `generate()` 메서드가 `config.cache_type`으로 dispatch
- edge case 처리: `num_sink_tokens + recent_window >= seq_len`이면 압축 skip

### Must NOT Have (Guardrails)
- `QuestionAnchoredCache` 기존 코드 변경 금지 — 새 클래스만 추가
- `accumulate_context_scores()` 로직 변경 금지
- `_reapply_rope()` 변경 금지 — SinkRecentCache에서도 그대로 동작
- `longbench_utils.py` 변경 금지
- 기존 `generate()` 메서드의 QuestionAnchoredCache 경로 변경 금지 (dispatch 추가만)
- Hook 메커니즘 변경 금지

---

## Verification Strategy

> **UNIVERSAL RULE: ZERO HUMAN INTERVENTION**

### Test Decision
- **Infrastructure exists**: NO (테스트 프레임워크 없음)
- **Automated tests**: None
- **Framework**: none — `main.py` 실행으로 검증

### Agent-Executed QA Scenarios (MANDATORY — ALL tasks)

| Type | Tool | How Agent Verifies |
|------|------|-------------------|
| Python 스크립트 | Bash | 실행, exit code 확인, stdout 파싱 |
| Type safety | LSP diagnostics | error 0건 |

---

## Execution Strategy

### Parallel + Sequential

```
┌─────────────────────────────┐   ┌──────────────────────────────┐
│ Task 1: config.py + main.py │   │ Task 2: kv_cache.py          │
│ (config fields + CLI args)  │   │ (SinkRecentCache class)      │
└──────────────┬──────────────┘   └──────────────┬───────────────┘
               │                                  │
               └──────────┬───────────────────────┘
                          ↓
               ┌──────────────────────┐
               │ Task 3: engine.py    │
               │ (generate_sink_recent│
               │  + dispatch)         │
               └──────────┬───────────┘
                          ↓
               ┌──────────────────────┐
               │ Task 4: Verification │
               │ (both cache types)   │
               └──────────────────────┘
```

### Dependency Matrix

| Task | Depends On | Blocks | Can Parallelize With |
|------|------------|--------|---------------------|
| 1 | None | 3 | Task 2 |
| 2 | None | 3 | Task 1 |
| 3 | 1, 2 | 4 | None |
| 4 | 3 | None | None (final) |

---

## TODOs

- [ ] 1. config.py + main.py — Config 필드 및 CLI 인자 추가

  **What to do**:

  **1a. config.py — 3개 필드 추가** (L17 `scoring_strategy` 아래):
  ```python
  # ── Cache Type ──────────────────────────────────────────────────
  cache_type: str = "question_anchored"  # "question_anchored" | "sink_recent"
  num_sink_tokens: int = 4               # sink_recent: attention sink tokens (first N)
  recent_window: int = 256               # sink_recent: recent tokens protected from eviction
  ```

  **1b. main.py — CLI 인자 3개 추가** (L108 `--scoring-strategy` 아래):
  ```python
  parser.add_argument("--cache-type", type=str, default=None,
                      choices=["question_anchored", "sink_recent"])
  parser.add_argument("--num-sink-tokens", type=int, default=None)
  parser.add_argument("--recent-window", type=int, default=None)
  ```

  **1c. main.py — config 바인딩 추가** (L136 `scoring_strategy` 바인딩 아래):
  ```python
  if args.cache_type:
      config.cache_type = args.cache_type
  if args.num_sink_tokens is not None:
      config.num_sink_tokens = args.num_sink_tokens
  if args.recent_window is not None:
      config.recent_window = args.recent_window
  ```

  **1d. main.py — summary에 cache_type 출력 추가** (L145 아래):
  ```python
  print(f"Cache type:        {config.cache_type}")
  ```

  **1e. main.py — summary.json에 cache_type 추가** (L196 `scoring_strategy` 아래):
  ```python
  "cache_type": config.cache_type,
  ```

  **Must NOT do**:
  - 기존 config 필드 기본값 변경 금지
  - `run_dataset()` 함수 변경 금지

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: A (with Task 2)
  - **Blocks**: Task 3
  - **Blocked By**: None

  **References**:
  - `config.py:17` — scoring_strategy 필드 위치. 바로 아래에 추가.
  - `main.py:107-108` — scoring-strategy CLI 정의. 같은 패턴으로 추가.
  - `main.py:135-136` — scoring_strategy 바인딩. 같은 패턴.
  - `main.py:145` — scoring_strategy 출력. 같은 패턴.
  - `main.py:196` — summary.json scoring_strategy. 같은 패턴.

  **Acceptance Criteria**:

  ```
  Scenario: config.py import 확인
    Tool: Bash
    Steps:
      1. python -c "from config import InferenceConfig; c = InferenceConfig(); print(c.cache_type, c.num_sink_tokens, c.recent_window)"
    Expected: "question_anchored 4 256"

  Scenario: main.py --help에 새 인자 표시
    Tool: Bash
    Steps:
      1. python main.py --help
    Expected: --cache-type, --num-sink-tokens, --recent-window 표시
  ```

  **Commit**: NO (Task 3과 그룹)

---

- [ ] 2. kv_cache.py — SinkRecentCache 클래스 추가

  **What to do**:

  `kv_cache.py` 파일 맨 아래 (`QuestionAnchoredCache` 클래스 다음)에 `SinkRecentCache` 추가.

  ```python
  class SinkRecentCache(QuestionAnchoredCache):
      """Sink + Top-K + Recent KV Cache Compression.

      Question K/V는 cache에 저장하지 않고 별도로 scoring 앵커로만 사용.
      KV cache에는 context만 저장하며 다음 구조로 압축:
          [Sink (first N)] + [Top-K by question attention] + [Recent (last M)]

      ── 핵심 구조 ──
      KV 캐시 = [context만] (question 제외)
      Scoring 앵커 = question K/Q (별도 저장)

      ── 압축 전략 ──
      1. Sink tokens (first num_sink_tokens): Attention Sink — 항상 보호
      2. Recent tokens (last recent_window): 최신 context — 항상 보호
      3. Mid tokens (sink 이후 ~ recent 이전): question attention score로 Top-K 선택

      ── Generate Flow ──
      1. Question encode (use_cache=False) → scoring 앵커만 캡처
      2. Context streaming → position 0부터, 압축 시 sink+recent 보호
      3. Question 재인코딩 (use_cache=True) → cache 뒤에 append
      4. Suffix encode → generate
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
          """Sink + Top-K + Recent 구조로 context 압축.

          압축 과정:
              1. target_context = max_cache_size * compression_ratio 계산
              2. Sink (first num_sink_tokens) + Recent (last recent_window) 무조건 보호
              3. Mid 영역 (sink 이후 ~ recent 이전)에서 score Top-K 선택
              4. keep = sink + selected_mid + recent (정렬 유지)

          캐시 구조 (압축 전후):
              압축 전: [context tokens (전부)]
              압축 후: [sink] + [selected mid] + [recent]
          """
          if not self.needs_compression():
              return None

          seq_len = self.get_seq_length()
          num_layers = self._num_layers
          device = self._get_device()

          sink_end = min(self.num_sink_tokens, seq_len)
          recent_start = max(seq_len - self.recent_window, sink_end)
          mid_len = recent_start - sink_end

          # sink + recent만으로 이미 전체를 커버하면 압축 불필요
          if mid_len <= 0:
              return None

          target_context = int(self.max_cache_size * self.compression_ratio)
          target_context = max(target_context, sink_end + (seq_len - recent_start) + 1)

          if target_context >= seq_len:
              return None

          mid_budget = target_context - sink_end - (seq_len - recent_start)
          mid_budget = max(mid_budget, 0)

          if mid_budget >= mid_len:
              return None

          # Mid 영역에서 score 기반 선택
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

              keep_mid = keep_mid.sort().values + sink_end  # absolute indices
          else:
              # Fallback: mid에서 가장 최근 것 유지
              keep_mid = torch.arange(
                  recent_start - mid_budget, recent_start, device=device,
              )

          # 최종 keep indices: sink + selected mid + recent
          sink_indices = torch.arange(sink_end, device=device)
          recent_indices = torch.arange(recent_start, seq_len, device=device)
          keep_indices = torch.cat([sink_indices, keep_mid, recent_indices])

          # 모든 레이어에서 선택된 토큰만 남김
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
  ```

  **핵심 설계 포인트**:
  - `question_length=0`으로 부모 초기화 → cache 전체가 context
  - `compress()` 완전 재정의 — sink/recent 보호 + mid Top-K
  - `needs_compression()`은 부모 그대로 사용 (question_length=0이면 정확히 맞음)
  - `accumulate_context_scores()` 부모 그대로 사용 — 동일 scoring 로직
  - cache access helpers 전부 부모 상속

  **Must NOT do**:
  - `QuestionAnchoredCache` 기존 코드 수정 금지
  - `accumulate_context_scores()` 오버라이드 금지
  - 새 파일 생성 금지 — `kv_cache.py`에 추가

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: A (with Task 1)
  - **Blocks**: Task 3
  - **Blocked By**: None

  **References**:

  **Pattern References**:
  - `kv_cache.py:234-319` (`QuestionAnchoredCache.compress()`) — 압축 로직의 구조적 패턴. scoring strategy 분기, keep_indices 계산, 레이어별 적용의 동일 패턴을 따를 것.
  - `kv_cache.py:30-73` (`QuestionAnchoredCache.__init__`) — 부모 초기화 시그니처. `question_length=0` 전달.

  **수정 대상 References**:
  - `kv_cache.py:331` (파일 끝) — 여기에 새 클래스 추가.

  **Acceptance Criteria**:

  ```
  Scenario: SinkRecentCache import 및 기본 생성
    Tool: Bash
    Steps:
      1. python -c "
         from kv_cache import SinkRecentCache
         cache = SinkRecentCache(max_cache_size=1024, num_sink_tokens=4, recent_window=256)
         print(f'question_length={cache.question_length}')
         print(f'sink={cache.num_sink_tokens}, recent={cache.recent_window}')
         print(f'compression_enabled={cache._compression_enabled}')
         print('OK')
         "
    Expected: question_length=0, sink=4, recent=256, OK

  Scenario: SinkRecentCache가 accumulate_context_scores 상속 확인
    Tool: Bash
    Steps:
      1. python -c "
         from kv_cache import SinkRecentCache
         assert hasattr(SinkRecentCache, 'accumulate_context_scores')
         assert hasattr(SinkRecentCache, 'store_raw_keys')
         assert hasattr(SinkRecentCache, 'set_question_keys')
         print('Inheritance OK')
         "
    Expected: "Inheritance OK"
  ```

  **Commit**: NO (Task 3과 그룹)

---

- [ ] 3. engine.py — generate_sink_recent() 메서드 + dispatch

  **What to do**:

  **3a. import 추가** (L7):
  ```python
  from kv_cache import QuestionAnchoredCache, SinkRecentCache
  ```

  **3b. generate() 메서드에 dispatch 추가** (L166, 기존 메서드 본문 시작점):
  기존 `generate()` 메서드의 맨 첫 줄 (`max_new_tokens = ...` 앞)에 dispatch 추가:
  ```python
  if self.config.cache_type == "sink_recent":
      return self.generate_sink_recent(
          question_prefix, context_body, question_suffix,
          question_text, max_new_tokens,
      )
  ```

  **3c. generate_sink_recent() 메서드 추가** (generate() 다음):

  기존 `generate()`와의 **차이점만** 명시:

  | 구간 | 기존 generate() | 새 generate_sink_recent() |
  |------|----------------|--------------------------|
  | Cache 생성 | `QuestionAnchoredCache(question_length=prefix_len, ...)` | `SinkRecentCache(num_sink_tokens=..., recent_window=..., ...)` |
  | Step 1 | `model(prefix_ids, use_cache=True)` → cache에 저장 | `model(prefix_ids, use_cache=False)` → cache에 안 넣음 |
  | Step 1 raw keys | `_store_raw_keys()` 호출 | 호출 안 함 (cache에 없으므로) |
  | current_pos 초기값 | `prefix_len` | `0` |
  | Step 2 (context) | 동일 | 동일 (scoring, compression, RoPE 모두 동일) |
  | Step 3 (새) | suffix 인코딩 | **question 재인코딩** (`use_cache=True`, pos=current_pos부터) |
  | Step 4 | — | suffix 인코딩 (기존 Step 3와 동일) |
  | Step 5 | generation | generation (동일) |

  구체적 코드 구조:
  ```python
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
      # Question은 cache에 넣지 않음. Scoring 앵커만 캡처.
      prefix_pos = torch.arange(prefix_len, device=self.device).unsqueeze(0)

      self.model(
          prefix_ids,
          position_ids=prefix_pos,
          use_cache=False,  # ← 핵심 차이: cache에 저장 안 함
      )

      # Question K/Q를 scoring 앵커로 저장 (RoPE 적용)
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

      # ── Step 2: Stream context chunks (position 0부터) ──
      current_pos = 0  # ← 핵심 차이: question이 cache에 없으므로 0부터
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

      # ── Step 3: Re-encode question (cache 뒤에 append) ──
      # Context 전체를 attend하는 contextualized question representation 생성.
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
  ```

  **Must NOT do**:
  - 기존 `generate()` 메서드 본문 변경 금지 — dispatch 추가만
  - `_store_raw_keys()`, `_reapply_rope()`, `_reshape_q()` 변경 금지
  - `_store_raw_keys` / `_reapply_rope` 타입 힌트 변경 불필요 (Liskov 원칙: SinkRecentCache는 QuestionAnchoredCache의 subtype)

  **Recommended Agent Profile**:
  - **Category**: `unspecified-low`
    - Reason: 복잡하지 않으나 코드량이 많음 (120줄+). 기존 패턴 복제 + 핵심 차이점 3곳만 변경.
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Sequential
  - **Blocks**: Task 4
  - **Blocked By**: Task 1, Task 2

  **References**:

  **Pattern References**:
  - `engine.py:166-345` (`generate()`) — 전체 구조의 원본. generate_sink_recent()는 이 코드의 변형.
  - `engine.py:206-211` — Step 1 (question encode). `use_cache=True` → `use_cache=False`로 변경.
  - `engine.py:213-228` — Question anchor 캡처 + RoPE. 동일 패턴 복제.
  - `engine.py:235-286` — Step 2 (context chunks). 동일 코드 복제.
  - `engine.py:289-303` — Step 3 (suffix encode). Step 3 (question re-encode)와 Step 4 (suffix)에서 패턴 재사용.

  **API/Type References**:
  - `engine.py:7` — import 위치. SinkRecentCache import 추가.

  **Acceptance Criteria**:

  ```
  Scenario: sink_recent로 1 sample 실행 (압축 발생)
    Tool: Bash
    Preconditions: GPU 사용 가능, Task 1+2 완료
    Steps:
      1. cd /mnt/thor/prompt_/longbench_kv_compress
      2. python main.py --datasets narrativeqa --max-samples 1 \
           --max-cache-size 1024 --scoring-strategy topk \
           --cache-type sink_recent --num-sink-tokens 4 --recent-window 256
      3. Assert: exit code 0
      4. Assert: stdout contains score 출력
    Expected Result: 정상 실행, 압축 발생
    Failure Indicators: RuntimeError, shape mismatch, CUDA error

  Scenario: question_anchored 기존 동작 유지 (regression)
    Tool: Bash
    Steps:
      1. python main.py --datasets narrativeqa --max-samples 1 \
           --max-cache-size 1024 --scoring-strategy topk \
           --cache-type question_anchored
      2. Assert: exit code 0
    Expected Result: 기존과 동일 동작
  ```

  **Commit**: YES
  - Message: `feat(cache): add SinkRecentCache with sink + top-k + recent compression`
  - Files: `config.py`, `kv_cache.py`, `engine.py`, `main.py`
  - Pre-commit: `python main.py --datasets narrativeqa --max-samples 1 --max-cache-size 1024 --cache-type sink_recent`

---

- [ ] 4. 전체 검증 — 6 strategies × 2 cache types

  **What to do**:
  - sink_recent: 6가지 scoring strategy 모두 `--max-cache-size 1024 --max-samples 1`로 crash 없이 완료
  - question_anchored: topk 1개만 regression 확인 (이미 검증됨)

  **Must NOT do**:
  - 코드 수정 금지 — 순수 검증 단계
  - 성능(점수) 비교/분석 금지 — 스코프 밖

  **Recommended Agent Profile**:
  - **Category**: `quick`
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Blocks**: None
  - **Blocked By**: Task 3

  **Acceptance Criteria**:

  ```
  Scenario: sink_recent × 6 strategies
    Tool: Bash
    Steps:
      1. for strat in topk bottomk absmax reverse attn attn_forward; do
           echo "=== sink_recent + $strat ==="
           python main.py --datasets narrativeqa --max-samples 1 \
             --max-cache-size 1024 --scoring-strategy $strat \
             --cache-type sink_recent
           echo "Exit code: $?"
         done
      2. Assert: 모든 6개 exit code가 0

  Scenario: question_anchored regression
    Tool: Bash
    Steps:
      1. python main.py --datasets narrativeqa --max-samples 1 \
           --max-cache-size 1024 --scoring-strategy topk \
           --cache-type question_anchored
      2. Assert: exit code 0
  ```

  **Commit**: NO (코드 변경 없음)

---

## Commit Strategy

| After Task | Message | Files |
|------------|---------|-------|
| 3 | `feat(cache): add SinkRecentCache with sink + top-k + recent compression` | `config.py`, `kv_cache.py`, `engine.py`, `main.py` |

단일 커밋: 모든 파일이 하나의 기능(SinkRecentCache)을 구성하므로 atomic commit.

---

## Success Criteria

### Verification Commands
```bash
# 1. sink_recent 기본 실행
python main.py --datasets narrativeqa --max-samples 1 --max-cache-size 1024 \
  --cache-type sink_recent --scoring-strategy topk
# Expected: exit 0, score 출력

# 2. 6 strategies × sink_recent
for s in topk bottomk absmax reverse attn attn_forward; do
  python main.py --datasets narrativeqa --max-samples 1 --max-cache-size 1024 \
    --cache-type sink_recent --scoring-strategy $s
done
# Expected: 6/6 exit 0

# 3. question_anchored regression
python main.py --datasets narrativeqa --max-samples 1 --max-cache-size 1024 \
  --cache-type question_anchored --scoring-strategy topk
# Expected: exit 0, 기존과 동일 동작
```

### Final Checklist
- [ ] `SinkRecentCache` 클래스가 `QuestionAnchoredCache` 상속
- [ ] `compress()`에서 sink + recent 보호, mid Top-K 선택
- [ ] `generate_sink_recent()`에서 Step 1 use_cache=False, position 0부터
- [ ] Question 재인코딩 (Step 3) 정상 동작
- [ ] `--cache-type` CLI 인자로 선택 가능
- [ ] 기존 QuestionAnchoredCache 경로 regression 없음
- [ ] 6 strategies 모두 sink_recent에서 정상
