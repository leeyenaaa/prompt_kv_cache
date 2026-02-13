# RoPE-Applied Scoring for KV Cache Compression

## TL;DR

> **Quick Summary**: 현재 pre-RoPE 공간에서 수행되는 Question-Anchored 스코어링을 post-RoPE 공간으로 교체하여, 실제 모델 attention 행동과 일치하는 중요도 점수를 산출한다. Hook은 그대로 유지하고, scoring 직전에 `rotary_emb` + `_apply_rotary_pos_emb`를 수동 적용하는 Method A 방식.
>
> **Deliverables**:
> - `engine.py`: 질문 앵커 및 컨텍스트 청크 Q/K에 RoPE 적용 + 죽은 코드 제거
> - `kv_cache.py`: docstring 업데이트
> - `debug_scores.py`: 시그니처 수정 + RoPE 적용 추가
> - `debug_tokens.py`: 시그니처 수정 + RoPE 적용 추가
>
> **Estimated Effort**: Short
> **Parallel Execution**: NO — sequential (각 단계가 이전 결과에 의존)
> **Critical Path**: Task 1 → Task 2 → Task 3 → Task 4

---

## Context

### Original Request
FlashAttention 환경에서 KV cache 압축 시 사용하는 중요도 점수가 pre-RoPE 좌표계에서 계산되고 있어, 실제 모델의 attention 행동(RoPE 적용 후)과 괴리가 있다. Hook이 잡는 pre-RoPE Q/K에 RoPE를 수동 적용하여 scoring 정확도를 개선하고자 한다.

### Interview Summary
**Key Discussions**:
- **점수의 정체**: `Q_ctx · K_q^T / √d` (pre-RoPE) = position-invariant content similarity. RoPE 없이는 상대적 위치 정보가 빠져 실제 attention과 상관이 약함.
- **방향성 비대칭**: Q_ctx→K_q (컨텍스트가 질문을 봄) vs Q_q→K_ctx (질문이 컨텍스트를 봄). 6가지 전략이 이미 양방향 구현.
- **기존 코드의 한계**: docstring에서 "기능어 편향" 문제를 이미 인식. pre-RoPE가 한 원인.
- **Method A 선택**: hook 유지 + scoring 전 직접 RoPE 적용. 가장 낮은 침습도.
- **완전 교체**: pre-RoPE 폴백 플래그 없이 전면 교체.

**Research Findings**:
- `compute_question_queries()` (engine.py:51-65): RoPE 적용 로직이 있지만 **한 번도 호출되지 않는 죽은 코드**.
- `debug_scores.py:78`, `debug_tokens.py:82-84`: `accumulate_context_scores()` 호출 시 `chunk_keys` 인자 누락 — **이미 깨진 상태**.
- `_reapply_rope()` (engine.py:160-170): 압축 후 KV cache에 RoPE 재적용하는 기존 패턴 존재 — 이 패턴을 그대로 따르면 됨.

### Metis Review
**Identified Gaps** (addressed):
- **압축 후 position ID 정합성**: 질문 positions 0..ql-1은 압축 후에도 불변. `_reapply_rope`가 `0..new_seq_len` 전체에 재적용하므로 질문 앵커 RoPE를 1회만 적용해도 안전. 단 이 불변성은 `compress()` 코드에서 `k[:,:,:ql,:]`를 항상 보존하는 것으로 보장됨.
- **GQA head count**: `rotary_emb(tensor, position_ids=...)`는 tensor를 dtype/device 추론에만 사용. cos/sin 출력은 `(1, seq_len, head_dim)` 형태로 head 수와 무관하게 broadcast 가능. `_apply_rotary_pos_emb`의 L21-26에서 unsqueeze로 처리.
- **dtype 안전성**: RoPE를 float16/bfloat16에서 적용 후 scoring 시 `.float()`로 캐스트 — 기존과 동일한 precision 경로.

---

## Work Objectives

### Core Objective
스코어링 경로의 Q/K에 RoPE를 적용하여, 점수가 실제 모델 attention의 좌표계(RoPE-rotated space)에서 계산되도록 한다.

### Concrete Deliverables
- `engine.py`: RoPE 적용 로직 추가 (질문 앵커 + 컨텍스트 청크), 죽은 코드 제거
- `kv_cache.py`: docstring 수정 (question_keys/question_queries 설명)
- `debug_scores.py`: 시그니처 수정 + RoPE 적용 추가
- `debug_tokens.py`: 시그니처 수정 + RoPE 적용 추가

### Definition of Done
- [x] 6가지 scoring strategy 모두 1 sample 이상 정상 실행
- [x] debug_scores.py 정상 실행 및 점수 덤프 생성
- [x] debug_tokens.py 정상 실행 및 압축 로그 출력
- [x] 압축이 실제로 trigger되는 조건(max-cache-size 1024)에서 crash 없음

### Must Have
- 질문 앵커(question_keys, question_queries)에 position 0..ql-1로 RoPE 1회 적용
- 컨텍스트 청크 Q/K에 current_pos..current_pos+chunk_len-1로 RoPE 매 청크 적용
- 기존 `_reapply_rope()` 패턴과 동일한 `rotary_emb` + `_apply_rotary_pos_emb` 사용
- debug 스크립트 시그니처 수정 및 RoPE 적용 동기화

### Must NOT Have (Guardrails)
- `accumulate_context_scores()` 내부 로직 변경 금지 — 입력 텐서만 바뀜
- `compress()`, `_reapply_rope()`, generation 루프 변경 금지
- suffix encoding (Step 3) 변경 금지 — 스코어링 미수행 구간
- pre-RoPE 폴백 플래그 / config 옵션 추가 금지
- `main.py`, `longbench_utils.py`, `config.py` 변경 금지
- Hook 캡처 메커니즘(q_proj/k_proj forward hook) 변경 금지
- GQA expansion 로직(`repeat_interleave`) 변경 금지
- cos/sin 캐싱 최적화 금지 (premature optimization)

---

## Verification Strategy

> **UNIVERSAL RULE: ZERO HUMAN INTERVENTION**
>
> ALL tasks in this plan MUST be verifiable WITHOUT any human action.

### Test Decision
- **Infrastructure exists**: NO (테스트 프레임워크 없음)
- **Automated tests**: None
- **Framework**: none — `debug_scores.py`와 `debug_tokens.py`가 검증 도구 역할

### Agent-Executed QA Scenarios (MANDATORY — ALL tasks)

**Verification Tool by Deliverable Type:**

| Type | Tool | How Agent Verifies |
|------|------|-------------------|
| Python 스크립트 | Bash | 실행, exit code 확인, stdout 파싱 |

---

## Execution Strategy

### Sequential Execution

```
Task 1: engine.py — 질문 앵커에 RoPE 적용
    ↓
Task 2: engine.py — 컨텍스트 청크 Q/K에 RoPE 적용 + 죽은 코드 제거 + kv_cache.py docstring
    ↓
Task 3: debug 스크립트 수정 (debug_scores.py + debug_tokens.py)
    ↓
Task 4: 전체 검증 (6 strategies + debug scripts)
```

### Dependency Matrix

| Task | Depends On | Blocks | Can Parallelize With |
|------|------------|--------|---------------------|
| 1 | None | 2 | None |
| 2 | 1 | 3 | None |
| 3 | 2 | 4 | None |
| 4 | 3 | None | None (final) |

---

## TODOs

- [x] 1. engine.py — 질문 앵커에 RoPE 적용

  **What to do**:
  - `engine.py:231-234`: 질문 K를 `cache.set_question_keys()`에 저장하기 전에 RoPE 적용
    ```python
    # 현재 (pre-RoPE):
    k = raw_k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
    cache.set_question_keys(layer_idx, k)

    # 변경 후 (post-RoPE):
    k = raw_k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
    cos, sin = self.rotary_emb(k, position_ids=prefix_pos)
    k_roped = _apply_rotary_pos_emb(k, cos, sin)
    cache.set_question_keys(layer_idx, k_roped)
    ```
  - `engine.py:236-239`: 질문 Q를 `cache.set_question_queries()`에 저장하기 전에 RoPE 적용
    ```python
    # 현재 (pre-RoPE):
    q = raw_q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
    cache.set_question_queries(layer_idx, q)

    # 변경 후 (post-RoPE):
    q = raw_q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
    cos, sin = self.rotary_emb(q, position_ids=prefix_pos)
    q_roped = _apply_rotary_pos_emb(q, cos, sin)
    cache.set_question_queries(layer_idx, q_roped)
    ```
  - 참고: `prefix_pos`는 이미 L220에서 `torch.arange(prefix_len, device=self.device).unsqueeze(0)`으로 정의되어 있음 — 재사용
  - 참고: cos/sin은 for loop 바깥에서 1회만 계산해도 되지만, loop 내에서 해도 동일 결과 (position_ids가 같으므로). 간결성을 위해 loop 밖에서 1회 계산 권장

  **Must NOT do**:
  - `_store_raw_keys()` 호출 변경 금지 — raw_key_cache는 `_reapply_rope`용으로 반드시 pre-RoPE 유지
  - Hook 변경 금지

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: 단일 파일 내 명확한 위치에 3-4줄 추가하는 간단한 수정
  - **Skills**: []
    - 외부 라이브러리나 브라우저 불필요

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Sequential
  - **Blocks**: Task 2
  - **Blocked By**: None

  **References**:

  **Pattern References**:
  - `engine.py:160-170` (`_reapply_rope`) — `rotary_emb` + `_apply_rotary_pos_emb` 호출 패턴의 정확한 예시. 이 패턴을 따를 것.
  - `engine.py:220` (`prefix_pos`) — 이미 정의된 position_ids. 재사용할 것.

  **API/Type References**:
  - `engine.py:10-13` (`_rotate_half`) — RoPE 내부 구현
  - `engine.py:16-27` (`_apply_rotary_pos_emb`) — cos/sin 적용 함수. dim 처리 로직 확인.
  - `engine.py:141` (`self.rotary_emb`) — 모델에서 추출한 RoPE 모듈. `(tensor, position_ids=...)` 시그니처.

  **수정 대상 References**:
  - `engine.py:231-234` — 질문 K 저장 블록. 여기에 RoPE 추가.
  - `engine.py:236-239` — 질문 Q 저장 블록. 여기에 RoPE 추가.

  **WHY Each Reference Matters**:
  - `_reapply_rope`: "RoPE를 어떻게 적용하는가"의 canonical 패턴. `rotary_emb(tensor, position_ids=pos)` → `(cos, sin)` → `_apply_rotary_pos_emb(tensor, cos, sin)`. 이 3단계를 그대로 따라야 함.
  - `prefix_pos`: 질문 토큰의 position_ids. 이미 계산되어 있으므로 새로 만들 필요 없음.
  - `_apply_rotary_pos_emb` L21-26: cos/sin이 2D/3D일 때 unsqueeze하는 로직이 있어 head dimension broadcast가 자동 처리됨.

  **Acceptance Criteria**:

  **Agent-Executed QA Scenarios:**

  ```
  Scenario: engine.py 수정 후 기본 실행 확인
    Tool: Bash
    Preconditions: GPU 사용 가능, 모델 다운로드 완료
    Steps:
      1. cd /mnt/thor/prompt_/longbench_kv_compress
      2. python -c "
         from config import InferenceConfig
         from engine import ChunkedInferenceEngine
         config = InferenceConfig()
         config.max_cache_size = 1024
         config.max_samples = 1
         engine = ChunkedInferenceEngine(config)
         print('Engine created successfully')
         "
      3. Assert: exit code 0
      4. Assert: stdout contains "Engine created successfully"
    Expected Result: 엔진 생성 성공 (import 및 초기화 오류 없음)
    Failure Indicators: ImportError, AttributeError, shape mismatch
  ```

  **Commit**: NO (Task 2와 그룹)

---

- [x] 2. engine.py — 컨텍스트 청크 RoPE + 죽은 코드 제거 + kv_cache.py docstring

  **What to do**:

  **2a. 컨텍스트 청크 Q에 RoPE 적용** (`engine.py:266`):
  ```python
  # 현재:
  chunk_queries = self._reshape_q(q_capturer.raw_queries)
  q_capturer.raw_queries.clear()

  # 변경 후:
  chunk_queries = self._reshape_q(q_capturer.raw_queries)
  q_capturer.raw_queries.clear()

  # Apply RoPE to chunk queries for scoring
  for layer_idx in chunk_queries:
      cos, sin = self.rotary_emb(chunk_queries[layer_idx], position_ids=position_ids)
      chunk_queries[layer_idx] = _apply_rotary_pos_emb(chunk_queries[layer_idx], cos, sin)
  ```
  - `position_ids`는 이미 L252-254에서 `torch.arange(current_pos, current_pos + chunk_len, ...)`로 정의됨 — 재사용

  **2b. 컨텍스트 청크 K에 RoPE 적용** (`engine.py:269-274`):
  ```python
  # 현재:
  chunk_keys_reshaped = {}
  for layer_idx, raw_k in raw_chunk_keys.items():
      bsz, seq_len, _ = raw_k.shape
      chunk_keys_reshaped[layer_idx] = raw_k.view(
          bsz, seq_len, self.num_kv_heads, self.head_dim,
      ).transpose(1, 2)

  # 변경 후 — reshape 후 RoPE 적용:
  chunk_keys_reshaped = {}
  for layer_idx, raw_k in raw_chunk_keys.items():
      bsz, seq_len, _ = raw_k.shape
      k = raw_k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
      cos, sin = self.rotary_emb(k, position_ids=position_ids)
      chunk_keys_reshaped[layer_idx] = _apply_rotary_pos_emb(k, cos, sin)
  ```

  **2c. 죽은 코드 제거** (`engine.py:51-65`):
  - `QueryCapturer.compute_question_queries()` 메서드 전체 삭제
  - 이유: 코드베이스 전체에서 호출 0건 (grep 검증 완료). RoPE 적용이 engine.py에서 직접 처리되므로 이 메서드는 불필요.

  **2d. kv_cache.py docstring 업데이트**:
  - `kv_cache.py:53-54`: "질문 인코딩 시 캡처한 raw K (RoPE 적용 전)" → "질문 인코딩 시 캡처 후 RoPE가 적용된 K. 스코어링의 앵커로 사용."
  - `kv_cache.py:57-58`: "질문 인코딩 시 캡처한 raw Q (RoPE 적용 전)" → "질문 인코딩 시 캡처 후 RoPE가 적용된 Q. reverse scoring용."

  **Must NOT do**:
  - `accumulate_context_scores()` 내부 로직 변경 금지
  - `_store_raw_keys()` 변경 금지 — raw_key_cache는 여전히 pre-RoPE 유지 필수
  - position_ids 새로 만들지 말 것 — L252-254의 기존 것 재사용

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: 명확한 패턴 반복 (Task 1과 동일 RoPE 적용 패턴) + 코드 삭제 + 주석 수정
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Sequential
  - **Blocks**: Task 3
  - **Blocked By**: Task 1

  **References**:

  **Pattern References**:
  - `engine.py:160-170` (`_reapply_rope`) — RoPE 적용 패턴 (Task 1과 동일)
  - Task 1에서 수정한 질문 앵커 RoPE 적용 코드 — 동일 패턴 반복

  **수정 대상 References**:
  - `engine.py:266-267` — chunk_queries reshape. 여기 바로 아래에 RoPE 추가.
  - `engine.py:269-274` — chunk_keys reshape loop. loop 내에서 RoPE 추가.
  - `engine.py:252-254` — position_ids 정의. 이미 존재, 재사용.
  - `engine.py:51-65` — `compute_question_queries()` 삭제 대상.
  - `kv_cache.py:53-54, 57-58` — docstring 수정 대상.

  **WHY Each Reference Matters**:
  - `engine.py:252-254`: 이 position_ids는 모델 forward에 전달되는 것과 **완전히 동일** — scoring에서도 이걸 써야 실제 attention과 좌표계가 일치.
  - `engine.py:51-65`: 죽은 코드가 남아있으면 "이걸 써야 하나?" 혼란 유발. 제거해야 의도가 명확.

  **Acceptance Criteria**:

  **Agent-Executed QA Scenarios:**

  ```
  Scenario: topk strategy로 1 sample 실행 (압축 발생 확인)
    Tool: Bash
    Preconditions: GPU 사용 가능
    Steps:
      1. cd /mnt/thor/prompt_/longbench_kv_compress
      2. python main.py --datasets narrativeqa --max-samples 1 \
           --max-cache-size 1024 --scoring-strategy topk
      3. Assert: exit code 0
      4. Assert: stdout contains score 출력
      5. Assert: results/ 디렉토리에 jsonl 파일 생성
    Expected Result: 정상 실행, 압축 발생 (max-cache-size 1024로 강제)
    Failure Indicators: RuntimeError, shape mismatch, CUDA error

  Scenario: compute_question_queries 완전 제거 확인
    Tool: Bash
    Steps:
      1. grep -n "compute_question_queries" /mnt/thor/prompt_/longbench_kv_compress/engine.py
      2. Assert: no output (0 matches)
    Expected Result: 메서드 완전 제거됨
  ```

  **Commit**: YES
  - Message: `refactor(scoring): apply RoPE to Q/K before importance scoring`
  - Files: `engine.py`, `kv_cache.py`
  - Pre-commit: `python main.py --datasets narrativeqa --max-samples 1 --max-cache-size 1024 --scoring-strategy topk`

---

- [x] 3. debug 스크립트 수정 (debug_scores.py + debug_tokens.py)

  **What to do**:

  **3a. debug_scores.py 수정**:
  
  - **시그니처 수정** (`debug_scores.py:78`):
    현재: `cache.accumulate_context_scores(chunk_queries, engine.num_kv_heads, engine.num_heads)`
    이 호출은 positional args로 넘기고 있어 `chunk_keys` 누락. `engine.py:276-281`의 keyword 방식으로 맞출 것.

  - **RoPE 적용 추가**: engine.py Step 2와 동일한 RoPE 적용 로직을 scoring 호출 전에 추가.
    - chunk_queries에 RoPE 적용 (position_ids = current_pos..current_pos+chunk_len-1)
    - chunk_keys reshape 추가 + RoPE 적용 (현재 debug_scores.py에는 chunk_keys 생성 자체가 없음)
    - 질문 앵커에 RoPE 적용 (L54-58 영역, 질문 K/Q 저장 시)

  - **질문 Q 캡처 추가**: 현재 `debug_scores.py:58`에서 `q_capturer.raw_queries.clear()`만 하고 question_queries를 저장하지 않음. reverse/attn 전략을 지원하려면 engine.py:236-239와 동일하게 저장 필요.

  **3b. debug_tokens.py 수정**:
  - **시그니처 수정** (`debug_tokens.py:82-84`):
    현재: `cache.accumulate_context_scores(chunk_queries, engine.num_kv_heads, engine.num_heads)`
    engine.py 방식과 동일하게 keyword args + chunk_keys 추가.

  - **RoPE 적용 추가**: debug_scores.py와 동일한 패턴.
    - chunk_queries에 RoPE 적용
    - chunk_keys reshape 추가 + RoPE 적용
    - 질문 앵커에 RoPE 적용

  - **질문 Q 캡처 추가**: debug_scores.py와 동일.

  **Must NOT do**:
  - debug 스크립트의 출력 포맷/로직 변경 금지 — 스코어링 입력만 수정
  - 새로운 CLI 인자 추가 금지

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: engine.py의 패턴을 debug 스크립트에 동일하게 복제하는 작업
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Sequential
  - **Blocks**: Task 4
  - **Blocked By**: Task 2

  **References**:

  **Pattern References**:
  - `engine.py:229-241` — Task 1에서 수정된 질문 앵커 RoPE 적용 패턴. debug 스크립트에 동일하게 적용.
  - `engine.py:263-281` — Task 2에서 수정된 컨텍스트 청크 RoPE 적용 + `accumulate_context_scores` 호출 패턴. debug 스크립트에 동일하게 적용.

  **수정 대상 References**:
  - `debug_scores.py:52-58` — 질문 K 저장. 여기에 RoPE 적용 + Q 저장 추가.
  - `debug_scores.py:74-78` — 청크 처리 루프. raw_keys 처리 + RoPE 적용 + 시그니처 수정.
  - `debug_tokens.py:53-59` — 질문 K 저장. 동일 수정.
  - `debug_tokens.py:78-84` — 청크 처리 루프. 동일 수정.

  **WHY Each Reference Matters**:
  - engine.py의 수정된 코드가 canonical pattern. debug 스크립트는 이 패턴의 정확한 복제본이어야 함. 차이가 생기면 debug 결과가 engine 동작과 달라져 디버깅 도구의 의미가 없어짐.

  **Acceptance Criteria**:

  **Agent-Executed QA Scenarios:**

  ```
  Scenario: debug_scores.py 실행 확인
    Tool: Bash
    Preconditions: GPU 사용 가능
    Steps:
      1. cd /mnt/thor/prompt_/longbench_kv_compress
      2. python debug_scores.py --dataset narrativeqa --sample 0 --max-cache-size 1024
      3. Assert: exit code 0
      4. Assert: stdout contains "FIRST COMPRESSION"
      5. Assert: stdout contains "TOP 30 scoring tokens"
      6. Assert: results/score_dump_sample0.txt 파일 생성됨
    Expected Result: 점수 덤프 정상 출력
    Failure Indicators: TypeError (시그니처 불일치), AttributeError

  Scenario: debug_tokens.py 실행 확인
    Tool: Bash
    Preconditions: GPU 사용 가능
    Steps:
      1. cd /mnt/thor/prompt_/longbench_kv_compress
      2. python debug_tokens.py --dataset narrativeqa --sample 0 --max-cache-size 1024
      3. Assert: exit code 0
      4. Assert: stdout contains "Total compressions:"
      5. Assert: stdout contains "FINAL SURVIVING CONTEXT"
    Expected Result: 압축 로그 정상 출력
    Failure Indicators: TypeError, missing argument error
  ```

  **Commit**: YES
  - Message: `fix(debug): sync debug scripts with RoPE-applied scoring and fix broken signatures`
  - Files: `debug_scores.py`, `debug_tokens.py`
  - Pre-commit: `python debug_scores.py --dataset narrativeqa --sample 0 --max-cache-size 1024`

---

- [x] 4. 전체 검증 — 6 strategies 실행

  **What to do**:
  - 6가지 scoring strategy 모두 `--max-cache-size 1024 --max-samples 1`로 실행하여 crash 없이 완료 확인
  - 전략별: `topk`, `bottomk`, `absmax`, `reverse`, `attn`, `attn_forward`

  **Must NOT do**:
  - 코드 수정 금지 — 순수 검증 단계
  - 성능(점수) 비교/분석 금지 — 이 태스크의 스코프 밖

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: 6개 커맨드 실행 + exit code 확인
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: NO
  - **Parallel Group**: Sequential (final)
  - **Blocks**: None
  - **Blocked By**: Task 3

  **References**:
  - `config.py:17` — scoring_strategy 허용값 목록: `"topk" | "bottomk" | "absmax" | "reverse"`
  - `main.py:108` — CLI choices: `["topk", "bottomk", "absmax", "reverse", "attn", "attn_forward"]`

  **Acceptance Criteria**:

  **Agent-Executed QA Scenarios:**

  ```
  Scenario: 6 strategies 전체 실행
    Tool: Bash
    Preconditions: Task 1-3 완료
    Steps:
      1. cd /mnt/thor/prompt_/longbench_kv_compress
      2. for strat in topk bottomk absmax reverse attn attn_forward; do
           echo "=== Testing $strat ==="
           python main.py --datasets narrativeqa --max-samples 1 \
             --max-cache-size 1024 --scoring-strategy $strat
           echo "Exit code: $?"
         done
      3. Assert: 모든 6개 exit code가 0
      4. Assert: 각 전략마다 score 출력
    Expected Result: 6/6 정상 완료
    Failure Indicators: 특정 전략에서만 crash (예: reverse에서 question_queries 누락)
  ```

  **Commit**: NO (코드 변경 없음)

---

## Commit Strategy

| After Task | Message | Files | Verification |
|------------|---------|-------|--------------|
| 2 | `refactor(scoring): apply RoPE to Q/K before importance scoring` | `engine.py`, `kv_cache.py` | `python main.py --datasets narrativeqa --max-samples 1 --max-cache-size 1024` |
| 3 | `fix(debug): sync debug scripts with RoPE-applied scoring and fix broken signatures` | `debug_scores.py`, `debug_tokens.py` | `python debug_scores.py --dataset narrativeqa --sample 0 --max-cache-size 1024` |

---

## Success Criteria

### Verification Commands
```bash
# 1. 기본 실행 (압축 발생)
python main.py --datasets narrativeqa --max-samples 1 --max-cache-size 1024 --scoring-strategy topk
# Expected: exit 0, score 출력

# 2. 전체 전략 실행
for s in topk bottomk absmax reverse attn attn_forward; do
  python main.py --datasets narrativeqa --max-samples 1 --max-cache-size 1024 --scoring-strategy $s
done
# Expected: 6/6 exit 0

# 3. Debug scripts
python debug_scores.py --dataset narrativeqa --sample 0 --max-cache-size 1024
python debug_tokens.py --dataset narrativeqa --sample 0 --max-cache-size 1024
# Expected: exit 0, 정상 출력

# 4. 죽은 코드 제거 확인
grep -c "compute_question_queries" engine.py
# Expected: 0
```

### Final Checklist
- [x] 모든 "Must Have" 충족
- [x] 모든 "Must NOT Have" 위반 없음
- [x] 6 strategies 모두 정상 실행
- [x] debug scripts 정상 실행
- [x] 죽은 코드 제거
- [x] docstring 업데이트
