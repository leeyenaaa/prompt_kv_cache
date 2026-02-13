# Question-Anchored KV Cache Compression (LongBench)

이 프로젝트는 긴 문맥(Long-context) 처리 시 발생하는 KV 캐시 메모리 문제를 해결하기 위해 **질문 고정형(Question-Anchored) KV 캐시 압축** 기법을 구현하고 테스트하는 프레임워크입니다.

## 🚀 프로젝트 개요

LLM의 문맥 창이 128k, 1M 등으로 늘어남에 따라 KV 캐시가 차지하는 메모리 용량이 기하급수적으로 증가합니다. 본 프로젝트는 모든 문맥을 캐시에 유지하는 대신, **질문(Query)과 관련성이 높은 정보**만을 선택적으로 남기는 압축 전략을 사용합니다.

### 핵심 개념: Question-Anchored Scoring
- **앵커(Anchor)**: 질문(System Prompt + Question) 토큰의 Key 벡터를 고정된 기준점(Anchor)으로 사용합니다.
- **스코어링(Scoring)**: 컨텍스트 루프 중에 각 토큰의 Query 벡터($Q$)가 질문의 Key 벡터($K$)와 얼마나 유사한지 계산합니다.
- **압축(Compression)**: 캐시가 설정된 `max_cache_size`를 초과하면, 위에서 계산된 점수가 낮은 토큰부터 제거(Evict)합니다.

## 📂 주요 파일 구조

- `engine.py`: 청크 단위 추론(Chunked Inference) 및 캐시 관리를 담당하는 핵심 엔진.
- `kv_cache.py`: `QuestionAnchoredCache` 클래스 구현 (DynamicCache 확장).
- `config.py`: 모델 설정, 캐시 크기, 압축 비율 등 주요 파라미터 관리.
- `main.py`: LongBench 데이터셋을 사용한 벤치마크 실행 스크립트.
- `debug_scores.py`: 특정 샘플에 대한 토큰별 점수 및 압축 상태를 분석하는 디버깅 도구.
- `longbench_utils.py`: LongBench 데이터셋 로드 및 결과 평가 유틸리티.

## 🛠 설치 및 설정

### 1. 환경 설치
```bash
pip install -r requirements.txt
```

### 2. 주요 설정 (`config.py`)
- `max_cache_size`: KV 캐시에 유지할 최대 토큰 수 (기본값: 4096)
- `chunk_size`: 한 번에 처리할 청크 크기 (기본값: 512)
- `compression_ratio`: 압축 발생 시 컨텍스트 유지 비율 (기본값: 0.5)

## 📊 실행 방법

### LongBench 벤치마크 실행
```bash
python main.py
```

### 점수 배분 및 압축 상태 디버깅
```bash
python debug_scores.py
```

## 🔍 관찰된 현상 및 개선 계획

현재 구현에서 상위 점수를 받는 토큰들이 주로 기능어(this, my, and, is)나 문장 부호(\n, , .)에 치우치는 현상이 확인되었습니다. 이를 해결하기 위해 다음과 같은 고도화 작업을 진행 중입니다:
1. **RoPE 적용**: 스코어링 시 위치 정보를 포함하여 문맥적 의미를 더 정확히 포착.
2. **스코어 집계 방식 변경**: Mean 대신 Max 기반의 집계를 사용하여 특정 질문 키워드에 강하게 반응하는 토큰 보호.
3. **Attention Sink 보호**: 첫 몇 개의 토큰(Sink)을 압축에서 제외하여 모델의 전반적인 성능 유지.
