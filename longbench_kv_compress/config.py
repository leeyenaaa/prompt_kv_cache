from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class InferenceConfig:
    """Configuration for question-anchored KV cache compression on LongBench."""

    # ── Model ──────────────────────────────────────────────────────────
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"

    # ── KV Cache ───────────────────────────────────────────────────────
    max_cache_size: int = 4096       # max tokens retained in KV cache
    chunk_size: int = 512            # tokens per processing chunk
    compression_ratio: float = 0.5   # fraction of context tokens kept after compression
    #   effective context budget = (max_cache_size - question_length) * compression_ratio
    scoring_strategy: str = "topk"   # "topk" | "bottomk" | "absmax" | "reverse"

    # ── Cache Type ─────────────────────────────────────────────────────
    cache_type: str = "question_anchored"  # "question_anchored" | "sink_recent"
    num_sink_tokens: int = 4               # sink_recent: attention sink tokens (first N)
    recent_window: int = 256               # sink_recent: recent tokens protected from eviction

    # ── Generation ─────────────────────────────────────────────────────
    max_new_tokens: int = 128
    temperature: float = 0.0         # 0 = greedy
    top_p: float = 1.0

    # ── Device ─────────────────────────────────────────────────────────
    device: str = "cuda"
    dtype: str = "float16"           # "float16" | "bfloat16"

    # ── LongBench ──────────────────────────────────────────────────────
    datasets: List[str] = field(default_factory=lambda: [
        # Single-doc QA
        "narrativeqa", "qasper", "multifieldqa_en",
        # Multi-doc QA
        "hotpotqa", "2wikimqa", "musique",
        # Summarization
        "gov_report", "qmsum", "multi_news",
        # Few-shot
        "trec", "triviaqa", "samsum",
        # Synthetic
        "passage_count", "passage_retrieval_en",
        # Code
        "lcc", "repobench-p",
    ])
    max_samples: Optional[int] = None   # limit per dataset (for debugging)

    # ── Output ─────────────────────────────────────────────────────────
    output_dir: str = "results"
