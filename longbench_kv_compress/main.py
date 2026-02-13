import argparse
import json
import os
import time
from pathlib import Path

import torch
from tqdm import tqdm

from config import InferenceConfig
from engine import ChunkedInferenceEngine
from longbench_utils import (
    build_prompt_parts,
    get_max_new_tokens,
    load_longbench_dataset,
    score_prediction,
    wrap_chat_template,
)


def _model_prefix(model_name: str) -> str:
    return model_name.replace("/", "_")


def run_dataset(
    engine: ChunkedInferenceEngine,
    dataset_name: str,
    config: InferenceConfig,
    output_dir: Path,
) -> dict:
    samples = load_longbench_dataset(dataset_name, config.max_samples)

    prefix = _model_prefix(config.model_name)
    jsonl_path = output_dir / f"{prefix}_{dataset_name}.jsonl"
    jsonl_file = open(jsonl_path, "w", encoding="utf-8")

    scores = []

    max_gen = get_max_new_tokens(dataset_name, default=config.max_new_tokens)

    for sample in tqdm(samples, desc=dataset_name):
        q_prefix, ctx_body, q_suffix = build_prompt_parts(
            dataset_name, sample["input"], sample["context"]
        )

        q_prefix, ctx_body, q_suffix = wrap_chat_template(
            engine.tokenizer, q_prefix, ctx_body, q_suffix, dataset_name,
        )

        t0 = time.time()
        prediction, stats = engine.generate(
            question_prefix=q_prefix,
            context_body=ctx_body,
            question_suffix=q_suffix,
            question_text=sample.get("input", ""),
            max_new_tokens=max_gen,
        )
        elapsed = time.time() - t0

        answers = sample.get("answers", sample.get("answer", []))
        if isinstance(answers, str):
            answers = [answers]

        score = score_prediction(dataset_name, prediction, answers)
        scores.append(score)

        length = len(engine.tokenizer.encode(
            sample.get("context", "") + sample.get("input", ""),
        ))

        record = {
            "pred": prediction,
            "answers": answers,
            "all_classes": sample.get("all_classes", None),
            "length": length,
            "time_sec": elapsed,
        }
        jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        jsonl_file.flush()

    jsonl_file.close()

    avg_score = sum(scores) / len(scores) if scores else 0.0
    return {
        "dataset": dataset_name,
        "num_samples": len(samples),
        "avg_score": round(avg_score, 4),
        "jsonl_path": str(jsonl_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Question-Anchored KV Cache Compression for LongBench"
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max-cache-size", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--compression-ratio", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--scoring-strategy", type=str, default=None,
                        choices=["topk", "bottomk", "absmax", "reverse", "attn", "attn_forward"])
    parser.add_argument("--cache-type", type=str, default=None,
                        choices=["question_anchored", "sink_recent"])
    parser.add_argument("--num-sink-tokens", type=int, default=None)
    parser.add_argument("--recent-window", type=int, default=None)

    args = parser.parse_args()
    config = InferenceConfig()

    if args.model:
        config.model_name = args.model
    if args.max_cache_size:
        config.max_cache_size = args.max_cache_size
    if args.chunk_size:
        config.chunk_size = args.chunk_size
    if args.compression_ratio is not None:
        config.compression_ratio = args.compression_ratio
    if args.max_new_tokens:
        config.max_new_tokens = args.max_new_tokens
    if args.temperature is not None:
        config.temperature = args.temperature
    if args.datasets:
        config.datasets = args.datasets
    if args.max_samples is not None:
        config.max_samples = args.max_samples
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.dtype:
        config.dtype = args.dtype
    if args.device:
        config.device = args.device
    if args.scoring_strategy:
        config.scoring_strategy = args.scoring_strategy
    if args.cache_type:
        config.cache_type = args.cache_type
    if args.num_sink_tokens is not None:
        config.num_sink_tokens = args.num_sink_tokens
    if args.recent_window is not None:
        config.recent_window = args.recent_window

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model:             {config.model_name}")
    print(f"Max cache size:    {config.max_cache_size}")
    print(f"Chunk size:        {config.chunk_size}")
    print(f"Compression ratio: {config.compression_ratio}")
    print(f"Scoring strategy:  {config.scoring_strategy}")
    print(f"Cache type:        {config.cache_type}")
    print(f"Datasets:          {config.datasets}")
    print(f"Output dir:        {config.output_dir}")
    print()

    engine = ChunkedInferenceEngine(config)

    all_results = {}
    summary = {}

    for dataset_name in config.datasets:
        print(f"\n{'='*60}")
        print(f"  Running: {dataset_name}")
        print(f"{'='*60}")

        try:
            result = run_dataset(engine, dataset_name, config, output_dir)
            all_results[dataset_name] = result
            summary[dataset_name] = result["avg_score"]

            print(f"  Score: {result['avg_score']:.4f}  ({result['num_samples']} samples)")
            print(f"  Saved: {result['jsonl_path']}")

        except Exception as e:
            print(f"  ERROR on {dataset_name}: {e}")
            summary[dataset_name] = f"error: {str(e)[:100]}"

    print(f"\n{'='*60}")
    print("  Summary")
    print(f"{'='*60}")

    numeric_scores = [v for v in summary.values() if isinstance(v, float)]
    for name, score in summary.items():
        if isinstance(score, float):
            print(f"  {name:30s} {score:.4f}")
        else:
            print(f"  {name:30s} {score}")

    avg = sum(numeric_scores) / len(numeric_scores) if numeric_scores else 0.0
    if numeric_scores:
        print(f"\n  {'Overall Average':30s} {avg:.4f}")

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "config": {
                    "model": config.model_name,
                    "max_cache_size": config.max_cache_size,
                    "chunk_size": config.chunk_size,
                    "compression_ratio": config.compression_ratio,
                    "scoring_strategy": config.scoring_strategy,
                    "cache_type": config.cache_type,
                },
                "scores": summary,
                "overall_avg": avg if numeric_scores else None,
            },
            f,
            indent=2,
        )

    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    main()
