"""Diagnose which tokens survive compression vs get evicted."""
import json
import torch
from config import InferenceConfig
from engine import ChunkedInferenceEngine, RawKeyCapturer, QueryCapturer, _get_layers, _apply_rotary_pos_emb
from kv_cache import QuestionAnchoredCache
from longbench_utils import build_prompt_parts, load_longbench_dataset, wrap_chat_template


def debug_sample(engine, dataset_name, sample_idx=0):
    samples = load_longbench_dataset(dataset_name, max_samples=sample_idx + 1)
    sample = samples[sample_idx]

    q_prefix, ctx_body, q_suffix = build_prompt_parts(
        dataset_name, sample["input"], sample["context"]
    )
    q_prefix, ctx_body, q_suffix = wrap_chat_template(
        engine.tokenizer, q_prefix, ctx_body, q_suffix, dataset_name,
    )

    print(f"Question: {sample['input'][:200]}")
    print(f"Answers:  {sample.get('answers', sample.get('answer', []))}")
    print()

    context_ids = engine.tokenizer(
        ctx_body, return_tensors="pt", add_special_tokens=False,
    ).input_ids.to(engine.device)

    context_tokens = [engine.tokenizer.decode([t]) for t in context_ids[0]]
    total_ctx = len(context_tokens)
    print(f"Total context tokens: {total_ctx}")

    prefix_ids = engine.tokenizer(
        q_prefix, return_tensors="pt", add_special_tokens=True,
    ).input_ids.to(engine.device)
    prefix_len = prefix_ids.shape[1]

    cache = QuestionAnchoredCache(
        question_length=prefix_len,
        max_cache_size=engine.config.max_cache_size,
        compression_ratio=engine.config.compression_ratio,
    )

    k_capturer = RawKeyCapturer()
    k_capturer.register(engine.model)
    q_capturer = QueryCapturer()
    q_capturer.register(engine.model)

    prefix_pos = torch.arange(prefix_len, device=engine.device).unsqueeze(0)
    outputs = engine.model(
        prefix_ids, position_ids=prefix_pos, past_key_values=cache, use_cache=True,
    )
    raw_keys = k_capturer.get_and_clear()
    engine._store_raw_keys(cache, raw_keys)
    for layer_idx, raw_k in raw_keys.items():
        bsz, seq_len, _ = raw_k.shape
        k = raw_k.view(bsz, seq_len, engine.num_kv_heads, engine.head_dim).transpose(1, 2)
        cos, sin = engine.rotary_emb(k, position_ids=prefix_pos)
        k_roped = _apply_rotary_pos_emb(k, cos, sin)
        cache.set_question_keys(layer_idx, k_roped)
    
    for layer_idx, raw_q in q_capturer.raw_queries.items():
        bsz, seq_len, _ = raw_q.shape
        q = raw_q.view(bsz, seq_len, engine.num_heads, engine.head_dim).transpose(1, 2)
        cos, sin = engine.rotary_emb(q, position_ids=prefix_pos)
        q_roped = _apply_rotary_pos_emb(q, cos, sin)
        cache.set_question_queries(layer_idx, q_roped)
    q_capturer.raw_queries.clear()
    current_pos = prefix_len

    survived_indices = list(range(total_ctx))
    compression_log = []

    chunk_size = engine.config.chunk_size
    for start in range(0, total_ctx, chunk_size):
        end = min(start + chunk_size, total_ctx)
        chunk = context_ids[:, start:end]
        chunk_len = chunk.shape[1]

        position_ids = torch.arange(
            current_pos, current_pos + chunk_len, device=engine.device,
        ).unsqueeze(0)

        outputs = engine.model(
            chunk, position_ids=position_ids, past_key_values=cache, use_cache=True,
        )
        raw_chunk_keys = k_capturer.get_and_clear()
        engine._store_raw_keys(cache, raw_chunk_keys)

        chunk_queries = engine._reshape_q(q_capturer.raw_queries)
        q_capturer.raw_queries.clear()

        # Apply RoPE to chunk queries for scoring
        for layer_idx in chunk_queries:
            cos, sin = engine.rotary_emb(chunk_queries[layer_idx], position_ids=position_ids)
            chunk_queries[layer_idx] = _apply_rotary_pos_emb(chunk_queries[layer_idx], cos, sin)

        chunk_keys_reshaped = {}
        for layer_idx, raw_k in raw_chunk_keys.items():
            bsz, seq_len, _ = raw_k.shape
            k = raw_k.view(bsz, seq_len, engine.num_kv_heads, engine.head_dim).transpose(1, 2)
            cos, sin = engine.rotary_emb(k, position_ids=position_ids)
            chunk_keys_reshaped[layer_idx] = _apply_rotary_pos_emb(k, cos, sin)

        cache.accumulate_context_scores(
            chunk_queries=chunk_queries,
            chunk_keys=chunk_keys_reshaped,
            num_kv_heads=engine.num_kv_heads,
            num_heads=engine.num_heads,
        )
        current_pos += chunk_len

        if cache.needs_compression():
            ctx_len_before = cache.get_seq_length() - prefix_len
            target_ctx = int(
                (engine.config.max_cache_size - prefix_len) * engine.config.compression_ratio
            )
            target_ctx = max(target_ctx, 1)

            importance = cache.context_importance
            if importance is not None and importance.shape[0] == ctx_len_before:
                _, keep_idx = importance.topk(min(target_ctx, ctx_len_before))
                keep_idx = keep_idx.sort().values.cpu().tolist()
            else:
                keep_idx = list(range(ctx_len_before - target_ctx, ctx_len_before))

            keep_set = set(keep_idx)
            num_ctx_tracked = len(survived_indices)
            evicted_original = [survived_indices[i] for i in range(num_ctx_tracked) if i not in keep_set]
            kept_original = [survived_indices[i] for i in keep_idx if i < num_ctx_tracked]

            evicted_text = [context_tokens[i] for i in evicted_original[:20]]
            kept_text = [context_tokens[i] for i in kept_original[:20]]

            compression_log.append({
                "compression_num": len(compression_log) + 1,
                "ctx_before": ctx_len_before,
                "ctx_after": len(keep_idx),
                "evicted_sample": evicted_text,
                "kept_sample": kept_text,
            })

            survived_indices = kept_original

            new_seq_len = cache.compress(
                num_kv_heads=engine.num_kv_heads, num_heads=engine.num_heads,
            )
            if new_seq_len is not None:
                engine._reapply_rope(cache, new_seq_len)
                current_pos = new_seq_len

    q_capturer.remove()
    k_capturer.remove()

    print(f"\n{'='*60}")
    print(f"  Total compressions: {len(compression_log)}")
    print(f"  Final surviving tokens: {len(survived_indices)} / {total_ctx}")
    print(f"{'='*60}")

    for log in compression_log:
        print(f"\n--- Compression #{log['compression_num']} ---")
        print(f"  Context: {log['ctx_before']} → {log['ctx_after']}")
        print(f"  Kept sample:    {''.join(log['kept_sample'][:30])}")
        print(f"  Evicted sample: {''.join(log['evicted_sample'][:30])}")

    print(f"\n{'='*60}")
    print("  FINAL SURVIVING CONTEXT (first 500 chars)")
    print(f"{'='*60}")
    final_text = "".join([context_tokens[i] for i in survived_indices])
    print(final_text[:500])

    print(f"\n{'='*60}")
    print("  ORIGINAL CONTEXT (first 500 chars)")
    print(f"{'='*60}")
    print("".join(context_tokens[:200])[:500])

    answer_strs = sample.get("answers", sample.get("answer", []))
    if isinstance(answer_strs, str):
        answer_strs = [answer_strs]
    print(f"\n{'='*60}")
    print(f"  ANSWER KEYWORDS CHECK")
    print(f"{'='*60}")
    for ans in answer_strs[:3]:
        keywords = [w.strip().lower() for w in ans.split() if len(w.strip()) > 3]
        final_lower = final_text.lower()
        for kw in keywords:
            found = kw in final_lower
            marker = "✓" if found else "✗"
            print(f"  {marker} '{kw}' in surviving context: {found}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="narrativeqa")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--max-cache-size", type=int, default=4096)
    args = parser.parse_args()

    config = InferenceConfig()
    config.device = args.device
    config.max_cache_size = args.max_cache_size

    engine = ChunkedInferenceEngine(config)

    with torch.no_grad():
        debug_sample(engine, args.dataset, args.sample)
