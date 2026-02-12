"""Dump actual importance scores at first compression to verify scoring quality."""
import torch
from config import InferenceConfig
from engine import ChunkedInferenceEngine, RawKeyCapturer, QueryCapturer, _apply_rotary_pos_emb
from kv_cache import QuestionAnchoredCache
from longbench_utils import build_prompt_parts, load_longbench_dataset, wrap_chat_template


def debug_scores(engine, dataset_name, sample_idx=0):
    samples = load_longbench_dataset(dataset_name, max_samples=sample_idx + 1)
    sample = samples[sample_idx]

    q_prefix, ctx_body, q_suffix = build_prompt_parts(
        dataset_name, sample["input"], sample["context"]
    )
    q_prefix, ctx_body, q_suffix = wrap_chat_template(
        engine.tokenizer, q_prefix, ctx_body, q_suffix, dataset_name,
    )

    print(f"Question: {sample['input']}")
    answers = sample.get("answers", sample.get("answer", []))
    if isinstance(answers, str):
        answers = [answers]
    print(f"Answers:  {answers}")

    context_ids = engine.tokenizer(
        ctx_body, return_tensors="pt", add_special_tokens=False,
    ).input_ids.to(engine.device)
    context_tokens = [engine.tokenizer.decode([t]) for t in context_ids[0]]
    total_ctx = len(context_tokens)

    prefix_ids = engine.tokenizer(
        q_prefix, return_tensors="pt", add_special_tokens=True,
    ).input_ids.to(engine.device)
    prefix_len = prefix_ids.shape[1]
    print(f"Prefix len: {prefix_len}, Context tokens: {total_ctx}\n")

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
    engine.model(prefix_ids, position_ids=prefix_pos, past_key_values=cache, use_cache=True)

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

    chunk_size = engine.config.chunk_size
    ctx_offset = 0

    for start in range(0, total_ctx, chunk_size):
        end = min(start + chunk_size, total_ctx)
        chunk = context_ids[:, start:end]
        chunk_len = chunk.shape[1]

        position_ids = torch.arange(
            current_pos, current_pos + chunk_len, device=engine.device,
        ).unsqueeze(0)

        engine.model(chunk, position_ids=position_ids, past_key_values=cache, use_cache=True)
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
            importance = cache.context_importance
            context_len = cache.get_seq_length() - prefix_len

            print(f"{'='*70}")
            print(f"  FIRST COMPRESSION — {context_len} context tokens")
            print(f"{'='*70}")
            print(f"  Score stats: min={importance.min():.2f} max={importance.max():.2f} "
                  f"mean={importance.mean():.2f} std={importance.std():.2f}")

            sorted_indices = importance.argsort(descending=True)

            print(f"\n  TOP 30 scoring tokens (KEPT):")
            for rank in range(min(30, len(sorted_indices))):
                idx = sorted_indices[rank].item()
                orig_idx = idx
                token = context_tokens[orig_idx] if orig_idx < len(context_tokens) else "???"
                score = importance[idx].item()
                print(f"    #{rank+1:3d}  score={score:8.2f}  pos={orig_idx:5d}  token={token!r}")

            print(f"\n  BOTTOM 30 scoring tokens (EVICTED):")
            for rank in range(min(30, len(sorted_indices))):
                idx = sorted_indices[-(rank+1)].item()
                orig_idx = idx
                token = context_tokens[orig_idx] if orig_idx < len(context_tokens) else "???"
                score = importance[idx].item()
                print(f"    #{rank+1:3d}  score={score:8.2f}  pos={orig_idx:5d}  token={token!r}")

            target_ctx = int((engine.config.max_cache_size - prefix_len) * engine.config.compression_ratio)
            _, keep_idx = importance.topk(min(target_ctx, context_len))
            keep_set = set(keep_idx.cpu().tolist())

            print(f"\n  ANSWER KEYWORD SCORES:")
            for ans in answers[:3]:
                keywords = [w.strip().lower() for w in ans.split() if len(w.strip()) > 2]
                for kw in keywords:
                    found_positions = []
                    for ci, tok in enumerate(context_tokens[:context_len]):
                        if kw in tok.lower():
                            score = importance[ci].item() if ci < importance.shape[0] else 0
                            kept = "KEPT" if ci in keep_set else "EVICTED"
                            found_positions.append((ci, tok, score, kept))
                    if found_positions:
                        for pos, tok, sc, kept in found_positions[:5]:
                            print(f"    '{kw}' at pos {pos}: token={tok!r} score={sc:.2f} [{kept}]")
                    else:
                        print(f"    '{kw}': NOT FOUND in first {context_len} tokens")

            dump_path = f"results/score_dump_sample{sample_idx}.txt"
            with open(dump_path, "w") as f:
                f.write(f"Question: {sample['input']}\n")
                f.write(f"Answers: {answers}\n")
                f.write(f"Context tokens: {context_len}\n")
                f.write(f"Score stats: min={importance.min():.2f} max={importance.max():.2f} "
                        f"mean={importance.mean():.2f} std={importance.std():.2f}\n")
                f.write(f"{'='*90}\n")
                f.write(f"{'RANK':>6} {'SCORE':>10} {'POS':>6} {'KEPT':>7} TOKEN\n")
                f.write(f"{'-'*90}\n")
                for rank in range(len(sorted_indices)):
                    idx = sorted_indices[rank].item()
                    token = context_tokens[idx] if idx < len(context_tokens) else "???"
                    score = importance[idx].item()
                    kept = "KEPT" if idx in keep_set else "EVICT"
                    f.write(f"{rank+1:>6} {score:>10.2f} {idx:>6} {kept:>7} {token!r}\n")
            print(f"\n  Full dump saved to {dump_path}")

            q_capturer.remove()
            k_capturer.remove()
            return

    print("No compression triggered")
    q_capturer.remove()
    k_capturer.remove()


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
        debug_scores(engine, args.dataset, args.sample)
