import json
import os
import re
import string
from collections import Counter
from typing import List, Tuple

from datasets import load_dataset
from rouge_score import rouge_scorer  # type: ignore[import-untyped]


_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_dataset2prompt() -> dict:
    return _load_json(os.path.join(_BASE_DIR, "config", "dataset2prompt.json"))


def _get_dataset2maxlen() -> dict:
    return _load_json(os.path.join(_BASE_DIR, "config", "dataset2maxlen.json"))


# Datasets where chat template should NOT be applied (LongBench official note).
NO_CHAT_TEMPLATE_DATASETS = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}

SUMMARIZATION_TASKS = {"gov_report", "multi_news", "samsum", "qmsum", "vcsum"}
CLASSIFICATION_TASKS = {"trec", "lsht"}
CODE_TASKS = {"lcc", "repobench-p"}


def get_max_new_tokens(dataset_name: str, default: int = 128) -> int:
    """Return the official per-dataset max generation length."""
    d2m = _get_dataset2maxlen()
    return int(d2m.get(dataset_name, default))


def _extract_answer_trigger(suffix: str) -> Tuple[str, str]:
    """Split suffix into (question_content, answer_trigger).

    Looks for the last occurrence of common answer triggers like
    ``Answer:``, ``Summary:``, ``Next line of code:``, etc.
    Everything before is question content (goes to pinned prefix),
    the trigger itself becomes the minimal suffix.
    """
    import re
    # Match common answer triggers at the end of the suffix.
    m = re.search(
        r'\n+(Answer:|Summary:|Category:|The final answer is: |The answer is: |Next line of code:\n)$',
        suffix,
    )
    if m:
        return suffix[:m.start()], suffix[m.start():]
    return suffix, ""


def build_prompt_parts(
    dataset_name: str,
    input_text: str,
    context: str,
) -> Tuple[str, str, str]:
    """Build ``(question_part, context_body, answer_suffix)`` for our KV compression engine.

    The official LongBench template is split on ``{context}``, then the actual
    question content from the suffix is moved INTO question_part so that:

    - ``question_part`` = instruction + actual question → encoded first, **pinned** in KV cache
    - ``context_body`` = raw document → streamed in chunks, compressible
    - ``answer_suffix`` = minimal trigger ("Answer:", "Summary:", etc.) → appended last
    """
    d2p = _get_dataset2prompt()
    fmt = d2p.get(dataset_name)

    if not isinstance(fmt, str) or not fmt:
        return (
            f"Answer the question based on the given text.\n\nQuestion: {input_text}\n\nText:\n",
            context,
            "\n\nAnswer:",
        )

    if "{context}" not in fmt:
        full = fmt.format(context=context, input=input_text)
        return full, "", ""

    prefix_template, suffix_template = fmt.split("{context}", 1)

    obj = {"context": context, "input": input_text}
    raw_prefix = prefix_template.format(**obj)
    raw_suffix = suffix_template.format(**obj)

    # Move question content from suffix into the pinned prefix.
    # Keep only the answer trigger (e.g. "\nAnswer:") as the suffix.
    q_content, answer_trigger = _extract_answer_trigger(raw_suffix)

    question_part = raw_prefix + q_content
    return question_part, context, answer_trigger


def should_use_chat_template(dataset_name: str) -> bool:
    """Whether to wrap this dataset's prompt with the model's chat template."""
    return dataset_name not in NO_CHAT_TEMPLATE_DATASETS


def wrap_chat_template(
    tokenizer,
    question_prefix: str,
    context_body: str,
    question_suffix: str,
    dataset_name: str,
) -> Tuple[str, str, str]:
    """Optionally wrap prompt parts with chat template structure.

    For datasets that use chat template, we wrap prefix/suffix with
    system + user message structure but keep context separate for
    chunked streaming.

    Returns ``(new_prefix, context_body, new_suffix)``.
    """
    if not should_use_chat_template(dataset_name):
        return question_prefix, context_body, question_suffix

    system = (
        "You are a helpful assistant. "
        "Answer the user's question directly. "
        "Do not repeat the question. "
        "Do not add extra commentary. "
        "Output only the answer."
    )

    # We need to build the full message and split on a marker so that
    # the context remains separate for chunked streaming.
    marker = "<<<CONTEXT_PLACEHOLDER>>>"
    user_content = f"{question_prefix}{marker}{question_suffix}"
    user_content += "\n\nInstruction: Output only the answer. Do not repeat the question."

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]

    try:
        formatted = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        if marker in formatted:
            new_prefix, new_suffix = formatted.split(marker, 1)
            return new_prefix, context_body, new_suffix
    except Exception:
        pass

    # Fallback: no chat wrapping.
    return question_prefix, context_body, question_suffix


def load_longbench_dataset(dataset_name: str, max_samples: int | None = None) -> List[dict]:
    ds = load_dataset("THUDM/LongBench", dataset_name, split="test")
    samples = list(ds)
    if max_samples is not None:
        samples = samples[:max_samples]
    return samples


# ── Scoring utilities ──────────────────────────────────────────────────


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = " ".join(s.split())
    return s


def compute_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_rouge_l(prediction: str, ground_truth: str) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(ground_truth, prediction)
    return scores["rougeL"].fmeasure


def compute_classification_accuracy(prediction: str, ground_truth: str) -> float:
    pred = normalize_answer(prediction).strip()
    gold = normalize_answer(ground_truth).strip()
    return float(pred == gold)


def compute_code_similarity(prediction: str, ground_truth: str) -> float:
    from fuzzywuzzy import fuzz
    return fuzz.ratio(prediction.strip(), ground_truth.strip()) / 100.0


def score_prediction(
    dataset_name: str, prediction: str, answers: List[str]
) -> float:
    if dataset_name in SUMMARIZATION_TASKS:
        return max(compute_rouge_l(prediction, a) for a in answers)
    elif dataset_name in CLASSIFICATION_TASKS:
        return max(compute_classification_accuracy(prediction, a) for a in answers)
    elif dataset_name in CODE_TASKS:
        return max(compute_code_similarity(prediction, a) for a in answers)
    else:
        return max(compute_f1(prediction, a) for a in answers)
