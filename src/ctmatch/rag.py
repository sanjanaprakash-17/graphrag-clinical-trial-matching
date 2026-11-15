"""Answer generation under a fixed context budget, shared by every RAG system.

All systems use the same prompt, the same trial-snippet format, the same token budget and greedy
decoding (temperature 0 equivalent), so differences come only from which trials are retrieved.
"""
from __future__ import annotations

import os
import re

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

SYSTEM_PROMPT = (
    "You are an information-retrieval assistant for clinical trial search (research use only, not medical "
    "advice). Using ONLY the trial records in the context, choose the 3 trials the patient is most likely "
    "eligible for. Answer in exactly this format, one line per trial:\n"
    "1. NCT######## - one short reason citing the record.\n"
    "Only use NCT ids that appear in the context. If fewer than 3 fit, list fewer."
)


def snippet(t: dict, max_summary_words: int = 60, max_criteria_words: int = 90) -> str:
    crit = " ".join(t["criteria"].split()[:max_criteria_words])
    summ = " ".join(t["summary"].split()[:max_summary_words])
    return (f"[{t['nct_id']}] {t['title']}. Conditions: {'; '.join(t['conditions'][:4])}. "
            f"Sex: {t['gender']}, age {t['min_age'] or 'NA'}-{t['max_age'] or 'NA'}. Summary: {summ} "
            f"Eligibility: {crit}")


def build_context(ranking: list[str], trials: dict[str, dict], tokenizer, budget_tokens: int = 4000,
                  reserve: int = 400) -> tuple[str, list[str]]:
    """Fill the context with top-ranked trial snippets until the token budget is reached."""
    parts, used, ids = [], 0, []
    for nid in ranking:
        if nid not in trials:
            continue
        s = snippet(trials[nid])
        n = len(tokenizer(s, add_special_tokens=False)["input_ids"])
        if used + n > budget_tokens - reserve:
            break
        parts.append(s)
        ids.append(nid)
        used += n
    return "\n\n".join(parts), ids


class Generator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).to("cuda" if torch.cuda.is_available() else "cpu")
        self.model.eval()

    def answer(self, patient: str, context: str, max_new_tokens: int = 160) -> tuple[str, int, int]:
        patient = " ".join(patient.split()[:220])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Patient:\n{patient}\n\nTrial records:\n{context}\n\nAnswer:"},
        ]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[0][enc["input_ids"].shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True).strip(), enc["input_ids"].shape[1], len(gen)


NCT_RE = re.compile(r"NCT\d{8}")


def extract_ids(answer: str) -> list[str]:
    seen, out = set(), []
    for m in NCT_RE.findall(answer):
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out
