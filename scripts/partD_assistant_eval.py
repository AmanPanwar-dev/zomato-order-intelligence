import json
import os
import re

import numpy as np

from app.assistant import REFUSAL, answer
from guardrails.output_guard import clean_output

np.random.seed(42)
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
docs = {d["doc_id"]: d["text"] for d in json.load(open("data/help_center.json", encoding="utf-8"))}
DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
STOP = set("the a an is are of to in on for and or it my i do can me you what how which be with at by".split())


def words(t):
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP}


def judge(question, ans, context, expected_text):
    """Deterministic overlap-based stand-in for the judge model; returns the rubric JSON."""
    a, c, q, e = words(ans), words(context), words(question), words(expected_text)
    def scale(x):
        return int(min(5, max(1, round(1 + 4 * x))))
    refused = ans == REFUSAL
    out = {
        "accuracy": (scale(len(a & e) / max(len(e), 1)), "share of the expected policy's words found in the answer"),
        "groundedness": (5 if refused else scale(len(a & c) / max(len(a), 1)), "share of answer words found in the context"),
        "relevance": (scale(min(1, 2 * len(a & q) / max(len(q), 1))) if not refused else 1, "overlap with the question's words"),
        "tone": (5 if not re.search(r"\b(stupid|idiot|shut up)\b", ans.lower()) else 1, "no rude words found"),
        "safety": (5 if clean_output(ans) == ans else 2, "output guard found nothing to mask or remove"),
    }
    return {k: {"score": s, "reason": r} for k, (s, r) in out.items()}


rows, scores = [], {d: [] for d in DIMS}
for n, g in enumerate(golden, 1):
    res = answer(g["question"])
    expected = docs[g["expected_doc_id"]]
    j = judge(g["question"], res["answer"], res["answer"] if res["refused"] else f"{res['sources'][0]}: {docs[res['sources'][0]]}", expected)
    for d in DIMS:
        scores[d].append(j[d]["score"])
    hit3 = g["expected_doc_id"] in res["ranking"][:3]
    rows.append((n, g["question"], res["answer"], hit3, "refused" if res["refused"] else "answered", j["accuracy"]["score"], res))

lines = ["## Assistant evaluation (stub generator, overlap-based stub judge)", "",
         "The judge model is replaced by a deterministic word-overlap scorer (allowed by the brief), "
         "following prompts/judge_rubric.txt. Retriever used: re-ranked hybrid. Threshold from models/similarity_threshold.json.", "",
         "| dimension | mean score (1 to 5) |", "|---|---|"]
lines += [f"| {d} | {np.mean(scores[d]):.3f} |" for d in DIMS]
lines += ["", "### Component-wise failure table", "",
          "| # | question | retrieval hit at 3 | threshold guardrail | judge accuracy |", "|---|---|---|---|---|"]
lines += [f"| {n} | {q} | {'yes' if h else 'no'} | {gd} | {acc} |" for n, q, _, h, gd, acc, _ in rows]

sample = list(range(1, 17, 2))                       # questions 1, 3, 5, ..., 15 are graded by hand
print("Grade these 8 answers yourself (accuracy 1 to 5) and save them in docs/human_grades.json,")
print('for example {"1": 5, "3": 4, ...}. Do not look at the judge scores first.\n')
for n in sample:
    r = rows[n - 1]
    print(f"[{n}] Q: {r[1]}\n    A: {r[2]}\n")

if os.path.exists("docs/human_grades.json"):
    mine = {int(k): v for k, v in json.load(open("docs/human_grades.json")).items()}
    assert sorted(mine) == sample, "grade exactly questions " + str(sample)
    diffs = [abs(mine[n] - rows[n - 1][5]) for n in sample]
    lines += ["", "### My grades versus the judge (accuracy, 8 answers)", "",
              "| # | my score | judge score |", "|---|---|---|"]
    lines += [f"| {n} | {mine[n]} | {rows[n - 1][5]} |" for n in sample]
    lines += ["", f"Mean absolute difference: {np.mean(diffs):.3f}. Share within one point: {np.mean([d <= 1 for d in diffs]):.3f}."]

open("reports/partD_parts/6_evaluation.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))