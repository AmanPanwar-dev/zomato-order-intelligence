import json
import re

import numpy as np
import pandas as pd

np.random.seed(42)
tickets = pd.read_csv("data/tickets.csv")
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
sample = tickets.sample(100, random_state=42)
used = set(sample["text"])

# six examples, one per category, whose text is not in the evaluation sample
pool = tickets[~tickets["text"].isin(used)].drop_duplicates("text")
assert all((pool["category"] == c).sum() >= 11 for c in LABELS)
examples = {c: pool[pool["category"] == c]["text"].iloc[0] for c in LABELS}
assert not set(examples.values()) & used

base = open("prompts/triage_zero_shot.txt", encoding="utf-8").read().split("Ticket: {ticket}")[0]
few = base + "Examples:\n" + "".join(
    f'Ticket: {t}\n{{"category": "{c}"}}\n' for c, t in examples.items()) + "\nTicket: {ticket}\n"
open("prompts/triage_few_shot.txt", "w", encoding="utf-8").write(few)

KEYWORDS = {
    "delivery_delay": ["late", "rider", "waiting", "delivery time", "hour"],
    "refund": ["refund", "money back", "reimburse"],
    "wrong_item": ["different", "missing", "wrong", "someone else"],
    "payment_failure": ["deducted", "payment", "charged", "debited", "declined"],
    "food_quality": ["cold", "stale", "smell", "hair", "soggy", "oily", "quality", "tasted"],
    "account": ["log in", "account", "phone number", "otp", "address"],
}


def words(t):
    return set(re.findall(r"[a-z0-9']+", t.lower()))


def classify_ticket(text, prompt):
    """Stub classifier. Returns a JSON string. The few-shot prompt also uses its worked examples."""
    t = text.lower()
    scores = {c: sum(k in t for k in ks) for c, ks in KEYWORDS.items()}
    if "Examples:" in prompt:
        for c, ex in re.findall(r'Ticket: (.+)\n\{"category": "(\w+)"\}', prompt)[:0] or []:
            pass
        for ex, c in re.findall(r'Ticket: (.+)\n\{"category": "(\w+)"\}', prompt):
            scores[c] += len(words(ex) & words(text)) / max(len(words(ex)), 1)
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "not json"                                  # counted as an invalid output
    return json.dumps({"category": best})


def parse(out):
    try:
        label = json.loads(out)["category"]
        return label if label in LABELS else None
    except Exception:
        return None


zero, fewp = (open(f"prompts/{n}.txt", encoding="utf-8").read() for n in ("triage_zero_shot", "triage_few_shot"))
lines = ["## Ticket triage (stub classifier, 100 tickets: tickets.sample(100, random_state=42))", "",
         "The language model is replaced by the deterministic stub allowed by the brief "
         "(keyword rules; the few-shot version also compares the ticket with its six worked examples).", ""]
for name, prompt in (("zero-shot", zero), ("few-shot", fewp)):
    preds = [parse(classify_ticket(t, prompt)) for t in sample["text"]]
    truth = sample["category"].tolist()
    invalid = sum(p is None for p in preds)
    acc = np.mean([p == t for p, t in zip(preds, truth)])
    lines += [f"### {name}", "", f"Accuracy {acc:.4f}; invalid-output rate {invalid / 100:.4f}.", "",
              "| label | precision | recall |", "|---|---|---|"]
    for c in LABELS:
        tp = sum(p == c and t == c for p, t in zip(preds, truth))
        npred, ntrue = sum(p == c for p in preds), sum(t == c for t in truth)
        lines.append(f"| {c} | {tp / npred if npred else 0:.4f} | {tp / ntrue if ntrue else 0:.4f} |")
    cm = pd.crosstab(pd.Series(truth, name="true"), pd.Series([p or "invalid" for p in preds], name="predicted"))
    cm = cm.reindex(index=LABELS, columns=LABELS + (["invalid"] if "invalid" in cm.columns else []), fill_value=0)
    lines += ["", "Confusion matrix (rows true, columns predicted):", "",
              "| true \\ predicted | " + " | ".join(cm.columns) + " |", "|---" * (len(cm.columns) + 1) + "|"]
    lines += [f"| {i} | " + " | ".join(str(v) for v in r) + " |" for i, r in cm.iterrows()] + [""]

open("reports/partD_parts/4_triage.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))