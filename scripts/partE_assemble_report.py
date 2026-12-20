import glob
import os

parts = sorted(glob.glob("reports/partE_parts/*.md"))
text = "# Part E: serving, MLOps and responsible AI\n\n"
for p in parts:
    text += open(p, encoding="utf-8").read() + "\n"
text += "\n" + open("docs/partE_notes.md", encoding="utf-8").read() + "\n"
open("reports/partE_serving_and_responsible_ai.md", "w", encoding="utf-8").write(text)
print("assembled", len(parts), "sections")