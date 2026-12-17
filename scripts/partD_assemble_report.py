import glob
import os

parts = sorted(glob.glob("reports/partD_parts/*.md"))
text = "# Part D: support assistant\n\n"
for p in parts:
    text += open(p, encoding="utf-8").read() + "\n"
if os.path.exists("docs/partD_notes.md"):
    text += open("docs/partD_notes.md", encoding="utf-8").read() + "\n"
open("reports/partD_support_assistant.md", "w", encoding="utf-8").write(text)
print("assembled", len(parts), "sections into reports/partD_support_assistant.md")