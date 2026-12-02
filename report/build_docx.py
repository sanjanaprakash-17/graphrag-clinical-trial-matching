"""Export the final report as an editable Word file (same text, tables, figures and references as the PDF).

Usage: python report/build_docx.py <output.docx>
In Word: right-click the contents list and choose Update Field to refresh page numbers.
"""
import sys
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_pdf as B  # noqa: E402

cfg = (B.ROOT / "config.yaml").read_text(encoding="utf-8")
ex, inc = B.body_counts()


def rd(name):
    return B.render_facts((HERE / name).read_text(encoding="utf-8"))


parts = [
    f"# {B.TITLE}\n\n**{B.SUBTITLE}**\n\nMSc Artificial Intelligence and Computer Science: Dissertation (AE2)\n\n"
    "**Student Name:** Sanjana Prakash  \n**Student ID:** 3157230  \n**Module:** LDSCI7237 (AI Dissertation Project)  \n"
    "**Supervisor:** Dr. Waleed Iqbal  \n**Submission Date:** 04 December 2026\n\n"
    "Faculty of Computing, Mathematics, Engineering and Natural Sciences, Northeastern University London",
    "# Declaration\n\n" + rd("00_declaration.md") + "\nSigned: Sanjana Prakash    Date: December 2026",
    "# Abstract\n\n" + rd("00_abstract.md"),
    "# Acknowledgements\n\n" + rd("00_acknowledgements.md"),
]
for f in B.CHAPTERS:
    parts.append(B.cite(B.strip_references((HERE / f).read_text(encoding="utf-8"))))
parts.append(B.reference_markdown())
app = rd("10_appendices.md").replace("{CONFIG}", cfg.strip()).replace("{WORDS_EXCL}", f"{ex:,}").replace("{WORDS_INCL}", f"{inc:,}")
parts.append(app)
md = "\n\n".join(parts)

out = Path(sys.argv[1])
pypandoc.convert_text(md, "docx", format="markdown+pipe_tables+implicit_figures", outputfile=str(out),
                      extra_args=["--toc", "--toc-depth=2", f"--resource-path={HERE}", "--wrap=none"])
print("written", out)
