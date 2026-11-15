"""Build the complete dissertation as ONE PDF (report/Dissertation.pdf) from the Markdown chapters.

Pipeline: Markdown -> HTML (python-markdown) -> PDF (headless Edge/Chrome) -> page numbers stamped
(reportlab + pypdf). The contents page is built in two passes so its page numbers are real.
Usage: python report/build_pdf.py
"""
import html
import re
import subprocess
import sys
from pathlib import Path

import markdown
sys.path.insert(0, str(Path(__file__).resolve().parent))
from facts import render as render_facts  # noqa: E402
import yaml
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_HTML = HERE / "Dissertation.html"
RAW_PDF = HERE / "_raw.pdf"
FINAL_PDF = HERE / "Dissertation.pdf"

TITLE = "Evaluating Hybrid Graph-Based RAG versus Vector-RAG for Clinical Trial Matching"
SUBTITLE = "A controlled comparison on the TREC Clinical Trials 2021 benchmark"
CHAPTERS = ["02_introduction.md", "03_background.md", "04_work_undertaken.md", "05_results.md", "05b_outputs.md", "06_discussion.md",
            "07_project_management.md", "08_further_work.md", "09_conclusion.md"]

CSS = """
@page { size: A4; margin: 24mm 22mm 24mm 22mm; }
body { font-family: 'Times New Roman', Times, serif; font-size: 11.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 20pt; margin: 0 0 14pt; page-break-before: always; border-bottom: 1.5px solid #333; padding-bottom: 4pt; }
h1.nobreak { page-break-before: avoid; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; page-break-after: avoid; }
h3 { font-size: 12pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p { margin: 0 0 8pt; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 4pt; font-size: 9.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #888; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #e8edf3; }
img { max-width: 100%; display: block; margin: 8pt auto 2pt; }
p > em:only-child { font-size: 9.5pt; color: #333; display: block; text-align: center; }
pre { background: #f4f4f4; border: 1px solid #ccc; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 9.5pt; }
figure { margin: 8pt 0 10pt; page-break-inside: avoid; }
figcaption { font-size: 9.5pt; font-style: italic; text-align: center; color: #333; margin-top: 2pt; }
mark { background: #fff2a8; padding: 0 2px; }
.cover { text-align: center; page-break-after: always; padding-top: 40mm; }
.cover h1 { font-size: 24pt; border: none; page-break-before: avoid; margin-bottom: 8pt; }
.cover .sub { font-size: 14pt; margin-bottom: 36mm; color: #333; }
.cover table { width: 80%; margin: 0 auto 30mm; font-size: 11pt; }
.cover td { border: none; padding: 4pt 8pt; text-align: left; }
.cover td:first-child { font-weight: bold; width: 38%; }
.toc p { margin: 0 0 3pt; text-align: left; }
.toc .l1 { font-weight: bold; margin-top: 7pt; }
.toc .l2 { margin-left: 16pt; }
.toc span.pg { float: right; }
.keep { page-break-before: always; }
"""


def strip_references(md: str) -> str:
    return re.split(r"\n##\s+References", md)[0]


def load_refs() -> dict:
    refs = {}
    for line in (HERE / "references.txt").read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            refs[k] = v
    return refs


REFS = load_refs()
CITE_RE = re.compile(r"\[(@[^\]]+)\]")
_ORDER: dict = {}


def citation_order() -> dict:
    """Number references in order of first citation across the chapters (IEEE style)."""
    if not _ORDER:
        for f in CHAPTERS:
            for m in CITE_RE.finditer(strip_references((HERE / f).read_text(encoding="utf-8"))):
                for key in re.findall(r"@([A-Za-z0-9_]+)", m.group(1)):
                    if key not in REFS:
                        sys.exit(f"Unknown reference key: {key} (in {f})")
                    _ORDER.setdefault(key, len(_ORDER) + 1)
    return _ORDER


def cite(text: str) -> str:
    order = citation_order()
    return render_facts(CITE_RE.sub(lambda m: ", ".join(f"[{order[k]}]" for k in re.findall(r"@([A-Za-z0-9_]+)", m.group(1))), text))


def reference_markdown() -> str:
    order = citation_order()
    lines = ["# References", ""]
    for key, n in sorted(order.items(), key=lambda kv: kv[1]):
        lines += [f"[{n}] {REFS[key]}", ""]
    return "\n".join(lines)


def count_words(text: str, include_tables: bool) -> int:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    if not include_tables:
        text = re.sub(r"^\|.*$", "", text, flags=re.M)
        text = re.sub(r"^!\[.*\]\(.*\)$", "", text, flags=re.M)
        text = re.sub(r"^\*Table.*\*$", "", text, flags=re.M)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-\.%/]*", text))


def body_counts() -> tuple[int, int]:
    ex = inc = 0
    for f in CHAPTERS:
        t = cite(strip_references((HERE / f).read_text(encoding="utf-8")))
        ex += count_words(t, False)
        inc += count_words(t, True)
    return ex, inc


def to_html(md_text: str) -> str:
    h = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    parts = re.split(r"(<pre>.*?</pre>)", h, flags=re.S)
    for i, p in enumerate(parts):
        if not p.startswith("<pre>"):
            parts[i] = re.sub(r"\[(?![\d, \u2013\-]+\])([^\]\n<]{3,}?)\]", r"<mark>[\1]</mark>", p)
    out = "".join(parts)
    # figures: <p><img alt="caption" src="..."></p>  ->  <figure><img><figcaption>caption</figcaption></figure>
    out = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)"\s*/?></p>',
                 lambda m: f'<figure><img src="{m.group(2)}"><figcaption>{m.group(1)}</figcaption></figure>', out)
    return out


def add_ids(h: str, toc: list) -> str:
    n = [0]

    def repl(m):
        level, attrs, text = m.group(1), m.group(2), m.group(3)
        n[0] += 1
        hid = f"h{n[0]}"
        plain = html.unescape(re.sub(r"<[^>]+>", "", text)).strip()
        if level in ("1", "2"):
            toc.append((int(level), plain, hid))
        return f'<h{level}{attrs} id="{hid}">{text}</h{level}>'

    return re.sub(r"<h([123])([^>]*)>(.*?)</h\1>", repl, h, flags=re.S)


def build_html(pages: dict | None) -> str:
    cfg = (ROOT / "config.yaml").read_text(encoding="utf-8")
    ex, inc = body_counts()
    toc: list = []
    body = []
    # cover
    cover = f"""<div class="cover"><h1>{TITLE}</h1><div class="sub">{SUBTITLE}</div>
<table>
<tr><td>Student name</td><td>Sanjana Prakash</td></tr>
<tr><td>Candidate ID</td><td>03157230</td></tr>
<tr><td>Programme</td><td><mark>[MSc programme title]</mark></td></tr>
<tr><td>Module</td><td>LDSCI7237 Artificial Intelligence Dissertation Project</td></tr>
<tr><td>Supervisor</td><td><mark>[Supervisor name]</mark></td></tr>
<tr><td>Submission date</td><td><mark>[Submission date]</mark> (deadline 4 December 2026, 1 pm GMT)</td></tr>
</table>
<div>Northeastern University London</div></div>"""
    body.append(cover)
    decl = """<h1 class="nobreak">Declaration</h1>
<p>I declare that this dissertation is my own work. All external sources, datasets, software libraries and prior research used or referred to have been acknowledged and cited.</p>
<p>Every quantitative result reported in this dissertation was produced by running the accompanying software artefact on the public TREC Clinical Trials 2021 data; no result has been fabricated, estimated or copied from another study. The data used are public and contain no real patient records.</p>
<p>The assessment brief permits the use of AI. <mark>[Edit this statement so that it accurately describes your own use: for example, "Generative AI (Claude, Anthropic) was used to help write and debug code, draft and edit text, and review the extraction validation sample. I have reviewed, tested and edited all material and I am responsible for the content."]</mark></p>
<p>Signed: <mark>[signature / name]</mark> &nbsp;&nbsp; Date: <mark>[date]</mark></p>"""
    body.append(decl)
    abstract = to_html(render_facts((HERE / "00_abstract.md").read_text(encoding="utf-8")))
    body.append('<h1>Abstract</h1>' + abstract)
    body.append('<h1>Acknowledgements</h1><p><mark>[Write your own acknowledgements, for example thanking your supervisor and anyone who helped.]</mark></p>')
    # TOC placeholder
    body.append("@@TOC@@")
    for f in CHAPTERS:
        body.append(to_html(cite(strip_references((HERE / f).read_text(encoding="utf-8")))))
    body.append(to_html(reference_markdown()))
    app = render_facts((HERE / "10_appendices.md").read_text(encoding="utf-8"))
    app = app.replace("{CONFIG}", cfg.strip()).replace("{WORDS_EXCL}", f"{ex:,}").replace("{WORDS_INCL}", f"{inc:,}")
    body.append(to_html(app))
    doc = "\n".join(body)
    doc = doc.replace('src="figures/', f'src="{(HERE / "figures").as_uri()}/')
    doc = add_ids(doc, toc)
    # skip front-matter headings in TOC (Declaration/Abstract/Acknowledgements/Contents)
    toc = [t for t in toc if t[1] not in ("Declaration", "Abstract", "Acknowledgements", TITLE)]
    lines = ['<h1>Contents</h1><div class="toc">']
    for lvl, text, hid in toc:
        pg = (pages or {}).get(hid, "")
        lines.append(f'<p class="l{lvl}"><a style="color:inherit;text-decoration:none" href="#{hid}">{html.escape(text)}</a>'
                     f'<span class="pg">{pg}</span></p>')
    lines.append("</div>")
    doc = doc.replace("@@TOC@@", "\n".join(lines))
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{TITLE}</title><style>{CSS}</style></head><body>{doc}</body></html>", toc


def find_browser() -> str:
    for p in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"]:
        if Path(p).exists():
            return p
    sys.exit("No Edge/Chrome found")


def render() -> None:
    cmd = [find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
           f"--print-to-pdf={RAW_PDF}", OUT_HTML.as_uri()]
    import time
    if RAW_PDF.exists():
        RAW_PDF.unlink()
    subprocess.run(cmd, check=True, timeout=300, capture_output=True)
    last, stable = -1, 0
    for _ in range(240):  # wait until the PDF exists and its size stops changing
        size = RAW_PDF.stat().st_size if RAW_PDF.exists() else -1
        stable = stable + 1 if size == last and size > 0 else 0
        last = size
        if stable >= 3:
            return
        time.sleep(1)
    sys.exit("PDF was not produced")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def locate(toc: list, reader: PdfReader) -> dict:
    texts = [norm(p.extract_text() or "") for p in reader.pages]
    toc_end = next(i for i, t in enumerate(texts) if re.match(r"^[\d ]*contents ", t))
    # contents may span >1 page: skip until the first page that starts with the first chapter heading
    first = norm(toc[0][1])
    start = next(i for i in range(toc_end + 1, len(texts)) if texts[i].startswith(first) or first in texts[i][:200])
    pages, cur = {}, start
    for lvl, text, hid in toc:
        key = norm(text)
        for i in range(cur, len(texts)):
            if key in texts[i]:
                pages[hid] = i + 1
                cur = i
                break
    return pages


def stamp(reader: PdfReader) -> None:
    w = PdfWriter()
    for i, page in enumerate(reader.pages):
        wp = w.add_page(page)
        if i > 0:  # no number on the cover
            pw, ph = float(wp.mediabox.width), float(wp.mediabox.height)
            tmp = HERE / "_num.pdf"
            c = canvas.Canvas(str(tmp), pagesize=(pw, ph))
            c.setFont("Times-Roman", 10)
            c.drawCentredString(pw / 2, 26, str(i + 1))
            c.save()
            wp.merge_page(PdfReader(str(tmp)).pages[0])
    w.add_metadata({"/Title": TITLE, "/Author": "Sanjana Prakash"})
    with open(FINAL_PDF, "wb") as f:
        w.write(f)


def main() -> None:
    h, toc = build_html(None)
    OUT_HTML.write_text(h, encoding="utf-8")
    render()
    pages = locate(toc, PdfReader(str(RAW_PDF)))
    h, toc = build_html(pages)
    OUT_HTML.write_text(h, encoding="utf-8")
    render()
    pages2 = locate(toc, PdfReader(str(RAW_PDF)))
    if pages2 != pages:  # contents length changed page positions: one more pass
        h, toc = build_html(pages2)
        OUT_HTML.write_text(h, encoding="utf-8")
        render()
    r = PdfReader(str(RAW_PDF))
    stamp(r)
    ex, inc = body_counts()
    print(f"Wrote {FINAL_PDF} ({len(r.pages)} pages). Body words: {ex} (excl. tables), {inc} (incl. tables/captions)")


if __name__ == "__main__":
    main()
