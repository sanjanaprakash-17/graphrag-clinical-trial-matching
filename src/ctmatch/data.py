"""Loading TREC Clinical Trials 2021 topics, qrels and trial XML records."""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Iterator

from lxml import etree


def load_topics(path: str | Path) -> dict[str, str]:
    """Return {topic_id: patient description}."""
    text = Path(path).read_text(encoding="utf-8")
    return {
        n: re.sub(r"\s+", " ", body).strip()
        for n, body in re.findall(r'<topic number="(\d+)">(.*?)</topic>', text, re.S)
    }


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    """Return {topic_id: {nct_id: grade}}; grade 0=not relevant, 1=excluded, 2=eligible."""
    qrels: dict[str, dict[str, int]] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) == 4:
            topic, _, doc, grade = parts
            qrels.setdefault(topic, {})[doc] = int(grade)
    return qrels


def _text(node, xpath: str) -> str:
    found = node.xpath(xpath)
    if not found:
        return ""
    el = found[0]
    s = el if isinstance(el, str) else "".join(el.itertext())
    return re.sub(r"\s+", " ", s).strip()


def _text_nl(node, xpath: str) -> str:
    """Like _text but keeps line breaks (needed to split eligibility bullets)."""
    found = node.xpath(xpath)
    if not found:
        return ""
    s = "".join(found[0].itertext())
    s = re.sub(r"[ \t]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n", s).strip()


def parse_trial(xml_bytes: bytes) -> dict | None:
    """Parse one ClinicalTrials.gov record into a flat dict."""
    try:
        root = etree.fromstring(xml_bytes)
    except etree.XMLSyntaxError:
        return None
    nct = _text(root, "//id_info/nct_id")
    if not nct:
        return None
    return {
        "nct_id": nct,
        "title": _text(root, "//brief_title") or _text(root, "//official_title"),
        "summary": _text(root, "//brief_summary"),
        "description": _text(root, "//detailed_description"),
        "conditions": [_text(c, ".") for c in root.xpath("//condition")],
        "interventions": [_text(i, "intervention_name") for i in root.xpath("//intervention")],
        "criteria": _text_nl(root, "//eligibility/criteria/textblock"),
        "gender": _text(root, "//eligibility/gender"),
        "min_age": _text(root, "//eligibility/minimum_age"),
        "max_age": _text(root, "//eligibility/maximum_age"),
        "healthy": _text(root, "//eligibility/healthy_volunteers"),
    }


def iter_trials(zip_paths: list[Path], wanted: set[str] | None = None) -> Iterator[dict]:
    """Stream trials from the TREC zips. If `wanted` is given, only parse those NCT ids."""
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            for name in zf.namelist():
                if not name.endswith(".xml"):
                    continue
                nct = Path(name).stem
                if wanted is not None and nct not in wanted:
                    continue
                rec = parse_trial(zf.read(name))
                if rec:
                    yield rec


def trial_text(t: dict) -> str:
    """Canonical plain-text form of a trial, used by every text-based system."""
    parts = [
        f"Title: {t['title']}",
        f"Conditions: {'; '.join(c for c in t['conditions'] if c)}",
        f"Interventions: {'; '.join(i for i in t['interventions'] if i)}",
        f"Summary: {t['summary']}",
        f"Eligibility: {re.sub(r'\s+', ' ', t['criteria'])}",
        f"Sex: {t['gender']}. Age: {t['min_age']} to {t['max_age']}.",
    ]
    return "\n".join(parts)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]
