"""Build a clean, small artefact zip for submission (code, config, tests, results, report sources and PDF).

The project folder is several GB because of downloaded data and caches; those are excluded (see data/README.md for how
to obtain or regenerate them). Usage: python scripts/package_artefact.py   ->   dist/graphrag-trial-matching-artefact.zip
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "graphrag-trial-matching-artefact.zip"
TOP_FILES = ["README.md", "config.yaml", "requirements.txt", "requirements-report.txt", ".gitignore"]
TOP_DIRS = ["src", "scripts", "tests", "results", "pictures", "report", "data"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", "_preview", "_my_original", "raw", "processed"}
SKIP_NAMES = {"user_import.py", "build_final_md.py", "final_text.py", "trim_text.py", "update_refs.py", "MARKS_RISK_REPORT.md", "Dissertation.html", "_raw.pdf", "_num.pdf", "_chain_done.txt"}


def wanted(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if any(part in SKIP_PARTS for part in rel.parts) or p.name in SKIP_NAMES or p.suffix == ".pyc":
        return False
    return not (rel.parts[0] == "data" and p.name != "README.md")


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in TOP_FILES:
            if (ROOT / f).exists():
                z.write(ROOT / f, f)
                n += 1
        for d in TOP_DIRS:
            for p in sorted((ROOT / d).rglob("*")):
                if p.is_file() and wanted(p):
                    z.write(p, p.relative_to(ROOT).as_posix())
                    n += 1
    print(f"{OUT} - {n} files, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
