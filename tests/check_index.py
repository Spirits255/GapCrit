"""Validate repository links and the experiment-to-result mapping without paper sources."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def links(page, content):
    for target in re.findall(r"\]\(([^)]+)\)", content):
        url = urlsplit(target)
        if url.scheme or url.netloc or not url.path:
            continue
        path = (page.parent / unquote(url.path)).resolve()
        assert ROOT in path.parents and path.exists(), (page.name, target)
        yield path.relative_to(ROOT).as_posix()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to check the index")
    pages = sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").rglob("*.md"))
    for page in pages:
        list(links(page, page.read_text(encoding="utf8")))

    page = ROOT / "EXPERIMENTS.md"
    tables, figures = page.read_text(encoding="utf8").split("## Figures\n")
    figures = figures.split("## Reading method identifiers")[0]
    linked = set()
    # Table 1 is the literature survey. It has no run or result file.
    for section, numbers in [(tables, range(2, 31)), (figures, range(1, 8))]:
        rows = re.findall(r"^\| (\d+) \| (.+)$", section, flags=re.M)
        assert [int(i) for i, _ in rows] == list(numbers)
        for number, row in rows:
            files = set(links(page, row))
            assert any(path.endswith(".py") for path in files), (number, row)
            assert any(path.startswith(("data/", "results/", "config/")) for path in files), (number, row)
            linked.update(files)
    expected = {p.relative_to(ROOT).as_posix() for p in (ROOT / "results").rglob("*.csv")}
    assert len(expected) == 42 and not expected - linked, sorted(expected - linked)
    print(f"Verified {len(pages)} documents, tables 2–30, figures 1–7 and all {len(expected)} CSV links")


if __name__ == "__main__":
    main()
