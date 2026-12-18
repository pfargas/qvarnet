"""The code on documentation pages runs as written: every ```python block of a page, in order, in one namespace."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
PAGES = ["explainers/wavefunctions.md", "explainers/bsplines.md", "migration-0.1.md"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # anything a snippet writes (checkpoints) lands here
    text = (DOCS / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert blocks, f"{page} has no python blocks"
    ns = {}
    for i, code in enumerate(blocks):
        try:
            exec(compile(code, f"{page}[block {i}]", "exec"), ns)
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"{page}, block {i} fails:\n{code}") from e
