"""Fixture tests for tools/check_markdown_links.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tools" / "check_markdown_links.py"


def _load_checker():
    name = "check_markdown_links"
    spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks the module up in sys.modules while the class body runs.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def test_missing_local_file_is_reported(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("[gone](missing.md)\n", encoding="utf-8")
    issues = checker.check_file(doc)
    assert len(issues) == 1
    assert issues[0].reason == "missing local target"
    assert issues[0].target == "missing.md"
    assert issues[0].line == 1


def test_missing_heading_anchor_is_reported(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("# Title\n\n[jump](#no-such-section)\n", encoding="utf-8")
    issues = checker.check_file(doc)
    assert len(issues) == 1
    assert issues[0].reason == "missing heading anchor"
    assert issues[0].target == "#no-such-section"


def test_directory_link_is_accepted(tmp_path: Path) -> None:
    measurements = tmp_path / "measurements"
    measurements.mkdir()
    doc = tmp_path / "report.md"
    doc.write_text("[samples](measurements)\n", encoding="utf-8")
    assert checker.check_file(doc) == []


def test_chinese_heading_anchor(tmp_path: Path) -> None:
    doc = tmp_path / "zh.md"
    doc.write_text("# 文档目录\n\n见 [本节](#文档目录)。\n", encoding="utf-8")
    assert checker.check_file(doc) == []
    anchors = checker.collect_heading_anchors(doc.read_text(encoding="utf-8"))
    assert "文档目录" in anchors


def test_fenced_code_heading_is_not_an_anchor(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# Real\n\n```md\n# Fake Heading\n```\n\n[bad](#fake-heading)\n",
        encoding="utf-8",
    )
    anchors = checker.collect_heading_anchors(doc.read_text(encoding="utf-8"))
    assert "real" in anchors
    assert "fake-heading" not in anchors
    issues = checker.check_file(doc)
    assert any(i.target == "#fake-heading" for i in issues)


def test_external_urls_are_skipped(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "[web](https://example.com/missing)\n[mail](mailto:a@b.c)\n",
        encoding="utf-8",
    )
    assert checker.check_file(doc) == []


def test_repository_markdown_links_pass() -> None:
    """The tracked docs must stay clean for CI."""
    issues = checker.check_repository(ROOT)
    assert issues == [], "\n".join(i.format(ROOT) for i in issues)


@pytest.mark.parametrize(
    ("heading", "slug"),
    [
        ("How a chunk key is built", "how-a-chunk-key-is-built"),
        ("`lookup(token_ids)`", "lookuptoken_ids"),
        ("可选 INT8 KV 压缩", "可选-int8-kv-压缩"),
        ("1. Build chunk keys", "1-build-chunk-keys"),
    ],
)
def test_github_heading_slug(heading: str, slug: str) -> None:
    assert checker.github_heading_slug(heading) == slug
