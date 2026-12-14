#!/usr/bin/env python3
"""Validate local Markdown links and heading anchors (stdlib only).

Checks version-controlled Markdown in this repository: relative file and
directory targets, and ``#heading`` anchors. External URLs are skipped with no
network access. Headings inside fenced code blocks are not treated as anchors.

Exit nonzero when any local target is missing. Report document, line, and
target on each failure.

Usage (from the repository root)::

    python tools/check_markdown_links.py
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Inline image or link: ![alt](target) or [text](target).
_IMAGE_OR_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")

# Paths relative to the repository root that always participate.
DEFAULT_GLOBS = (
    "*.md",
    "docs/**/*.md",
    "benchmarks/**/*.md",
    "examples/**/*.md",
    ".github/**/*.md",
)


@dataclass(frozen=True)
class LinkIssue:
    path: Path
    line: int
    target: str
    reason: str

    def format(self, root: Path) -> str:
        rel = self.path.relative_to(root)
        return f"{rel}:{self.line}: {self.reason}: {self.target}"


def github_heading_slug(heading: str) -> str:
    """Approximate GitHub's heading-anchor algorithm for this repo's docs."""
    text = heading.strip().lower().replace("`", "")
    kept: list[str] = []
    for ch in text:
        if ch.isalnum() or ch in "-_ ":
            kept.append(ch)
    collapsed = re.sub(r"\s+", "-", "".join(kept).strip())
    return re.sub(r"-{2,}", "-", collapsed)


def _strip_atx_heading_text(raw: str) -> str:
    """Remove trailing ATX closing hashes from a heading line's text."""
    return re.sub(r"\s+#+\s*$", "", raw).strip()


def collect_heading_anchors(markdown: str) -> set[str]:
    """Return GitHub-style anchors for headings outside fenced code blocks."""
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    fence_marker: str | None = None

    for line in markdown.splitlines():
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif fence_marker == marker:
                in_fence = False
                fence_marker = None
            continue
        if in_fence:
            continue
        match = _HEADING_RE.match(line)
        if not match:
            continue
        slug = github_heading_slug(_strip_atx_heading_text(match.group(2)))
        if not slug:
            continue
        n = counts.get(slug, 0)
        counts[slug] = n + 1
        anchors.add(slug if n == 0 else f"{slug}-{n}")
    return anchors


def _is_external(target: str) -> bool:
    lower = target.lower()
    return lower.startswith(
        ("http://", "https://", "mailto:", "ftp://", "//", "data:")
    )


def iter_markdown_files(root: Path) -> list[Path]:
    files: set[Path] = set()
    for pattern in DEFAULT_GLOBS:
        files.update(root.glob(pattern))
    return sorted(p for p in files if p.is_file())


def check_file(path: Path) -> list[LinkIssue]:
    text = path.read_text(encoding="utf-8")
    own_anchors = collect_heading_anchors(text)
    anchor_cache: dict[Path, set[str]] = {path.resolve(): own_anchors}
    issues: list[LinkIssue] = []

    for line_no, line in enumerate(text.splitlines(), start=1):
        for match in _IMAGE_OR_LINK_RE.finditer(line):
            raw = match.group(1).strip()
            if not raw or _is_external(raw):
                continue
            if raw.startswith("#"):
                anchor = raw[1:]
                if anchor and anchor not in own_anchors:
                    issues.append(
                        LinkIssue(path, line_no, raw, "missing heading anchor")
                    )
                continue

            file_part, sep, fragment = raw.partition("#")
            target_path = (path.parent / file_part).resolve()

            if not target_path.exists():
                issues.append(LinkIssue(path, line_no, raw, "missing local target"))
                continue
            if not sep:
                continue
            if target_path.is_dir():
                issues.append(
                    LinkIssue(
                        path,
                        line_no,
                        raw,
                        "heading anchor on a directory target",
                    )
                )
                continue
            if target_path.suffix.lower() != ".md":
                continue
            resolved = target_path.resolve()
            if resolved not in anchor_cache:
                anchor_cache[resolved] = collect_heading_anchors(
                    target_path.read_text(encoding="utf-8")
                )
            if fragment and fragment not in anchor_cache[resolved]:
                issues.append(
                    LinkIssue(path, line_no, raw, "missing heading anchor")
                )
    return issues


def check_repository(root: Path) -> list[LinkIssue]:
    root = root.resolve()
    issues: list[LinkIssue] = []
    for path in iter_markdown_files(root):
        issues.extend(check_file(path))
    return issues


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="repository root (default: current directory)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = args.root.resolve()
    issues = check_repository(root)
    for issue in issues:
        print(issue.format(root), file=sys.stderr)
    if issues:
        print(f"{len(issues)} broken local Markdown link(s)", file=sys.stderr)
        return 1
    print("All local Markdown links OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
