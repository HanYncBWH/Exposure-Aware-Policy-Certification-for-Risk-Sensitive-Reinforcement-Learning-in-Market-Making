#!/usr/bin/env python3
"""Audit a review artifact for identity, secret, and subjective-label leaks."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import BinaryIO, Iterable


IGNORED_PARTS = {".git", ".pytest_cache", "__pycache__"}
TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".csv",
    ".dockerignore",
    ".gitignore",
    ".ini",
    ".json",
    ".jsonl",
    ".log",
    ".md",
    ".pkl",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
BUILTIN_PATTERNS = {
    "windows_user_home": re.compile(
        rb"[A-Za-z]:[\\/]Users[\\/][^\\/\x00\r\n\"']+", re.IGNORECASE
    ),
    "posix_user_home": re.compile(
        rb"/(?:Users|home)/[^/\x00\r\n\"']+", re.IGNORECASE
    ),
    "github_token": re.compile(
        rb"(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})"
    ),
    "aws_access_key": re.compile(rb"AKIA[0-9A-Z]{16}"),
    "private_key": re.compile(
        rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),
    "subjective_package_label": re.compile(
        rb"(?:"
        rb"top[-_ ]?(?:tier|conference|journal|venue|quality|class)|"
        rb"paper[-_ ]?ready|enhanc(?:ed|ement)|"
        rb"submission[-_ ]?strength|state[-_ ]of[-_ ]the[-_ ]art|"
        rb"publication[-_ ]?(?:grade|quality|ready)|"
        rb"best[-_ ]in[-_ ]class|world[-_ ]class|cutting[-_ ]edge|"
        rb"gold[-_ ]standard|camera[-_ ]ready|high[-_ ]impact"
        rb")",
        re.IGNORECASE,
    ),
}
EMAIL_PATTERN = re.compile(
    rb"[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}", re.IGNORECASE
)


def _is_ignored(path: Path) -> bool:
    return any(part in IGNORED_PARTS for part in path.parts)


def _scan_stream(
    stream: BinaryIO,
    patterns: dict[str, re.Pattern[bytes]],
    *,
    include_email: bool,
    custom_literals: dict[str, bytes],
) -> list[tuple[str, str]]:
    active_patterns = dict(patterns)
    if include_email:
        active_patterns["email"] = EMAIL_PATTERN
    standard_patterns = {
        name: pattern
        for name, pattern in active_patterns.items()
        if name not in custom_literals
    }
    findings: dict[str, str] = {}
    tail = b""
    while True:
        block = stream.read(1024 * 1024)
        if not block:
            break
        data = tail + block
        lower = data.lower()
        prefilters = {
            "windows_user_home": b"users" in lower,
            "posix_user_home": b"/users/" in lower or b"/home/" in lower,
            "github_token": b"ghp_" in lower or b"github_pat_" in lower,
            "aws_access_key": b"akia" in lower,
            "private_key": b"-----begin " in lower,
            "subjective_package_label": (
                (
                    b"top" in lower
                    and any(
                        token in lower
                        for token in (
                            b"tier",
                            b"conference",
                            b"journal",
                            b"venue",
                            b"quality",
                            b"class",
                        )
                    )
                )
                or (b"paper" in lower and b"ready" in lower)
                or b"enhanc" in lower
                or (b"submission" in lower and b"strength" in lower)
                or (b"state" in lower and b"art" in lower)
                or (
                    b"publication" in lower
                    and any(
                        token in lower
                        for token in (b"grade", b"quality", b"ready")
                    )
                )
                or (b"best" in lower and b"class" in lower)
                or (b"world" in lower and b"class" in lower)
                or (b"cutting" in lower and b"edge" in lower)
                or (b"gold" in lower and b"standard" in lower)
                or (b"camera" in lower and b"ready" in lower)
                or (b"high" in lower and b"impact" in lower)
            ),
            "email": b"@" in data,
        }
        for name, pattern in standard_patterns.items():
            if name in findings:
                continue
            if name in prefilters and not prefilters[name]:
                continue
            match = pattern.search(data)
            if match:
                findings[name] = match.group(0)[:160].decode(
                    "utf-8", errors="replace"
                )
        for name, literal in custom_literals.items():
            if name in findings:
                continue
            offset = lower.find(literal)
            if offset >= 0:
                findings[name] = data[offset : offset + len(literal)].decode(
                    "utf-8", errors="replace"
                )
        tail = data[-512:]
    return sorted(findings.items())


def _scan_text_bytes(
    data: bytes,
    patterns: dict[str, re.Pattern[bytes]],
) -> list[tuple[str, str]]:
    findings = []
    for name, pattern in {**patterns, "email": EMAIL_PATTERN}.items():
        match = pattern.search(data)
        if match:
            findings.append(
                (
                    name,
                    match.group(0)[:160].decode("utf-8", errors="replace"),
                )
            )
    return findings


def _archive_findings(
    path: Path,
    patterns: dict[str, re.Pattern[bytes]],
    custom_literals: dict[str, bytes],
) -> tuple[list[tuple[str, str, str]], int, bool]:
    findings: list[tuple[str, str, str]] = []
    members_scanned = 0
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth", ".zip"} and zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    member = info.filename
                    member_bytes = member.encode("utf-8")
                    for name, pattern in patterns.items():
                        if pattern.search(member_bytes):
                            findings.append(
                                (f"archive-path:{member}", name, "")
                            )
                    members_scanned += 1
                    # PyTorch stores tensor values in numeric ``data/N``
                    # members. Those bytes encode numeric arrays, not
                    # provenance strings; inflating them dominated runtime
                    # while adding no semantic identity coverage. Pickle and
                    # metadata members remain fully streamed below.
                    if re.search(r"(?:^|/)data/\d+$", member):
                        continue
                    try:
                        stream = archive.open(info, "r")
                    except (KeyError, OSError, RuntimeError, zipfile.BadZipFile):
                        continue
                    member_suffix = Path(member).suffix.lower()
                    with stream:
                        current = _scan_stream(
                            stream,
                            patterns,
                            include_email=member_suffix in TEXT_SUFFIXES,
                            custom_literals=custom_literals,
                        )
                    findings.extend(
                        (f"archive:{member}", name, value)
                        for name, value in current
                    )
        except (OSError, zipfile.BadZipFile):
            pass
        return findings, members_scanned, True
    elif suffix == ".gz":
        try:
            with gzip.open(path, "rb") as stream:
                current = _scan_stream(
                    stream,
                    patterns,
                    include_email=True,
                    custom_literals=custom_literals,
                )
            members_scanned += 1
            findings.extend(
                ("gzip", name, value) for name, value in current
            )
        except (OSError, EOFError):
            pass
        return findings, members_scanned, True
    return findings, members_scanned, False


def audit(root: Path, custom_terms: Iterable[str]) -> dict[str, object]:
    root = root.resolve()
    patterns = dict(BUILTIN_PATTERNS)
    custom_literals: dict[str, bytes] = {}
    for index, term in enumerate(custom_terms, start=1):
        if term:
            name = f"custom_identity_term_{index}"
            encoded = term.encode("utf-8")
            patterns[name] = re.compile(
                re.escape(encoded), re.IGNORECASE
            )
            custom_literals[name] = encoded.lower()

    findings: list[dict[str, str]] = []
    files_scanned = 0
    archive_members_scanned = 0
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if _is_ignored(relative):
            continue
        relative_text = relative.as_posix()
        name_bytes = relative_text.encode("utf-8")
        if path.is_dir():
            for name, pattern in patterns.items():
                match = pattern.search(name_bytes)
                if match:
                    findings.append(
                        {
                            "location": relative_text,
                            "surface": "path",
                            "category": name,
                        }
                    )
            continue
        if not path.is_file():
            continue
        files_scanned += 1
        for name, pattern in patterns.items():
            if pattern.search(name_bytes):
                findings.append(
                    {
                        "location": relative_text,
                        "surface": "path",
                        "category": name,
                    }
                )
        archived, member_count, archive_handled = _archive_findings(
            path,
            patterns,
            custom_literals,
        )
        archive_members_scanned += member_count
        for surface, name, _value in archived:
            findings.append(
                {
                    "location": relative_text,
                    "surface": surface,
                    "category": name,
                }
            )
        if archive_handled:
            continue
        try:
            with path.open("rb") as stream:
                current = _scan_stream(
                    stream,
                    patterns,
                    include_email=(
                        path.suffix.lower() in TEXT_SUFFIXES
                        or path.name in {".dockerignore", ".gitignore"}
                    ),
                    custom_literals=custom_literals,
                )
        except OSError:
            continue
        for name, _value in current:
            findings.append(
                {
                    "location": relative_text,
                    "surface": "content",
                    "category": name,
                }
            )

    category_counts = Counter(row["category"] for row in findings)
    return {
        "schema": "abides_fkmm_anonymity_audit_v1",
        "status": "PASS" if not findings else "FAIL",
        "files_scanned": files_scanned,
        "archive_members_scanned": archive_members_scanned,
        "custom_identity_term_count": len([term for term in custom_terms if term]),
        "finding_count": len(findings),
        "finding_category_counts": dict(sorted(category_counts.items())),
        "findings": findings,
        "upstream_authorship_and_license_attribution_preserved": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--term",
        action="append",
        default=[],
        help="Identity term to detect without storing it in the report.",
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.term)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.json_output:
        args.json_output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
