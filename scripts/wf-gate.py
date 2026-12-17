#!/usr/bin/env python3
"""Fixed-baseline conservation gate for the W-F learning-experience waves.

Unlike rewrite-gate.py, this checker never uses moving HEAD.  It compares a
working chapter with ``git show <explicit-sha>:<path>`` and requires a full
block map for every changed source.  A self-vs-self GATE OK checks only false
positives; it is not evidence of cross-commit conservation.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from functools import lru_cache
from pathlib import Path
import re
import subprocess
import sys
from typing import Optional


LEDGER_KEYS = {"version", "chapter", "moves", "explanatoryMath", "caveats"}
MOVE_TYPES = {"keep", "wrap-in-place", "move-within-section", "duplicate-of"}
VISIBILITIES = {"visible", "collapsed"}
SHA_RE = re.compile(r"[0-9a-fA-F]{40}\Z")


@dataclass(frozen=True)
class Block:
    id: str
    kind: str
    section: str
    ordinal: int
    body: str
    display_ordinal: Optional[int] = None
    fence_ordinal: Optional[int] = None


def _repository_path(path):
    absolute = Path(path).resolve()
    directory = absolute.parent
    result = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    root = Path(result.stdout.strip())
    try:
        relative = absolute.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"chapter is outside its Git repository: {path}") from exc
    return root, relative


def load_original(path: str, sha: str) -> str:
    """Load a chapter from an immutable full Git SHA, never from HEAD."""
    if not SHA_RE.fullmatch(sha):
        raise ValueError("--base must be a full 40-character Git SHA")
    root, relative = _repository_path(path)
    result = subprocess.run(
        ["git", "show", f"{sha}:{relative}"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout


def _section_key(level, title):
    if level == 1:
        return "0"
    match = re.match(r"(\d+(?:\.\d+)*)(?:\.|\s|$)", title)
    return match.group(1) if match else title.strip()


def _starts_special(line):
    return bool(
        re.match(r"^#{1,3}\s", line)
        or re.match(r"^```", line)
        or re.match(r"^\s*\$\$", line)
    )


def _is_symbol_continuation(line):
    stripped = line.lstrip()
    return stripped.startswith("|") or stripped.startswith("**符号**") or stripped.startswith("**符号:")


def parse_blocks(text: str) -> list[Block]:
    """Parse source-order blocks and stable per-kind display/fence ordinals.

    H2/H3 sections use their section number (or unnumbered title).  A display
    and its immediately following symbol table/``**符号**`` paragraph form one
    block.  IDs are ``<section>:<source-ordinal>`` and are intentionally
    positional; a changed ID therefore needs a ledger move entry.
    """
    lines = text.splitlines()
    blocks = []
    ordinals = defaultdict(int)
    section = "0"
    display_ordinal = 0
    fence_ordinal = 0

    def emit(kind, body_lines, block_section):
        ordinal = ordinals[block_section]
        ordinals[block_section] += 1
        blocks.append(
            Block(
                id=f"{block_section}:{ordinal}",
                kind=kind,
                section=block_section,
                ordinal=ordinal,
                body="\n".join(body_lines),
            )
        )

    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        heading = re.match(r"^(#{1,3})\s+(.*?)\s*$", line)
        if heading:
            level = len(heading.group(1))
            if level >= 2:
                section = _section_key(level, heading.group(2))
            emit(f"h{level}", [line], section)
            i += 1
            continue

        if re.match(r"^```[^`]*$", line):
            body = [line]
            i += 1
            while i < len(lines):
                body.append(lines[i])
                i += 1
                if re.match(r"^```\s*$", body[-1]):
                    break
            emit("fence", body, section)
            blocks[-1] = Block(
                id=blocks[-1].id,
                kind=blocks[-1].kind,
                section=blocks[-1].section,
                ordinal=blocks[-1].ordinal,
                body=blocks[-1].body,
                fence_ordinal=fence_ordinal,
            )
            fence_ordinal += 1
            continue

        if re.match(r"^\s*\$\$", line):
            body = [line]
            single_line = bool(re.match(r"^\s*\$\$.+\$\$\s*$", line))
            i += 1
            if not single_line:
                while i < len(lines):
                    body.append(lines[i])
                    i += 1
                    if "$$" in body[-1]:
                        break
            # Absorb an adjacent symbol table or symbol-definition paragraph,
            # including the separating blank lines, into the display unit.
            k = i
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k < len(lines) and _is_symbol_continuation(lines[k]):
                body.extend(lines[i:k])
                i = k
                while i < len(lines) and lines[i].strip():
                    body.append(lines[i])
                    i += 1
            emit("display", body, section)
            blocks[-1] = Block(
                id=blocks[-1].id,
                kind=blocks[-1].kind,
                section=blocks[-1].section,
                ordinal=blocks[-1].ordinal,
                body=blocks[-1].body,
                display_ordinal=display_ordinal,
            )
            display_ordinal += 1
            continue

        body = [line]
        if line.lstrip().startswith(">"):
            kind = "callout"
        elif line.lstrip().startswith("|"):
            kind = "table"
        elif re.match(r"^\s*(?:[-+*]|\d+[.)])\s+", line):
            kind = "list"
        else:
            kind = "prose"
        i += 1
        while i < len(lines) and lines[i].strip() and not _starts_special(lines[i]):
            if kind == "callout" and not lines[i].lstrip().startswith(">"):
                break
            if kind == "table" and not lines[i].lstrip().startswith("|"):
                break
            body.append(lines[i])
            i += 1
        emit(kind, body, section)

    return blocks


def load_ledger(path: str) -> dict:
    """Read the exactly-one-json-fence ledger envelope from Markdown."""
    text = Path(path).read_text(encoding="utf-8")
    fences = list(
        re.finditer(
            r"^```json[ \t]*\n(.*?)^```[ \t]*(?:\n|$)",
            text,
            flags=re.MULTILINE | re.DOTALL,
        )
    )
    if len(fences) != 1:
        raise ValueError("ledger must contain exactly one json fence")
    try:
        ledger = json.loads(fences[0].group(1))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid ledger JSON: {exc}") from exc
    if not isinstance(ledger, dict):
        raise ValueError("ledger JSON must be an object")
    return ledger


def _display_source(body):
    match = re.search(r"\$\$[\s\S]*?\$\$", body)
    return match.group(0) if match else ""


def _symbol_attachment(body):
    match = re.search(r"\$\$[\s\S]*?\$\$", body)
    if not match:
        return None
    attachment = body[match.end():]
    return attachment if attachment.strip() else None


def _without_fences_and_displays(text):
    text = re.sub(r"^```[^`]*$[\s\S]*?^```\s*$", "", text, flags=re.MULTILINE)
    return re.sub(r"\$\$[\s\S]*?\$\$", "", text)


def _inline_math(text):
    plain = _without_fences_and_displays(text)
    return re.findall(r"(?<!\\)(?<!\$)\$[^$\n]+?\$(?!\$)", plain)


def _citations(text):
    return Counter(
        (match.group(1), match.group(2))
        for match in re.finditer(r"\[([^\]\n]+)\]\(([^)\s]+)(?:\s+[^)]*)?\)", text)
    )


def _arxiv_identities(text):
    identities = []
    for match in re.finditer(r"(?i)\barxiv\s*:\s*(\d{4}\.\d{4,5}(?:v\d+)?)", text):
        identities.append(match.group(1).lower())
    for match in re.finditer(
        r"(?i)https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?",
        text,
    ):
        identities.append(match.group(1).lower())
    return Counter(identities)


def repository_context_from_references(text):
    """Derive known bare owner/repo identities from repository bibliography rows.

    A row with a GitHub URL is an explicit repository context. Other bare names
    on that row (including renamed or deliberately rejected repositories) are
    known identities too; arbitrary slash units elsewhere are not admitted.
    """
    known = set()
    candidate_pattern = r"(?<![\w./-])([a-z][\w.-]*/[a-z0-9_.-]+)(?![\w./-])"
    for line in text.splitlines():
        if not re.search(r"(?i)github\.com[:/][a-z0-9_.-]+/[a-z0-9_.-]+", line):
            continue
        for match in re.finditer(candidate_pattern, line, re.I):
            candidate = match.group(1).lower().removesuffix(".git")
            if candidate.endswith((".py", ".md", ".mjs", ".js", ".ts", ".sh", ".astro", ".css")):
                continue
            known.add(candidate)
    return known


@lru_cache(maxsize=1)
def _default_repository_context():
    """Load dimension reference context for direct validate_conservation callers."""
    root = Path(__file__).resolve().parent.parent
    reference_texts = []
    for dimension in ("models", "training", "inference", "gpu", "cluster"):
        references = root / dimension / "references.md"
        if references.is_file():
            reference_texts.append(references.read_text(encoding="utf-8"))
    return frozenset(repository_context_from_references("\n".join(reference_texts)))


def _repository_identities(text, known_repositories=None):
    occurrences = []

    def collect(match, offset=0):
        candidate = match.group(1).lower().removesuffix(".git")
        occurrences.append((offset + match.start(1), offset + match.end(1), candidate))

    for match in re.finditer(r"(?i)github\.com[:/]([a-z0-9_.-]+/[a-z0-9_.-]+)", text):
        collect(match)
    # Bare owner/repo identities are accepted in bibliographic repository
    # entries, not in arbitrary prose where slash-separated units/terms live.
    for match in re.finditer(
        r"\]\(\.\./references\.md\)\s*[:：]\s*(?<![\w./-])([a-z][\w.-]*/[a-z0-9_.-]+)(?![\w./-])\s*[，,]\s*\[[ABC]\]",
        text,
        re.I,
    ):
        collect(match)
    for code_span in re.finditer(r"`([^`\n]+)`", text):
        for match in re.finditer(
            r"(?<![\w./-])([a-z][\w.-]*/[a-z0-9_.-]+)(?![\w./-])",
            code_span.group(1),
            re.I,
        ):
            candidate = match.group(1)
            if candidate.lower().endswith((".py", ".md", ".mjs", ".js", ".ts", ".sh", ".astro", ".css")):
                continue
            collect(match, code_span.start(1))
    if known_repositories:
        known = {candidate.lower() for candidate in known_repositories}
        for match in re.finditer(
            r"(?<![\w./-])([a-z][\w.-]*/[a-z0-9_.-]+)(?![\w./-])",
            text,
            re.I,
        ):
            candidate = match.group(1).lower().removesuffix(".git")
            if candidate in known:
                collect(match)

    # Recognizers overlap on the same source text (for example a bibliographic
    # row also matched by the known-repository scan). Merge intervals per
    # identity, but keep non-overlapping repeats as distinct occurrences.
    spans_by_identity = defaultdict(list)
    for start, end, candidate in occurrences:
        spans_by_identity[candidate].append((start, end))
    repositories = []
    for candidate, spans in spans_by_identity.items():
        merged = []
        for start, end in sorted(spans):
            if merged and start < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        repositories.extend([candidate] * len(merged))
    return Counter(repositories)


def _commit_identities(text):
    return Counter(
        match.group(0).lower()
        for match in re.finditer(r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])", text, re.I)
        if re.search(r"[a-f]", match.group(0), re.I)
    )


def _evidence_grades(text):
    return Counter(re.findall(r"(?<!\w)\[([ABC])\](?!\w)", text))


def _numeric_tokens(text):
    tokens = set()
    patterns = [
        r"\b\d{4}-\d{1,2}-\d{1,2}\b",
        r"\b(?:[\w.-]+/)*[\w.-]+\.[A-Za-z0-9]+:\d+(?:-\d+)?\b",
        r"\bL\d+(?:-\d+)?\b",
        r"\b[vV]\d+(?:\.\d+)*(?:[-+][\w.-]+)?\b",
        r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*(?:%|KiB/token|MiB/token|GiB/token|KiB|MiB|GiB|KB|MB|GB|TB/s|GB/s|MB/s|TB|B/s|TFLOPS|FLOPs?|tokens?/s|tokens?|requests?|regs?|bytes?|GHz|MHz|ms|ns|s|W|V|K|M|B|×)(?![\w])",
        r"(?<![\w.])\d+(?:\.\d+)*(?:[eE][+-]?\d+)?(?![\w.])",
    ]
    for pattern in patterns:
        tokens.update(match.group(0) for match in re.finditer(pattern, text))
    return tokens


def _structure(blocks, text):
    lines = text.splitlines()
    metadata = None
    h1_index = next((i for i, line in enumerate(lines) if re.match(r"^#\s+", line)), None)
    if h1_index is not None:
        i = h1_index + 1
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i < len(lines):
            match = re.match(r"^>\s+(.+)$", lines[i])
            if match:
                metadata = match.group(1)
    return (
        [block.body for block in blocks if block.kind == "h1"],
        metadata,
        [(block.kind, block.section) for block in blocks if block.kind in {"h2", "h3"}],
    )


def _is_subsequence(old, new):
    position = 0
    for item in new:
        if position < len(old) and old[position] == item:
            position += 1
    return position == len(old)


def _pure_duplicate_prose(block, known_repositories=None):
    return (
        block.kind == "prose"
        and not _inline_math(block.body)
        and not _citations(block.body)
        and not _arxiv_identities(block.body)
        and not _repository_identities(block.body, known_repositories)
        and not _evidence_grades(block.body)
        and "```" not in block.body
        and "http://" not in block.body
        and "https://" not in block.body
    )


def _ledger_schema(ledger):
    problems = []
    if set(ledger) != LEDGER_KEYS:
        problems.append("ledger keys must be exactly version, chapter, moves, explanatoryMath, caveats")
    if ledger.get("version") != 1:
        problems.append("ledger version must be 1")
    if not isinstance(ledger.get("chapter"), str) or not ledger.get("chapter"):
        problems.append("ledger chapter must be a non-empty string")
    moves = ledger.get("moves")
    explanatory = ledger.get("explanatoryMath")
    caveats = ledger.get("caveats")
    if not isinstance(moves, list):
        problems.append("ledger moves must be a list")
        moves = []
    if not isinstance(explanatory, list) or not all(isinstance(item, str) for item in explanatory):
        problems.append("ledger explanatoryMath must be a list of exact inline-math strings")
        explanatory = []
    if not isinstance(caveats, list):
        problems.append("ledger caveats must be a list")
    else:
        caveat_ids = set()
        for caveat in caveats:
            valid = (
                isinstance(caveat, dict)
                and set(caveat) == {"id", "classification", "text"}
                and isinstance(caveat.get("id"), str)
                and bool(caveat.get("id"))
                and caveat.get("id") not in caveat_ids
                and caveat.get("classification") in {"correctness-premise", "audit"}
                and isinstance(caveat.get("text"), str)
                and bool(caveat.get("text"))
            )
            if not valid:
                problems.append("caveat inventory entries require a unique id, valid classification, and non-empty text")
                continue
            caveat_ids.add(caveat["id"])
    return problems, moves, explanatory


def validate_conservation(old: str, new: str, ledger: dict, known_repositories=None) -> list[str]:
    """Return conservation violations; an empty list means the fixed gate passed."""
    if old == new and not ledger:
        return []
    if known_repositories is None:
        known_repositories = _default_repository_context()

    problems = []
    old_blocks = parse_blocks(old)
    new_blocks = parse_blocks(new)

    if _structure(old_blocks, old) != _structure(new_blocks, new):
        problems.append("mandatory structure changed: H1, metadata, H2/H3 numbering/order, or 总结/练习/参考")

    old_displays = [_display_source(block.body) for block in old_blocks if block.kind == "display"]
    new_displays = [_display_source(block.body) for block in new_blocks if block.kind == "display"]
    if old_displays != new_displays:
        problems.append("display content/number/relative order changed")

    old_fences = [block.body for block in old_blocks if block.kind == "fence"]
    new_fences = [block.body for block in new_blocks if block.kind == "fence"]
    if old_fences != new_fences:
        problems.append("fence content/language/relative order changed")

    explanatory = []
    if ledger:
        schema_problems, moves, explanatory = _ledger_schema(ledger)
        problems.extend(schema_problems)
    else:
        moves = []
        problems.append("full block map required for changed source")

    old_inline = Counter(_inline_math(old))
    approved_inline = Counter(explanatory)
    new_inline = Counter(_inline_math(new))
    if new_inline != old_inline + approved_inline:
        problems.append("inline math multiset does not equal original plus explanatoryMath")

    old_numbers = _numeric_tokens(old)
    new_numbers = _numeric_tokens(new)
    missing_numbers = sorted(old_numbers - new_numbers)
    new_without_explanatory = new
    for formula, count in Counter(explanatory).items():
        new_without_explanatory = new_without_explanatory.replace(formula, "", count)
    added_numbers = sorted(_numeric_tokens(new_without_explanatory) - old_numbers)
    if missing_numbers:
        problems.append(f"numeric tokens lost: {missing_numbers}")
    if added_numbers:
        problems.append(f"numeric tokens added without an exact explanatoryMath entry: {added_numbers}")

    if _citations(old) != _citations(new):
        problems.append("citation link text/targets changed")
    if _arxiv_identities(old) != _arxiv_identities(new):
        problems.append("arXiv identities changed")
    if _repository_identities(old, known_repositories) != _repository_identities(new, known_repositories):
        problems.append("repository identities changed")
    if _commit_identities(old) != _commit_identities(new):
        problems.append("commit identities changed")
    if _evidence_grades(old) != _evidence_grades(new):
        problems.append("evidence grades changed")

    old_by_id = {block.id: block for block in old_blocks}
    new_by_id = {block.id: block for block in new_blocks}
    seen_old = Counter()
    retained_targets = set()
    duplicate_targets = []

    for entry in moves:
        if not isinstance(entry, dict):
            problems.append("block map entries must be objects")
            continue
        old_id = entry.get("old")
        new_id = entry.get("new")
        kind = entry.get("type")
        seen_old[old_id] += 1
        if kind not in MOVE_TYPES:
            problems.append(f"invalid block map type for {old_id}: {kind}")
            continue
        old_block = old_by_id.get(old_id)
        new_block = new_by_id.get(new_id)
        if old_block is None or new_block is None:
            problems.append(f"unknown block map endpoint: {old_id} -> {new_id}")
            continue

        if kind == "duplicate-of":
            duplicate_targets.append((old_block, new_block, entry))
            if not _pure_duplicate_prose(old_block, known_repositories):
                problems.append(f"duplicate-of requires pure prose without math, citations, evidence, or fences: {old_id}")
            if not isinstance(entry.get("claim"), str) or not entry.get("claim"):
                problems.append(f"duplicate-of requires a retained claim ID: {old_id}")
            if old_block.section != new_block.section:
                problems.append(f"cross-section move is forbidden: {old_id} -> {new_id}")
            continue

        if new_id in retained_targets:
            problems.append(f"multiple retained blocks map to {new_id}")
        retained_targets.add(new_id)

        if old_block.section != new_block.section:
            problems.append(f"cross-section move is forbidden: {old_id} -> {new_id}")
        if old_block.kind != new_block.kind:
            wrap_change = kind == "wrap-in-place" and {old_block.kind, new_block.kind} <= {"prose", "callout"}
            if not wrap_change:
                problems.append(f"block kind changed for {old_id}: {old_block.kind} -> {new_block.kind}")
        if kind == "keep" and old_id != new_id:
            problems.append(f"position change requires move-within-section: {old_id} -> {new_id}")
        if kind == "wrap-in-place":
            if old_id != new_id:
                problems.append(f"wrap-in-place must preserve block position: {old_id}")
            if entry.get("defaultVisibility") not in VISIBILITIES:
                problems.append(f"wrap-in-place requires defaultVisibility visible|collapsed: {old_id}")
        if kind == "move-within-section" and entry.get("defaultVisibility") not in VISIBILITIES:
            problems.append(f"move-within-section requires defaultVisibility visible|collapsed: {old_id}")

        if not _is_subsequence(_inline_math(old_block.body), _inline_math(new_block.body)):
            problems.append(f"inline math order changed in block {old_id}")
        if old_block.kind == "display":
            old_attachment = _symbol_attachment(old_block.body)
            new_attachment = _symbol_attachment(new_block.body)
            if (old_attachment is None) != (new_attachment is None):
                problems.append(f"display and symbol table separated: {old_id}")
            elif old_attachment != new_attachment:
                problems.append(f"display symbol-table attachment changed: {old_id}")

    for old_block in old_blocks:
        if seen_old[old_block.id] != 1:
            problems.append(f"full block map must cover original block exactly once: {old_block.id}")
    for old_id in seen_old:
        if old_id not in old_by_id:
            problems.append(f"block map contains unknown original ID: {old_id}")
    for new_block in new_blocks:
        if new_block.id not in retained_targets and new_block.kind != "prose":
            problems.append(f"unmapped new non-prose block: {new_block.id}")
    for old_block, target, entry in duplicate_targets:
        if target.id not in retained_targets:
            problems.append(f"duplicate-of target is not a retained block: {entry.get('old')} -> {target.id}")

    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", help="repository-relative chapter Markdown path")
    parser.add_argument("--base", required=True, help="immutable full baseline Git SHA")
    parser.add_argument("--ledger", help="Markdown ledger containing exactly one json fence")
    args = parser.parse_args(argv)

    try:
        chapter_path = Path(args.chapter)
        new = chapter_path.read_text(encoding="utf-8")
        old = load_original(args.chapter, args.base)
        ledger = load_ledger(args.ledger) if args.ledger else {}
        root, relative = _repository_path(args.chapter)
        if ledger and Path(ledger.get("chapter", "")).as_posix() != relative:
            raise ValueError(
                f"ledger chapter {ledger.get('chapter')!r} does not match {relative!r}"
            )
        known_repositories = set()
        parts = Path(relative).parts
        if len(parts) > 1:
            references = root / parts[0] / "references.md"
            if references.is_file():
                reference_text = load_original(str(references), args.base) + "\n" + references.read_text(encoding="utf-8")
                known_repositories = repository_context_from_references(reference_text)
        problems = validate_conservation(old, new, ledger, known_repositories)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        print(f"FAIL: {detail}")
        return 1

    for problem in problems:
        print(f"FAIL: {problem}")
    if problems:
        return 1
    print(f"GATE OK: {args.chapter} (fixed base {args.base})")
    if old == new:
        print("NOTE: source equals baseline; this checks false positives only, not conservation across edits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
