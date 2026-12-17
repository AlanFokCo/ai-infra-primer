import hashlib
import importlib.util
import json
import pathlib
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE_SHA = "7aadeb7a0d811a236cf440fa2574dd157828721a"
CHAPTER = "inference/04-scheduling-and-batching/01-continuous-batching.md"
CHAPTER_SHA256 = "2202f64f1c516ab3640db3d63b91179708f4fa60d09f0d65129f7aac9757747d"

spec = importlib.util.spec_from_file_location("wf_gate", pathlib.Path(__file__).parent / "wf-gate.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)


def make_ledger(old, new, destinations, *, moved=(), duplicates=(), explanatory=()):
    """Build a full map; destinations maps every old block index to a new block index."""
    old_blocks = wf.parse_blocks(old)
    new_blocks = wf.parse_blocks(new)
    assert len(destinations) == len(old_blocks)
    moves = []
    for old_index, new_index in enumerate(destinations):
        if old_index in duplicates:
            kind = "duplicate-of"
        elif old_index in moved:
            kind = "move-within-section"
        else:
            kind = "keep"
        entry = {
            "old": old_blocks[old_index].id,
            "new": new_blocks[new_index].id,
            "type": kind,
        }
        if kind == "move-within-section":
            entry["defaultVisibility"] = "visible"
        if kind == "duplicate-of":
            entry["claim"] = "retained-claim"
        moves.append(entry)
    return {
        "version": 1,
        "chapter": "fixture.md",
        "moves": moves,
        "explanatoryMath": list(explanatory),
        "caveats": [],
    }


class WFGate(unittest.TestCase):
    def assertViolation(self, old, new, ledger, text, **kwargs):
        problems = wf.validate_conservation(old, new, ledger, **kwargs)
        self.assertTrue(any(text in problem for problem in problems), problems)

    def test_real_fixed_baseline_loading(self):
        original = wf.load_original(str(ROOT / CHAPTER), BASE_SHA)
        self.assertEqual(
            hashlib.sha256(original.encode("utf-8")).hexdigest(),
            CHAPTER_SHA256,
        )
        self.assertEqual(wf.validate_conservation(original, original, {}), [])

    def test_parse_blocks_assigns_fence_and_display_ordinals_in_source_order(self):
        text = """## 1. Demo

```
first
```

$$
a \\qquad (1)
$$

```
second
```

$$
b \\qquad (2)
$$
"""
        blocks = wf.parse_blocks(text)
        self.assertEqual([b.fence_ordinal for b in blocks if b.kind == "fence"], [0, 1])
        self.assertEqual([b.display_ordinal for b in blocks if b.kind == "display"], [0, 1])

    def test_display_order_swap_fails_even_when_content_survives(self):
        old = """## 1. Demo

$$
a \\qquad (1)
$$

$$
b \\qquad (2)
$$
"""
        new = """## 1. Demo

$$
b \\qquad (2)
$$

$$
a \\qquad (1)
$$
"""
        ledger = make_ledger(old, new, [0, 2, 1], moved={1, 2})
        self.assertViolation(old, new, ledger, "display content/number/relative order changed")

    def test_fence_move_within_section_preserves_block_index_and_passes_with_ledger(self):
        old = """## 1. Demo

Before.

```python
x = 1
```

After.
"""
        new = """## 1. Demo

Before.

After.

```python
x = 1
```
"""
        ledger = make_ledger(old, new, [0, 1, 3, 2], moved={2, 3})
        self.assertEqual(wf.validate_conservation(old, new, ledger), [])
        moved_fence = wf.parse_blocks(new)[3]
        self.assertEqual(moved_fence.fence_ordinal, 0)

    def test_display_move_across_fence_with_same_display_order_passes_with_ledger(self):
        old = """## 1. Demo

$$
a \\qquad (1)
$$

```
timeline
```

$$
b \\qquad (2)
$$
"""
        new = """## 1. Demo

```
timeline
```

$$
a \\qquad (1)
$$

$$
b \\qquad (2)
$$
"""
        ledger = make_ledger(old, new, [0, 2, 1, 3], moved={1, 2})
        self.assertEqual(wf.validate_conservation(old, new, ledger), [])

    def test_inline_multiset_allows_block_move_but_not_within_block_rewrite(self):
        old = """## 1. Demo

First $x$ then $y$.

Second $z$.
"""
        moved = """## 1. Demo

Second $z$.

First $x$ then $y$.
"""
        ledger = make_ledger(old, moved, [0, 2, 1], moved={1, 2})
        self.assertEqual(wf.validate_conservation(old, moved, ledger), [])

        rewritten = """## 1. Demo

First $y$ then $x$.

Second $z$.
"""
        ledger = make_ledger(old, rewritten, [0, 1, 2])
        self.assertViolation(old, rewritten, ledger, "inline math order changed in block")

    def test_duplicate_prose_containing_inline_math_fails(self):
        old = """## 1. Demo

Claim $x$.

Claim $x$.
"""
        new = """## 1. Demo

Claim $x$.
"""
        ledger = make_ledger(old, new, [0, 1, 1], duplicates={2})
        self.assertViolation(old, new, ledger, "duplicate-of requires pure prose")

    def test_pure_prose_duplicate_of_passes_with_ledger(self):
        old = """## 1. Demo

A repeated explanation.

A repeated explanation.
"""
        new = """## 1. Demo

A repeated explanation.
"""
        ledger = make_ledger(old, new, [0, 1, 1], duplicates={2})
        self.assertEqual(wf.validate_conservation(old, new, ledger), [])

    def test_wrap_in_place_allows_prose_to_callout_with_ledger(self):
        old = """## 1. Demo

Explain this.
"""
        new = """## 1. Demo

> **查证**：Explain this.
"""
        ledger = make_ledger(old, new, [0, 1])
        ledger["moves"][1]["type"] = "wrap-in-place"
        ledger["moves"][1]["defaultVisibility"] = "collapsed"
        self.assertEqual(wf.validate_conservation(old, new, ledger), [])

    def test_explanatory_inline_requires_exact_ledger_entry(self):
        old = """## 1. Demo

Base $x$.
"""
        new = """## 1. Demo

Base $x$.

Explain $x + 1$.
"""
        destinations = [0, 1]
        approved = make_ledger(old, new, destinations, explanatory=["$x + 1$"])
        self.assertEqual(wf.validate_conservation(old, new, approved), [])
        missing = make_ledger(old, new, destinations)
        self.assertViolation(old, new, missing, "inline math multiset")
        wrong = make_ledger(old, new, destinations, explanatory=["$x+1$"])
        self.assertViolation(old, new, wrong, "inline math multiset")

    def test_explanatory_math_does_not_release_same_number_in_unrelated_prose(self):
        old = """## 1. Demo

Base $x$.
"""
        new = """## 1. Demo

Base $x$.

Explain $x + 42$.

共 42 个请求
"""
        ledger = make_ledger(old, new, [0, 1], explanatory=["$x + 42$"])
        self.assertViolation(old, new, ledger, "numeric tokens added")

    def test_real_pilot_unit_slash_rewrite_is_not_repository_identity(self):
        old = wf.load_original(str(ROOT / CHAPTER), BASE_SHA)
        self.assertIn("FLOP/byte", old)
        new = old.replace("FLOP/byte", "FLOP per byte")
        old_blocks = wf.parse_blocks(old)
        new_blocks = wf.parse_blocks(new)
        self.assertEqual(len(old_blocks), len(new_blocks))
        ledger = make_ledger(old, new, list(range(len(old_blocks))))
        self.assertEqual(wf.validate_conservation(old, new, ledger), [])

    def test_real_pilot_bare_repository_tamper_fails(self):
        old = wf.load_original(str(ROOT / CHAPTER), BASE_SHA)
        self.assertIn("[vLLM repo](../references.md)：vllm-project/vllm，[A]", old)
        new = old.replace("vllm-project/vllm", "evil-project/malware")
        old_blocks = wf.parse_blocks(old)
        new_blocks = wf.parse_blocks(new)
        self.assertEqual(len(old_blocks), len(new_blocks))
        ledger = make_ledger(old, new, list(range(len(old_blocks))))
        self.assertViolation(old, new, ledger, "repository identities changed")

    def test_real_pilot_equivalent_repository_layout_passes(self):
        old = wf.load_original(str(ROOT / CHAPTER), BASE_SHA)
        original = "[vLLM repo](../references.md)：vllm-project/vllm，[A]"
        replacement = "[vLLM repo](../references.md) 的实现为 vllm-project/vllm，[A]"
        known = wf.repository_context_from_references(
            (ROOT / "inference/references.md").read_text(encoding="utf-8")
        )
        self.assertEqual(wf._repository_identities(original, known), {"vllm-project/vllm": 1})
        self.assertEqual(wf._repository_identities(replacement, known), {"vllm-project/vllm": 1})
        new = old.replace(original, replacement)
        old_blocks = wf.parse_blocks(old)
        new_blocks = wf.parse_blocks(new)
        ledger = make_ledger(old, new, list(range(len(old_blocks))))
        self.assertEqual(wf.validate_conservation(old, new, ledger), [])

    def test_repository_occurrence_merge_preserves_genuine_repeats(self):
        known = wf.repository_context_from_references(
            (ROOT / "inference/references.md").read_text(encoding="utf-8")
        )
        identities = wf._repository_identities(
            "`vllm-project/vllm` and `vllm-project/vllm`",
            known,
        )
        self.assertEqual(identities, {"vllm-project/vllm": 2})

    def test_real_glm_prose_repository_tamper_fails_with_reference_context(self):
        chapter = "models/03-objectives-and-variants/01-objectives-and-masks.md"
        references = (ROOT / "models/references.md").read_text(encoding="utf-8")
        known = wf.repository_context_from_references(references)
        self.assertIn("thudm/glm", known)
        self.assertIn("zai-org/glm", known)
        old = wf.load_original(str(ROOT / chapter), BASE_SHA)
        cases = [
            "GLM 的官方实现在 THUDM/GLM",
            "zai-org/GLM 不是 2021 论文代码",
        ]
        for original in cases:
            with self.subTest(original=original):
                self.assertIn(original, old)
                new = old.replace(original, original.replace("THUDM/GLM", "evil-project/malware").replace("zai-org/GLM", "evil-project/malware"))
                old_blocks = wf.parse_blocks(old)
                new_blocks = wf.parse_blocks(new)
                self.assertEqual(len(old_blocks), len(new_blocks))
                ledger = make_ledger(old, new, list(range(len(old_blocks))))
                self.assertViolation(
                    old,
                    new,
                    ledger,
                    "repository identities changed",
                    known_repositories=known,
                )

    def test_real_glm_body_tamper_fails_with_default_dimension_context(self):
        chapter = "models/03-objectives-and-variants/01-objectives-and-masks.md"
        old = wf.load_original(str(ROOT / chapter), BASE_SHA)
        original = "GLM 的官方实现在 THUDM/GLM"
        new = old.replace(original, "GLM 的官方实现在 evil-project/malware")
        old_blocks = wf.parse_blocks(old)
        new_blocks = wf.parse_blocks(new)
        ledger = make_ledger(old, new, list(range(len(old_blocks))))
        self.assertViolation(old, new, ledger, "repository identities changed")

    def test_reference_context_preserves_real_prose_without_recapturing_units(self):
        chapter = "models/03-objectives-and-variants/01-objectives-and-masks.md"
        known = wf.repository_context_from_references(
            (ROOT / "models/references.md").read_text(encoding="utf-8")
        )
        old = wf.load_original(str(ROOT / chapter), BASE_SHA)
        original = "GLM 的官方实现在 THUDM/GLM"
        new = old.replace(original, "GLM 官方实现位于 THUDM/GLM")
        old_blocks = wf.parse_blocks(old)
        new_blocks = wf.parse_blocks(new)
        ledger = make_ledger(old, new, list(range(len(old_blocks))))
        self.assertEqual(
            wf.validate_conservation(old, new, ledger, known_repositories=known),
            [],
        )
        identities = wf._repository_identities("FLOP/byte; THUDM/GLM", known)
        self.assertEqual(identities, {"thudm/glm": 1})

    def test_missing_integer_or_unit_or_citation_text_fails(self):
        old = """## 1. Demo

Uses 8 requests, 64 KB, and 50%. See [Orca 2022](../references.md) and `vllm-project/vllm`.
"""
        cases = [
            ("numeric tokens lost", """## 1. Demo

Uses requests, 64 KB, and 50%. See [Orca 2022](../references.md) and `vllm-project/vllm`.
"""),
            ("numeric tokens lost", """## 1. Demo

Uses 8 requests, 64, and 50%. See [Orca 2022](../references.md) and `vllm-project/vllm`.
"""),
            ("citation link text/targets changed", """## 1. Demo

Uses 8 requests, 64 KB, and 50%. See [Renamed](../references.md) and `vllm-project/vllm`.
"""),
            ("repository identities changed", """## 1. Demo

Uses 8 requests, 64 KB, and 50%. See [Orca 2022](../references.md) and `other-project/vllm`.
"""),
        ]
        for expected, new in cases:
            with self.subTest(expected=expected, new=new):
                ledger = make_ledger(old, new, [0, 1])
                self.assertViolation(old, new, ledger, expected)

    def test_cross_section_move_fails(self):
        old = """## 1. One

Move $x$.

## 2. Two

Stay.
"""
        new = """## 1. One

## 2. Two

Move $x$.

Stay.
"""
        ledger = make_ledger(old, new, [0, 2, 1, 3], moved={1, 3})
        self.assertViolation(old, new, ledger, "cross-section move")

    def test_display_and_symbol_table_cannot_be_separated(self):
        old = """## 1. Demo

$$
a \\qquad (1)
$$

| Symbol | Meaning |
| --- | --- |
| $a$ | value |

```
timeline
```
"""
        moved_together = """## 1. Demo

```
timeline
```

$$
a \\qquad (1)
$$

| Symbol | Meaning |
| --- | --- |
| $a$ | value |
"""
        ledger = make_ledger(old, moved_together, [0, 2, 1], moved={1, 2})
        self.assertEqual(wf.validate_conservation(old, moved_together, ledger), [])

        separated = """## 1. Demo

| Symbol | Meaning |
| --- | --- |
| $a$ | value |

$$
a \\qquad (1)
$$

```
timeline
```
"""
        ledger = make_ledger(old, separated, [0, 2, 3], moved={1, 2})
        self.assertViolation(old, separated, ledger, "display and symbol table separated")

    def test_display_symbol_table_swap_fails_even_with_unchanged_displays(self):
        old = """## 1. Demo

$$
a \\qquad (1)
$$

| Symbol | Meaning |
| --- | --- |
| alpha | first value |

$$
b \\qquad (2)
$$

| Symbol | Meaning |
| --- | --- |
| beta | second value |
"""
        new = """## 1. Demo

$$
a \\qquad (1)
$$

| Symbol | Meaning |
| --- | --- |
| beta | second value |

$$
b \\qquad (2)
$$

| Symbol | Meaning |
| --- | --- |
| alpha | first value |
"""
        ledger = make_ledger(old, new, [0, 1, 2])
        self.assertViolation(old, new, ledger, "display symbol-table attachment changed")

    def test_fence_content_or_language_change_fails(self):
        old = """## 1. Demo

```python
x = 1
```
"""
        new = """## 1. Demo

```text
x = 1
```
"""
        ledger = make_ledger(old, new, [0, 1])
        self.assertViolation(old, new, ledger, "fence content/language/relative order changed")

    def test_new_numeric_token_requires_review_channel(self):
        old = """## 1. Demo

Eight requests.
"""
        new = """## 1. Demo

Eight requests and 42 tokens.
"""
        ledger = make_ledger(old, new, [0, 1])
        self.assertViolation(old, new, ledger, "numeric tokens added")

    def test_mandatory_sections_and_metadata_survive(self):
        old = """# 1. Title

> Hook | 前置：A | 锚点：B

## 1. Demo

Body.

## 总结

Summary.

## 练习

Exercise.

## 参考

[Source](../references.md)
"""
        new = old.replace("## 总结", "## 2. Renamed")
        old_blocks = wf.parse_blocks(old)
        new_blocks = wf.parse_blocks(new)
        self.assertEqual(len(old_blocks), len(new_blocks))
        ledger = make_ledger(old, new, list(range(len(old_blocks))))
        self.assertViolation(old, new, ledger, "mandatory structure changed")

    def test_caveat_inventory_requires_stable_ids_and_classification(self):
        old = """## 1. Demo

Explain this.
"""
        new = """## 1. Demo

Explain this differently.
"""
        ledger = make_ledger(old, new, [0, 1])
        valid = {"id": "boundary", "classification": "audit", "text": "Boundary note."}
        ledger["caveats"] = [valid]
        self.assertEqual(wf.validate_conservation(old, new, ledger), [])
        ledger["caveats"] = [
            valid,
            {"id": "boundary", "classification": "invalid", "text": ""},
        ]
        self.assertViolation(old, new, ledger, "caveat inventory entries")

    def test_ledger_loader_requires_exactly_one_json_fence(self):
        payload = {
            "version": 1,
            "chapter": "fixture.md",
            "moves": [],
            "explanatoryMath": [],
            "caveats": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "ledger.md"
            path.write_text("# Ledger\n\n```json\n" + json.dumps(payload) + "\n```\n", encoding="utf-8")
            self.assertEqual(wf.load_ledger(str(path)), payload)
            path.write_text(path.read_text(encoding="utf-8") + "\n```json\n{}\n```\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one json fence"):
                wf.load_ledger(str(path))

    def test_loss_remains_visible_after_later_commit_with_fixed_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            chapter = repo / "fixture.md"
            original = """## 1. Demo

Keep this explanation.

$$
a \\qquad (1)
$$
"""
            chapter.write_text(original, encoding="utf-8")

            def git(*args):
                return subprocess.run(
                    ["git", *args], cwd=repo, check=True, capture_output=True, text=True
                ).stdout.strip()

            git("init", "-q")
            git("config", "user.name", "W-F Fixture")
            git("config", "user.email", "wf-fixture@example.invalid")
            git("config", "commit.gpgsign", "false")
            git("add", "fixture.md")
            git("commit", "-q", "-m", "original", "-m", "Co-Authored-By: Kimi <noreply@anthropic.com>")
            base = git("rev-parse", "HEAD")

            chapter.write_text("## 1. Demo\n\nKeep this explanation.\n", encoding="utf-8")
            git("add", "fixture.md")
            git("commit", "-q", "-m", "lose display", "-m", "Co-Authored-By: Kimi <noreply@anthropic.com>")
            chapter.write_text("## 1. Demo\n\nA later commit rewrites this explanation.\n", encoding="utf-8")
            git("add", "fixture.md")
            git("commit", "-q", "-m", "later rewrite", "-m", "Co-Authored-By: Kimi <noreply@anthropic.com>")

            current = chapter.read_text(encoding="utf-8")
            self.assertEqual(git("show", "HEAD:fixture.md"), current.rstrip("\n"))
            loaded = wf.load_original(str(chapter), base)
            self.assertEqual(loaded, original)
            self.assertViolation(loaded, current, {}, "display content/number/relative order changed")


if __name__ == "__main__":
    unittest.main()
