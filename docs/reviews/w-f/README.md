# W-F 固定基线与章节守恒 ledger

## 唯一守恒基线

W-F 的固定原稿是 `7aadeb7a0d811a236cf440fa2574dd157828721a`，机器可读记录见 `qa/wf-baseline.json`。对指定章节运行：

```bash
python3 scripts/wf-gate.py <chapter-path> \
  --base 7aadeb7a0d811a236cf440fa2574dd157828721a \
  --ledger docs/reviews/w-f/<dim>-<chapter>.md
```

无 `--ledger` 的 self-check 只用于发现误报：

```bash
python3 scripts/wf-gate.py inference/04-scheduling-and-batching/01-continuous-batching.md \
  --base 7aadeb7a0d811a236cf440fa2574dd157828721a
```

**旧 `scripts/rewrite-gate.py` 使用移动 HEAD，只是诊断工具。旧门绿色不是跨提交守恒证据；工作树等于已改写的 HEAD 时尤其可能假通过。W-F 只以显式固定 SHA 的新门结果为准。self-vs-self 绿色同样只证明没有误报，不证明改写守恒。**

## 块模型

`parse_blocks` 产生 `{id, kind, section, ordinal, body, display_ordinal, fence_ordinal}`：

- `kind` 为 `h1/h2/h3/prose/list/table/callout/display/fence`；H2/H3 各是块。
- `section` 是 H2/H3 节号；未编号节使用标题。`id = <section>:<ordinal>`，`ordinal` 是该节内从 0 开始的源位置，因此位置变化会改变 ID。
- display 与其紧随的符号表或 `**符号**` 段是同一个不可拆分单元。
- `display_ordinal`、`fence_ordinal` 分别按全文源顺序从 0 编号。fence 相对 prose/display 移动不改变其 fence ordinal，因而保留 `replacesBlock` 的 `blockIndex` 对应关系。

门保持 display 内容、编号和相对顺序，fence 语言、原文和相对顺序，原 inline 的 multiset 及块内相对顺序，数值 token、引用链接文字和目标、arXiv/repo/commit/tag、证据等级，以及 H1、源 metadata 和 H2/H3 节号结构。任何跨 H2/H3 移动都失败。

## Markdown ledger：恰好一个 `json` fence

每章 ledger 是 `docs/reviews/w-f/<dim>-<chapter>.md`。文件中可有审查说明，但必须有且仅有一个 `json` fence；JSON 顶层只能有以下五个键：

| 键 | 合约 |
| --- | --- |
| `version` | 整数 `1`。 |
| `chapter` | 仓库相对章节路径，必须与 CLI 章节完全一致。 |
| `moves` | 全量 block map。每个原块恰好出现一次，不能只登记移动块。 |
| `explanatoryMath` | 新增解释性 inline 的原始字符串数组，例如 `"$x + 1$"`；按 multiset 精确核销，空白差异也算不同。 |
| `caveats` | 全量 caveat inventory 数组。每项使用 `{id, classification, text}`；`classification` 为 `correctness-premise` 或 `audit`，`id` 章内唯一。后续 HTML 门用该 ID 检查默认可见性。 |

`moves` 每项的公共字段为 `old`、`new`、`type`：

| `type` | 规则 |
| --- | --- |
| `keep` | 原位置保留，`old == new`。被其他块移动挤压而换位置时也不能伪标 `keep`。 |
| `wrap-in-place` | 原位包裹，`old == new`，另填 `defaultVisibility: visible\|collapsed`；允许 prose 与 callout 间的包装变化。 |
| `move-within-section` | 同节位置变化，另填 `defaultVisibility: visible\|collapsed`。old/new 的节必须相同。 |
| `duplicate-of` | 删除纯 prose 重复副本；`new` 指向仍保留的块，另填非空 `claim`。原块不得含公式、引用、证据或 fence，且目标必须另有保留映射。 |

所有非 prose 新块都必须有原块映射；新 prose 可以承载获批解释，但不能借此增加未登记公式、引用或数值。新增 display、交换 display/fence 相对顺序、拆分 display 与符号表均没有例外通道。`explanatoryMath` 中的数值随该公式精确放行；其他新增事实数值必须走独立 errata/设计变更，不得私加 ledger 键绕过。

示例（仅展示字段，不是任何真实章节的完整 map）：

```json
{
  "version": 1,
  "chapter": "inference/04-scheduling-and-batching/01-continuous-batching.md",
  "moves": [
    {"old": "1:2", "new": "1:3", "type": "move-within-section", "defaultVisibility": "visible"},
    {"old": "1:3", "new": "1:2", "type": "move-within-section", "defaultVisibility": "visible"}
  ],
  "explanatoryMath": ["$x + 1$"],
  "caveats": [
    {"id": "pure-decode", "classification": "correctness-premise", "text": "增益结论只在纯 decode 等前提下成立。"}
  ]
}
```

## 机器门与人工审查边界

机器门证明上述代数没有被破坏，不判断 prose 改写是否仍表达原 claim，也不代替移动后的上下文重读、workload 绑定、独立重算或一手证据复核。`上文/下文/前式/如下`、display 与符号表语境、正确性 caveat 的渲染可见性仍由章节 reviewer 和后续 HTML/浏览器门验收。
