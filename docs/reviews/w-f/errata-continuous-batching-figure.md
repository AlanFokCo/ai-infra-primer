# Errata：continuous batching 图两套 workload 混排（W-F0 先行事实修正）

- 日期：2026-12-15
- 图注册项：`site/scripts/lib/figures/inference-part04.mjs` → `inference/04-scheduling-and-batching/01-continuous-batching#block-0`（`staticVsContinuous`，`replacesBlock: 0`）
- 触发 finding：`T-S1-1`（`docs/reviews/w-f-learning-experience-design-review.md`）
- 范围：只改解释性标签与可访问标签；不改 `replacesBlock`、几何、交互、Markdown、公式、数字或注册锚点。

## 问题

原图顶部写「同一批请求，两种调度」，把两套互不相干的 workload 混成一批：

1. **mini 机制时间线**：ASCII 重绘自 Orca Fig.1 结构（章 §1 第 39 行），R1–R4 输出长度 2 / 4 / 3 / 8，R5 在 iter3 到达，共 4 行 × 8 iteration。
2. **聚合利用率示例**：章首教学 workload（章 §1 第 3 行），8 条请求同时到达，输出为 7 条 64 token + 1 条 512 token。

两者请求数、长度分布、到达方式都不同；把 `η = 960/4096` 直接安在 R1–R5 时间线上是事实错误。

## 源证据

- 章 §1 第 3 行：「8 条请求同时进 batch，输出长度是 7 条 64 token 加 1 条 512 token（教学 workload，全章例题复用）」。
- 章 §1 第 25 行：「$\sum T_{o,i}$ = 7 × 64 + 512 = 960，$B \max T_{o,i}$ = 8 × 512 = 4096，$\eta$ = 960 / 4096 ≈ 23.4%」。
- 章 §1 第 39–57 行：时间线 ASCII「重绘自 Orca Fig.1 的示意结构……R1–R4 为四条请求……R5 ↓iter3 到达」；图中不含 960/4096 的聚合统计。
- 章 §1 第 39 行前的 padding 计算：「7 条 prompt 512 token 加 1 条 2048 token，补齐后算 8 × 2048 = 16384 token，有用仅 5632，浪费 10752 token（65.6%）」。
- 章 §4 第 162 行：static 512 步 × 5.13 ms ≈ 2.62 s；continuous 120 步 × 5.13 ms ≈ 0.62 s；增益 4.27 = 1/0.234。

## 独立算术（controller 复核口径）

| 量 | 计算 | 结果 |
| --- | --- | --- |
| mini 时间线 static 有用格 | 2 + 4 + 3 + 8 | 17 |
| mini 时间线 static 总格 | 4 行 × 8 iteration | 32 |
| mini 时间线 static η（仅本 errata 记录，不进生产图） | 17 / 32 | 0.53125 = 53.1% |
| 聚合示例有用 token | 7 × 64 + 512 = 448 + 512 | 960 |
| 聚合示例 slot-步容量 | 8 × 512 | 4096 |
| 聚合示例 η | 960 / 4096 | 0.234375 ≈ 23.4% |
| 空转 slot-步 | 4096 − 960 | 3136 |
| 吞吐增益 | 1 / 0.234375 | 4.2667 ≈ 4.27× |
| continuous 饱和步数 | 960 有用 token / 8 slot | 120 步 |
| padding 有用 token | 7 × 512 + 1 × 2048 = 3584 + 2048 | 5632 |
| padding 补齐总量 | 8 × 2048 | 16384 |
| padding 浪费 | 16384 − 5632 | 10752（65.625%） |

结论：`17/32` 只属于 mini 时间线，`960/4096` 只属于另一组 8 条同时到达请求；两者不可共用「同一批请求」叙述。

## 本次修正

1. 顶注改为「机制示意（mini 时间线）：R1–R4 与 iter3 到达的 R5……」，明确上图只是机制示意。
2. 底部利用率面板改名为「聚合示例（另一组 8 条请求）」；workload 行改为「另一组 8 条请求（同时到达）：输出 7×64 + 512」。
3. 为 mini 时间线与聚合面板各加一个 `<g role="group">` 分组标签，两者文本不同；外层 `scene` aria-label 同步说明「下方是另一组 8 条请求的聚合示例」。
4. 生产图不写 `17/32`；不改任何数字、几何、动画、`replacesBlock:0` 或注册锚点。

## 可访问性限制（必读）

根 `<svg>` 带 `role="img"`，其 `aria-label` 会覆盖内部语义：两个 `<g role="group" aria-label>` 只是**标记层**分组名，屏幕阅读器实际只播报外层 `scene` aria-label。因此本 errata **不声称** per-panel 标签在 AT（辅助技术）层可达；当前两套 workload 的区分由外层 scene label 承担（「机制示意（mini 时间线）……下方是另一组 8 条请求的聚合示例」）。

`site/tests/figure-workloads.test.mjs` 只证明分组标记存在且文本不同，**不证明** AT 暴露。后续 inference 试点应去掉根 `role="img"`（把 `role`/`aria-label` 下放到面板）或把图拆成两个独立 SVG；在此之前保持本限制说明。

后续 inference 试点会把这幅 interim 图替换为 mini-only 设计；本 errata 不承担该重设计。

## 验证

```text
node --test site/tests/figure-workloads.test.mjs   → 2/2 pass
node --test site/tests/figure-workloads.test.mjs site/tests/figure-anchors.test.mjs → 4/4 pass
cd site && node scripts/fig-check.mjs inference-part04 → all figures render
```

`qa/figs-inference-part04/fig-0.png` 人工核对：上下两组标签可区分，几何与数字未变。