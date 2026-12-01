# R2 试点验收包：gpu 2.2 缓存层级（渲染页 before/after 供用户判）

- 日期：2026-12-01（验证复跑于 2026-11-30 23:50，见 `/tmp/qa-r2-task7.log`）
- 分支：readability-r2，HEAD=`40e3ecd`
- 材料来源：Task 5 改稿 `ada1d14`（`gpu/02-memory-hierarchy/02-cache-hierarchy.md`）+ 对照文档 `docs/reviews/r2-pilot-cache-hierarchy-before-after.md`；Task 6 图注去黑话 `40e3ecd`（`site/scripts/lib/figures/gpu-p02.mjs` 三函数 6 处 caption）；本任务复跑全部门/QA + 补拍渲染页 before/after 截图。
- **验收判题（用户读渲染页判）**：像 CS:APP / 阿里云文档、读得下去、能学到东西。
- **判定规则**：验收通过 → 另起按维度铺开计划（spec §9 顺序 gpu/cluster/inference → models/training）；不通过 → 回 spec §3/§5 调整，**不铺开**。

---

## 0. 怎么读渲染页（一站式入口）

1. **直接看截图**（本包 §1 表，before/after 同机位同规格）：首屏看 metadata 三格与 §1 开场，mid 看公式走读，end 看总结/练习，fig-0/1/2 看三张注册图图注，full 为整页长图。
2. **看 live 页**：`cd site && npm run dev`（dev 先跑 build:content），浏览器开
   `http://localhost:4321/ai-infra-primer/gpu/02-memory-hierarchy/02-cache-hierarchy/`。
   或静态产物：`cd site && npm run build && npx astro preview --port 4321`，同 URL。
3. **看 before live 页（可选）**：`git worktree add --detach /tmp/r2-before f8b60e3`，克隆 node_modules（`cp -Rc site/node_modules /tmp/r2-before/site/node_modules`），在 worktree 内 `npm run build:content && npx astro build && npx astro preview --port 4322`，开 `http://localhost:4322/ai-infra-primer/gpu/02-memory-hierarchy/02-cache-hierarchy/`；用完 `git worktree remove --force /tmp/r2-before`。本包 before 截图即此法产出（worktree 已清理）。
4. 截图与 fig 产物均在 `site/qa/`（**gitignored 本地产物，不入库**）；再生命令见附录 A。

---

## 1. 渲染页 before/after 截图（正文 + 图注）

### 1.1 qa-shots 全量样页（真实产出路径）

`npm run qa` 的 qa-shots 阶段写至 **`site/qa/`**（`site/scripts/qa-shots.mjs` 的 `OUT = <site>/qa`），命名 `{desktop,mobile}-<样页名>.png`（章节页另加 `-mid`/`-end`）。本次 **57 样页 × 桌面/移动 = 114 张全 ok**，如 `site/qa/desktop-gpu.png`、`site/qa/mobile-gpu.png`、`site/qa/desktop-gpu-ch-roofline.png`（2.4 邻章，公式/表密对照）。**试点章 2.2 不在 qa-shots PAGES 表内**，故另补试点专拍（§1.2），并补测溢出/交叠/控制台（§3）。

### 1.2 试点章专拍（before = f8b60e3 渲染，after = HEAD 渲染）

同规格 qa-shots：桌面 1440×900 @1.5x、移动 390×844 @2x、reducedMotion=reduce。

| 机位 | before | after |
| --- | --- | --- |
| 桌面首屏（metadata 三格 + §1 开场） | `site/qa/pilot-r2-before-desktop-top.png` | `site/qa/pilot-r2-after-desktop-top.png` |
| 桌面中部（40% 滚动，公式/表区） | `site/qa/pilot-r2-before-desktop-mid.png` | `site/qa/pilot-r2-after-desktop-mid.png` |
| 桌面末尾（总结/练习/参考/pager） | `site/qa/pilot-r2-before-desktop-end.png` | `site/qa/pilot-r2-after-desktop-end.png` |
| 桌面整页长图 | `site/qa/pilot-r2-before-desktop-full.png` | `site/qa/pilot-r2-after-desktop-full.png` |
| 移动首屏 | `site/qa/pilot-r2-before-mobile-top.png` | `site/qa/pilot-r2-after-mobile-top.png` |
| 注册图 1 cacheHierarchy 元素 | `site/qa/pilot-r2-before-fig-0.png` | `site/qa/pilot-r2-after-fig-0.png` |
| 注册图 2 amat 元素 | `site/qa/pilot-r2-before-fig-1.png` | `site/qa/pilot-r2-after-fig-1.png` |
| 注册图 3 lineSector 元素 | `site/qa/pilot-r2-before-fig-2.png` | `site/qa/pilot-r2-after-fig-2.png` |

**看图判点**：
- 首屏 before：定位格＝考点枚举墙（「本章交付……延迟账……缓存口径……有效带宽账……」）、前置格含「下游 2.3/2.4/3.2/4.1/7.1/7.3」枚举、§1 标题为论断式「1. 40.7 对 478.8 个周期：命中决定延迟」、字数徽章 3,577 字。
- 首屏 after：定位格＝一句设问 hook、前置格收敛（无下游枚举）、§1 标题「1. 命中哪一层，决定一条 load 等多久」+ 思想实验开场、右栏 TOC 全为设问/描述式标题、字数徽章 3,932 字。
- fig-2（lineSector）after 图注：「η = 128/128 = 1（**即 1.4 的** s_warp = 4）」「**注意：**流量按 line 数或地址跨度算会高估散乱流量 4×……」「**sector 粒度**也解释 1.4 式 (2)……」（before 同处为 recap 1.4 / 坑： / sector 口径）。
- fig-0/fig-1 after 图注：「均按每 SM 计算」「kernel 优化的主线」「按 load-to-use 计」（before 为 per-SM 同口径 / kernel 主线 / load-to-use 口径）。

### 1.3 fig-check 模块级产物（after，本任务重拍）

`site/qa/figs-gpu-p02/fig-0.png … fig-7.png` + `site/qa/figs-gpu-p02/index.html`（`node scripts/fig-check.mjs gpu-p02`，8 张）。试点三图＝fig-1/2/3；fig-0 属 2.1、fig-4/5 属 2.3、fig-6/7 属 2.4（范围外）。

### 1.4 渲染文本交叉核（dist HTML grep，本任务）

after 页（`site/dist/gpu/02-memory-hierarchy/02-cache-hierarchy/index.html`）：6 新串各 ≥1（均按每 SM 计算 / kernel 优化的主线 / 按 load-to-use 计 / 即 1.4 的 / sector 粒度 / 注意：流量按 line 数），退役串各 0（per-SM 同口径 / kernel 主线 / load-to-use 口径 / recap 1.4 / sector 口径 / 章脊锁定 / 表外不再换）；新 §1 标题与总结 prose 首段各 ≥1。before 页（worktree dist）旧串各 ≥1。**渲染页确含改后文案，非仅源文件改动。**

---

## 2. §1 / 总结 / metadata 文本 before/after（引 Task 5 文档）

全文并列见 `docs/reviews/r2-pilot-cache-hierarchy-before-after.md` §1（metadata）、§2（§1 全节）、§3（总结）。此处摘关键对照：

**metadata 第 1 格**（三格管道结构保留：单行、恰好 3 竖线、「前置：」「锚点」前缀 intact）
- Before：「同一条 global load，为什么 L1 命中 40.7 个周期就回数据，miss 到 HBM 却要 478.8 个周期？本章交付缓存层级的延迟账（命中率加权 AMAT，实测 [B] 口径）、L1/shared 统一的缓存口径（line 128 B / sector 32 B）与 sector 有效带宽账、L2 两分区（H100 50 MB，partitioned crossbar）与跨分区访问、L2 persistence（cudaAccessPolicyWindow）、一致性模型（片内 L2 一致、跨 GPU 非一致、Blackwell 双 die NV-HBI 例外）与常量/纹理缓存路径」
- After：「同一条 global load，为什么命中 L1 只要 40.7 个周期、一路 miss 到 HBM 却要 478.8 个周期？本章从这个问题出发，讲清缓存层级如何决定访存的延迟与有效带宽」
- 第 2 格删「下游」枚举（目标在章末边界句与各节就地注仍各 ≥1 次）；第 3 格 7 条引用 + arXiv + 证据等级 + 核实日期一字未动。

**§1 开场**
- Before：「同一条 global load，L1 命中与 miss 到 HBM 的实测延迟差 11.8 倍（40.7 对 478.8 cycles，……[B]）。硬件不区分「重要的数据」——每条访问的延迟由它命中哪一层决定。」后接「本章口径（章脊锁定）」「实测口径声明（沿 1.4）」「符号声明」「边界声明」四块集中声明。
- After：「先做一个思想实验：让 SM 发出一条 global load，读一个整数。如果它恰好已在 L1 里，40.7 个周期后数据就回到寄存器；如果一路 miss 到 HBM，要等 478.8 个周期。同一条指令，延迟差 11.8 倍（H800 微基准实测，[Luo et al., 2024]，arXiv:2402.13499，Table IV，[B]）。」接直觉段（硬件不知道哪个数据重要，只按层级往下找，每下一层延迟跳一档）→ 本章三问 → 一段平实数据来源说明；四块声明拆散就地交代。

**总结**
- Before：纯表格（11 行论断×公式×回指），无 prose 收束。
- After：三段 prose 综合先行，首段＝「本章的心智模型是一座存储金字塔：越往上越快、越小，越往下越慢、越大。硬件不知道哪个数据重要，只按层级往下找，一条 load 的延迟因此由命中哪一层决定。平均延迟是三类互斥命中概率对各层全程延迟的凸组合（式 (1)），介于最快与最慢层之间，随命中率提高单调下降；命中率也压低 HBM 流量——到达 HBM 的请求比例就是两级都 miss 的概率。」二段＝粒度与结构主线，三段＝归结到 kernel 优化主线；原表保留为查阅辅助（公式/数值/回指零改动）。

**节标题**（号锚保留，非锚定文本解冻）：§1 命中哪一层，决定一条 load 等多久 / §2 一条 load 要走多远：层级路径与平均延迟 / §3 缓存按什么粒度搬数据：128 B 的 line 与 32 B 的 sector / §4 50 MB 的 L2 为什么不是一整块 / §5 让热数据留在 L2：access policy window / §6 SM 0 写的数据，SM 1 能看到吗：一致性四层 / §7 两条旁路：常量缓存与纹理/只读缓存。

---

## 3. 验证结果（本任务于 HEAD=40e3ecd 复跑）

| 检查 | 命令 | 结果 |
| --- | --- | --- |
| R2 门 | `python3 scripts/rewrite-gate.py gpu/02-memory-hierarchy/02-cache-hierarchy.md` | **GATE OK**，exit 0，无 flag |
| lint | `bash scripts/lint-chapter.sh gpu/02-memory-hierarchy/02-cache-hierarchy.md` | **LINT OK**，exit 0 |
| build:content | `cd site && npm run build:content` | 无错；models 51 / training 39 / inference 37 / gpu 41 / cluster 35 = **203 章 / 49 Part** |
| 测试 | `cd site && npm test` | **29/29 pass, 0 fail**（figure-anchors 两条 + metadata 三格断言 PASS） |
| 全量 QA | `cd site && npm run qa` | **QA_EXIT=0**，四阶段全绿（下表） |
| fig-check | `node scripts/fig-check.mjs gpu-p02` + `node site/qa/figqa-r2-p02.mjs gpu-p02` | 8 张重拍；**三目标图实测出框 0**（详下） |
| 试点页补测 | `node site/qa/pilot-page-shots.mjs <BASE> <before\|after>` | 桌面/移动横向溢出 0、栏间交叠 0、控制台错误 0（before 同） |

`npm run qa` 四阶段（`/tmp/qa-r2-task7.log`）：
1. build：`265 page(s) built in 25.61s` + `Complete!`
2. pagefind：`Indexed 1 language / 203 pages / 135150 words`
3. check-links：`265 页 / 8645 个站内引用` → `OK`
4. qa-shots：57 样页 × 桌面/移动全 ok（无横向溢出/控制台错误/栏间交叠）+ `og.png 已生成` + `全部通过`

**fig-check 双口径**（口径 B＝Playwright 实测 getBBox vs viewBox ±0.5px 双轴，为权威口径）：
- 口径 B：**fig-1(cacheHierarchy) / fig-2(amat) / fig-3(lineSector) 全部 text 元素出框 = 0**。唯一实测出框为范围外 fig-6(boundFlow，2.4 章图)「式 (7)…」0.9px（先存）。
- 口径 A（静态粗估，保守上界）：fig-1=0.0、fig-2=0.0、fig-3=4.8——4.8 全部来自**未改动**顶帽「line 128 B = 4 × sector 32 B…」（低于该工具 12px WARN 阈，实测余量 119px）；6 处改词各自贡献 0。
- **模块级静态 worstTextOver=32.0 ≠ 0 为先存、范围外残值**（fig-7 rooflineMeasured，2.4 章图），**非试点缺陷**（controller 裁定）。验收以「三目标图实测出框 0 / 改词零新增出框」为准，不以模块级静态值为门。

---

## 4. 守恒清单（内容零改动；对照 f8b60e3，机械门 + 人工核）

| 锁项 | Before | After | 结论 |
| --- | --- | --- | --- |
| display `$$` 块数 + 内容 | 3 | 3 | 逐字相同 |
| 公式编号序列 `\qquad (N)` | (1)(2)(3) | (1)(2)(3) | 顺序不变 |
| 行内 `$...$` 数 + multiset | 103 | 103 | multiset 逐字相同（仅 relocated 到首次用到处） |
| 围栏块数/语言/内容 | 3 / bare,bare,cuda | 3 / bare,bare,cuda | byte-identical（场景图序号映射不动） |
| 节号结构（层级+编号+数量+顺序） | ## 1–7 + 总结/练习/参考 | 同 | 守恒；§2 号锚 `/^## 2\. /` 仍匹配 |
| distinct 十进制 token 集合 | 48 | 48 | 零丢失、零新增 |
| `§N` / `式 (N)` 目标集合 | 10 | 10 | 零丢失、零新增 |
| arXiv ID 集合 | 2402.13499 / 2507.10789 | 同 | 守恒 |
| `../references.md` 引用链接数 | 25 | 25 | 守恒 |
| 证据等级 [C]（fence-stripped） | 21 | 21 | 守恒 |
| 证据等级 [B]（fence-stripped） | 13 | 12 | 见下说明，**非内容丢失** |
| metadata 三格结构 | 3 格 / 前置： / 锚点 | 同 | 单行、恰好 3 竖线、前缀 intact |
| H1 | # 2.2 缓存层级（Cache Hierarchy） | 同 | 守恒 |

**[B] 13→12 说明**：唯一减少的 [B] 是旧 metadata 定位格枚举「命中率加权 AMAT，实测 [B] 口径」里的重复标注，随定位格收敛为一句 hook 而去重（spec §5.1 允许考点枚举压缩）。**正文 [B] 10→10、正文 [C] 16→16 不变**（本任务剥 metadata 行与围栏后对 f8b60e3/HEAD 重新计数核实）；AMAT 实测 [B] 出处在 §1/§2/参考 Luo 条目完整保留。

数值事实语境抽查（40.7/478.8/263.0/29.0、3352/419 GB/s、126 MB/2.52×、0.625、11.8 倍/64%/12.5%、实例表 cycles+ns、练习校验值 370.9/−330.2/4.49、V1.04、1830 MHz、章号引用 1.1–7.3）全部 ≥1 次且语境不变——详见 Task 5 文档 §5。

---

## 5. CJK 字数变化

**3577 → 3932（+355，+9.9%）**，落在 spec ±10% 目标内；R2 门无 CJK flag（骤降 >20% / 增长 >15% 才 flag）。交叉核：渲染页字数徽章 3,577 字 → 3,932 字（§1.2 首屏截图）。
- 增长来源＝prose 总结综合（原稿无）+ §1 思想实验直觉展开 + 各节设问开场。
- 腾出空间＝拆四块声明脚手架 + 退役黑话（口径 30→0、账 20→0、recap 9→0）+ 降交叉引用饱和（「归 X」18→1）。
- 未加新主题/净内容；公式/数值/练习/参考全保留（§4）。

---

## 6. 对照 spec §10 反目标自查

| 反目标项（spec §10） | 自查结果 | 证据 |
| --- | --- | --- |
| 黑话未退役 | 已退役：口径 30→0、账 20→0、recap 9→0、章脊锁定 1→0、表外不再换 1→0；图注 6 处（Task 6） | 源文件计数 + 渲染页 grep 退役串各 0（§1.4） |
| 声明脚手架未拆 | 已拆：四块开场声明 → 就地交代 + 章末一句边界；符号首次用到时定义 | §2 对照 + Task 5 文档 §2 |
| xref 仍饱和 | 已降：「归 X」deflection 18→1（正文 18→0）、章号引用 60→49、正文 ref 密度 2.4→2.2 /100 CJK；前置就地补一句 | Task 5 报告 §4 |
| 总结仍纯表 | 三段 prose 综合先行，表降为查阅辅助 | §2 总结对照 + after-desktop-end/full 截图 |
| 图注未教材化（§13 Q5 纳入） | 6 处 caption 去黑话，坐标/构图/注册表/锚点零改动，实测出框 0 | §1.2 fig 截图 + §3 fig-check |
| 内容零变更 / 不加新主题 / 不动围栏 / metadata 三格 / H1 | 全守恒 | §4 清单 |
| 营销式友好 / 禁令词 | 无；教材作者语气（设问/思想实验/「你」/数值走读），lint 通过 | §3 LINT OK |

**结论**：机械门全过之外，行文已非 spec 腔——开场是思想实验而非元数据墙+声明块，符合 CS:APP / 阿里云文档靶子。**最终判定权在用户读渲染页**（§0 入口 + §7 判点）。

---

## 7. 验收判点（供用户）

按序读 after 渲染页：① 首屏 hook 与 §1 思想实验（是否「读得下去」）；② §2 式 (1) 推导走读 + 实例表代入（是否「能学到东西」）；③ §3 两模式对照与坑 callout；④ 总结三段 prose（是否有收束的心智模型）；⑤ 三张图图注（是否教材语气、无黑话）。对照 before 同机位截图判反差。
- **通过** → 另起按维度铺开计划；**不通过** → 回 spec §3/§5 调整，不铺开。

---

## 附录 A：产物再生命令

```bash
# after 截图 + fig 产物（当前 HEAD）
cd site && npm run build && npx astro preview --port 4321 &   # 或 npm run dev
node site/qa/pilot-page-shots.mjs http://localhost:4321/ai-infra-primer after
node scripts/fig-check.mjs gpu-p02 && node site/qa/figqa-r2-p02.mjs gpu-p02
# before 截图（f8b60e3 渲染）
git worktree add --detach /tmp/r2-before f8b60e3
cp -Rc site/node_modules /tmp/r2-before/site/node_modules
(cd /tmp/r2-before/site && npm run build:content && npx astro build && npx astro preview --port 4322 &)
node site/qa/pilot-page-shots.mjs http://localhost:4322/ai-infra-primer before
git worktree remove --force /tmp/r2-before
# 全量 QA
cd site && npm run qa
```

截图/fig/审计脚本均 `site/qa/`（gitignored）；`site/qa/pilot-page-shots.mjs` 与 `site/qa/figqa-r2-p02.mjs` 为本包随附再生脚本（Playwright 规格同 qa-shots）。