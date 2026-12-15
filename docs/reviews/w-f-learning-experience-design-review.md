# W-F 学习体验与解释型图系统设计审查记录

- 日期：2026-12-14
- 设计稿：`docs/superpowers/specs/2026-12-14-learning-experience-redesign-design.md`（按仓库约定为本地 spec，`.gitignore` 排除）
- 状态：三路独立首轮及教学/工程聚焦复审均已闭环；V2.1 定稿待用户批准。
- 范围：设计审查，不是正文或代码实现审查；未授权批量改写。

## 基线核实

1. 抽查正文：models 2.3、inference 4.1、gpu 6.3、cluster 4.2；核对首屏与注册图实拍。
2. 运行 `npm --prefix site run build:content` 成功；生成章节计数 models 51 / training 39 / inference 37 / gpu 41 / cluster 35，共 203 章。
3. 对生成章节中的 `<figure class="fig` 计数：models 302 / training 167 / inference 218 / gpu 209 / cluster 196，共 **1092 张，平均 5.38 张/章**。
4. 核对 `Chapter.astro`、`build-content.mjs`、`metadata.mjs`、`rewrite-gate.py`、图样式、锚点测试和 `qa-shots.mjs`，确认 metadata 三格、bare fence 序号、afterHeading 与现有 QA 约束。

## 独立审查分工

- Builder-check：只问会妨碍实施计划且答案会改变计划的问题。
- 教学对抗审查：攻击“更引人入胜”的有效性、新模板腔与正确性信息被隐藏的风险。
- 工程/准确性对抗审查：攻击零丢失保证、Astro 静态实现、回退、可访问性与工作量可行性。

## Findings 与裁定

### 教学对抗审查（已返回；controller 已核源文/代码）

| ID | 级别 | 已核实的问题 | 裁定与要求的修订 | 状态 |
| --- | --- | --- | --- | --- |
| T-S1-1 | S1 | 设计 §6.3.A 把两套 workload 合并：R1–R4+R5@iter3 时间线的 static η=17/32=53.1%；η=960/4096=23.4% 属于另一组 8 条同时到达、输出 7×64+512 的请求。现注册图 `staticVsContinuous` 也以“同一批请求”把两种数据放进一张图。 | 接受。两套 workload 显式分名、分图/分面板；stepper 只承载 mini timeline，23.4% 用聚合视图；默认值 golden test。现图混排列为 W-F0 先行事实修正，独立 errata，不夹带在文风 diff。 | 复审 CLOSED |
| T-S2-1 | S2 | §3/§6 承诺认知重排，§9 却冻结全部 inline/display 公式顺序；符号块无法移动，可能退化为 W-E+折叠。 | 接受问题，但不采用“含 inline math 一律禁移”的过度限制。改为 display/fence/heading 锚段模型：段内 prose block（含 inline math）可整体重排；inline 公式原文 multiset 守恒、块内顺序不变，display/fence 不跨越；所有 move 入 ledger。 | 复审 CLOSED |
| T-S2-2 | S2 | reader 测试未指定媒介；读源 Markdown 会使折叠可见性测试失效，通用问题可被模型先验回答。 | 接受。默认折叠的渲染页为测试媒介，图-only 用截图；caveat 用 Playwright 默认可见性断言；问题必须章节特定且可由文中证据判分，记录模型先验局限。 | 复审 CLOSED |
| T-S2-3 | S2 | `SearchBox.astro:121-146` 结果仅链接 `d.url`，折叠文本被索引后，跳转不会自动展开目标。 | 接受。搜索链接携带查询上下文，章节页揭示匹配 details 并滚动到目标；无法可靠匹配时给可见提示而非静默失败。新增“折叠区唯一词→搜索→跳转→目标可见”QA。 | 复审 CLOSED |
| T-S2-4 | S2 | “正确性 caveat 禁折叠”缺全量清单与默认可见断言，短 ledger + 抽查一条不足。 | 接受。每章建立全量 caveat inventory（所有坑/提点/说明及假设/理想化/限制），逐项标 correctness-premise/audit；正确性项默认可见由机械断言保证。 | 复审 CLOSED |
| T-S2-5 | S2 | 四种章级固定序列会制造四种新模板，cluster 4.2 实为拓扑+放置+数据流+局部选型混合章。 | 接受。改为节级认知工具，可混用；cluster 4.2 按混合章处理。W-F2/W-F3 加跨章多样性审查，比较开场与段落骨架而非只逐章自评。 | 复审 CLOSED |

S3 一并修订：1092 是全量渲染图基线；class 级复核为 **1091 张注册图 + 1 张 training bare-fence 自动图**，figure map 两者都登记但采用不同锚；gpu 6.3 的 S/P/O 物理对象图放在 §2 定义之后；生产/排障示例收窄到适用章；新增解释性 inline math 走显式审查例外，不与原公式零变更混为一谈。

已验证无需按 reviewer 另行修改的点：1092 计数、43 图 50 处债务、FA2 默认 64 KB/252 regs/余 3 与 192→364 regs、静态导入选择、无 JS/reduced-motion 作为验收主路径均与代码和重算一致。

### Builder-check（已返回）

| ID | 已核实的问题 | 裁定与要求的修订 | 状态 |
| --- | --- | --- | --- |
| B-Q1 | 公式顺序冻结与认知重排冲突；inline 新解释没有例外通道；inference 的“先图后式”在现有 afterHeading/fence 锚下不可直接实现。 | 采用“稳定序列 + 可移动块”规则：display 公式内容/编号/相对顺序守恒，fence 内容/相对顺序守恒，inline 原文 multiset 守恒；同节内 prose/display/fence 可作为登记块调整相对位置，不能交换两个 display 或两个 fence 的相对顺序。新增解释性 inline math 必须登记审查。需要精确落在引言后的新 hero 使用唯一 `<!-- fig:id -->` 源标记及匹配/孤儿负例，不依赖段落序号。 | 复审 CLOSED |
| B-Q2 | §5/§13 看似全书切换 metadata，§2 又承诺老章默认不变；共享 `Chapter.astro` 当前无 per-chapter flag。 | 选择**共享 metadata 呈现一次全站 UI 切换、统一回退**；正文与 figure presentation 仍按章 opt-in。W-F0 记录全 203 章几何基线，严格“首屏两句正文”作为迁移章验收；全站另跑无溢出、details 可访问、搜索/打印回归，避免双重渲染路径和 203 个开关。 | 复审 CLOSED |

### 工程/准确性对抗审查（已返回）

工程 reviewer 独立复现了 T-S1-1，不再重复计为第二个独立问题；其余 findings 如下。

| ID | 级别 | 已核实的问题 | 裁定与要求的修订 | 状态 |
| --- | --- | --- | --- | --- |
| E-S2-1 | S2 | 当前是 `.md` 而非 MDX，build-content 在 Markdown 中注入 raw HTML；无法在章节锚点实例化 per-figure Astro 组件。 | 接受。改为 build-time HTML emitter + Chapter 级 processed/bundled script 事件委托；不拆 Markdown、不引入 MDX。 | 复审 CLOSED |
| E-S2-2 | S2 | 公式/引用计数与全文顺序冻结同去重、移动冲突；所有 references 目标相同，引用身份在 link text。 | 接受。明确守恒代数：原 display 内容/编号/相对顺序、fence 相对顺序不变；inline 原文 multiset；prose 可去重，公式/引用不得借去重删除，新增走审查例外。引用检查含 link text 与 arXiv/repo 身份。 | 复审 CLOSED |
| E-S2-3 | S2 | 旧门以 HEAD 为基线，多提交后丢失首版错误会被洗白；self-vs-self 绿不能证明跨提交守恒。 | 接受。W-F0 固定原始 SHA，所有后续检查显式 `--base <sha>`；self-check 只测误报，负例在临时 fixture 中证明跨提交仍能检出。 | 复审 CLOSED |
| E-S2-4 | S2 | source-only 对 replacesBlock 会触发 ASCII fallback 和新锚，不是简单“不展示”。 | 接受并简化：W-F 删除 source-only 类别，只保留 hero/support/reference；所有注册图至少以折叠形式可访问，禁止在 W-F 隐式 suppress/fallback。 | 复审 CLOSED |
| E-S2-5 | S2 | 共享 Chapter 首屏改造与逐章 opt-in/回退承诺冲突。 | 确认冲突；不采用 reviewer 建议的双渲染路径。修订目标为“metadata 呈现一次全站 UI 切换并统一回退；正文与图展示按章 opt-in”，与 B-Q2 一致。 | 复审 CLOSED |
| E-S2-6 | S2 | 新移动纵向 SVG 会被 legacy `.fig-svg{min-width:640px}` 强制放大并横滚；当前移动本来就不是整页微缩。 | 接受。新 learning figure 使用独立 class + scoped responsive override；新 hero 移动禁止横滚，support/reference 可保留 legacy 横滚并登记债务。有效字号按实际 scale 测量。 | 复审 CLOSED |

S3 修订项：

- metadata dossier 在 `article[data-pagefind-body]` 外，原“转 details 后即可索引”不成立；新版把前置/锚点 details 移到 article 顶部，hook 仍在章头。
- 打印不假定 `display:block` 足够；W-F0 实测 `::details-content` 与 beforeprint/afterprint 回退，Safari/Firefox 未实测前不得声称无 JS 全浏览器等价。
- 有效字号按 `font-size × renderedScale` 计算；新 hero 禁用 `textLength/lengthAdjust` 压缩，旧图小字登记为存量债务。
- 试点交互采用**原注册项就地扩展**：保留 `svg` 为唯一静态渲染字段，新增 `learning` 可选对象，禁止新旧同锚并排；`learning.steps/values` 必须由共享 compute 生成并做 golden test。
- afterHeading 正/负例测试已存在，不重复声称新增；补 replacesBlock 直接映射测试和新 fig marker 唯一性/孤儿测试。
- qa-shots 目前只拍 reduced-motion，新增正常动效与交互状态检查。

## 教学聚焦复审（V2，已返回）

原 T-S1-1、T-S2-1、T-S2-2、T-S2-3、T-S2-4、T-S2-5 全部 **CLOSED**；专项确认同节块移动可实现两个试点且不破坏门禁，17/32 与 23.4% 已被结构性隔离，全量 caveat 机制可执行。V2 未引入新的 S1/S2。

四项 S3 说明将在定稿补入：

1. display 与紧随的符号表作为一个移动单元，语境检查包含符号表邻接；
2. `duplicate-of` 仅限不含公式、引用、fence 的纯 prose 块；
3. 每个 correctness-premise 在生成 HTML 中有稳定 `data-caveat-id`；
4. aggregate 的 64/512 摘要为静态图，不增加第二个 inference 交互。

## 工程聚焦复审（V2，已返回）

原 E-S2-1..E-S2-6 全部 **CLOSED**，相关 S3 也关闭；V2 未引入新的 S1/S2。专项结论：

- build-time emitter + Chapter bundled static import 可用于当前普通 Markdown 管线；
- inference §1 移动 fence-0 到式 (1) 前，display 相对顺序与 fence blockIndex 均保持；
- metadata 全站 UI 切换与正文/图逐章 opt-in 的双轨边界一致；
- 实测 scoped responsive 覆盖在 390px 下无横向滚动，legacy 行为不受影响；
- 固定 SHA、搜索揭示、打印矩阵、自动图覆盖、共享 compute golden test 均形成可执行要求。

五项残留 S3 已并入 V2.1：figure hydration 与全页脚本职责区分；旧 HEAD 门假通过风险显式化；自动图 blockIndex 与 DOM figNo 双键映射；桌面/移动 SVG 双预渲染保证无 JS 正确布局；`svg` 字段兼容不等于冻结函数体，重复机制旧图须降 reference。

## Controller 补充核验

- mini timeline：`(2+4+3+8)/(4×8)=17/32=0.53125`；aggregate：`960/4096=0.234375`、`1/η≈4.2667`。
- FA2 默认：`(128+2×64)×128×2=65536 B=64 KB`；寄存器 `192+32+28=252`，余 3。`T_M=192` 时 shared 为 80 KB，寄存器为 `288+48+28=364`。
- 生成图 class 复核：1091 张 `fig-sig` 注册图 + 1 张自动图；自动图位置与工程 reviewer 独立结果一致。
- V2 全文检索确认：无遗留的 per-figure Astro 组件方案、无 source-only 展示类别、无全文 inline 顺序冻结；`git diff --check` 通过。

## V2 修订摘要

设计稿已整体升级为 V2，主要变化：

1. continuous batching 两套 workload 分名、分图、分计算；现图混排列 W-F0 独立 errata。
2. 以同节块移动代数替代“全文 inline 顺序冻结”：display/fence 保持各自相对顺序，inline 原文 multiset；允许登记后的同节重排与解释性 inline 新增。
3. 新 hero 使用唯一 `<!-- fig:id -->` 源标记，避免 afterHeading 抢占引言位置或段落序号漂移。
4. 删除 source-only；老图至少以 reference 折叠可访问，注册升级就地完成，`svg` 保持唯一静态入口。
5. metadata 呈现确定为独立全站 UI 变更、统一回退，前置/锚点移入 Pagefind body；正文/图按章 opt-in。
6. Astro 实现确定为 build-time HTML emitter + Chapter bundled static import，不引入 MDX。
7. 固定 `WF_BASE_SHA`，增加全量 block map、全量 caveat inventory 和默认可见机械断言。
8. 增加搜索折叠命中揭示、打印浏览器矩阵、正常动效、replacesBlock/marker、响应式有效字号与共享 compute golden test。
9. 四种整章模板改为节级认知工具，增加 W-F2/W-F3 跨章多样性审查。

## 最终结论

**设计审查闭环，V2.1 可以提交用户批准；未授权开始实现。**

- 首轮：教学 reviewer 提出 1 个 S1 + 5 个 S2，工程 reviewer 独立复现该 S1 并提出 6 个 S2，builder-check 提出 2 个会改变计划的问题；部分问题交叉，均在表内裁定。
- 聚焦复审：教学与工程原 reviewer 分别确认其全部 S1/S2 **CLOSED**，均未发现 V2 引入新的 S1/S2；builder-check 的公式守恒与全站/逐章边界已由 V2 明文解决并被两路专项复核。
- 收尾：教学 4 项、工程 5 项非阻塞 S3 已全部纳入 V2.1，包括符号表随 display 移动、纯 prose 去重边界、稳定 caveat DOM 锚、静态 aggregate、旧 HEAD 门假通过警示、自动图双键和无 JS 双预渲染。
- 核验边界：设计阶段的算术、注册图计数、代码路径和 responsive CSS 有实证；Astro initializer、Pagefind 折叠命中、Firefox/WebKit 打印和全 203 章首屏几何仍须在 W-F0 实测，设计已把它们列为硬门，未冒充已验证事实。
- 工作区：未修改任何教材正文、站点实现或图模块；设计 spec 按仓库约定位于 gitignored `docs/superpowers/`，本审查记录为新增未跟踪文件；未提交、未推送。

用户批准后，下一步仅进入实现计划。实施顺序首先是固定基线与先行修正 continuous batching 图文 workload 混排，然后才是共享 metadata UI 和两个试点。

待修订与复审完成后填写。
