# 站点 Apple 式重构设计文档（2026-12-03）

依据：`apple-design-skill`（SKILL.md + references/hig/*，已读 always-load 集与 liquid-glass/materials/motion/dark-mode/branding/design-principles/cross-platform）。
目标：Awwwards / Webby / FWA 获奖品质——专业感、高级感、美观感；一眼看懂、看着舒服。
范围：site/ 全部 UI（令牌/基底/落地页/章节页/维度页/Part 页/文献页/搜索/404/OG/图标/全部插图）。
**内容锁**：五维度 203 章 markdown 源与 1091 张图的几何/文字/动画语义零改动；图只经构建期调色重映射换装。

## 设计论点（thesis）

把「公式级 AI 基础设施中文教程」做成 Apple 产品页式的工程知识读物：
内容层纸白/玄黑双外观 + 系统色浅染数据图，功能层 Liquid Glass 导航，
交互一律系统蓝，朱砂审定印只作品牌时刻。**签名元素 = 首页深色「推导标本」面板**——
attention 公式四拍逐式显影，全站唯一编排动效时刻（motion.md › Best practices：动效克制、有目的）。

## 令牌系统（tokens.css，对比度全部实算）

| 角色 | light | dark | 对比度（实算） |
| --- | --- | --- | --- |
| bg-primary / secondary / elevated | #ffffff / #f5f5f7 / #ffffff | #000000 / #161617 / #1d1d1f | — |
| label | #1d1d1f | #f5f5f7 | 16.83:1 / 19.29:1 |
| label-secondary | #515154 | #a1a1a6 | 7.91:1 / 8.16:1 |
| label-tertiary | #6e6e73 | #86868b | 5.07:1（gray 4.66）/ 5.80:1（elevated 4.65） |
| accent（按钮底） | #0071e3 | #0071e3 | 白字 4.70:1 |
| accent-link（文本链接） | #0066cc | #2997ff | 5.57:1 / 6.96:1 |
| seal-brand（内容层品牌） | #a83228 | #e0655a | 6.66:1 / 6.18:1 |
| grade A/B/C/W | #a83228 / #5856d6 / #b25000 / #6e6e73 | #e0655a / #7d7aff / #ff9f0a / #a1a1a6 | 全部 ≥ 4.5:1 |
| separator / soft | #d2d2d7 / #e8e8ed | #424245 / #323234 | — |

- 一色一义（color.md › Best practices）：蓝=交互；朱砂=审定/品牌/证据A；靛/橙/灰=证据B/C/W；图角色色=数据编码（attn红/norm绿/proj蓝/data灰/cache橙/op紫，Apple 系统色 7%/14%/48% mix 浅染，dark 16%/26%/70% mix）。
- 字体：系统 SF/苹方优先（-apple-system → PingFang SC），Noto Sans SC 400/500/600/700 兜底非 Apple 平台；mono = SF Mono → IBM Plex Mono。**衬线标题全部移除**（Apple 语汇为无衬线 + 字重/字号分层，typography.md › Conveying hierarchy）。正文 17px/1.85（HIG body 基准 + CJK 长读行高）。
- 圆角语义：控件 8 / 面板 12 / 卡片 18 / 主视觉 28 / 胶囊 980。
- 深色外观跟随系统（prefers-color-scheme），**无应用内开关**（dark-mode.md › Best practices）。
- prefers-contrast: more → 加深次级文字与分隔线；prefers-reduced-transparency → 玻璃退不透明；prefers-reduced-motion → 时长归零 + 静态终态。

## Liquid Glass 纪律（liquid-glass.md › Review checklist）

玻璃只出现在两处功能层：站点头（regular：blur 20px saturate 1.8 + 72% 白/黑底）与搜索浮层 dimming。
内容层（卡片/图/表格/正文）一律不透明。滚动边缘效果：内容滚到导航下方才显 hairline（.scrolled）。
颜色预算：每视图一个主按钮（蓝胶囊），导航/标签单色，品牌朱砂只在印章与证据徽章。

## 图系统换装（内容零改动）

- `figure-palette.mjs`：旧纸面 105 色 → `var(--fig-*)` 语义令牌；只触碰颜色属性上下文（fill/stroke/stop-color/flood-color/color + style），不动文本（Issue #491 类）与 url(#id)；幂等。
- 注入点：figure-kit `scene()` 输出 + build-content 三处注入 + fig-check/fig-preview（QA 工具同色）。
- 旧令牌名（--ink/--seal/--paper…）保留为别名 → 新语义值，图内 6000+ 处 var() 引用自动获得双外观。
- 数据流脉冲：朱砂 → 系统蓝渐变（--fig-pulse-a/b）；朱砂保留给 hot 格/seal 渐变卡/重点值（品牌强调）。
- 守卫测试：tests/figure-palette.test.mjs（1091 张图零残留、幂等、文本/引用不受伤）。

## 页面结构

- **落地页**：居中大标题「从 token 到 teraflops。」→ 蓝胶囊 CTA + 蓝链接副动作 → 深色推导标本（签名时刻，四拍 CSS delay 显影）→ specs 式账目条 → 灰底维度卡片（5 张，自绘 SF Symbols 风图标：cube/loop/bolt/cpu/server-rack）→ 分段控件（ARIA tabs，方向键循环，#parts-<dim> 深链）切 5 维度 Part 索引（渐进披露，layout.md › Visual hierarchy）→ 阅读路径图卡 → 写法 2×2 → Apple 式三栏小字 footer。
- **章节页**：三栏保留（macOS 侧栏式圆角选中片 Part 导航 / 640px 正文 / TOC 细轨）；章头 kicker「第 N 章」+ 大标题 + 灰色英文题 + 账目行 + 分组 inset 档案面板；证据徽章浅染 pill（不旋转）；正文链接系统蓝 hover 下划线；表格干净账本；代码深色图版 radius 12；审结印 = 朱砂圆角方章「审」；上下章卡片式 pager；阅读进度条系统蓝。
- **维度/Part/文献/404**：统一 page.css 版面（大标题头 + 干净列表行 + 分组表格 + chevron  affordance）。
- **搜索**：Apple 式浮层（dimming+blur 功能层），17px 输入、圆角结果行、mark 蓝浅染、焦点圈定 + 关闭按钮 + esc/⌘K//。
- **图标**：Icon.astro 自绘一套（24 网格 1.7 描边圆头，SF Symbols 风格，currentColor，aria-hidden）；GitHub 用官方 octicon mark。favicon = 朱砂圆角方章「算」。

## 动效

唯一编排时刻 = 首页标本四拍显影（600ms ease-out，280ms + i×560ms）。
图内机制动画（SMIL 脉冲/sig-* 填充/旋转/虚线流动）保留原语义，入视口才启动，reduced-motion 静态终态。
hover 150ms 色彩/阴影过渡；卡片浮起 3px（reduced-motion 取消）；无滚动入场动画散射。

## QA

`npm test`（35 项）→ `build:content` → `build`（KaTeX 守卫）→ pagefind → check-links（265 页/10757 引用）→ qa-shots（桌面/移动 × 64 页，溢出/交叠/控制台零错）→ qa/redesign/ 深色+交互+动效中间态截图人审 → evaluator 对抗审查（HIG 合规 / 获奖级视觉 / 无障碍交互实测 三路并行）。

## 自审修复记录（首轮截图人审 + 探针）

1. **搜索浮层包含块**：header 的 backdrop-filter 成为 fixed 后代包含块 → overlay inset:0 解析成 header 盒（dimming 只盖顶带）。修：初始化时把 overlay  reparent 到 body。
2. **TOC scroll-spy**：IntersectionObserver 带版在瞬移滚动后视口带内无标题时不高亮。修：改确定性 scroll 定位（顶线 96px 之上最后一个标题；页底兜底末节）。
3. **标本公式对齐**：KaTeX 内层 `.katex-display > .katex` 自带 center 覆盖外层 left → 前三拍改左对齐成推导账、末拍合成居中（og-card 同修）。
4. **Icon 类名静默丢失**：组件读 `class` 而调用方传 `className` → 移动端 chevron 未隐藏折行、hover 位移/配色失效。修：两种传法都收。
5. **依赖图标题溢卡**：sans 字宽与旧 serif 实测不同 → 标题卡内贪心折行（估宽 CJK 11/ASCII 6.4 @11px，可用 72px），卡高 52→64（连线画在不透明卡下层，起点自然遮罩，几何零改动）。
6. **CJK 行首禁则**：闭口公式后空格给行首 。制造断行机会 → math-transform 增规则去除公式与全角闭标点间空格（UAX#14 闭标点前禁断），附测试。
7. **文献表 URL 列**：break-all 逐字折行过窄 → ref-id max-width 17rem、被引列允许自然换行（max-width 15rem）。
8. **触屏命中区**：pointer:coarse 下 nav/搜索 44px、分段 tab 40px、breadcrumb 32px（覆写写在各自样式文件内保证 cascade 顺序）。

## 二轮：三路 evaluator 对抗审查后的裁定与修复（2026-12-03）

三路并行：HIG 合规（135 组对比度实算 + 27 章 180 图深色普查）、获奖级视觉批评、无障碍交互实测（键序/几何/CDP 降级）。交叉证实的实锤全部修复：

### 实锤修复
- **移动端正文裁切（blocker，两路独立证实）**：grid item 的 auto margin 使 stretch 失效 → `.prose` 在 350px 轨里按 640px 溢出，被 `overflow-x:clip` 剪掉且无滚动救济。修：`max-width: min(var(--prose-width), 100%)`（prose/head-inner/closure/pager 同），≤60rem `justify-content: stretch`。章头/审结/pager 改 `grid-column: 2` 与正文同轨（消 16px 错位）。
- **调色单引号漏映射（C1，深色 79 图 1.05:1）**：ATTR_RE/STYLE_RE/unmapped 改引号无关（回引配对）；`var(--cache, #f3ecdc)` 类未定义回退收编；补 #454b57/#636a78；**管线守卫**：build-content 注入点重映射后 unmapped 非空即构建失败；守卫测试补单引号/回退/有限循环用例。
- **Tab 洪水（F2）**：行内 KaTeX 滚动 span 幻影溢出被 Chrome 纳入键序（整章 100+ stop）。新增 rehype-katex-a11y：行内 .katex tabindex=-1（保留触屏滚动）；真实溢出的 display/fig-body/table-scroll 由运行时 JS 补 tabindex=0 + role=region（Safari/Firefox 不自动聚焦滚动容器）。
- **对比度缺口（C3/C4/H1/F3/F4）**：site-seal 改固定 --seal-mark（白字 6.66:1 双外观）；证据色加深（light b #4f4dc9 / c #9a4400 / w #5c5c61，dark a #ff8a80 / b #918eff）；badge-ref 与行内 code 显式 label/secondary；tertiary light #66666b / dark #98989d（hover 沉底面 ≥4.8）；dark accent-wash 0.10；search-trigger 换 secondary。
- **命中区（C5/F6）**：coarse 页脚链接 28px、TOC 28px、wordmark 44px、nav 间距、search-close 44px 命中（视觉 28 圆点）、coarse 覆写统一置于定义之后。
- **动效合规（H2/M1/L4/F7）**：print 媒体全显；sig 隐藏态改 html.js 门控（无 JS 默认可见）；SMIL repeatCount indefinite→3、CSS 无限循环改有限次（spin 3 / pulse 3 / dash 6）留静态终态；离屏 animation-play-state paused；reduce 分支补 pauseAnimations()；进度条 reduce 归零。
- **语义（M3/F8/L2）**：seal-mark/徽章 role=img + aria-label；specimen 第二个 figcaption 改 p；dep-graph role=group；refs 表 th scope + visually-hidden caption。
- **搜索完成度（M5/F5/视觉12）**：空态加目录链接；焦点逃逸拉回；焦点环只给 input；结果底部渐隐 mask + 计数行；摘要裸 LaTeX 替换〔公式〕。
- **视觉批评采纳**：两档 measure（外 76rem / 内 56rem）；账目改一句 inline tabular 账（删大数字压标签模板句式）+ 删页脚重复统计（Chanel）；卡片 hover 去浮起只改 border/shadow；维度卡文案配平、slug 副标题移除；标本令牌化 + 深色 ring 0.14 存在感；公式与注之间点线 leader 消真空；section 间距收一档；creed 行 gap 2rem；404 加三条推荐章；文献 URL 单行省略 + title（永不 break-all）；依赖图边标签 halo + 11px + 结构边 ≥3:1；cache 浅染降饱和（去 cream 脸）；文案去黑话（审结行/写法/页脚）与中点串。

### 裁定记录（named trade-offs）
- **C2 图内微字**：盲提 11px 下限经全量普查会令 350 图 602 处溢出（内容锁锁几何）。裁定：**选择性下限**——估宽（CJK 1em / ASCII 0.62em @11px）+ 24px 安全余量确认 fits 才提；贴边长注保留作者原字号。普查工具固化 `scripts/fig-overflow-census.mjs`（--raw 区分存量）。**存量债务**：作者原稿即有 43 图 50 处溢出（RAW 与重映射后普查完全一致，管线零新增），留待图质量波次修几何，清单 `qa/fig-overflow.json`。移动端图保持 ≥0.89× 尺度横向滚动（不再缩到 0.49×）。
- **图内 ascii 数学标识符**（x_0 类）：属代码标识符语汇（data-on-ack 语言），非数学散文；改真下标需逐图重排，属内容波次，本轮不动。
- **figcaption 与图内标题并存**：figcaption 是图的无障碍名字与编号标签，图内标题是构图一部分；保留（语义不同层）。
- **prefers-reduced-transparency** 仅 Chromium 支持（liquid-glass.md 已注明）；Safari/Firefox 保持 72% fill 玻璃（可读），接受。

### 保留（三路共同点名，下一轮勿删）
深色推导标本签名面板；章节阅读机组（640px/1.85 + 侧栏选中片 + TOC 蓝 active + 玻璃头下进度 hairline）；一色一义 + 玻璃纪律。
