// figure-palette：旧纸面调色 → Apple 语义令牌的构建期重映射。
// 图模块（figures/*.mjs）内容锁不变——几何/文字/动画语义一律不动，只把颜色属性
// 重写为 var(--fig-*)，由 figure.css 提供 light/dark 双值。
// 只触碰颜色属性上下文（fill/stroke/stop-color/flood-color/color + style 内 fill/stroke），
// 绝不触碰文本内容（如 Issue #491）与 url(#id) 引用。幂等：var() 值不含 hex，二次通过为 no-op。
// 引号无关：存量模块单/双引号混用（HIG 审查 C1：只匹配双引号曾造成深色 79 图假阴）。

// 旧 hex → 令牌名（不含 --fig- 前缀）。分类依据见 docs/site-apple-redesign.md。
const HEX_MAP = {
  // --- 墨色 ---
  '#181b20': 'ink',
  '#23272d': 'ink',
  '#3a3f46': 'ink-soft',
  '#3a3f47': 'ink-soft',
  '#3a4048': 'ink-soft',
  '#454b57': 'ink-soft',
  '#636a78': 'ink-faint',
  '#fff': 'knockout',
  '#ffffff': 'knockout',
  // --- 纸面 ---
  '#fdfcf9': 'paper-raised',
  '#fbf9f3': 'paper-raised',
  '#f7f6f2': 'paper',
  '#d9d6cc': 'rule',
  '#e7e5db': 'rule-soft',
  // --- 朱砂（品牌强调，内容层） ---
  '#a83228': 'seal',
  '#a83288': 'seal', // 存量笔误（品红），按朱砂收编
  '#c4503f': 'seal-bright',
  '#8a2620': 'seal-deep',
  // --- attn / rose ---
  '#f8ebe6': 'attn-fill',
  '#f9eeea': 'attn-fill',
  '#f6e9e5': 'attn-fill',
  '#f1d8cf': 'attn-fill-strong',
  '#efd9d2': 'attn-fill-strong',
  '#f1dcd4': 'attn-fill-strong',
  '#cf9d92': 'attn-stroke',
  '#dfa79e': 'attn-stroke',
  '#bd8577': 'attn-stroke-strong',
  '#b87f72': 'attn-stroke-strong',
  '#b87f73': 'attn-stroke-strong',
  // --- norm / green ---
  '#ecf2ec': 'norm-fill',
  '#e9efe9': 'norm-fill',
  '#dfe9df': 'norm-fill-strong',
  '#cfe0cf': 'norm-fill-strong',
  '#a9bfa9': 'norm-stroke',
  '#b7d0b7': 'norm-stroke',
  '#8fae8f': 'norm-stroke-strong',
  // --- proj / blue ---
  '#eef1f4': 'proj-fill',
  '#ecf0f6': 'proj-fill',
  '#e9edf2': 'proj-fill',
  '#e9edf3': 'proj-fill',
  '#e2e7ec': 'proj-fill-strong',
  '#d9e1ea': 'proj-fill-strong',
  '#dfe6ef': 'proj-fill-strong',
  '#dfe4ee': 'proj-fill-strong',
  '#c9d2de': 'proj-stroke',
  '#c9d3df': 'proj-stroke',
  '#aebcd2': 'proj-stroke',
  '#9fb0c6': 'proj-stroke',
  '#8a9cb4': 'proj-stroke-strong',
  '#7d94b5': 'proj-stroke-strong',
  '#5f7794': 'proj-text',
  '#5a7099': 'proj-text',
  // --- data / neutral warm-gray ---
  '#f3f1ea': 'data-fill',
  '#f1efe8': 'data-fill',
  '#e8e4d8': 'data-fill-strong',
  '#e7e3d8': 'data-fill-strong',
  '#e9e5da': 'data-fill-strong',
  '#e8e5dc': 'data-fill-strong',
  '#e9e6dc': 'data-fill-strong',
  '#e9e5d8': 'data-fill-strong',
  '#c6c0af': 'data-stroke',
  '#d8d5cc': 'data-stroke',
  '#b8b3a7': 'data-stroke',
  '#b3ada0': 'data-stroke-strong',
  // --- cache / warm ---
  '#f7edde': 'cache-fill',
  '#fbf7ef': 'cache-fill',
  '#f4ecdd': 'cache-fill',
  '#f5efe2': 'cache-fill',
  '#f3ecdc': 'cache-fill',
  '#f4f0e3': 'cache-fill',
  '#f0e1c8': 'cache-fill-strong',
  '#ece4d0': 'cache-fill-strong',
  '#ece0c8': 'cache-fill-strong',
  '#ece1cb': 'cache-fill-strong',
  '#ece2cc': 'cache-fill-strong',
  '#ece2cd': 'cache-fill-strong',
  '#ece1cc': 'cache-fill-strong',
  '#e4dcc8': 'cache-fill-strong',
  '#e4d9be': 'cache-fill-strong',
  '#e3d5b8': 'cache-fill-strong',
  '#cbb98d': 'cache-stroke',
  '#e8c9a8': 'cache-stroke',
  '#d9b48c': 'cache-stroke',
  '#b3a077': 'cache-stroke-strong',
  '#8a6d3b': 'cache-text',
  // --- op / purple-gray ---
  '#f0f0f4': 'op-fill',
  '#e4e4ec': 'op-fill-strong',
  '#e4e4ea': 'op-fill-strong',
  '#e2e2ea': 'op-fill-strong',
  '#b6b6c4': 'op-stroke',
  // --- plain / 中性线 ---
  '#c9c4b8': 'plain-stroke',
  '#a9a498': 'edge-opaque',
  '#8b867a': 'edge-opaque-strong',
};

// rgb 字面量 → 令牌（ink = 旧 #181b20 系，seal = 旧 #a83228 系）
const RGB_MAP = {
  'rgb(24 27 32 / 0.45)': 'ink-45',
  'rgb(24 27 32 / 0.5)': 'ink-50',
  'rgb(24 27 32 / 0.4)': 'ink-40',
  'rgb(24 27 32 / 0.35)': 'ink-35',
  'rgb(24 27 32 / 0.30)': 'ink-30',
  'rgb(24 27 32 / 0.3)': 'ink-30',
  'rgb(24 27 32 / 0.28)': 'ink-28',
  'rgb(24 27 32 / 0.25)': 'ink-25',
  'rgb(24 27 32 / 0.22)': 'ink-22',
  'rgb(24 27 32 / 0.16)': 'ink-16',
  'rgb(168 50 40 / 0.75)': 'seal-75',
  'rgb(168 50 40 / 0.55)': 'seal-55',
  'rgb(168 50 40 / 0.5)': 'seal-50',
  'rgb(168 50 40 / 0.4)': 'seal-40',
  'rgb(168 50 40 / 0.25)': 'seal-25',
  'rgb(168 50 40 / 0.03)': 'seal-03',
};

// tokens.css 别名集：这些 var() 引用已有双外观语义值，回退hex可安全丢弃
const KNOWN_VARS = new Set([
  'ink', 'ink-soft', 'ink-faint', 'paper', 'paper-raised', 'paper-sunk',
  'rule', 'rule-soft', 'seal', 'seal-deep', 'seal-wash',
  'font-mono', 'font-sans', 'font-serif',
]);

// 引号无关的颜色属性匹配（\2 回引保证开闭引号一致）
const ATTR_RE = /\b(fill|stroke|stop-color|flood-color|color)=(["'])(#[0-9a-fA-F]{3,8})\2/g;
const STYLE_RE = /\bstyle=(["'])(.*?)\1/g;
const FONT_RE = /font-family=(["'])IBM Plex Mono, monospace\1/g;
// 未定义令牌回退：var(--cache, #f3ecdc) 类——深色会落到奶油回退值
const FALLBACK_RE = /var\(--([a-z0-9-]+),\s*(#[0-9a-fA-F]{3,8})\)/g;
// 图内微字下限 11px（HIG typography.md › Ensuring legibility）。
// 内容锁锁几何：盲提字号会让 350 张图的手算排印溢出 viewBox（普查实测 602 处）。
// 故选择性下限：估宽（CJK=1em / ASCII=0.62em / 空格=0.32em @11px）确认提字号后
// 仍 fits viewBox 才提；贴边长注保留作者原字号（裁定记录见 docs/site-apple-redesign.md）。
const MIN_FONT = 11;
const TEXT_RE = /<text\b[^>]*>[\s\S]*?<\/text>/g;
const CJK_RE = /[⺀-鿿-﫿＀-￯]/;
const estWidth = (s, fs) =>
  [...s].reduce((w, ch) => w + (CJK_RE.test(ch) ? fs : ch === ' ' ? fs * 0.32 : fs * 0.62), 0);
// 无限循环 → 有限次（motion.md › Make motion optional；留静态终态）
const REPEAT_RE = /repeatCount=(["'])indefinite\1/g;

/** 把图 SVG 输出中的旧调色重写为语义令牌。幂等。 */
export function recolor(svg) {
  let out = svg.replace(ATTR_RE, (m, attr, q, hex) => {
    const token = HEX_MAP[hex.toLowerCase()];
    if (!token) return m;
    // flood-color 是投影色：双模式都用近黑，透明度由 flood-opacity 承担
    if (attr === 'flood-color') return `${attr}=${q}var(--fig-drop)${q}`;
    return `${attr}=${q}var(--fig-${token})${q}`;
  });
  out = out.replace(STYLE_RE, (m, q, body) => {
    const nb = body.replace(/(fill|stroke):\s*(#[0-9a-fA-F]{3,8})/g, (mm, prop, hex) => {
      const token = HEX_MAP[hex.toLowerCase()];
      return token ? `${prop}:var(--fig-${token})` : mm;
    });
    return nb === body ? m : `style=${q}${nb}${q}`;
  });
  out = out.replace(FALLBACK_RE, (m, name, hex) => {
    if (KNOWN_VARS.has(name)) return m;
    const token = HEX_MAP[hex.toLowerCase()];
    return token ? `var(--fig-${token})` : m;
  });
  for (const [lit, token] of Object.entries(RGB_MAP)) {
    out = out.split(lit).join(`var(--fig-${token})`);
  }
  out = out.replace(FONT_RE, (m, q) => `font-family=${q}var(--font-mono)${q}`);
  const vb = /viewBox=["']0 0 ([\d.]+) ([\d.]+)["']/.exec(out);
  const vbW = vb ? Number(vb[1]) : 720;
  out = out.replace(TEXT_RE, (textEl) => {
    const open = /^<text\b[^>]*>/.exec(textEl)[0];
    const fsM = /\bfont-size=["'](\d+(?:\.\d+)?)["']/.exec(open);
    if (!fsM || Number(fsM[1]) >= MIN_FONT) return textEl;
    const xM = /\bx=["'](-?[\d.]+)["']/.exec(open);
    if (!xM) return textEl;
    const x = Number(xM[1]);
    const anchor = (/\btext-anchor=["'](start|middle|end)["']/.exec(open) ?? [])[1] ?? 'start';
    const content = textEl.slice(open.length, -'</text>'.length).replace(/<[^>]*>/g, '');
    const w = estWidth(content, MIN_FONT);
    const M = 24; // 估宽误差安全余量（普查校准：宁可不提，不可溢出）
    const fits =
      anchor === 'middle' ? x - w / 2 >= M && x + w / 2 <= vbW - M
      : anchor === 'end' ? x - w >= M
      : x + w <= vbW - M;
    if (!fits) return textEl;
    return open.replace(fsM[0], `font-size="${MIN_FONT}"`) + textEl.slice(open.length);
  });
  out = out.replace(REPEAT_RE, (m, q) => `repeatCount=${q}3${q}`);
  return out;
}

/** 审计：返回输出中仍残留的未映射颜色（属性上下文，引号无关）。供测试与普查用。 */
export function unmapped(svg) {
  const found = new Set();
  for (const m of svg.matchAll(/\b(?:fill|stroke|stop-color|flood-color|color)=(["'])(#[0-9a-fA-F]{3,8})\1/g)) {
    if (!HEX_MAP[m[2].toLowerCase()]) found.add(m[2]);
  }
  for (const m of svg.matchAll(/\bstyle=(["'])(.*?)\1/g)) {
    for (const c of m[2].matchAll(/(?:fill|stroke):\s*(#[0-9a-fA-F]{3,8})/g)) {
      if (!HEX_MAP[c[1].toLowerCase()]) found.add(c[1]);
    }
  }
  for (const m of svg.matchAll(/var\(--([a-z0-9-]+),\s*(#[0-9a-fA-F]{3,8})\)/g)) {
    if (!KNOWN_VARS.has(m[1]) && !HEX_MAP[m[2].toLowerCase()]) found.add(m[0]);
  }
  for (const m of svg.matchAll(/rgb\([^)]*\)/g)) {
    if (!RGB_MAP[m[0]]) found.add(m[0]);
  }
  return [...found];
}
