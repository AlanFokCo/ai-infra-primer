// 富文本小件：frontmatter/heading 等纯文本字段 → 安全 HTML
// 顺序铁律：先按 $...$ 分段（LaTeX 原样喂 KaTeX），纯文本段才做 HTML 转义。
import katex from 'katex';

export function richText(text) {
  if (!text) return '';
  return text
    .split(/(\$[^$]+\$)/g)
    .map((seg, i) => {
      if (i % 2 === 1) {
        const tex = seg.slice(1, -1);
        try {
          return katex.renderToString(tex, { throwOnError: true });
        } catch (e) {
          throw new Error(`[richtext] KaTeX 失败：「${tex}」 in 「${text.slice(0, 100)}…」 — ${e.message}`);
        }
      }
      // 纯文本段：先 HTML 转义，再渲染 markdown 链接 [text](url) → <a>。
      // url scheme 白名单（http/https/站内相对/锚点/mailto），拒 javascript: 等不安全 scheme。
      // 链接语法 [ ] ( ) 不被 &<> 转义影响，转义后仍可匹配；label 已转义故插入安全。
      const escaped = seg.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      return escaped.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (whole, label, url) => {
        if (/^(https?:\/\/|\/|#|mailto:)/.test(url)) {
          return `<a href="${url}">${label}</a>`;
        }
        return whole;
      });
    })
    .join('');
}

export function richWithBadges(text) {
  return richText(text).replace(
    /\[([ABCW])\]/g,
    (_, g) => `<span class="badge badge-${g.toLowerCase()}" role="img" aria-label="证据等级 ${g}" title="证据等级 ${g}">${g}</span>`
  );
}
