// KaTeX 行内公式的键盘卫生：行内 .katex 滚动 span 因亚像素幻影溢出被 Chrome
// 自动纳入 Tab 序（实测整章 100+ 个 Tab stop）。tabindex=-1 保留触屏滚动、
// 移出键序；宽 display 公式的真实溢出由运行时 JS 补 tabindex=0 + role=region。
import { visit } from 'unist-util-visit';

export function rehypeKatexA11y() {
  return (tree) => {
    visit(tree, 'element', (node, _i, parent) => {
      if (node.tagName !== 'span') return;
      const cls = node.properties?.className;
      const list = Array.isArray(cls) ? cls : typeof cls === 'string' ? cls.split(/\s+/) : [];
      if (!list.includes('katex')) return;
      const parentCls = parent?.properties?.className;
      const plist = Array.isArray(parentCls) ? parentCls : typeof parentCls === 'string' ? parentCls.split(/\s+/) : [];
      if (plist.includes('katex-display')) return; // display 内层不是滚动容器
      node.properties.tabIndex = -1;
    });
  };
}
