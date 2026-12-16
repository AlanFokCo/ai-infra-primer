// W-F0 学习层运行时入口（spec §5.1；Task 4 建立，T6 将在此追加 initLearningFigures）。
// 职责一：搜索命中揭示 —— SearchBox 用 URL API 给结果链接追加 ?q=<trimmed query>（保留路径/hash）；
//   这里在查阅 details 内做字面匹配（先全查询，再空白分词；textContent 口径），
//   打开最近的 details、标记并滚动到命中元素、使其可键盘聚焦；
//   无字面匹配时给出可见回退区（手动披露链接，鼠标/键盘均可展开）。
// 职责二：打印等价 —— beforeprint 快照原开/闭态并全开，afterprint 逐元素精确还原；
//   no-JS 打印由 chapter.css 的 @media print{details::details-content{content-visibility:visible}} 兜底。
// 无查阅层 DOM（非章节页）立即返回：不装任何监听、不建任何节点。

const HIT_CLASS = 'reference-hit';
const HIT_ATTR = 'data-search-hit';
const FALLBACK_ATTR = 'data-search-fallback';

export function initChapterLearning(): void {
  const details = Array.from(
    document.querySelectorAll<HTMLDetailsElement>('details.chapter-reference')
  );
  if (details.length === 0) return;
  const layer = details[0].closest('.chapter-reference-layer') ?? details[0].parentElement;
  const q = (new URLSearchParams(window.location.search).get('q') ?? '').trim();
  if (q) revealQuery(q, details, layer);
  installPrintHandlers(details);
}

// 滚动行为沿用站点约定：常规平滑，reduced-motion 瞬时（与 base.css 的 scroll-behavior 口径一致）
function scrollBehavior(): ScrollBehavior {
  return matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth';
}

function revealQuery(q: string, details: HTMLDetailsElement[], layer: Element | null): void {
  // 全查询优先；不中再按空白分词逐词尝试（词序即查询序）
  const needles = [q, ...q.split(/\s+/).filter((t) => t && t !== q)];
  for (const needle of needles) {
    for (const d of details) {
      const hit = findHit(d, needle);
      if (!hit) continue;
      d.open = true;
      hit.classList.add(HIT_CLASS);
      hit.setAttribute(HIT_ATTR, '');
      hit.tabIndex = -1; // 键盘焦点可落在命中上；Tab 继续走向 details 内链接
      hit.focus({ preventScroll: true });
      hit.scrollIntoView({ block: 'center', behavior: scrollBehavior() });
      return;
    }
  }
  showFallback(q, details, layer);
}

// textContent 口径找“最近”命中元素：嵌套链上取最深者（不再包含其他命中元素），
// 并列取文档序首个；命中落在裸文本节点时回退到根元素本身。
function findHit(root: HTMLElement, needle: string): HTMLElement | null {
  const n = needle.toLowerCase();
  if (!(root.textContent ?? '').toLowerCase().includes(n)) return null;
  const matches: HTMLElement[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
  while (walker.nextNode()) {
    const el = walker.currentNode as HTMLElement;
    if ((el.textContent ?? '').toLowerCase().includes(n)) matches.push(el);
  }
  const leaf = matches.find((el) => !matches.some((o) => o !== el && el.contains(o)));
  return leaf ?? root;
}

// 可见回退区：查询文本经文本节点插入（不拼 HTML）；每条 details 一个手动披露链接，
// 点击/Enter 打开对应 details 并聚焦其 summary。链接 href 指向运行时补齐的 details id。
function showFallback(q: string, details: HTMLDetailsElement[], layer: Element | null): void {
  if (!layer || layer.querySelector(`[${FALLBACK_ATTR}]`)) return;
  const p = document.createElement('p');
  p.className = 'reference-search-fallback';
  p.setAttribute(FALLBACK_ATTR, '');
  p.setAttribute('role', 'status');
  p.append(`未找到「${q}」的字面匹配，可手动展开查阅：`);
  details.forEach((d, i) => {
    const key = d.dataset.reference || String(i);
    if (!d.id) d.id = `reference-${key}`;
    if (i > 0) p.append(' · ');
    const a = document.createElement('a');
    a.href = `#${d.id}`;
    a.textContent = d.querySelector('summary')?.textContent?.trim() || key;
    a.addEventListener('click', (ev) => {
      ev.preventDefault();
      d.open = true;
      d.querySelector('summary')?.focus();
      d.scrollIntoView({ block: 'center', behavior: scrollBehavior() });
    });
    p.append(a);
  });
  layer.prepend(p);
}

// 打印开合还原：快照逐元素原态，afterprint 精确还原（不是“全关”）；
// 孤立 afterprint（无快照）不改任何状态。
function installPrintHandlers(details: HTMLDetailsElement[]): void {
  let snapshot: boolean[] | null = null;
  window.addEventListener('beforeprint', () => {
    snapshot = details.map((d) => d.open);
    for (const d of details) d.open = true;
  });
  window.addEventListener('afterprint', () => {
    const s = snapshot;
    if (!s) return;
    details.forEach((d, i) => {
      d.open = s[i];
    });
    snapshot = null;
  });
}
