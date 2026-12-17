// W-F0 学习层运行时入口（spec §5.1 / §8；Task 4 搜索与打印，Task 6 静态学习图）。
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
      // 非交互文本容器补程序化焦点；原生链接/控件不得退出自然 Tab 顺序。
      if (!hit.matches('a[href], area[href], button, input, select, textarea, summary, iframe, [contenteditable="true"], [tabindex]')) {
        hit.tabIndex = -1;
      }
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

// 学习图不在这里计算章节事实，也不生成/重排 SVG。每个 island 的状态与文字值
// 已由 learning.states()/compute() 在构建期序列化；运行时只同步 hidden/data 属性、
// 原生 range/output 和简短 aria-live 摘要。无学习图时早退，不安装任何委托监听。
type LearningState = {
  id: string;
  label: string;
  summary: string;
  values: Array<[string, string]>;
  data: Record<string, unknown>;
};
type LearningSpec = {
  version: number;
  kind: 'stepper' | 'parameters';
  initial: string;
  states: LearningState[];
};
type LearningController = {
  figure: HTMLElement;
  spec: LearningSpec;
  select(index: number, stopPlayback?: boolean): void;
  play(): void;
  pause(): void;
  setReduced(reduced: boolean): void;
};

const LEARNING_FIGURE = '.fig-learning[data-learning-kind]';
const LEARNING_PLAY_MS = 1000;

export function initLearningFigures(): void {
  const figures = Array.from(document.querySelectorAll<HTMLElement>(LEARNING_FIGURE));
  if (figures.length === 0) return;

  const controllers = new Map<HTMLElement, LearningController>();
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const visibility = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) controllers.get(entry.target as HTMLElement)?.pause();
    }
  });

  for (const figure of figures) {
    const island = figure.querySelector<HTMLScriptElement>('script[data-learning-spec]');
    const controls = figure.querySelector<HTMLElement>('[data-learning-controls]');
    if (!island || !controls) continue;
    let spec: LearningSpec;
    try {
      spec = JSON.parse(island.textContent ?? '') as LearningSpec;
    } catch {
      continue;
    }
    if (!['stepper', 'parameters'].includes(spec.kind) || !Array.isArray(spec.states) || spec.states.length === 0) continue;
    const initialIndex = spec.states.findIndex((state) => state.id === spec.initial);
    if (initialIndex < 0 || new Set(spec.states.map((state) => state.id)).size !== spec.states.length) continue;

    const range = controls.querySelector<HTMLInputElement>('input[type="range"][data-learning-range]');
    const output = controls.querySelector<HTMLOutputElement>('[data-learning-output]');
    const summary = figure.querySelector<HTMLElement>('[data-learning-summary]');
    const playButton = controls.querySelector<HTMLButtonElement>('[data-learning-action="play"]');
    const previousButton = controls.querySelector<HTMLButtonElement>('[data-learning-action="previous"]');
    const nextButton = controls.querySelector<HTMLButtonElement>('[data-learning-action="next"]');
    const panels = Array.from(figure.querySelectorAll<HTMLElement>('.fig-learning-state'));
    let currentIndex = initialIndex;
    let timer: number | null = null;
    let reduced = reducedMotion.matches;

    const render = (): void => {
      const state = spec.states[currentIndex];
      figure.dataset.active = state.id;
      for (const panel of panels) panel.hidden = panel.dataset.state !== state.id;
      if (range) {
        range.value = String(currentIndex);
        range.setAttribute('aria-valuetext', state.label);
      }
      if (output) output.textContent = state.label;
      if (summary) summary.textContent = `${state.label}：${state.summary}`;
      if (previousButton) previousButton.disabled = currentIndex === 0;
      if (nextButton) nextButton.disabled = currentIndex === spec.states.length - 1;
    };
    const pause = (): void => {
      if (timer !== null) window.clearInterval(timer);
      timer = null;
      figure.dataset.playing = 'false';
      if (playButton) {
        playButton.textContent = '播放';
        playButton.setAttribute('aria-pressed', 'false');
      }
    };
    const select = (index: number, stopPlayback = true): void => {
      if (!Number.isInteger(index) || index < 0 || index >= spec.states.length) return;
      if (stopPlayback) pause();
      if (index === currentIndex) return;
      currentIndex = index;
      render();
    };
    const play = (): void => {
      if (spec.kind !== 'stepper' || reduced || timer !== null) return;
      if (currentIndex === spec.states.length - 1) select(initialIndex);
      figure.dataset.playing = 'true';
      if (playButton) {
        playButton.textContent = '暂停';
        playButton.setAttribute('aria-pressed', 'true');
      }
      timer = window.setInterval(() => {
        if (currentIndex >= spec.states.length - 1) {
          pause();
          return;
        }
        select(currentIndex + 1, false);
        if (currentIndex === spec.states.length - 1) pause();
      }, LEARNING_PLAY_MS);
    };
    const setReduced = (value: boolean): void => {
      reduced = value;
      if (reduced) pause();
      if (playButton) playButton.disabled = reduced;
    };
    const controller: LearningController = { figure, spec, select, play, pause, setReduced };
    controllers.set(figure, controller);
    controls.hidden = false;
    figure.dataset.playing = 'false';
    render();
    setReduced(reduced);
    visibility.observe(figure);
  }

  if (controllers.size === 0) {
    visibility.disconnect();
    return;
  }

  // 原生 range 自己处理 Arrow/Home/End；委托只消费它发出的离散 input 值。
  document.addEventListener('input', (event) => {
    const target = event.target as Element | null;
    const range = target?.closest<HTMLInputElement>('input[type="range"][data-learning-range]');
    const figure = range?.closest<HTMLElement>(LEARNING_FIGURE);
    const controller = figure ? controllers.get(figure) : undefined;
    if (!range || !controller) return;
    controller.select(Number(range.value));
  });
  document.addEventListener('click', (event) => {
    const target = event.target as Element | null;
    const button = target?.closest<HTMLButtonElement>('button[data-learning-action]');
    const figure = button?.closest<HTMLElement>(LEARNING_FIGURE);
    const controller = figure ? controllers.get(figure) : undefined;
    if (!button || !controller) return;
    const index = controller.spec.states.findIndex((state) => state.id === controller.figure.dataset.active);
    switch (button.dataset.learningAction) {
      case 'previous': controller.select(index - 1); break;
      case 'next': controller.select(index + 1); break;
      case 'play':
        if (controller.figure.dataset.playing === 'true') controller.pause();
        else controller.play();
        break;
      case 'reset': controller.select(controller.spec.states.findIndex((state) => state.id === controller.spec.initial)); break;
    }
  });
  reducedMotion.addEventListener('change', (event) => {
    for (const controller of controllers.values()) controller.setReduced(event.matches);
  });
}
