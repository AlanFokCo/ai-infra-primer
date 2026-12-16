// Explicit figure anchors and presentation wrappers. Unclassified figures retain
// the legacy HTML byte-for-byte; no presentation route restores an ASCII fence.
import { emitLearningFigure } from './learning-figure.mjs';

const MARKER_ID = /^[A-Za-z][A-Za-z0-9_-]*$/;
const PRESENTATIONS = new Set(['hero', 'support', 'reference']);

const dimOf = (figure) => figure.dim ?? 'models';
const chapterOf = (figure) => `${dimOf(figure)}/${figure.slug}`;

/** Validate globally unique, single-route marker registrations. */
export function validateMarkerRegistry(figures, sourceChapters) {
  const owners = new Map();
  for (const figure of figures) {
    if (figure.marker === undefined) continue;
    const marker = figure.marker;
    if (typeof marker !== 'string' || !MARKER_ID.test(marker)) {
      throw new Error(`invalid marker registration: ${String(marker)}`);
    }
    const legacyAnchors = Number(Boolean(figure.afterHeading)) + Number(typeof figure.replacesBlock === 'number');
    if (legacyAnchors !== 0) {
      throw new Error(`conflicting anchors for marker ${marker} (${chapterOf(figure)})`);
    }
    const chapter = chapterOf(figure);
    const previous = owners.get(marker);
    if (previous) {
      const kind = previous === chapter ? 'duplicate marker registration' : 'cross-chapter marker conflict';
      throw new Error(`${kind}: ${marker} (${previous} vs ${chapter})`);
    }
    owners.set(marker, chapter);
  }

  if (sourceChapters !== undefined) {
    for (const [marker, chapter] of owners) {
      if (!sourceChapters.has(chapter)) {
        throw new Error(`missing marker ${marker}: source chapter ${chapter} not found`);
      }
    }
  }

  const domAnchors = new Map();
  for (const figure of figures) {
    const marked = figure.marker !== undefined;
    const suffix = marked
      ? figure.marker
      : figure.afterHeading
        ? `sig-${figure.title}`
        : typeof figure.replacesBlock === 'number'
          ? `block-${figure.replacesBlock}`
          : null;
    if (suffix === null) continue;
    const anchor = `${chapterOf(figure)}#${suffix}`;
    const previous = domAnchors.get(anchor);
    if (previous && (marked || previous.marker !== undefined)) {
      throw new Error(`duplicate DOM anchor: ${anchor}`);
    }
    domAnchors.set(anchor, figure);
  }
}

/**
 * Replace source-level fig comments for one chapter. The optional figures option
 * is the registry slice used by build-content; render receives the registration.
 */
export function insertMarkerFigures(body, { dim, slug, figures = [], render }) {
  if (typeof render !== 'function') throw new TypeError('marker render must be a function');
  validateMarkerRegistry(figures);
  const chapter = `${dim}/${slug}`;
  const expected = new Map();
  for (const figure of figures) {
    if (chapterOf(figure) === chapter && figure.marker !== undefined) expected.set(figure.marker, figure);
  }

  const seen = new Set();
  const lines = body.split('\n');
  const output = [];
  let fence = null;
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const fenceMatch = line.match(/^\s*(`{3,}|~{3,})/);
    if (fence) {
      output.push(line);
      if (fenceMatch && fenceMatch[1][0] === fence.char && fenceMatch[1].length >= fence.length && /^\s*(?:`{3,}|~{3,})\s*$/.test(line)) {
        fence = null;
      }
      continue;
    }
    if (fenceMatch) {
      fence = { char: fenceMatch[1][0], length: fenceMatch[1].length };
      output.push(line);
      continue;
    }

    const match = line.match(/^\s*<!--\s*fig:([A-Za-z][A-Za-z0-9_-]*)\s*-->\s*$/);
    if (!match) {
      if (/<!--\s*fig:/.test(line)) throw new Error(`${chapter}:${index + 1}: malformed figure marker`);
      output.push(line);
      continue;
    }
    const marker = match[1];
    const figure = expected.get(marker);
    if (!figure) throw new Error(`${chapter}:${index + 1}: orphan marker ${marker}`);
    if (seen.has(marker)) throw new Error(`${chapter}:${index + 1}: duplicate marker ${marker}`);
    seen.add(marker);
    output.push(render(figure));
  }

  const missing = [...expected.keys()].filter((marker) => !seen.has(marker));
  if (missing.length) throw new Error(`${chapter}: missing marker ${missing.join(', ')}`);
  return output.join('\n');
}

function presentationOf(value) {
  if (value === undefined) return 'legacy';
  if (!PRESENTATIONS.has(value)) throw new Error(`invalid figure presentation: ${String(value)}`);
  return value;
}

function presentFigure(html, { presentation, summary, dataFigKey }) {
  const kind = presentationOf(presentation);
  if (kind === 'legacy') return html;
  if (!/<figure\b/.test(html)) throw new Error('presented figure HTML must contain a figure element');
  const key = dataFigKey ? ` data-fig-key="${dataFigKey}"` : '';
  const figure = html.replace(/<figure\b/, `<figure data-presentation="${kind}"${key}`);
  if (kind !== 'reference') return figure;
  return [
    '<details class="fig-reference" data-presentation="reference">',
    `<summary>${summary}</summary>`,
    figure,
    '</details>',
  ].join('\n');
}

/** Render a registered SVG figure at its existing data-fig anchor. */
export function renderRegisteredFigure(figure, { dataFig, recolor }) {
  const html = figure.learning
    ? emitLearningFigure({ figure, dataFig, recolor })
    : [
        `<figure class="fig fig-sig" data-fig="${dataFig}">`,
        `<span class="fig-tag">${figure.title}</span>`,
        '<div class="fig-body">',
        recolor(figure.svg()),
        '</div>',
        '</figure>',
      ].join('\n');
  return presentFigure(html, {
    presentation: figure.presentation,
    summary: figure.title,
  });
}

/** Wrap an already rendered automatic figure without changing its legacy alias. */
export function renderAutomaticFigure({ dim, slug, blockIndex, domAlias, presentation, html }) {
  if (!Number.isInteger(blockIndex) || blockIndex < 0) throw new Error(`invalid automatic blockIndex: ${blockIndex}`);
  if (!/^#\d+$/.test(domAlias)) throw new Error(`invalid automatic DOM alias: ${domAlias}`);
  const dataFig = `${slug}${domAlias}`;
  const anchor = `data-fig="${dataFig}"`;
  if (!html.includes(anchor)) throw new Error(`automatic figure anchor mismatch: expected ${dataFig}`);
  return presentFigure(html, {
    presentation,
    summary: `参考图 FIG ${Number(domAlias.slice(1)) + 1}`,
    dataFigKey: `${dim}/${slug}#auto-block-${blockIndex}`,
  });
}
