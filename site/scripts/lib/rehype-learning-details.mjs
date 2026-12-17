// Correctness premises stay in the visible learning path. Only the two explicit
// audit blockquote labels become native details; no prose heuristic is used.
const PREMISE_ID = /^[A-Za-z][A-Za-z0-9_-]*$/;
const BLOCK_CONTEXTS = new Set([
  'article', 'aside', 'blockquote', 'body', 'dd', 'details', 'div', 'dl', 'fieldset',
  'figure', 'footer', 'header', 'li', 'main', 'nav', 'section',
]);
const BLOCK_TARGETS = new Set([
  'address', 'article', 'aside', 'blockquote', 'details', 'div', 'dl', 'fieldset',
  'figure', 'footer', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'header', 'hr', 'li',
  'main', 'nav', 'ol', 'p', 'pre', 'section', 'table', 'ul',
]);

const isWhitespace = (node) => node.type === 'text' && /^\s*$/.test(node.value);
const isElement = (node) => node.type === 'element';
const isBlockContext = (node) => node.type === 'root' || (isElement(node) && BLOCK_CONTEXTS.has(node.tagName));
function isBlockTarget(node) {
  if (!isElement(node)) return false;
  if (BLOCK_TARGETS.has(node.tagName)) return true;
  if (node.tagName !== 'span') return false;
  const classes = node.properties?.className;
  const classList = Array.isArray(classes) ? classes : typeof classes === 'string' ? classes.split(/\s+/) : [];
  return classList.includes('katex-display');
}
const caveatId = (node) => node.properties?.dataCaveatId ?? node.properties?.['data-caveat-id'];

function textOf(node) {
  if (node.type === 'text') return node.value;
  return (node.children || []).map(textOf).join('');
}

function premiseComment(node) {
  if (node.type !== 'comment' || !/^\s*premise:/.test(node.value)) return null;
  const match = node.value.match(/^\s*premise:([A-Za-z][A-Za-z0-9_-]*)\s*$/);
  if (!match) throw new Error(`malformed premise marker: ${node.value.trim()}`);
  return match[1];
}

function disclosureLabel(node) {
  if (!isElement(node) || node.tagName !== 'blockquote') return null;
  const paragraph = node.children.find((child) => !isWhitespace(child));
  if (!paragraph || paragraph.type !== 'element' || paragraph.tagName !== 'p') return null;
  const strongIndex = paragraph.children.findIndex((child) => !isWhitespace(child));
  const strong = paragraph.children[strongIndex];
  if (!strong || strong.type !== 'element' || strong.tagName !== 'strong') return null;
  const label = textOf(strong);
  if (label !== '查证' && label !== '深读') return null;
  const colon = paragraph.children[strongIndex + 1];
  if (!colon || colon.type !== 'text' || !/^[：:]/.test(colon.value)) return null;
  return { label, paragraph, strongIndex };
}

function isDisclosure(node) {
  return Boolean(disclosureLabel(node)) || (isElement(node) && node.tagName === 'details');
}

function containsDisclosure(node) {
  if (isDisclosure(node)) return true;
  return (node.children || []).some(containsDisclosure);
}

function containsCaveat(node) {
  if (caveatId(node) || premiseComment(node)) return true;
  return (node.children || []).some(containsCaveat);
}

function foldDisclosure(node, label, paragraph, strongIndex) {
  if (containsCaveat(node)) {
    throw new Error(`correctness premise/caveat cannot be nested in ${label} details`);
  }
  const colon = paragraph.children[strongIndex + 1];
  paragraph.children.splice(strongIndex, 1);
  colon.value = colon.value.replace(/^[：:]\s?/, '');
  if (colon.value === '') {
    const colonIndex = paragraph.children.indexOf(colon);
    if (colonIndex >= 0) paragraph.children.splice(colonIndex, 1);
  }
  if (!paragraph.children.some((child) => !isWhitespace(child))) {
    const paragraphIndex = node.children.indexOf(paragraph);
    if (paragraphIndex >= 0) node.children.splice(paragraphIndex, 1);
  }
  node.tagName = 'details';
  node.properties = {
    className: ['learning-details'],
    dataLearningDetails: label,
  };
  node.children.unshift({
    type: 'element',
    tagName: 'summary',
    properties: {},
    children: [{ type: 'text', value: label }],
  });
}

/** Attach premise comments and adapt explicit 查证/深读 blockquotes. */
export function rehypeLearningDetails() {
  return (tree) => {
    const ids = new Set();

    // Include raw-HTML caveat IDs in the chapter-wide uniqueness contract.
    (function collectIds(node) {
      if (isElement(node)) {
        const id = caveatId(node);
        if (id !== undefined) {
          if (typeof id !== 'string' || !PREMISE_ID.test(id)) throw new Error(`invalid premise ID: ${String(id)}`);
          if (ids.has(id)) throw new Error(`duplicate premise ID: ${id}`);
          ids.add(id);
        }
      }
      for (const child of node.children || []) collectIds(child);
    })(tree);

    function attachPremises(parent, insideDisclosure = false) {
      const folded = insideDisclosure || isDisclosure(parent);
      for (let index = 0; index < parent.children.length;) {
        const child = parent.children[index];
        const id = premiseComment(child);
        if (id !== null) {
          if (!isBlockContext(parent)) {
            throw new Error(`malformed premise ${id}: marker must be in a block-level context`);
          }
          if (folded) throw new Error(`premise ${id} cannot be nested in details`);
          let next = index + 1;
          while (next < parent.children.length && (isWhitespace(parent.children[next]) || parent.children[next].type === 'comment')) {
            if (premiseComment(parent.children[next])) throw new Error(`multiple premise markers target one block: ${id}`);
            next += 1;
          }
          const target = parent.children[next];
          if (!target || !isElement(target)) throw new Error(`orphan premise marker: ${id}`);
          if (isDisclosure(target)) throw new Error(`premise ${id} cannot be attached to details`);
          if (containsDisclosure(target)) throw new Error(`premise ${id} cannot annotate an element containing details`);
          if (!isBlockTarget(target)) {
            throw new Error(`malformed premise ${id}: next target must be a block element`);
          }
          if (caveatId(target)) throw new Error(`duplicate premise target: ${id}`);
          if (ids.has(id)) throw new Error(`duplicate premise ID: ${id}`);
          target.properties = target.properties || {};
          target.properties.dataCaveatId = id;
          ids.add(id);
          parent.children.splice(index, 1);
          continue;
        }
        if (isElement(child)) attachPremises(child, folded);
        index += 1;
      }
    }
    attachPremises(tree);

    (function foldTree(node) {
      if (isElement(node) && node.tagName === 'details' && containsCaveat(node)) {
        throw new Error('correctness premise/caveat cannot be nested in native details');
      }
      const disclosure = disclosureLabel(node);
      if (disclosure) foldDisclosure(node, disclosure.label, disclosure.paragraph, disclosure.strongIndex);
      for (const child of node.children || []) foldTree(child);
    })(tree);

    // Raw data-caveat-id elements never pass through comment attachment. Validate
    // the final tree in both directions: no caveat in details and no details in a caveat.
    (function validateCaveatVisibility(node) {
      const id = isElement(node) ? caveatId(node) : undefined;
      if (id !== undefined && (node.children || []).some(containsDisclosure)) {
        throw new Error(`correctness premise/caveat ${id} cannot contain details`);
      }
      for (const child of node.children || []) validateCaveatVisibility(child);
    })(tree);
  };
}
