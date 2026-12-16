// W-F0 Task 6: deterministic project semantic-palette gate.
// No dataviz-skill installation path or runtime dependency is used.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { validatePalette } from './lib/palette-validator.mjs';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const tokens = readFileSync(path.join(SITE, 'src/styles/tokens.css'), 'utf8');
const roots = [...tokens.matchAll(/:root\s*\{([^}]+)\}/g)].map((match) => match[1]);

function token(body, name) {
  const match = body.match(new RegExp(`--${name}\\s*:\\s*(#[0-9a-fA-F]{6})\\b`));
  if (!match) throw new Error(`missing semantic token --${name}`);
  return match[1].toLowerCase();
}

export function readProjectPalette(mode) {
  const body = mode === 'light'
    ? roots.find((root) => token(root, 'bg-primary') === '#ffffff')
    : roots.find((root) => token(root, 'bg-primary') === '#000000');
  if (!body) throw new Error(`cannot locate ${mode} semantic root`);
  return {
    mode,
    surface: token(body, 'bg-elevated'),
    colors: [token(body, 'accent'), token(body, 'seal-brand')],
    badPair: [token(body, 'accent'), token(body, 'accent-hover')],
  };
}

function report(result) {
  for (const check of result.checks) {
    console.log(`  [${check.status.toUpperCase().padEnd(4)}] ${check.name.padEnd(22)} ${check.detail}`);
  }
}

function validateProject(mode) {
  const palette = readProjectPalette(mode);
  const result = validatePalette(palette.colors, palette);
  console.log(`[palette] ${mode}: ${palette.colors.join(',')} on ${palette.surface}`);
  report(result);
  return result.ok;
}

const args = process.argv.slice(2);
let selfTest = false;
let mode = 'light';
let modeSeen = false;
let invalid = false;
for (let index = 0; index < args.length; index += 1) {
  const arg = args[index];
  if (arg === '--self-test') selfTest = true;
  else if (arg === '--mode') {
    mode = args[++index] ?? '';
    modeSeen = true;
  } else if (arg.startsWith('--mode=')) {
    mode = arg.slice('--mode='.length);
    modeSeen = true;
  } else invalid = true;
}
if (!['light', 'dark'].includes(mode) || invalid || (selfTest && modeSeen)) {
  console.error('usage: node scripts/qa-figure-palette.mjs [--mode light|dark] | [--self-test]');
  process.exit(2);
}

if (selfTest) {
  const projectOk = ['light', 'dark'].every(validateProject);
  const bad = readProjectPalette('light');
  const rejected = validatePalette(bad.badPair, bad);
  console.log(`[palette] deliberate low-separation pair: ${bad.badPair.join(',')}`);
  report(rejected);
  const selfOk = projectOk && !rejected.ok;
  console.log(`[palette] self-test ${selfOk ? 'PASS' : 'FAIL'}: project palettes pass; bad pair ${rejected.ok ? 'incorrectly passed' : 'failed as required'}`);
  process.exit(selfOk ? 0 : 1);
}

const ok = validateProject(mode);
console.log(`[palette] ${mode} ${ok ? 'PASS' : 'FAIL'}`);
process.exit(ok ? 0 : 1);
