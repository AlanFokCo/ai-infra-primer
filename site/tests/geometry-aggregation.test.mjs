import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SCRIPT = fileURLToPath(new URL('../scripts/aggregate-chapter-geometry.mjs', import.meta.url));
const ROUTE = 'models/part/chapter';
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];

const digest = (value) => createHash('sha256').update(value).digest('hex');
function writeJson(directory, name, value) {
  const text = `${JSON.stringify(value, null, 2)}\n`;
  writeFileSync(path.join(directory, name), text);
  return { path: `./${name}`, sha256: digest(text) };
}

function geometryReport({ failedViewports = [], omitMobile = false } = {}) {
  const results = VIEWPORTS.filter((viewport) => !(omitMobile && viewport.name === 'mobile')).map((viewport) => ({
    route: ROUTE,
    viewport: viewport.name,
    metrics: { articlePresent: true, firstParagraphVisible: true },
    structuralFailures: failedViewports.includes(viewport.name) ? ['fixture structural failure'] : [],
    consoleErrors: [],
  }));
  const structuralFailures = results.reduce((sum, result) => sum + result.structuralFailures.length, 0);
  return {
    tool: 'qa-chapter-geometry',
    expect: 'new',
    viewports: VIEWPORTS,
    chapterCount: 1,
    measured: results.length,
    results,
    summary: {
      structuralFailures,
      failedResults: results.filter((result) => result.structuralFailures.length).map((result) => `${result.viewport} ${result.route}`),
      firstParagraphFalseCount: 0,
      firstParagraphExceptions: [],
      consoleErrorCount: 0,
    },
  };
}

function fixture() {
  const directory = mkdtempSync(path.join(tmpdir(), 'wf-geometry-aggregate-'));
  const manifest = {
    stats: { chapters: 1 },
    dimensions: { models: { parts: [{ chapters: [{ slug: 'part/chapter' }] }] } },
  };
  const routeManifest = writeJson(directory, 'manifest.json', manifest);
  return { directory, routeManifest };
}

function configure(directory, routeManifest, sources) {
  return writeJson(directory, 'config.json', {
    version: 1,
    expectedChapters: 1,
    routeManifest,
    sources,
  }).path;
}

function runAggregator(directory, config) {
  return spawnSync(process.execPath, [
    SCRIPT,
    `--config=${path.join(directory, config)}`,
    `--out=${path.join(directory, 'coverage.json')}`,
    `--summary=${path.join(directory, 'summary.json')}`,
  ], { encoding: 'utf8' });
}

test('aggregator reproduces complete coverage with a fully recorded recovered retry', () => {
  const { directory, routeManifest } = fixture();
  const shard = writeJson(directory, 'shard.json', geometryReport({ failedViewports: ['desktop'] }));
  const retry = { ...writeJson(directory, 'retry.json', geometryReport()), role: 'retry', retryOf: './shard.json' };
  const config = configure(directory, routeManifest, [{ ...shard, role: 'shard' }, retry]);
  const result = runAggregator(directory, config);
  assert.equal(result.status, 0, `${result.stdout}\n${result.stderr}`);
  const summary = JSON.parse(readFileSync(path.join(directory, 'summary.json'), 'utf8'));
  assert.equal(summary.chapterCount, 1);
  assert.equal(summary.measured, 2);
  assert.equal(summary.uniqueRouteViewports, 2);
  assert.equal(summary.structuralFailures, 0);
  assert.equal(summary.recoveredResults.length, 1);
  assert.deepEqual(summary.recoveredResults[0], {
    route: ROUTE,
    viewport: 'desktop',
    source: './retry.json',
    recoveredFailures: ['fixture structural failure'],
  });
  assert.equal(summary.sourceReports.length, 2);
  assert.match(summary.sourceReports[0].sha256, /^[0-9a-f]{64}$/);
});

test('aggregator fails closed for a missing source report', () => {
  const { directory, routeManifest } = fixture();
  const config = configure(directory, routeManifest, [{ path: './missing.json', sha256: '0'.repeat(64), role: 'shard' }]);
  const result = runAggregator(directory, config);
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /missing.*missing\.json/i);
});

test('aggregator fails closed when a source report hash changes', () => {
  const { directory, routeManifest } = fixture();
  const source = writeJson(directory, 'shard.json', geometryReport());
  const config = configure(directory, routeManifest, [{ ...source, role: 'shard' }]);
  writeFileSync(path.join(directory, 'shard.json'), `${JSON.stringify(geometryReport({ omitMobile: true }), null, 2)}\n`);
  const result = runAggregator(directory, config);
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /hash mismatch.*shard\.json/i);
});

test('aggregator fails closed for unrecovered structural failures and missing viewports', () => {
  for (const options of [{ failedViewports: ['desktop'] }, { omitMobile: true }]) {
    const { directory, routeManifest } = fixture();
    const source = writeJson(directory, 'shard.json', geometryReport(options));
    const config = configure(directory, routeManifest, [{ ...source, role: 'shard' }]);
    const result = runAggregator(directory, config);
    assert.notEqual(result.status, 0, JSON.stringify(options));
    assert.match(result.stderr, /structural failures|missing route\/viewports/i);
  }
});
