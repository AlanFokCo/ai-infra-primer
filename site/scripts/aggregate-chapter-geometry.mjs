// Reproduce W-F0 shard+retry geometry coverage from hash-pinned source reports.
// Missing/changed inputs, incomplete route coverage, duplicate shards, invalid
// report structure, unrecovered failures, and changed adjudicated debt all fail.
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const ROOT = path.dirname(SITE);
const VIEWPORTS = [
  { name: 'desktop', width: 1440, height: 900 },
  { name: 'mobile', width: 390, height: 844 },
];
const VIEWPORT_NAMES = VIEWPORTS.map((viewport) => viewport.name);
const args = process.argv.slice(2);
const argVal = (name) => args.find((arg) => arg.startsWith(`--${name}=`))?.slice(name.length + 3) ?? null;
const configPath = path.resolve(process.cwd(), argVal('config') ?? path.join(ROOT, 'qa/wf-geometry-sources.json'));
const outPath = path.resolve(process.cwd(), argVal('out') ?? path.join(SITE, 'qa/wf-geometry-final-coverage.json'));
const summaryPath = path.resolve(process.cwd(), argVal('summary') ?? path.join(ROOT, 'qa/wf-geometry-coverage-summary.json'));
const configDirectory = path.dirname(configPath);
const sha256 = (buffer) => createHash('sha256').update(buffer).digest('hex');

function readJson(filePath) {
  try {
    return JSON.parse(readFileSync(filePath, 'utf8'));
  } catch (error) {
    throw new Error(`invalid JSON ${filePath}: ${error.message}`);
  }
}

function readHashed(entry, label) {
  if (!entry || typeof entry.path !== 'string' || !/^[0-9a-f]{64}$/.test(entry.sha256 ?? '')) {
    throw new Error(`${label} requires path and a lowercase SHA-256`);
  }
  const absolute = path.resolve(configDirectory, entry.path);
  if (!existsSync(absolute)) throw new Error(`missing input ${entry.path}`);
  const buffer = readFileSync(absolute);
  const actual = sha256(buffer);
  if (actual !== entry.sha256) throw new Error(`hash mismatch ${entry.path}: expected ${entry.sha256}, got ${actual}`);
  let value;
  try {
    value = JSON.parse(buffer.toString('utf8'));
  } catch (error) {
    throw new Error(`invalid JSON ${entry.path}: ${error.message}`);
  }
  return { entry, absolute, value };
}

function routesFromManifest(manifest, expectedChapters) {
  const routes = [];
  for (const [dimension, record] of Object.entries(manifest?.dimensions ?? {})) {
    for (const part of record.parts ?? []) {
      for (const chapter of part.chapters ?? []) routes.push(`${dimension}/${chapter.slug}`);
    }
  }
  if (routes.length !== expectedChapters || manifest?.stats?.chapters !== expectedChapters || new Set(routes).size !== routes.length) {
    throw new Error(`route manifest count/uniqueness mismatch: expected ${expectedChapters}, enumerated ${routes.length}, stats ${manifest?.stats?.chapters}`);
  }
  return routes;
}

function validateReport(report, source) {
  const label = source.entry.path;
  if (report?.tool !== 'qa-chapter-geometry' || report.expect !== 'new' || !Array.isArray(report.results)) {
    throw new Error(`structural report failure ${label}: tool/expect/results`);
  }
  if (JSON.stringify((report.viewports ?? []).map((viewport) => viewport.name)) !== JSON.stringify(VIEWPORT_NAMES)) {
    throw new Error(`structural report failure ${label}: viewports`);
  }
  const keys = new Set();
  const routes = new Set();
  for (const result of report.results) {
    if (!result || typeof result.route !== 'string' || !VIEWPORT_NAMES.includes(result.viewport) ||
        typeof result.metrics !== 'object' || result.metrics === null ||
        !Array.isArray(result.structuralFailures) || result.structuralFailures.some((failure) => typeof failure !== 'string') ||
        !Array.isArray(result.consoleErrors) || result.consoleErrors.some((error) => typeof error !== 'string')) {
      throw new Error(`structural report failure ${label}: invalid result row`);
    }
    const key = `${result.route}|${result.viewport}`;
    if (keys.has(key)) throw new Error(`structural report failure ${label}: duplicate ${key}`);
    keys.add(key);
    routes.add(result.route);
  }
  const structuralFailures = report.results.reduce((sum, result) => sum + result.structuralFailures.length, 0);
  const consoleErrorCount = report.results.reduce((sum, result) => sum + result.consoleErrors.length, 0);
  const firstParagraphFalseCount = report.results.filter((result) => result.metrics.articlePresent && !result.metrics.firstParagraphVisible).length;
  if (report.chapterCount !== routes.size || report.measured !== report.results.length ||
      report.summary?.structuralFailures !== structuralFailures ||
      report.summary?.consoleErrorCount !== consoleErrorCount ||
      report.summary?.firstParagraphFalseCount !== firstParagraphFalseCount) {
    throw new Error(`structural report failure ${label}: count/summary mismatch`);
  }
  return { ...source, report };
}

function firstParagraphKeys(results) {
  return results.filter((result) => result.metrics.articlePresent && !result.metrics.firstParagraphVisible)
    .map((result) => `${result.route}|${result.viewport}`).sort();
}

function consoleErrorKeys(results) {
  return results.flatMap((result) => result.consoleErrors.map((error) => `${result.route}|${result.viewport}|${error}`)).sort();
}

try {
  const config = readJson(configPath);
  if (config?.version !== 1 || !Number.isInteger(config.expectedChapters) || config.expectedChapters < 1 || !Array.isArray(config.sources) || config.sources.length === 0) {
    throw new Error('config requires version=1, expectedChapters>=1, and non-empty sources');
  }
  const routeManifest = readHashed(config.routeManifest, 'routeManifest');
  const routes = routesFromManifest(routeManifest.value, config.expectedChapters);
  const expectedKeys = new Set(routes.flatMap((route) => VIEWPORT_NAMES.map((viewport) => `${route}|${viewport}`)));
  const loadedSources = config.sources.map((source) => {
    const loaded = readHashed(source, 'source report');
    return validateReport(loaded.value, loaded);
  });
  const selected = new Map();
  const recoveredResults = [];

  for (let sourceIndex = 0; sourceIndex < loadedSources.length; sourceIndex += 1) {
    const source = loadedSources[sourceIndex];
    const role = source.entry.role ?? 'shard';
    if (!['shard', 'retry'].includes(role)) throw new Error(`invalid source role ${source.entry.path}: ${role}`);
    let retryTarget = -1;
    if (role === 'retry') {
      if (typeof source.entry.retryOf !== 'string') throw new Error(`retry source ${source.entry.path} requires retryOf`);
      const retryOf = path.resolve(configDirectory, source.entry.retryOf);
      retryTarget = loadedSources.findIndex((candidate, index) => index < sourceIndex && candidate.absolute === retryOf);
      if (retryTarget < 0) throw new Error(`retry source ${source.entry.path} must follow retryOf ${source.entry.retryOf}`);
    }
    for (const result of source.report.results) {
      const key = `${result.route}|${result.viewport}`;
      if (!expectedKeys.has(key)) throw new Error(`unknown route/viewport in ${source.entry.path}: ${key}`);
      const previous = selected.get(key);
      if (previous && (role !== 'retry' || previous.sourceIndex !== retryTarget)) {
        throw new Error(`duplicate shard coverage ${key} in ${source.entry.path}`);
      }
      if (role === 'retry') {
        const target = loadedSources[retryTarget];
        if (!target.report.results.some((candidate) => `${candidate.route}|${candidate.viewport}` === key)) {
          throw new Error(`retry ${source.entry.path} introduces ${key} absent from retryOf`);
        }
        if (previous && previous.result.structuralFailures.length > 0 && result.structuralFailures.length === 0) {
          recoveredResults.push({
            route: result.route,
            viewport: result.viewport,
            source: source.entry.path,
            recoveredFailures: previous.result.structuralFailures,
          });
        }
      }
      selected.set(key, { result, sourceIndex });
    }
  }

  const orderedResults = routes.flatMap((route) => VIEWPORT_NAMES.map((viewport) => selected.get(`${route}|${viewport}`)?.result).filter(Boolean));
  const missingRouteViewports = [...expectedKeys].filter((key) => !selected.has(key)).sort();
  const structuralFailures = orderedResults.reduce((sum, result) => sum + result.structuralFailures.length, 0);
  const firstParagraphExceptions = orderedResults
    .filter((result) => result.metrics.articlePresent && !result.metrics.firstParagraphVisible)
    .map((result) => ({
      route: result.route,
      viewport: result.viewport,
      firstParagraphTop: result.metrics.firstParagraphTop ?? null,
      viewportHeight: result.metrics.viewportHeight ?? null,
      firstHeadingVisible: result.metrics.firstHeadingVisible ?? null,
      firstParagraphText: result.metrics.firstParagraphText ?? null,
    }));
  const summary = {
    version: 1,
    routeManifest: { path: config.routeManifest.path, sha256: config.routeManifest.sha256 },
    sourceReports: loadedSources.map((source) => ({
      path: source.entry.path,
      sha256: source.entry.sha256,
      role: source.entry.role ?? 'shard',
      ...(source.entry.retryOf ? { retryOf: source.entry.retryOf } : {}),
      chapterCount: source.report.chapterCount,
      measured: source.report.measured,
      structuralFailures: source.report.summary.structuralFailures,
    })),
    chapterCount: routes.length,
    measured: orderedResults.length,
    uniqueRouteViewports: selected.size,
    missingRouteViewports,
    structuralFailures,
    failedResults: orderedResults.filter((result) => result.structuralFailures.length).map((result) => `${result.viewport} ${result.route}`),
    recoveredResults,
    firstParagraphFalseCount: firstParagraphExceptions.length,
    consoleErrorCount: orderedResults.reduce((sum, result) => sum + result.consoleErrors.length, 0),
  };

  if (config.debtReference) {
    const debt = readHashed(config.debtReference, 'debtReference');
    const debtReport = validateReport(debt.value, debt).report;
    const firstParagraphMatches = JSON.stringify(firstParagraphKeys(orderedResults)) === JSON.stringify(firstParagraphKeys(debtReport.results));
    const consoleErrorsMatch = JSON.stringify(consoleErrorKeys(orderedResults)) === JSON.stringify(consoleErrorKeys(debtReport.results));
    summary.debtReference = {
      path: config.debtReference.path,
      sha256: config.debtReference.sha256,
      firstParagraphFalseCount: debtReport.summary.firstParagraphFalseCount,
      consoleErrorCount: debtReport.summary.consoleErrorCount,
      firstParagraphExceptionSetMatches: firstParagraphMatches,
      consoleErrorMultisetMatches: consoleErrorsMatch,
    };
  }

  const report = {
    tool: 'aggregate-chapter-geometry',
    derivedEvidence: 'shard+retry; not a monolithic runner result',
    generatedAt: new Date().toISOString(),
    expect: 'new',
    viewports: VIEWPORTS,
    chapterCount: summary.chapterCount,
    measured: summary.measured,
    results: orderedResults,
    summary: { ...summary, firstParagraphExceptions },
  };
  mkdirSync(path.dirname(outPath), { recursive: true });
  mkdirSync(path.dirname(summaryPath), { recursive: true });
  writeFileSync(outPath, `${JSON.stringify(report, null, 2)}\n`);
  writeFileSync(summaryPath, `${JSON.stringify(summary, null, 2)}\n`);
  console.log(`[geo-aggregate] chapterCount=${summary.chapterCount}`);
  console.log(`[geo-aggregate] measured=${summary.measured}`);
  console.log(`[geo-aggregate] uniqueRouteViewports=${summary.uniqueRouteViewports}`);
  console.log(`[geo-aggregate] missing=${missingRouteViewports.length}`);
  console.log(`[geo-aggregate] structuralFailures=${structuralFailures}`);
  console.log(`[geo-aggregate] recoveredRetries=${recoveredResults.length}`);
  console.log(`[geo-aggregate] firstParagraphFalseCount=${summary.firstParagraphFalseCount}`);
  console.log(`[geo-aggregate] consoleErrorCount=${summary.consoleErrorCount}`);
  console.log(`[geo-aggregate] summary → ${summaryPath}`);
  console.log(`[geo-aggregate] output → ${outPath}`);
  if (missingRouteViewports.length) throw new Error(`missing route/viewports: ${missingRouteViewports.join(', ')}`);
  if (structuralFailures) throw new Error(`unrecovered structural failures: ${structuralFailures} (${summary.failedResults.join(', ')})`);
  if (summary.debtReference && (!summary.debtReference.firstParagraphExceptionSetMatches || !summary.debtReference.consoleErrorMultisetMatches)) {
    throw new Error('adjudicated first-paragraph/console-error debt reference mismatch');
  }
  console.log('[geo-aggregate] PASS');
} catch (error) {
  console.error(`[geo-aggregate] FAIL: ${error.message}`);
  process.exitCode = 1;
}
