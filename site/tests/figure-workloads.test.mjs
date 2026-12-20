import { test } from 'node:test';
import assert from 'node:assert/strict';
import { FIGURES } from '../scripts/lib/figures/inference-part04.mjs';
import { continuousMiniStates } from '../scripts/lib/figures/learning/continuous-batching.mjs';

// W-F1 final mini-only contract (supersedes the W-F0 interim errata test):
// the hero figure is now ONLY the Orca Fig.1 mini mechanism timeline (R1–R4 + R5@iter3).
// The aggregate workload (8 simultaneous, 7×64+512, η=960/4096≈23.4%), the 1/η gain,
// and the padding example stay in the chapter's static Markdown — never in this figure.
// The no-mixed-workload assertion is retained: the figure must not call the mini rows
// "同一批请求" nor reuse the aggregate numbers. 17/32 is the mini timeline's OWN static
// accounting (R1–R4 only, R5 excluded) and is allowed; 23.4% / 960/4096 are not.
const continuousBatchingFigure = FIGURES.find(
  (fig) =>
    fig.dim === 'inference' &&
    fig.slug === '04-scheduling-and-batching/01-continuous-batching' &&
    fig.replacesBlock === 0,
);

const AGGREGATE_TOKENS = [/23\.4/, /960\s*\/\s*4096/, /4\.27/, /65\.6/, /另一组 8 条请求/, /聚合示例/, /padding 是另一项浪费/];

test('continuous batching hero is mini-only with no aggregate workload leakage', () => {
  assert.ok(continuousBatchingFigure, '注册图 inference/04-scheduling-and-batching/01-continuous-batching#block-0 不存在');
  assert.equal(continuousBatchingFigure.replacesBlock, 0);

  for (const state of continuousMiniStates()) {
    for (const layout of ['desktop', 'mobile']) {
      const svg = continuousBatchingFigure.svg({ layout, state: state.id });
      // retained no-mixed-workload assertion
      assert.doesNotMatch(svg, /同一批请求/, `${state.id}/${layout} mixes workloads`);
      for (const re of AGGREGATE_TOKENS) {
        assert.doesNotMatch(svg, re, `${state.id}/${layout} leaks aggregate token ${re}`);
      }
      assert.match(svg, /机制示意|mini 时间线/, `${state.id}/${layout} must be the mini mechanism timeline`);
      assert.match(svg, /R1/);
      assert.match(svg, /R5/);
    }
  }
});

test('mini static accounting 17/32 is scoped to R1–R4 and distinct from the aggregate', () => {
  const svg = continuousBatchingFigure.svg({ layout: 'desktop', state: 'iter-8' });
  // 17/32 belongs to the mini timeline's own R1–R4 static count, not the aggregate.
  assert.match(svg, /17\s*\/\s*32/);
  assert.match(svg, /R1–R4/);
  for (const re of [/23\.4/, /960\s*\/\s*4096/]) assert.doesNotMatch(svg, re);
});

test('mini distinction is carried by the outer scene label, not per-panel AT claims', () => {
  const svg = continuousBatchingFigure.svg();
  // Root role="img" carries a comprehensive mini label; no separate aggregate group label.
  const rootLabel = svg.match(/<svg[^>]*\baria-label="([^"]*)"/)?.[1] ?? '';
  assert.match(rootLabel, /mini 时间线/);
  assert.match(rootLabel, /R1–R4/);
  assert.match(rootLabel, /R5/);
  for (const re of AGGREGATE_TOKENS) assert.doesNotMatch(rootLabel, re);
  // No per-panel <g role="group"> aggregate claim survives under root role="img".
  const groupLabels = [...svg.matchAll(/<g\b[^>]*\baria-label="([^"]*)"[^>]*>/g)].map((m) => m[1]);
  assert.ok(!groupLabels.some((label) => /聚合|另一组 8 条/.test(label)), 'aggregate panel group must be gone');
});
