import { test } from 'node:test';
import assert from 'node:assert/strict';
import { FIGURES } from '../scripts/lib/figures/inference-part04.mjs';

// W-F0 先行事实修正：staticVsContinuous 把两套 workload 混排——
// 上：Orca Fig.1 结构的 mini 机制时间线（R1–R4 + R5@iter3）；
// 下：另一组 8 条同时到达、输出 7×64+512 的聚合示例（η=960/4096）。
// 本测试锁死两套 workload 的显式分名，防止回退到「同一批请求」的混排叙述。
const continuousBatchingFigure = FIGURES.find(
  (fig) =>
    fig.dim === 'inference' &&
    fig.slug === '04-scheduling-and-batching/01-continuous-batching' &&
    fig.replacesBlock === 0,
);

const accessibleGroupLabels = (svg) =>
  [...svg.matchAll(/<g\b[^>]*\baria-label="([^"]*)"[^>]*>/g)].map((m) => m[1]);

test('continuous batching 图显式区分 mini 时间线与独立聚合示例', () => {
  assert.ok(continuousBatchingFigure, '注册图 inference/04-scheduling-and-batching/01-continuous-batching#block-0 不存在');
  assert.equal(continuousBatchingFigure.replacesBlock, 0);
  const svg = continuousBatchingFigure.svg();

  assert.doesNotMatch(svg, /同一批请求/);
  assert.match(svg, /机制示意/);
  assert.match(svg, /R1/);
  assert.match(svg, /R5/);
  assert.match(svg, /另一组 8 条请求/);
  assert.match(svg, /960 \/ 4096/);
  // 17/32 是 mini 时间线的 static 利用率，不属于本聚合示例；errata 阶段不得混入。
  assert.doesNotMatch(svg, /17\s*\/\s*32/);
});

test('mini 面板与 aggregate 面板具有不同的可访问标签', () => {
  const svg = continuousBatchingFigure.svg();
  const labels = accessibleGroupLabels(svg);
  const mini = labels.find((label) => /机制示意/.test(label) && /mini 时间线/.test(label));
  const aggregate = labels.find((label) => /另一组 8 条请求/.test(label) && /聚合示例/.test(label));

  assert.ok(mini, `缺少 mini 时间线分组 aria-label；实际分组标签: ${JSON.stringify(labels)}`);
  assert.ok(aggregate, `缺少独立聚合示例分组 aria-label；实际分组标签: ${JSON.stringify(labels)}`);
  assert.notEqual(mini, aggregate);
  assert.match(aggregate, /7×64 \+ 512/);
});