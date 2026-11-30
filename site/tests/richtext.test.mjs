import { test } from 'node:test';
import assert from 'node:assert/strict';
import { richText, richWithBadges } from '../src/lib/richtext.mjs';

// bug ①：frontmatter anchors 含 markdown 链接 [text](url)，richText 须渲染为 <a>，
// 否则锚点面板显示字面 ](../references.md) 文本（全书终审 pre-existing bug）。
test('richText 渲染 markdown 链接为 anchor', () => {
  const out = richText('见 [gVisor, docs](/ai-infra-primer/cluster/references/)（[C] 官方）');
  assert.match(out, /<a href="\/ai-infra-primer\/cluster\/references\/">gVisor, docs<\/a>/);
  assert.ok(!out.includes(']('), '不应残留字面 ]( 链接语法');
});

test('richText 多链接 + 锚点 fragment', () => {
  const out = richText('[A](/ai-infra-primer/models/references/#a) 与 [B](https://example.com/x)');
  assert.match(out, /<a href="\/ai-infra-primer\/models\/references\/#a">A<\/a>/);
  assert.match(out, /<a href="https:\/\/example.com\/x">B<\/a>/);
});

test('richText 拒绝 javascript: 等不安全 scheme（保留字面）', () => {
  const out = richText('[x](javascript:alert(1))');
  assert.ok(!out.includes('<a href="javascript:'), '不得渲染不安全 scheme');
});

test('richText 纯文本仍 HTML 转义（无链接不误伤）', () => {
  const out = richText('a < b & c > d');
  assert.equal(out, 'a &lt; b &amp; c &gt; d');
});

test('richWithBadges 链接 + 证据徽章共存', () => {
  const out = richWithBadges('[Firecracker, repo](/ai-infra-primer/cluster/references/)（[A]，NSDI）');
  assert.match(out, /<a href="[^"]+">Firecracker, repo<\/a>/);
  assert.match(out, /badge-a/);
  assert.ok(!out.includes(']('), '不应残留字面 ](');
});
