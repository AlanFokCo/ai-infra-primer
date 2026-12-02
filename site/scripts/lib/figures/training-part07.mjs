// training Part 7（07-pretraining）场景图：数据管线 / 过滤横评 / LSH S 曲线 / packing 效率 /
// 四家 LR 曲线 / batch ramp / µP 宽度缩放 / µTransfer / spike 先行 / 四类触发 / 检测流水线 /
// 干预阶梯 / checkpoint 五分量 / 14N 字节 / dist-ckpt 重分片 / async save 泳道 / 最优间隔 /
// 三带分界 / 扩窗成本 / 训练≠推理。
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言参考试点 gpu-p02.mjs。
// 脉冲统一用页面级 PULSE_GRAD_ID（Chapter.astro / fig-check 注入 defs）；reduced-motion 静态终态由 figure.css 兜底。
// 内容全部来自章节原文（数字、机制措辞）；replacesBlock 只计无语言围栏。

import { scene, edge, cap as kitCap, matrix, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径
const easePulse = (d, delay, dur = 1.8, r = 4) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/></circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 常用渐变组
const G = {
  warm: ['warm', '#f7edde', '#f0e1c8'],
  sealwash: ['sealwash', '#f8ebe6', '#f1d8cf'],
  cool: ['cool', '#eef1f4', '#e2e7ec'],
  cool2: ['cool2', '#e9edf2', '#d9e1ea'],
  green: ['green', '#ecf2ec', '#dfe9df'],
  neutral: ['neutral', '#f4f0e3', '#ece4d0'],
  seal: ['seal', '#c4503f', '#a83228'],
  panel: ['panel', '#fbf7ef', '#f4ecdd'],
};
const S = { warm: '#cbb98d', sealwash: '#cf9d92', cool: '#aebcd2', cool2: '#9fb0c6', green: '#a9bfa9', neutral: '#c6c0af', seal: '#a83228', panel: '#cbb98d' };
const allGrads = (UID) => gradDefs(UID, Object.values(G));

// 左名/右指标双栏卡
const dualCard = (UID, g, x, y, w, h, name, sub, right, rsub, hot = false) => {
  const out = [gradCard(UID, g, x, y, w, h, S[g])];
  out.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13">${name}</text>`);
  if (sub) out.push(`<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="9">${sub}</text>`);
  if (right) out.push(`<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="11.5"${hot ? ' style="fill:var(--seal-deep)" font-weight="650"' : ' style="fill:var(--ink-soft)"'}>${right}</text>`);
  if (rsub) out.push(`<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9">${rsub}</text>`);
  return out.join('');
};

/* ============================================================
 * 7.1 §1（block 0）— 数据管线五站 + FineWeb 漏斗
 * ============================================================ */
function dataPipeline() {
  const UID = 'p7a';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '五段管线：从网页快照到训练张量 —— token 量级沿站递减，每个决策靠代理规模消融背书（§7）', { size: 12, color: 'var(--ink-soft)' }));

  const xs = [22, 160, 298, 436, 574];
  const defs = [
    ['来源', '网页快照 · 书籍 · 代码', 'warm'],
    ['过滤（§2）', '启发式 · 分类器 · ppl', 'neutral'],
    ['去重（§3）', 'MinHash/LSH · Bloom', 'neutral'],
    ['配比（§4）', '手工表 · DoReMi · 课程', 'cool'],
    ['tokenize+pack（§6）', '定长 packed 序列', 'green'],
  ];
  defs.forEach(([title, sub, g], i) => {
    body.push(gradCard(UID, g, xs[i], 48, 124, 58, S[g]));
    body.push(`<text class="dia-title" x="${xs[i] + 62}" y="72" text-anchor="middle" font-size="11.5">${title}</text>`);
    body.push(`<text class="dia-sub" x="${xs[i] + 62}" y="90" text-anchor="middle" font-size="8.5">${sub}</text>`);
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge([xs[i] + 124, 77], [xs[i + 1], 77], { pulse: true, dur: 1.2, delay: i * 0.25, uid: UID, eid: i }));
    body.push(arrowHead(xs[i + 1], 77, 1, 0));
  }

  // FineWeb 漏斗（3 px/T，同一比例）
  body.push(cap(36, 130, 'FineWeb 实测：token 量级沿管线递减（条宽 3 px/T，同一比例）', { size: 10 }));
  const funnel = [[36, 108, '36T tok', '基础过滤后（§3.3）'], [200, 60, '20T tok', '逐快照 MinHash 后（§3.4）'], [330, 45, '15T tok', 'C4 式 + 三条启发式后（§3.6）']];
  funnel.forEach(([x, w, lab, note], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.3).toFixed(2)}" x="${x}" y="140" width="${w}" height="16" rx="4" fill="url(#${UID}-${i === 2 ? 'seal' : 'warm'})"/>`);
    body.push(cap(x, 178, lab, { mono: true, size: 10.5, color: 'var(--ink)' }));
    body.push(cap(x, 192, note, { size: 8.5 }));
  });
  body.push(edge([146, 148], [198, 148], { pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'f0' }));
  body.push(arrowHead(198, 148, 1, 0));
  body.push(cap(172, 166, '去重', { size: 8.5, anchor: 'middle' }));
  body.push(edge([262, 148], [328, 148], { pulse: true, dur: 1.1, delay: 0.7, uid: UID, eid: 'f1' }));
  body.push(arrowHead(328, 148, 1, 0));
  body.push(cap(295, 166, '过滤', { size: 8.5, anchor: 'middle' }));

  // 配比站：Llama-3 最终表（2.4 px/%）
  body.push(cap(430, 130, 'Llama-3 最终配比表（§4，2.4 px/%）', { size: 10 }));
  const segs = [[50, 'seal'], [25, 'cool2'], [17, 'neutral'], [8, 'warm']];
  let cx = 430;
  segs.forEach(([w, g], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(0.9 + i * 0.15).toFixed(2)}" x="${cx}" y="140" width="${(w * 2.4).toFixed(1)}" height="16" rx="3" fill="url(#${UID}-${g})"/>`);
    cx += w * 2.4 + 2;
  });
  body.push(cap(430, 178, '50/25/17/8', { mono: true, size: 10.5, color: 'var(--ink)' }));
  body.push(cap(430, 206, '通用知识 / 数学推理 / 代码 / 多语', { size: 8.5 }));

  // pack 站输出
  for (let i = 0; i < 6; i++)
    body.push(`<rect class="dia-mx-warm sig-cell" style="--i:${(1.4 + i * 0.12).toFixed(2)}" x="${36 + i * 18}" y="206" width="15" height="14" rx="3"/>`);
  body.push(cap(150, 217, '[B, T] int32 —— 下游唯一直接消费的形态', { mono: true, size: 10, color: 'var(--ink)' }));

  body.push(`<rect x="36" y="236" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 253, '每个决策先过代理消融：1.71B 模型、70 余次对照、约 8 万 H100 小时（§7）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 280, 'GLM-4.5 过滤段多挂一道 SemDedup（语义近重）；DCLM 同位用 Bloom filter（10TB 以上更好扩展）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 294, body, { label: '数据管线五站：来源、过滤、去重、配比、tokenize+pack；FineWeb 36T→20T→15T 漏斗按 3px/T 同比例，Llama-3 配比 50/25/17/8，输出 [B,T] int32' }).svg();
}

/* ============================================================
 * 7.1 §2（afterHeading）— 过滤三类：启发式三条 + DCLM 七方案横评
 * ============================================================ */
function filterRank() {
  const UID = 'p7b';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '过滤：三类手段串联，各拦一种形态的低质 —— 便宜按单文档处理成本衡量', { size: 12, color: 'var(--ink-soft)' }));

  // 左：FineWeb 三条启发式（8 px/%）
  body.push(gradCard(UID, 'panel', 36, 48, 300, 160, S.panel));
  body.push(cap(52, 70, 'FineWeb 三条启发式（§3.6，条宽 8 px/%）', { size: 10, color: 'var(--ink-soft)' }));
  const rules = [['行末标点行占比 ≤ 0.12', 10.14], ['重复行字符占比 ≥ 0.1', 12.47], ['短行(<30字符)占比 ≥ 0.67', 3.73]];
  rules.forEach(([lab, v], i) => {
    const y = 92 + i * 34;
    body.push(cap(52, y, lab, { size: 9 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.25).toFixed(2)}" x="52" y="${y + 6}" width="${(v * 8).toFixed(1)}" height="10" rx="3" fill="url(#${UID}-warm)"/>`);
    body.push(cap(52 + v * 8 + 8, y + 15, `删 ${v}%`, { mono: true, size: 9, color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 196, '并集删 ~22%，聚合基准分反升 ~1pp', { size: 9.5, color: 'var(--ink-soft)' }));

  // 左下：fastText 配方
  body.push(gradCard(UID, 'green', 36, 224, 300, 84, S.green));
  body.push(cap(52, 246, 'fastText 二分类器配方（DCLM）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 264, '正例：OpenHermes-2.5 指令 + ELI5 高分帖', { size: 9 }));
  body.push(cap(52, 280, '负例：RefinedWeb 随机网页抽样', { size: 9 }));
  body.push(cap(52, 296, '训练集 ~40 万文档、两类各半', { size: 9 }));

  // 右：DCLM 七方案（截断尺度 (score−25)×28 px）
  body.push(gradCard(UID, 'panel', 360, 48, 324, 260, S.panel));
  body.push(cap(376, 70, 'DCLM 七方案 Core 均分（1B-1x，Table 4）', { size: 10, color: 'var(--ink-soft)' }));
  const schemes = [['fastText 分类器', 30.2, true], ['top-k logit', 29.2], ['perplexity', 29.0], ['AskLLM', 28.6], ['BGE 嵌入', 27.2], ['SemDedup', 27.1], ['PageRank 前20%', 26.1]];
  schemes.forEach(([name, v, hot], i) => {
    const y = 92 + i * 28;
    const w = (v - 25) * 28;
    body.push(cap(376, y, name, { size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: hot ? '650' : undefined }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.15).toFixed(2)}" x="470" y="${y - 9}" width="${w.toFixed(1)}" height="12" rx="3" fill="url(#${UID}-${hot ? 'seal' : 'cool'})"/>`);
    body.push(cap(470 + w + 6, y, v.toFixed(1), { mono: true, size: 9, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(376, 278, '1B-1x = 1B 参数 × Chinchilla 最优 token 量（约 20× 参数）；2x 翻倍', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(376, 296, '条长 =（Core 分 − 25）× 28 px（截断尺度）；保留前 10% 优于 15%/20%', { size: 8.5 }));

  body.push(`<rect x="36" y="324" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 341, '正例选择比换算法影响更大：换正例集 Core 分在 34.7–37.5 摆动；perplexity 输 1pp+ 且更贵，退居次要', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 366, 'GLM-4.5 在 MinHash 之外加 SemDedup：模板页语义近似但逐字不重复，n-gram 重合不灵敏（§2 末）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 380, body, { label: '过滤三类：FineWeb 三条启发式删 10.14/12.47/3.73% 并集 22%；DCLM 七方案 Core 均分 fastText 30.2 居首，截断尺度条；正例选择影响大于算法' }).svg();
}

/* ============================================================
 * 7.1 §3（afterHeading）— MinHash/LSH：签名桶 + S 曲线
 * ============================================================ */
function lshBanding() {
  const UID = 'p7c';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '去重：签名比较替代两两比较 —— 112 个哈希分 14 桶，任一桶 8 位全同即候选', { size: 12, color: 'var(--ink-soft)' }));

  // 左：签名网格 14 桶 × 8 位
  body.push(gradCard(UID, 'panel', 36, 48, 250, 192, S.panel));
  body.push(cap(52, 70, '文档 A：112 哈希 = 14 桶 × 8 位（FineWeb §3.4）', { size: 9.5, color: 'var(--ink-soft)' }));
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 14; c++) {
      const hot = c === 5;
      const x = 52 + c * 15, y = 84 + r * 15;
      if (hot) body.push(`<rect class="sig-cell" style="--i:${(0.3 + r * 0.1).toFixed(2)}" x="${x}" y="${y}" width="12" height="12" rx="3" fill="var(--seal)"/>`);
      else body.push(`<rect class="dia-mx-warm" x="${x}" y="${y}" width="12" height="12" rx="3"/>`);
    }
  }
  body.push(cap(52, 222, '与文档 B 的同桶 8 位逐位全同 → 判候选重复对', { size: 9.5, color: 'var(--seal-deep)' }));

  // 右：S 曲线 P = 1-(1-s^8)^14
  body.push(gradCard(UID, 'panel', 310, 48, 374, 192, S.panel));
  const X = (s) => 330 + s * 330;
  const Y = (p) => 210 - p * 140;
  body.push(`<line class="dia-edge strong" x1="330" y1="210" x2="660" y2="210"/>`);
  body.push(`<line class="dia-edge" x1="330" y1="70" x2="330" y2="210"/>`);
  body.push(cap(330, 62, '候选概率 P', { size: 9 }));
  body.push(cap(660, 228, '真实相似度 s', { size: 9, anchor: 'end' }));
  let d = `M${X(0)} ${Y(0)}`;
  for (let i = 1; i <= 60; i++) {
    const s = i / 60;
    d += ` L${X(s).toFixed(1)} ${Y(1 - Math.pow(1 - Math.pow(s, 8), 14)).toFixed(1)}`;
  }
  body.push(`<path d="${d}" fill="none" stroke="var(--seal)" stroke-width="2.2" stroke-linecap="round"/>`);
  body.push(easePulse(d, 0.5, 3, 3.6));
  body.push(`<line x1="${X(0.75)}" y1="70" x2="${X(0.75)}" y2="210" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 4" opacity="0.5"/>`);
  const pts = [[0.5, 0.053, 's=0.5 → 0.053'], [0.75, 0.771, 's=0.75 → 0.771'], [0.9, 0.9995, 's=0.9 → 0.9995']];
  pts.forEach(([s, p, lab]) => {
    body.push(`<circle cx="${X(s)}" cy="${Y(p)}" r="4" fill="var(--seal)"/>`);
    body.push(cap(X(s) - 8, Y(p) - 8, lab, { mono: true, size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  });
  body.push(cap(X(0.75) - 6, 76, '目标阈值 0.75', { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));

  body.push(cap(36, 258, '读法：0.75 处约四分之三被捞出，0.9 处几乎不漏；半相似文档九成五不会被误判成候选', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(`<rect x="36" y="272" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 289, '阈值附近的漏检与误检由 b、r 两个旋钮显式控制 —— 近似且可调，是相对精确去重的核心卖点', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 316, '判重后传递聚类每簇留一篇；逐快照独立去重产 20T，全局去重到 4T 反伤性能（§3）；m=112、J=0.75 处估计 std ≈ 0.041', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 330, body, { label: 'MinHash/LSH：112 哈希分 14 桶×8 位，highlighted 桶与另一篇签名同桶逐位全同判候选；S 曲线 P=1-(1-s^8)^14 标 0.5/0.75/0.9 三点，阈值由 b,r 控制' }).svg();
}

/* ============================================================
 * 7.1 §6（afterHeading）— packing 效率 + 跨文档 mask 三路线
 * ============================================================ */
function packingEta() {
  const UID = 'p7d';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '同样的 GPU 小时，pack 多喂一半以上有效 token —— E[L]=2000、T=4096', { size: 12, color: 'var(--ink-soft)' }));

  // 两条序列条（300 px = 4096 tokens）
  const U = 300 / 4096;
  body.push(cap(36, 56, '不 pack：一文档 + 尾部 pad（pad 被 mask，算力白花）', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="36" y="64" width="${(2000 * U).toFixed(1)}" height="22" rx="4" fill="url(#${UID}-warm)"/>`);
  body.push(`<rect x="${36 + 2000 * U}" y="64" width="${(2096 * U).toFixed(1)}" height="22" rx="4" fill="none" stroke="var(--rule)" stroke-width="1.1" stroke-dasharray="4 3"/>`);
  body.push(cap(350, 80, 'η_pad ≈ 0.49', { size: 11, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 104, '顺序 pack：文档逐条填入，只浪费边界残尾 ≈ E[L]/2', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="36" y="112" width="${(3096 * U).toFixed(1)}" height="22" rx="4" fill="url(#${UID}-green)"/>`);
  body.push(`<rect x="${36 + 3096 * U}" y="112" width="${(1000 * U).toFixed(1)}" height="22" rx="4" fill="none" stroke="var(--rule)" stroke-width="1.1" stroke-dasharray="4 3"/>`);
  body.push(`<line x1="${36 + 2000 * U}" y1="112" x2="${36 + 2000 * U}" y2="134" stroke="var(--paper-raised)" stroke-width="1.5"/>`);
  body.push(cap(350, 128, 'η_pack ≈ 0.76', { size: 11, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 152, '条宽按 token 数同比例：300 px = 4096 tokens；虚线段 = 被 mask 的 pad / 残尾', { size: 8.5, color: 'var(--ink-faint)' }));

  // 跨文档 mask
  body.push(cap(36, 180, 'pack 后一条序列装多篇文档：跨文档 attention 的处置（§6）', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(matrix({ x: 60, y: 196, n: 6, cell: 14, gap: 2, on: (i, j) => i >= j }));
  body.push(cap(60, 300, '默认 causal：后文看到前序文档', { size: 9 }));
  body.push(cap(60, 314, 'GPT-3 / DSv3：不 mask，换吞吐', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(matrix({ x: 250, y: 196, n: 6, cell: 14, gap: 2, on: (i, j) => i >= j && Math.floor(i / 3) === Math.floor(j / 3) }));
  body.push(cap(250, 300, '块对角：文档内 causal、跨文档全零', { size: 9 }));
  body.push(cap(250, 314, '现代开放栈默认：语义干净', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(60, 330, 'position: 0 1 2 3 4 5', { mono: true, size: 8.5 }));
  body.push(cap(250, 330, 'position: 0 1 2 0 1 2（逐文档重置）', { mono: true, size: 8.5 }));

  body.push(gradCard(UID, 'cool', 470, 196, 214, 100, S.cool));
  body.push(cap(486, 218, 'FlashAttention varlen', { size: 11, weight: '650' }));
  body.push(cap(486, 238, 'flash_attn_varlen_func', { mono: true, size: 9 }));
  body.push(cap(486, 256, 'cu_seqlens 传累计边界', { size: 9 }));
  body.push(cap(486, 274, '不必物化 [B,T,T] mask', { size: 9 }));

  body.push(`<rect x="36" y="348" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 365, '坑：pack 后仍用默认 causal mask —— 模型学到虚构跨文档依赖；规避：position 逐文档重置 + 块对角', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 392, 'best-fit packing 把截断降到近零：GLM-4.5 预训练不用（随机截断=数据增强），mid-training 改用（推理链/repo 代码不可截断）', { size: 8.5, color: 'var(--ink-faint)' }));

  return scene(720, 406, body, { label: 'packing 效率：不 pack η≈0.49 对顺序 pack η≈0.76，条宽同比例；跨文档 attention 默认 causal 对块对角矩阵，position 逐文档重置，FA varlen 接口' }).svg();
}

/* ============================================================
 * 7.2 §1（block 0）— 四家 LR 曲线对照
 * ============================================================ */
function lrCurves() {
  const UID = 'p7e';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '四家 decay 形态：纵轴 lr/peak、横轴 tokens（不按比例）；warmup 段全部 <1% 日程（图中略）', { size: 12, color: 'var(--ink-soft)' }));

  const Y = (v) => 250 - v * 200;
  body.push(`<line class="dia-edge strong" x1="60" y1="250" x2="700" y2="250"/>`);
  body.push(`<line class="dia-edge" x1="60" y1="46" x2="60" y2="250"/>`);
  for (const v of [1.0, 0.1]) {
    body.push(`<line x1="60" y1="${Y(v)}" x2="700" y2="${Y(v)}" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 5"/>`);
    body.push(cap(52, Y(v) + 4, v.toFixed(1), { mono: true, size: 10, anchor: 'end' }));
  }
  body.push(cap(700, 268, 'tokens', { mono: true, size: 10, anchor: 'end' }));
  body.push(cap(52, 42, 'lr/peak', { mono: true, size: 10, anchor: 'end' }));

  // DeepSeek-V3（seal）：恒定 10T → cosine 4.3T → 常数尾 500B
  const dsFlat = 'M70 50 H300';
  let dsCos = 'M300 50';
  for (let i = 1; i <= 20; i++) {
    const t = i / 20;
    dsCos += ` L${(300 + t * 110).toFixed(1)} ${Y(0.5 * (1 + Math.cos(Math.PI * t)) * 0.9 + 0.1).toFixed(1)}`;
  }
  const dsTail = 'M410 ' + Y(0.1) + ' H452';
  body.push(`<path d="${dsFlat}" fill="none" stroke="var(--seal)" stroke-width="2.4" stroke-linecap="round"/>`);
  body.push(`<path d="${dsCos}" fill="none" stroke="var(--seal)" stroke-width="2.4" stroke-linecap="round"/>`);
  body.push(`<path d="${dsTail}" fill="none" stroke="var(--seal)" stroke-width="2.4" stroke-linecap="round"/>`);
  body.push(easePulse(dsFlat + ' ' + dsCos.slice(dsCos.indexOf('L')) + ' ' + dsTail.slice(dsTail.indexOf('H') - 1), 0, 6, 3.8));
  body.push(cap(185, 42, '恒定 10T', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(432, Y(0.1) - 8, '常数尾 500B', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // Llama-3 405B（ink）：cosine 至 1%（1.2M 步）
  let l3 = 'M70 50';
  for (let i = 1; i <= 30; i++) {
    const t = i / 30;
    l3 += ` L${(70 + t * 520).toFixed(1)} ${Y(Math.max(0.01, 0.5 * (1 + Math.cos(Math.PI * t)))).toFixed(1)}`;
  }
  body.push(`<path d="${l3}" fill="none" stroke="var(--ink)" stroke-width="2" stroke-linecap="round"/>`);
  body.push(easePulse(l3, 0.8, 7, 3.4));

  // GLM-4.5（ink-soft 虚线）：cosine 全程至 mid-training 末（峰值的 10%）
  let glm = 'M70 50';
  for (let i = 1; i <= 30; i++) {
    const t = i / 30;
    glm += ` L${(70 + t * 595).toFixed(1)} ${Y(Math.max(0.1, 0.5 * (1 + Math.cos(Math.PI * t)))).toFixed(1)}`;
  }
  body.push(`<path d="${glm}" fill="none" stroke="var(--ink-soft)" stroke-width="1.8" stroke-dasharray="6 4" stroke-linecap="round"/>`);

  // OLMo 2 7B（warm）：cosine 按 5T 标定，4T 处截断 → mid-training 线性 → 0
  let ol = 'M70 50';
  for (let i = 1; i <= 22; i++) {
    const t = i / 22;
    if (t > 0.8) break;
    ol += ` L${(70 + t * 550).toFixed(1)} ${Y(0.5 * (1 + Math.cos(Math.PI * t))).toFixed(1)}`;
  }
  const olTruncX = 70 + 0.8 * 550;
  const olTruncY = Y(0.5 * (1 + Math.cos(Math.PI * 0.8)));
  const olLin = `M${olTruncX} ${olTruncY.toFixed(1)} L585 250`;
  body.push(`<path d="${ol}" fill="none" stroke="#8a6d3b" stroke-width="2" stroke-linecap="round"/>`);
  body.push(`<path d="${olLin}" fill="none" stroke="#8a6d3b" stroke-width="2" stroke-linecap="round"/>`);
  body.push(easePulse(ol + ' ' + olLin.slice(olLin.indexOf('L')), 1.6, 6.5, 3.4));
  body.push(`<line x1="${olTruncX}" y1="205" x2="${olTruncX}" y2="250" stroke="#8a6d3b" stroke-width="1" stroke-dasharray="4 4" opacity="0.55"/>`);
  body.push(`<circle cx="${olTruncX}" cy="${olTruncY.toFixed(1)}" r="4" fill="#8a6d3b"/>`);
  body.push(cap(olTruncX + 6, 200, '4T 处截断', { size: 9.5, color: '#8a6d3b' }));

  // 图例卡（右上）
  body.push(gradCard(UID, 'panel', 470, 56, 234, 92, S.panel, 8));
  const legend = [
    ['var(--seal)', '', 'DeepSeek-V3：恒定→cosine→常数尾'],
    ['var(--ink)', '', 'Llama-3 405B：cosine 至 1%'],
    ['#8a6d3b', '', 'OLMo 2 7B：截断→线性→0'],
    ['var(--ink-soft)', '6 4', 'GLM-4.5：cosine 全程'],
  ];
  legend.forEach(([color, dash, name], i) => {
    const y = 74 + i * 20;
    body.push(`<line x1="482" y1="${y}" x2="514" y2="${y}" stroke="${color}" stroke-width="2.2"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`);
    body.push(cap(520, y + 3.5, name, { size: 9 }));
  });

  body.push(`<rect x="36" y="278" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 295, '下限两派：收到峰值 10%（GPT-3/Llama-2/GLM-4.5），或近零（Llama-3→1%；OLMo 2 线性→0 + 模型平均）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 322, 'cosine 一家占五席；DeepSeek-V3 为 WSD 梯形变体。形状差异无公开跨家消融裁决，应读作工程偏好、不是性能结论', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 336, body, { label: '四家预训练 LR 曲线：DeepSeek-V3 梯形、Llama-3 与 GLM-4.5 全程 cosine、OLMo 2 截断后线性退火；下限两派' }).svg();
}

/* ============================================================
 * 7.2 §3（afterHeading）— batch ramp 步数计算
 * ============================================================ */
function rampSteps() {
  const UID = 'p7f';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, 'ramp 段步数 = batch 倒数的积分：线性爬升换来约 2 倍更新，早期小步接近无损', { size: 12, color: 'var(--ink-soft)' }));

  // 左：爬升示意
  body.push(gradCard(UID, 'panel', 36, 48, 300, 150, S.panel));
  body.push(cap(52, 70, 'DeepSeek-V3：batch 线性爬升（§4.2）', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(`<line class="dia-edge" x1="60" y1="170" x2="310" y2="170"/>`);
  body.push(`<line class="dia-edge" x1="60" y1="170" x2="60" y2="80"/>`);
  body.push(`<path d="M60 170 L310 80" fill="none" stroke="var(--seal)" stroke-width="2.2" stroke-linecap="round"/>`);
  body.push(easePulse('M60 170 L310 80', 0.3, 2.2, 3.6));
  body.push(arrowHead(310, 80, 250, -90));
  body.push(cap(52, 174, '12.6M', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(52, 84, '62.9M', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(60, 188, '0', { mono: true, size: 8.5 }));
  body.push(cap(310, 188, '469B tokens', { mono: true, size: 8.5, anchor: 'end' }));

  // 右：公式 + 读法
  body.push(gradCard(UID, 'cool', 360, 48, 324, 150, S.cool));
  body.push(cap(376, 76, 'S_ramp = D_r·ln(B₁/B₀)/(B₁−B₀)（式 1）', { mono: true, size: 10.5, color: 'var(--ink)' }));
  body.push(cap(376, 102, '早期噪声尺度小：拆成更多小步接近无损', { size: 9.5 }));
  body.push(cap(376, 122, '终值由墙钟效率决定：大 batch 摊薄通信与 kernel 开销', { size: 9.5 }));
  body.push(cap(376, 142, 'ramp 占总预算：DSv3 3.2%、GLM-4.5 2.2%', { size: 9.5 }));
  body.push(cap(376, 166, '幅度 3–5 倍、位置前 2%–5% tokens，各家高度一致', { size: 9, color: 'var(--ink-faint)' }));

  // 步数对比条（0.02 px/步）
  body.push(cap(36, 222, '步数对比（条宽 0.02 px/步，同一比例）', { size: 10 }));
  const rows = [['DSv3：ramp', 15000, 'seal', 232], ['DSv3：恒定 62.9M', 7450, 'cool', 256], ['GLM-4.5：ramp', 14400, 'warm', 288], ['GLM-4.5：恒定 64M', 7800, 'cool', 312]];
  rows.forEach(([lab, v, g, y], i) => {
    body.push(cap(150, y + 11, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.2).toFixed(2)}" x="160" y="${y}" width="${v * 0.02}" height="14" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(160 + v * 0.02 + 8, y + 11, `≈${v} 步`, { mono: true, size: 9, color: 'var(--ink-soft)' }));
  });
  body.push(cap(620, 248, '2.0×', { mono: true, size: 12, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(620, 304, '1.84×', { mono: true, size: 12, color: 'var(--seal-deep)', weight: '650' }));

  body.push(`<rect x="36" y="340" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 357, 'ramp = 把 batch 从「早期不亏」平滑推到「晚期必须」；同样的 tokens、更多的更新', { size: 10, color: 'var(--seal-deep)' }));

  return scene(720, 380, body, { label: 'batch ramp：DSv3 12.6M→62.9M 线性爬升，ramp 15000 步对恒定 7450 步（2.0×）；GLM 14400 对 7800（1.84×）；早期小步无损' }).svg();
}

/* ============================================================
 * 7.2 §4（afterHeading）— µP 宽度缩放结论表 + SP/µP 对照
 * ============================================================ */
function muPWidth() {
  const UID = 'p7g';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, 'µP：宽度翻倍、lr 减半 —— 最优超参成为宽度方向的不变量', { size: 12, color: 'var(--ink-soft)' }));

  // 左：结论表三行
  body.push(cap(36, 56, 'µP 结论表（TP-V Table 3，Adam lr）', { size: 10, color: 'var(--ink-soft)' }));
  body.push(dualCard(UID, 'green', 36, 66, 340, 52, '输入权重与全部 bias', 'init 1/fan_in 不变', 'lr 常数', '不随宽度变'));
  body.push(dualCard(UID, 'warm', 36, 124, 340, 52, '输出权重', 'init 1/fan_in²（SP：1/fan_in）', 'lr ∝ 1/fan_in', 'SP 为 1', true));
  body.push(dualCard(UID, 'cool', 36, 182, 340, 52, '隐藏权重', 'init 1/fan_in（与 SP 同）', 'lr ∝ 1/fan_in', 'SP 为 1', true));

  // 右：SP vs µP 示意
  body.push(gradCard(UID, 'panel', 400, 48, 284, 186, S.panel));
  body.push(cap(416, 70, '每条线 = 一组固定超参（纵轴 loss，示意）', { size: 9.5, color: 'var(--ink-soft)' }));
  // µP：loss 随宽度单调下降、互不交叉
  body.push(`<line class="dia-edge" x1="420" y1="146" x2="668" y2="146"/>`);
  body.push(`<path d="M430 96 C500 104, 580 112, 660 118" fill="none" stroke="var(--seal)" stroke-width="2" stroke-linecap="round"/>`);
  body.push(`<path d="M430 110 C500 118, 580 126, 660 132" fill="none" stroke="#cbb98d" stroke-width="2" stroke-linecap="round"/>`);
  body.push(`<path d="M430 124 C500 132, 580 140, 660 144" fill="none" stroke="#aebcd2" stroke-width="2" stroke-linecap="round"/>`);
  body.push(cap(416, 160, 'µP：更宽只会更好（实线，不交叉）', { size: 8.5, color: 'var(--seal-deep)' }));
  // SP：交叉（更宽反而更差）
  body.push(`<line class="dia-edge" x1="420" y1="214" x2="668" y2="214"/>`);
  body.push(`<path d="M430 172 C500 182, 580 194, 660 206" fill="none" stroke="var(--ink-soft)" stroke-width="1.6" stroke-dasharray="5 4" stroke-linecap="round"/>`);
  body.push(`<path d="M430 202 C500 192, 580 184, 660 180" fill="none" stroke="var(--ink-soft)" stroke-width="1.6" stroke-dasharray="5 4" stroke-linecap="round"/>`);
  body.push(cap(416, 228, 'SP：曲线交叉（虚线）', { size: 8.5 }));
  body.push(cap(668, 228, '宽度 →', { size: 8.5, anchor: 'end' }));

  // 底部两卡
  body.push(gradCard(UID, 'sealwash', 36, 250, 340, 64, S.sealwash));
  body.push(cap(52, 272, 'attention 归一化：1/√d → 1/d', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 292, '训练中 q,k 相关，内积按 d 而非 √d 累积（Def 4.1）', { size: 9 }));
  body.push(gradCard(UID, 'cool', 400, 250, 284, 64, S.cool));
  body.push(cap(416, 272, '等价写法：输出头乘子 1/fan_in、lr 不变', { size: 10.5, weight: '650' }));
  body.push(cap(416, 292, 'embedding lr 不随宽度变；逐层可特化', { size: 9 }));

  body.push(`<rect x="36" y="330" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 347, 'µP 是让所有层保持特征学习的唯一参数化；它是逐层缩放律，而非一个全局规则', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 374, '「ΔW 与 x 相关 ⇒ 按 n 倍累积」的严格处理依赖 TP-V 附录 J；本书只给结论与机制读法', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 388, body, { label: 'µP 结论表：输入/bias lr 常数，输出与隐藏 Adam lr ∝1/fan_in，输出 init 1/fan_in²；SP 曲线交叉对 µP 单调改善；attention 1/√d→1/d' }).svg();
}

/* ============================================================
 * 7.2 §5（afterHeading）— µTransfer 成本与边界
 * ============================================================ */
function muTransfer() {
  const UID = 'p7h';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, 'µTransfer：40M 代理调超参，零样本搬到 6.7B —— 调参成本约为目标一次预训练的 7%', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'warm', 36, 60, 200, 84, S.warm));
  body.push(`<text class="dia-title dia-mono" x="136" y="88" text-anchor="middle" font-size="14">代理 ~40M</text>`);
  body.push(`<text class="dia-sub" x="136" y="108" text-anchor="middle" font-size="9.5">宽度 256</text>`);
  body.push(`<text class="dia-sub" x="136" y="126" text-anchor="middle" font-size="9.5">随机搜索超参</text>`);
  body.push(gradCard(UID, 'seal', 420, 60, 264, 84, S.seal));
  body.push(`<text class="dia-title dia-mono" x="552" y="88" text-anchor="middle" font-size="14" style="fill:var(--paper-raised)">目标 6.7B</text>`);
  body.push(`<text class="dia-sub" x="552" y="108" text-anchor="middle" font-size="9.5" style="fill:var(--paper-raised)">宽度 4096 · 参数差 168×</text>`);
  body.push(`<text class="dia-sub" x="552" y="126" text-anchor="middle" font-size="9.5" style="fill:var(--paper-raised)">零样本迁移，达 13B 水平</text>`);
  body.push(edge([236, 102], [420, 102], { pulse: true, dur: 1.6, delay: 0.2, uid: UID, eid: 't', strong: true }));
  body.push(arrowHead(420, 102, 1, 0));
  body.push(cap(328, 92, '零样本迁移', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 成本条（6 px/%）
  body.push(cap(36, 176, '调参成本占目标一次预训练（条宽 6 px/%）', { size: 10 }));
  body.push(`<rect x="36" y="186" width="600" height="16" rx="4" fill="none" stroke="var(--rule)" stroke-width="1.1" stroke-dasharray="4 3"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="36" y="186" width="42" height="16" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(86, 198, '7%', { mono: true, size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(636, 198, '100%', { mono: true, size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  // 边界三卡
  body.push(gradCard(UID, 'green', 36, 222, 208, 64, S.green));
  body.push(cap(52, 244, '可迁移', { size: 10.5, weight: '650' }));
  body.push(cap(52, 262, '优化器相关 / 初始化 / 参数乘子', { size: 8.5 }));
  body.push(gradCard(UID, 'sealwash', 256, 222, 208, 64, S.sealwash));
  body.push(cap(272, 244, '不迁移', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(272, 262, 'dropout、wd（正则化类）', { size: 8.5 }));
  body.push(gradCard(UID, 'cool', 476, 222, 208, 64, S.cool));
  body.push(cap(492, 244, '深度方向', { size: 10.5, weight: '650' }));
  body.push(cap(492, 262, '仅 Pre-LN；init std 不随深度迁移', { size: 8.5 }));

  body.push(cap(36, 310, '对照 MiniCPM 风洞：外推的是规律（幂律系数）；µTransfer 外推的是数值（lr 本身）—— 两条路线可叠加', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 324, body, { label: 'µTransfer：40M 代理（宽 256）零样本迁移到 6.7B（宽 4096，168×），调参成本 7%，达 13B 水平；正则类不迁移、深度仅 Pre-LN' }).svg();
}

/* ============================================================
 * 7.3 §1（afterHeading）— spike 先行：grad norm → loss 干预窗口
 * ============================================================ */
function spikeLead() {
  const UID = 'p7i';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, 'grad norm 先突刺，loss 数步后才崩溃 —— 检测器架在梯度端，买到数步干预窗口', { size: 12, color: 'var(--ink-soft)' }));

  // 干预窗口底色
  body.push(`<rect x="380" y="56" width="50" height="172" fill="var(--seal-wash)" opacity="0.6"/>`);
  body.push(cap(405, 50, '干预窗口（数步）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // grad norm lane
  body.push(cap(44, 96, 'grad norm', { mono: true, size: 10 }));
  const gn = 'M120 100 L200 98 L260 102 L320 99 L370 98 L380 64 L392 96 L404 100 L480 99 L560 101 L680 100';
  body.push(`<path d="${gn}" fill="none" stroke="var(--ink)" stroke-width="2" stroke-linecap="round"/>`);
  body.push(easePulse(gn, 0.3, 3.2, 3.4));
  body.push(`<circle cx="380" cy="64" r="4.5" fill="var(--seal)"/>`);
  body.push(cap(368, 76, 'grad norm 突刺', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));

  // loss lane
  body.push(cap(44, 186, 'loss', { mono: true, size: 10 }));
  const ls = 'M120 190 L200 188 L280 186 L360 184 L420 182 L430 158 L444 176 L470 180 L560 178 L680 176';
  body.push(`<path d="${ls}" fill="none" stroke="var(--seal)" stroke-width="2" stroke-linecap="round"/>`);
  body.push(easePulse(ls, 1.2, 3.2, 3.4));
  body.push(`<circle cx="430" cy="158" r="4.5" fill="var(--seal)"/>`);
  body.push(cap(442, 150, 'loss 突刺（滞后数步）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(`<line x1="380" y1="56" x2="380" y2="228" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 4" opacity="0.5"/>`);
  body.push(`<line x1="430" y1="56" x2="430" y2="228" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 4" opacity="0.5"/>`);
  body.push(cap(680, 244, '训练步 →', { size: 9, anchor: 'end' }));

  // 三段过程
  const phases = [['先行：grad norm 突刺', '监控要抓这一段', 'warm'], ['爆发：loss spike', '干预要在这一段之前', 'sealwash'], ['收尾：自行恢复或崩溃', 'grad norm 与 loss 先后突刺 → 发散', 'cool']];
  phases.forEach(([t, s, g], i) => {
    const x = 36 + i * 224;
    body.push(gradCard(UID, g, x, 256, 200, 44, S[g], 8));
    body.push(cap(x + 16, 274, t, { size: 10, weight: '650' }));
    body.push(cap(x + 16, 290, s, { size: 8.5 }));
  });

  body.push(`<rect x="36" y="312" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 329, '判据式 (1)：s_t =（x_t − 滚动均值）/ 滚动标准差 > k；OLMo 2 工作点 W=1000、k=7，spike score = 触发率', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 356, 'k=7 高斯误报 ≈ 1.3×10⁻¹²；基线窗从 warmup 结束后起算，否则系统性斜升被误报成 spike（§1）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 370, body, { label: 'spike 先行形态：grad norm 突刺在先、loss 突刺滞后数步，中间是干预窗口；先行/爆发/收尾三段；判据 W=1000 k=7' }).svg();
}

/* ============================================================
 * 7.3 §2（afterHeading）— 四类触发通道：指纹与对策
 * ============================================================ */
function triggerTaxonomy() {
  const UID = 'p7j';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '四类触发通道：每类有自己的指纹与一手对策 —— 监控信号按通道对号入座', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    [36, 48, 'warm', '数据：坏 batch', 'spike 与特定 batch 相关；换 shuffle 不复现', '长重复 n-gram（≥32 重复）的高频序列', 'n-gram 过滤 + mask；skip / rewind 换数据（§5）'],
    [372, 48, 'cool', '优化器：二阶矩宿醉', 'v̂ 被抬高约 500 倍，约 20 步回落；m 驻留约 10 步', 'Muon 栈另一表型：max logit 慢爬破 100', 'clip 兜底；ε 下调；MuonClip（2.5 §7）'],
    [36, 168, 'sealwash', '数值：溢出与 logit 爆炸', 'fp16 logit 约 11 即溢出；Pre-LN 深层主支可极大', 'grad norm 骤升为前兆，数步后 spike 甚至 NaN', 'QK-norm / soft-capping / z-loss（模型侧封死）'],
    [372, 168, 'cool2', '硬件：SDC 与故障', '无数据规律、无先行预警；466 次中断 / 54 天', 'GPU 类是最大类别；SDC 6 次不报错', '间接检出 + 硬件隔离；中断恢复见 7.4'],
  ];
  cards.forEach(([x, y, g, t, f1, f2, act]) => {
    body.push(gradCard(UID, g, x, y, 312, 104, S[g]));
    body.push(cap(x + 16, y + 24, t, { size: 12.5, weight: '650' }));
    body.push(cap(x + 16, y + 46, f1, { size: 9 }));
    body.push(cap(x + 16, y + 62, f2, { size: 9 }));
    body.push(cap(x + 16, y + 86, act, { size: 9.5, color: 'var(--seal-deep)' }));
  });

  body.push(`<rect x="36" y="288" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 305, 'SDC 是四类里唯一无法从日志提前检出的通道：统计判据先报警，再对疑似 rank 做定点硬件测试定位', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 332, '对策收敛到三层：架构（norm 摆放 / QK-norm / DeepNorm）· 优化器（ε / wd 名单 / EGS / MuonClip）· 数据（n-gram 过滤）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 346, body, { label: '四类触发通道：数据坏 batch、优化器二阶矩宿醉、数值溢出与 logit 爆炸、硬件 SDC 与故障，各给指纹与一手对策' }).svg();
}

/* ============================================================
 * 7.3 §4（block 0）— 检测流水线：信号 → 检测 → 动作
 * ============================================================ */
function detectPipeline() {
  const UID = 'p7k';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '检测流水线：逐指标分层 —— 硬层零延迟零误报，软层带自身基线', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(111, 52, '逐步信号', { size: 10, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(355, 52, '检测层', { size: 10, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(599, 52, '动作层（§5）', { size: 10, anchor: 'middle', color: 'var(--ink-soft)' }));

  const rows = [
    ['loss / grad', '非有限检查', 'NaN/Inf · 硬判据零误报', '触发即 skip batch', '（§5.1）', 'sealwash'],
    ['grad norm', '式 (1)：s_t > k', 'W=1000、k=7（OLMo 2）', '单次 → 告警', '连续 → rewind 评估', 'cool'],
    ['update ratio', '偏离自身基线带', '式 (3) 结构', '逐层定位 →', '查该层梯度 / 参数', 'cool'],
    ['logit max', 'S_max > τ（τ=100）', 'Muon 栈', 'MuonClip 自动收缩', '（2.5 §7）', 'cool'],
  ];
  rows.forEach(([sig, det, dsub, act, asub, g], i) => {
    const y = 64 + i * 56;
    body.push(gradCard(UID, 'neutral', 36, y, 150, 44, S.neutral, 8));
    body.push(`<text class="dia-title dia-mono" x="111" y="${y + 27}" text-anchor="middle" font-size="11">${sig}</text>`);
    body.push(gradCard(UID, g, 230, y, 250, 44, S[g], 8));
    body.push(cap(246, y + 18, det, { size: 10.5, weight: '650' }));
    body.push(cap(246, y + 34, dsub, { size: 8.5 }));
    body.push(gradCard(UID, 'green', 514, y, 170, 44, S.green, 8));
    body.push(cap(530, y + 18, act, { size: 9.5 }));
    body.push(cap(530, y + 34, asub, { size: 8.5 }));
    body.push(edge([186, y + 22], [230, y + 22], { pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `a${i}` }));
    body.push(arrowHead(230, y + 22, 1, 0));
    body.push(edge([480, y + 22], [514, y + 22], { pulse: true, dur: 1.1, delay: 0.15 + i * 0.3, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(514, y + 22, 1, 0));
  });

  body.push(gradCard(UID, 'panel', 36, 296, 648, 30, S.panel, 6));
  body.push(cap(48, 315, '全部序列进 spike score 周报（7σ / 1000 窗触发率，OLMo 2 §3.2），跨 phase 比较稳定性回归', { size: 9.5, color: 'var(--ink-soft)' }));

  return scene(720, 340, body, { label: '检测流水线四行：loss/grad 非有限检查即 skip；grad norm 式(1) 告警或 rewind；update ratio 逐层定位；logit max MuonClip 收缩；底部 spike score 周报' }).svg();
}

/* ============================================================
 * 7.3 §5（afterHeading）— 干预四档：代价升序阶梯
 * ============================================================ */
function interventionLadder() {
  const UID = 'p7l';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '干预四档按代价升序：步级 skip → 段级 rewind → 重 warmup → phase 级降 LR', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['green', 'skip batch', '步级 · 代价约零', ['判据：非有限或 s_t>2k', '动作：不反传、不更新', 'schedule 照常前进'], '先例：OPT-175B / OLMo 2 mask'],
    ['warm', 'rewind + 换数据', '段级 · 重算 K 步', ['回到健康 checkpoint', '跳过 / 重排触发段', '必须连优化器状态回滚'], 'K=1000 ≈ 1.7 小时（16K 卡）'],
    ['cool', '重新 warmup', '段级 · 配合回滚', ['LR 重爬数百步', '让宿醉窗口过去', '干净恢复不需要'], '论证见 7.4 §5'],
    ['sealwash', '降 LR / 延长 decay', 'phase 级 · 保底', ['降峰值、延长 decay', '不治病根、只降当量', '源在数据/硬件：推迟复发'], '先例：OLMo 2 §3.5'],
  ];
  steps.forEach(([g, t, chip, lines, foot], i) => {
    const x = 36 + i * 168;
    body.push(gradCard(UID, g, x, 56, 150, 150, S[g]));
    body.push(cap(x + 14, 80, t, { size: 11.5, weight: '650' }));
    body.push(cap(x + 14, 98, chip, { size: 8.5, color: 'var(--seal-deep)' }));
    lines.forEach((l, k) => body.push(cap(x + 14, 120 + k * 17, l, { size: 8.5 })));
    body.push(cap(x + 14, 186, foot, { size: 8, color: 'var(--ink-faint)' }));
    if (i < 3) {
      body.push(`<line class="dia-edge" x1="${x + 150}" y1="131" x2="${x + 168}" y2="131"/>`);
      body.push(arrowHead(x + 168, 131, 1, 0));
    }
  });

  // 代价阶梯条
  const heights = [8, 24, 44, 70];
  const labs = ['~零', 'K 步重算', '数百步', '降当量'];
  heights.forEach((h, i) => {
    const x = 36 + i * 168;
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.25).toFixed(2)}" x="${x + 25}" y="${288 - h}" width="100" height="${h}" rx="4" fill="url(#${UID}-seal)" opacity="${(0.45 + i * 0.18).toFixed(2)}"/>`);
    body.push(cap(x + 75, 304, labs[i], { size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(36, 324, '代价升序 → 任何一档落地后，§3 各指标的基线带都要重估', { size: 9, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="336" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 353, '决策序：步级异常先 skip；段级反复则 rewind + 换数据 + 重 warmup；phase 级顽固才动 LR', { size: 10, color: 'var(--seal-deep)' }));

  return scene(720, 376, body, { label: '干预四档阶梯：skip batch 代价约零、rewind 重算 K 步、重新 warmup 数百步、降 LR 保底，代价条升序' }).svg();
}

/* ============================================================
 * 7.4 §1（afterHeading）— checkpoint 五分量
 * ============================================================ */
function ckptComponents() {
  const UID = 'p7m';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, 'checkpoint 五分量：缺任何一项，「接上了」就不成立 —— 状态级精确，数值近似一致', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(52, 50, '分量', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(210, 50, '内容', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(470, 50, '缺失的后果', { size: 9, color: 'var(--ink-faint)' }));

  const rows = [
    ['warm', '模型参数', 'bf16 工作参数（+ fp32 master，若分开存）', ['不可恢复'], false],
    ['cool', '优化器状态', 'fp32 master、m、v、step 计数器 t', ['m/v 丢 → 冷启动，重 warmup', 't 丢 → bias correction 算错'], false],
    ['sealwash', 'RNG 状态（三路）', 'python random / torch CPU / 每卡 CUDA', ['少一路 → 随机序列分叉', 'dropout mask 换序列'], true],
    ['neutral', '数据游标', '全局已消费样本数（非 per-rank 偏移）', ['换并行度后偏移拼不回', '数据重复消费或静默跳过'], false],
    ['green', 'schedule 相位', '全局 step + LR 相位 + ramp 进度', ['t 存错 → LR 恢复点跳变', '7.3 §3 LR 监控立刻报警'], false],
  ];
  rows.forEach(([g, name, content, cons, hot], i) => {
    const y = 58 + i * 50;
    body.push(gradCard(UID, g, 36, y, 648, 44, S[g], 8));
    body.push(cap(52, y + 27, name, { size: 11.5, weight: '650', color: hot ? 'var(--seal-deep)' : undefined }));
    body.push(cap(210, y + 27, content, { size: 9 }));
    cons.forEach((c, k) => body.push(cap(470, y + 18 + k * 15, c, { size: 8.5, color: 'var(--seal-deep)' })));
  });

  body.push(`<rect x="36" y="316" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 333, '坑：只存 CPU generator、漏逐卡 CUDA 状态 —— 续训后 dropout mask 换序列，轨迹悄悄分叉且 loss 照常下降', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 360, '游标存全局样本序号：数据顺序是（seed, consumed_samples）的确定函数，重建 sampler 按游标跳过，换并行度后仍有效（§3）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 374, body, { label: 'checkpoint 五分量：模型参数、优化器状态含 step 计数、三路 RNG、全局数据游标、schedule 相位，各给缺失后果' }).svg();
}

/* ============================================================
 * 7.4 §2（afterHeading）— 14N 字节分解与写盘时间
 * ============================================================ */
function byteBudget() {
  const UID = 'p7n';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '14N 字节：405B 全量 ≈ 5.7 TB，阻塞写一次 ≈ 半个 step', { size: 12, color: 'var(--ink-soft)' }));

  // 堆叠条（40 px/N）
  const segs = [[80, 'warm', '2N', 'bf16 参数'], [160, 'cool', '4N', 'fp32 master'], [160, 'cool2', '4N', 'm'], [160, 'neutral', '4N', 'v']];
  let x = 36;
  segs.forEach(([w, g, n, name], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${x}" y="56" width="${w}" height="30" rx="4" fill="url(#${UID}-${g})"/>`);
    body.push(cap(x + w / 2, 50, name, { size: 9, anchor: 'middle' }));
    body.push(cap(x + w / 2, 76, n, { mono: true, size: 10.5, anchor: 'middle', color: 'var(--ink)' }));
    x += w;
  });
  body.push(cap(610, 76, '= 14N bytes', { mono: true, size: 12, color: 'var(--seal-deep)', weight: '650' }));

  // 三个指标卡
  const chips = [['405B 全量', '≈ 5.7 TB', 'SI 单位'], ['16384 卡每卡', '≈ 0.35 GB', '8192 卡 ≈ 0.69 GB'], ['2 TB/s 写盘下界', '≈ 2.8 s', 'herd 可持续吞吐']];
  chips.forEach(([t, v, s], i) => {
    const cx = 36 + i * 216;
    body.push(gradCard(UID, 'panel', cx, 104, 200, 56, S.panel, 8));
    body.push(cap(cx + 16, 122, t, { size: 9.5 }));
    body.push(cap(cx + 16, 142, v, { mono: true, size: 14, color: 'var(--seal-deep)', weight: '650' }));
    body.push(cap(cx + 16, 154, s, { size: 8, color: 'var(--ink-faint)' }));
  });

  // 写盘 vs step（40 px/s）
  body.push(cap(36, 190, '写盘 vs step（条宽 40 px/s，同一比例）', { size: 10 }));
  body.push(cap(150, 215, '阻塞写 2.8 s', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.8" x="160" y="204" width="112" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(280, 215, '≈ 半个 step', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(150, 243, '一个 step ≈ 5.9 s', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:1.0" x="160" y="232" width="236" height="14" rx="3" fill="url(#${UID}-cool2)"/>`);
  body.push(cap(404, 243, 'Table 4 配置（16M tokens/batch）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="264" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 281, '一次阻塞式全量写盘 ≈ 半个 step —— 1.6 万卡同时写，瞬时功率摆动以十 MW 计；herd 目标：minimize GPU pause time', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 308, '变体：推理/评测发布 checkpoint 不含优化器态（2N 或 4N）；DeepSeek-V3 两阶矩存 BF16 → 10N（2.2 §7）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 322, body, { label: '14N 字节分解堆叠条 2N+4N+4N+4N；405B≈5.7TB、每卡 0.35GB、写盘下界 2.8s 对 step 5.9s 约半个 step' }).svg();
}

/* ============================================================
 * 7.4 §3（block 0）— 分布式 checkpoint 重分片
 * ============================================================ */
function distCkpt() {
  const UID = 'p7o';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '分布式 checkpoint：逻辑张量与物理分片用元数据分开 —— 保存 / 加载网格的并行度解耦', { size: 12, color: 'var(--ink-soft)' }));

  // 左：保存网格 DP=4
  body.push(gradCard(UID, 'panel', 16, 44, 150, 238, S.panel));
  body.push(cap(32, 66, '保存网格 · DP=4', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(32, 80, '每 rank 写 1/4', { size: 8.5 }));
  const ranks = [0, 1, 2, 3].map((i) => {
    const y = 92 + i * 46;
    body.push(gradCard(UID, 'warm', 30, y, 104, 36, S.warm, 8));
    body.push(`<text class="dia-title dia-mono" x="82" y="${y + 23}" text-anchor="middle" font-size="11">rank${i} [t${i}]</text>`);
    return { right: [134, y + 18], y };
  });

  // 中：逻辑全量张量元数据卡
  body.push(cap(250, 72, '逻辑全量张量 · 元数据', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'cool', 250, 82, 224, 176, S.cool));
  const meta = ['key: "layer3.w"', 'global_shape = [4096, 4096]', 'shard0: offset [0:1024, :]', 'shard1: offset [1024:2048, :]', 'shard2: offset [2048:3072, :]', 'shard3: offset [3072:4096, :]'];
  meta.forEach((m, i) => body.push(cap(266, 110 + i * 25, m, { mono: true, size: 10, color: 'var(--ink)' })));

  // 右：加载网格 DP=2
  body.push(gradCard(UID, 'panel', 524, 44, 180, 238, S.panel));
  body.push(cap(540, 66, '加载网格 · DP=2', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(540, 80, '每 rank 读 1/2', { size: 8.5 }));
  body.push(gradCard(UID, 'green', 538, 92, 152, 52, S.green, 8));
  body.push(`<text class="dia-title dia-mono" x="614" y="114" text-anchor="middle" font-size="11.5">rank0′</text>`);
  body.push(`<text class="dia-sub" x="614" y="132" text-anchor="middle" font-size="9">← shard0 + shard1</text>`);
  body.push(gradCard(UID, 'green', 538, 196, 152, 52, S.green, 8));
  body.push(`<text class="dia-title dia-mono" x="614" y="218" text-anchor="middle" font-size="11.5">rank1′</text>`);
  body.push(`<text class="dia-sub" x="614" y="236" text-anchor="middle" font-size="9">← shard2 + shard3</text>`);

  // 保存流：各 rank 只写本地片 —— rank i 箭头指向 shard i 行
  ranks.forEach((r, i) => {
    const ty = 160 + i * 25;
    body.push(edge(r.right, [250, ty], { pulse: true, dur: 2.0, delay: i * 0.25, uid: UID, eid: `w${i}` }));
    body.push(arrowHead(250, ty, 116, ty - r.right[1]));
  });
  // 加载流：按目标网格重规划，跨旧分片边界拼装（起点对齐所读 shard 对）
  body.push(edge([474, 172], [538, 118], { pulse: true, dur: 2.2, delay: 1.1, uid: UID, eid: 'r0', strong: true }));
  body.push(arrowHead(538, 118, 64, -54));
  body.push(edge([474, 222], [538, 222], { pulse: true, dur: 2.2, delay: 1.35, uid: UID, eid: 'r1', strong: true }));
  body.push(arrowHead(538, 222, 1, 0));
  body.push(cap(506, 42, '按目标网格重规划', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 308, '保存：各 rank 只写自己的本地片（SPMD）；加载：读计划按新网格声明全局区间，rank0′ 跨旧分片边界拼装 shard0 + shard1', { size: 9.5 }));
  body.push(cap(36, 325, '元数据与数据分离的附带能力：只读元数据即可检视内容清单（不搬张量字节）；按 key 子集加载 = 部分恢复（评测加载 / 换优化器续训，§5）', { size: 9.5 }));

  return scene(720, 338, body, { label: '分布式 checkpoint：DP=4 保存网格各写本地片，元数据记录逻辑全量张量，DP=2 加载网格跨边界拼装' }).svg();
}

/* ============================================================
 * 7.4 §4（block 1）— async save 三级泳道
 * ============================================================ */
function asyncSave() {
  const UID = 'p7p';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, 'async_save 两段式：GPU 可见的停顿只剩 D2H 一段，写盘整体藏进后台（DCP 文档描述）', { size: 12, color: 'var(--ink-soft)' }));

  // 三条泳道
  body.push(gradCard(UID, 'panel', 16, 46, 688, 64, S.panel));
  body.push(cap(32, 68, 'GPU 显存', { size: 10, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 16, 126, 688, 64, S.panel));
  body.push(cap(32, 148, '主机内存（staging）', { size: 10, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 16, 206, 688, 64, S.panel));
  body.push(cap(32, 228, '持久存储（fabric）', { size: 10, color: 'var(--ink-soft)' }));

  // 泳道 1：训练 bar 持续推进
  body.push(`<rect class="sig-bar" style="--i:0" x="170" y="72" width="470" height="16" rx="5" fill="url(#${UID}-cool2)"/>`);
  body.push(cap(480, 68, '训练 step 继续（不等写盘）', { size: 10, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(`<line x1="300" y1="66" x2="300" y2="94" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(cap(300, 60, 'async_save()', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  // 泳道 2：D2H 阻塞段 + staging 驻留
  body.push(`<rect class="sig-bar" style="--i:0.5" x="300" y="152" width="62" height="16" rx="5" fill="url(#${UID}-seal)"/>`);
  body.push(cap(296, 164, 'D2H（阻塞段，~秒级以下）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect x="362" y="152" width="180" height="16" rx="5" fill="none" stroke="var(--rule)" stroke-width="1.1" stroke-dasharray="4 4"/>`);
  body.push(cap(452, 164, 'staging 驻留', { size: 9.5, anchor: 'middle' }));
  body.push(`<circle class="sig-cell" style="--i:1.2" cx="366" cy="160" r="4.5" fill="var(--seal)"/>`);
  body.push(cap(376, 146, 'staging_completion（future）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  // 泳道 3：后台 upload
  body.push(`<rect class="sig-bar" style="--i:1.0" x="366" y="232" width="240" height="16" rx="5" fill="url(#${UID}-warm)"/>`);
  body.push(cap(430, 226, 'upload：后台线程 / 进程（写文件 · 对象存储）', { size: 9.5 }));
  body.push(`<circle class="sig-cell" style="--i:1.8" cx="610" cy="240" r="4.5" fill="var(--seal)"/>`);
  body.push(cap(610, 264, 'upload_completion（future）', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 连接
  body.push(`<path class="dia-edge" d="M300 94 V118 H330 V150"/>`);
  body.push(easePulse('M300 94 V118 H330 V150', 0.2, 1.6, 3.6));
  body.push(arrowHead(330, 150, 0, 1));
  body.push(`<path class="dia-edge" d="M368 170 V196 H400 V230"/>`);
  body.push(easePulse('M368 170 V196 H400 V230', 0.9, 1.6, 3.6));
  body.push(arrowHead(400, 230, 0, 1));

  body.push(cap(36, 292, 'staging_completion 之后 GPU 侧张量可安全复写 —— 正确性约束：staging 完成前训练侧不能原地改写被保存的张量', { size: 9.5 }));
  body.push(cap(36, 308, '量级：每卡 staging ≈ 0.35 GB（405B / 16384 卡）对 step ≈ 6 s；阻塞写整盘 ≈ 半个 step、2.8 s 下界的写盘全部藏进后台（§2 计算）', { size: 9.5 }));

  return scene(720, 320, body, { label: '异步 checkpoint 三泳道：GPU 训练不停，D2H staging 是唯一阻塞段，upload 后台完成，两个 future 标记里程碑' }).svg();
}

/* ============================================================
 * 7.4 §6（afterHeading）— MTBF 与最优 checkpoint 间隔
 * ============================================================ */
function optimalInterval() {
  const UID = 'p7q';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '最优存档间隔 T* = √(2δ·MTBF)：存档越便宜，越值得频繁存', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'neutral', 36, 48, 648, 30, S.neutral, 6));
  body.push(cap(48, 68, 'MTBF ≈ 54×86400 ÷ 466 ≈ 10⁴ s ≈ 2.8 小时（466 次中断 / 54 天，herd §3.3.4）', { mono: true, size: 10.5, color: 'var(--ink)' }));

  body.push(cap(250, 100, '最优间隔 T*（0.8 px/s）', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(560, 100, '最优点浪费率（40 px/%）', { size: 9.5, color: 'var(--ink-soft)' }));

  // 阻塞写
  body.push(gradCard(UID, 'sealwash', 36, 108, 150, 40, S.sealwash, 8));
  body.push(cap(52, 126, '阻塞写', { size: 10.5, weight: '650' }));
  body.push(cap(52, 140, 'δ = 2.8 s', { mono: true, size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="250" y="116" width="189.6" height="16" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(448, 128, '≈237 s（约 4 分钟）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="560" y="116" width="96" height="16" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(664, 128, '2.4%', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  // 异步
  body.push(gradCard(UID, 'green', 36, 172, 150, 40, S.green, 8));
  body.push(cap(52, 190, '异步 staging', { size: 10.5, weight: '650' }));
  body.push(cap(52, 204, 'δ = 0.3 s', { mono: true, size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.6" x="250" y="180" width="61.6" height="16" rx="4" fill="url(#${UID}-green)"/>`);
  body.push(cap(320, 192, '≈77 s', { mono: true, size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.8" x="560" y="180" width="32" height="16" rx="4" fill="url(#${UID}-green)"/>`);
  body.push(cap(600, 192, '0.8%', { mono: true, size: 9.5 }));

  body.push(cap(36, 240, 'T* = √(2δ·MTBF)（式 4）；重启成本 R 只抬总损失，不进最优条件', { mono: true, size: 10.5, color: 'var(--ink)' }));
  body.push(`<rect x="36" y="252" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 269, 'δ 越小 → 最优间隔越短、浪费率越低：异步把 δ 压低一个量级，换来更高频率与更低故障损失', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 296, '实践不顶到分钟级下限：元数据开销、存储回收、评测节奏推到分钟至小时档；压 R（重启+重载+重建连接）是另一提效手段', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 310, body, { label: '最优 checkpoint 间隔：MTBF≈2.8 小时；阻塞 δ2.8s→T*≈237s 浪费 2.4%，异步 δ0.3s→T*≈77s 浪费 0.8%' }).svg();
}

/* ============================================================
 * 7.5 §2（block 0）— 训练三带与分界判据
 * ============================================================ */
function threeBands() {
  const UID = 'p7r';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '训练三带：pre-training → mid-training → post-training，分界看三条判据', { size: 12, color: 'var(--ink-soft)' }));

  const bands = [
    ['warm', 'pre-training', '4K–8K', '通用语料 · 随机截断 packing · 14.8T（DSv3）/ 15.6T（Llama-3 主阶段）', 'NTP · cosine/WSD 主升段 · LR 峰值平台'],
    ['sealwash', 'mid-training', '32K–256K', '数学/代码/repo/长文档上采样 · best-fit packing · DSv3 ≈126B / Llama-3 ≈800B', 'NTP · 同一条 schedule 收尾 · LR 接预训练末值'],
    ['cool', 'post-training', '视任务', '指令 + 偏好对 + RL rollout · SFT 以百万样本计', '条件似然 / RL · 另起 schedule 与小 LR（第 9 章）'],
  ];
  bands.forEach(([g, name, win, data, loss], i) => {
    const y = 52 + i * 80;
    body.push(gradCard(UID, g, 36, y, 648, 72, S[g]));
    body.push(`<text class="dia-title" x="52" y="${y + 24}" font-size="13.5">${name}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 24}" text-anchor="end" font-size="11" style="fill:var(--ink-soft)">${win}</text>`);
    body.push(cap(52, y + 44, data, { size: 9 }));
    body.push(cap(52, y + 60, loss, { size: 9, color: 'var(--ink-soft)' }));
    if (i < 2) {
      body.push(`<line class="dia-edge strong" x1="360" y1="${y + 72}" x2="360" y2="${y + 80}"/>`);
      body.push(arrowHead(360, y + 80, 0, 1));
    }
  });

  body.push(cap(36, 306, 'mid vs post 分界三判据（§2）：数据形态不能当分界 —— mid-training 已混入 instruction data', { size: 9.5, color: 'var(--ink-soft)' }));
  const crit = ['loss 仍是 next-token', 'schedule 连续（同一条 LR）', '量级 10⁹–10¹²'];
  crit.forEach((c, i) => {
    const x = 36 + i * 224;
    body.push(gradCard(UID, 'green', x, 316, 200, 32, S.green, 8));
    body.push(cap(x + 100, 336, c, { size: 9.5, anchor: 'middle' }));
  });

  return scene(720, 362, body, { label: '训练三带：pre-training 4K-8K 通用语料、mid-training 32K-256K 专项上采样、post-training 指令与 RL；分界三判据 loss/schedule/量级' }).svg();
}

/* ============================================================
 * 7.5 §3（afterHeading）— 扩窗成本：attention 随窗长线性
 * ============================================================ */
function attnCost() {
  const UID = 'p7s';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '扩窗成本：per-token attention 随窗长线性增长，与 dense 项交叉点约 6×10⁴', { size: 12, color: 'var(--ink-soft)' }));

  // 左：成本曲线
  body.push(gradCard(UID, 'panel', 36, 48, 364, 222, S.panel));
  const X = (W) => 60 + (W / 131072) * 320;
  const Y = (v) => 230 - (v / 36e9) * 160;
  body.push(`<line class="dia-edge strong" x1="60" y1="230" x2="380" y2="230"/>`);
  body.push(`<line class="dia-edge" x1="60" y1="230" x2="60" y2="70"/>`);
  body.push(cap(60, 62, '每 token fwd FLOPs', { size: 9 }));
  body.push(cap(380, 244, '窗长 W', { size: 9, anchor: 'end' }));
  const denseY = Y(16e9);
  body.push(`<line x1="60" y1="${denseY}" x2="380" y2="${denseY}" stroke="var(--ink-soft)" stroke-width="1.4" stroke-dasharray="5 4"/>`);
  body.push(cap(380, denseY - 6, 'dense 项 2N ≈ 16×10⁹', { size: 8.5, anchor: 'end' }));
  const attn = `M60 230 L380 ${Y(2 * 131072 * 4096 * 32).toFixed(1)}`;
  body.push(`<path d="${attn}" fill="none" stroke="var(--seal)" stroke-width="2.2" stroke-linecap="round"/>`);
  body.push(easePulse(attn, 0.4, 2.6, 3.6));
  body.push(`<circle cx="${X(8192)}" cy="${Y(2 * 8192 * 4096 * 32)}" r="4" fill="var(--seal)"/>`);
  body.push(cap(60, 246, '8K：约 dense 的 13%', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(`<circle cx="380" cy="${Y(2 * 131072 * 4096 * 32)}" r="4" fill="var(--seal)"/>`);
  body.push(cap(372, Y(2 * 131072 * 4096 * 32) - 8, '128K：约 dense 的 2 倍', { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  const wx = X(61035);
  body.push(`<line x1="${wx}" y1="${denseY}" x2="${wx}" y2="230" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 4" opacity="0.5"/>`);
  body.push(`<circle cx="${wx}" cy="${denseY}" r="4" fill="var(--seal)"/>`);
  body.push(cap(wx + 6, 246, '交叉点 W* ≈ 6×10⁴', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 264, '8B 参照形态：h=4096、L=32（models 4.6 §1.1）', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：DSv3 两阶段
  body.push(gradCard(UID, 'cool', 420, 48, 264, 210, S.cool));
  body.push(cap(436, 70, 'DSv3 两阶段扩窗（§4.3）', { size: 10.5, weight: '650' }));
  body.push(cap(436, 92, '阶段 1：1920 条 × 32K', { mono: true, size: 9.5 }));
  body.push(cap(436, 112, '阶段 2：480 条 × 128K', { mono: true, size: 9.5 }));
  body.push(cap(436, 136, 'tokens/step 恒为 62,914,560', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(436, 156, '序列数 ÷4 ⇒ attention FLOPs ×4', { size: 9.5 }));
  body.push(cap(436, 180, '≈126B tokens · 占 0.8%', { size: 9.5 }));
  body.push(cap(436, 200, '119K 卡时 · 占 4.3%', { size: 9.5 }));
  body.push(cap(436, 226, '长窗 token 单价约 5 倍', { size: 11, weight: '650', color: 'var(--seal-deep)' }));

  body.push(`<rect x="36" y="276" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 293, '固定预算，窗长 ×s ⇒ attention 项 ×s；阶梯不亏：两段成本比落在 1/2 与 1 之间，买的是逐段可校验的过程控制', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 320, '位置分布：只抬窗不改配比 = 把成本花在短上下文行为上；Qwen2.5-1M 75% 满长 + 25% 短，长文档上采样重加权位置分布', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 334, body, { label: '扩窗成本：per-token attention 2WhL 随窗长线性，8K 占 dense 13%、128K 约 2 倍，交叉点约 6×10⁴；DSv3 两阶段 tokens/step 恒定、单价约 5 倍' }).svg();
}

/* ============================================================
 * 7.5 §4（afterHeading）— 训练 256K ≠ 推理 1M
 * ============================================================ */
function trainVsInfer() {
  const UID = 'p7t';
  const body = [allGrads(UID)];
  body.push(cap(36, 28, '训练 256K ≠ 推理 1M：两个长度是独立变量，分两列读', { size: 12, color: 'var(--ink-soft)' }));

  // 两条长度条（0.0005 px/token）
  body.push(cap(190, 77, '训练窗长', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="200" y="64" width="131" height="18" rx="4" fill="url(#${UID}-cool2)"/>`);
  body.push(cap(339, 77, '262,144', { mono: true, size: 9.5 }));
  body.push(cap(190, 109, '推理外推', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="200" y="96" width="505" height="18" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(697, 109, '1,010,000', { mono: true, size: 9.5, anchor: 'end', color: 'var(--paper-raised)' }));
  body.push(cap(420, 88, '4×', { mono: true, size: 12, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(200, 132, '条宽 0.0005 px/token，同一比例；Qwen2.5-1M config 写 1,010,000，训练章节只到 262,144', { size: 8.5, color: 'var(--ink-faint)' }));

  // 训练侧四档
  body.push(cap(36, 156, '训练侧四档（§3 Table 2）与 ABF base 阶梯', { size: 9.5, color: 'var(--ink-soft)' }));
  const ladder = [['32,768', '10⁶'], ['65,536', '10⁶'], ['131,072', '5×10⁶'], ['262,144', '10⁷']];
  ladder.forEach(([w, base], i) => {
    const x = 36 + i * 168;
    body.push(gradCard(UID, 'cool', x, 166, 150, 34, S.cool, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 75}" y="188" text-anchor="middle" font-size="11">${w}</text>`);
    body.push(cap(x + 75, 214, `base ${base}`, { mono: true, size: 8.5, anchor: 'middle' }));
    if (i < 3) {
      body.push(`<line class="dia-edge" x1="${x + 150}" y1="183" x2="${x + 168}" y2="183"/>`);
      body.push(arrowHead(x + 168, 183, 1, 0));
    }
  });

  // 推理侧机制
  body.push(gradCard(UID, 'warm', 36, 228, 648, 56, S.warm));
  body.push(cap(52, 250, 'DCA + YaRN attention scaling（推理侧，§5.1）', { size: 11, weight: '650' }));
  body.push(cap(52, 270, 'DCA 把相对位置重编号进训练见过的值域；YaRN 给 logits 补温度 —— 把 256K 训练的模型推到 1M 推理', { size: 9 }));

  body.push(`<rect x="36" y="296" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 313, '坑：模型卡只给一个窗口数字 —— 训练长度只认训练章节表格，外推长度只认推理章节；混排即事实错误', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 340, '反向依赖：更长序列训练提高外推质量上限；32K 训练 + DCA 已能 passkey @1M 超 80% —— 两列独立但不无关', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 354, body, { label: '训练 256K 对推理 1M：Qwen2.5-1M 训练窗 262144 四档阶梯，推理 1010000 由 DCA+YaRN 外推，相差 4 倍，两列分开读' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { dim: 'training', slug: '07-pretraining/01-data-pipeline', replacesBlock: 0, title: '数据管线五站：36T → 20T → 15T → [B, T] int32', svg: dataPipeline },
  { dim: 'training', slug: '07-pretraining/01-data-pipeline', afterHeading: /^## 2\. /, title: '过滤三类：启发式删 22%，fastText 居七方案之首', svg: filterRank },
  { dim: 'training', slug: '07-pretraining/01-data-pipeline', afterHeading: /^## 3\. /, title: 'MinHash/LSH：14 桶 × 8 位，S 曲线让阈值可调', svg: lshBanding },
  { dim: 'training', slug: '07-pretraining/01-data-pipeline', afterHeading: /^## 6\. /, title: 'packing 效率：0.49 → 0.76，块对角 mask 防跨文档污染', svg: packingEta },
  { dim: 'training', slug: '07-pretraining/02-recipes', replacesBlock: 0, title: '四家 LR 曲线：恒定平台 / cosine / 截断退火', svg: lrCurves },
  { dim: 'training', slug: '07-pretraining/02-recipes', afterHeading: /^## 3\. /, title: 'batch ramp：同样的 tokens，约 2 倍更新', svg: rampSteps },
  { dim: 'training', slug: '07-pretraining/02-recipes', afterHeading: /^## 4\. /, title: 'µP：宽度翻倍、lr 减半', svg: muPWidth },
  { dim: 'training', slug: '07-pretraining/02-recipes', afterHeading: /^## 5\. /, title: 'µTransfer：40M 代理调参，成本 7%', svg: muTransfer },
  { dim: 'training', slug: '07-pretraining/03-training-stability', afterHeading: /^## 1\. /, title: 'spike 先行：grad norm 在前，loss 在后', svg: spikeLead },
  { dim: 'training', slug: '07-pretraining/03-training-stability', afterHeading: /^## 2\. /, title: '四类触发通道：指纹与一手对策', svg: triggerTaxonomy },
  { dim: 'training', slug: '07-pretraining/03-training-stability', replacesBlock: 0, title: '检测流水线：硬层零延迟，软层带基线', svg: detectPipeline },
  { dim: 'training', slug: '07-pretraining/03-training-stability', afterHeading: /^## 5\. /, title: '干预四档：代价升序', svg: interventionLadder },
  { dim: 'training', slug: '07-pretraining/04-checkpointing-and-resumption', afterHeading: /^## 1\. /, title: 'checkpoint 五分量', svg: ckptComponents },
  { dim: 'training', slug: '07-pretraining/04-checkpointing-and-resumption', afterHeading: /^## 2\. /, title: '14N 字节：写盘 ≈ 半个 step', svg: byteBudget },
  { dim: 'training', slug: '07-pretraining/04-checkpointing-and-resumption', replacesBlock: 0, title: '分布式 checkpoint：保存 / 加载网格解耦', svg: distCkpt },
  { dim: 'training', slug: '07-pretraining/04-checkpointing-and-resumption', replacesBlock: 1, title: 'async save：GPU 停顿只剩 D2H 一段', svg: asyncSave },
  { dim: 'training', slug: '07-pretraining/04-checkpointing-and-resumption', afterHeading: /^## 6\. /, title: '最优 checkpoint 间隔：T* = √(2δ·MTBF)', svg: optimalInterval },
  { dim: 'training', slug: '07-pretraining/05-long-context-and-mid-training', replacesBlock: 0, title: '训练三带与分界三判据', svg: threeBands },
  { dim: 'training', slug: '07-pretraining/05-long-context-and-mid-training', afterHeading: /^## 3\. /, title: '扩窗成本：attention 随窗长线性', svg: attnCost },
  { dim: 'training', slug: '07-pretraining/05-long-context-and-mid-training', afterHeading: /^## 4\. /, title: '训练 256K ≠ 推理 1M', svg: trainVsInfer },
];