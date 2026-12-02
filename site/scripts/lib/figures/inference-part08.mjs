// inference Part 8（08-distributed-and-pd）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+双栏扫读+缓动脉冲）。
// 脉冲渐变：页面级 PULSE_GRAD_DEFS 固定 id；pulse delay < 3.5s；sig-cell --i ≤ 2.6、sig-bar --i ≤ 2.6。
// 块序号 = 该章第 N 个无语言围栏（0 计，2026-11-23 census）；带语言围栏（8.3 cpp / 8.5 text）管线逐字保留，不画。
// 数值口径：V4.1 MLA = 512 元素（448 latent + 64 rope），NOT 576（V3 几何）；
//           BW* = 0.376 GB/s（V3 FP8）；moe_lb 1.074/1.045/1.090；NIXL 18 插件；TP 每层 2 次（非 4 非 1）。

import { scene, node, edge, zone, cap as kitCap, bars, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 覆盖 cap() 的 fill 属性 —— 显式 color 补 inline style 提权（不改 kit API）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

const sealDash = (x, y, w, h) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="none" stroke="var(--seal)" stroke-width="1.3" stroke-dasharray="4 4"/>`;

// 渐变 defs + 软阴影（沿 gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 左名/右指标双栏扫读卡
const dual = (UID, g, x, y, w, h, stroke, title, sub, metric, msub, o = {}) => {
  const { ts = 13, ss = 9.5, ms = 12, hot = false, mono = false, light = false } = o;
  const ink = light ? 'var(--paper-raised)' : 'var(--ink)';
  const faint = light ? 'var(--paper-raised)' : 'var(--ink-faint)';
  const mfill = light ? 'var(--paper-raised)' : (hot ? 'var(--seal-deep)' : 'var(--ink-soft)');
  let s = gradCard(UID, g, x, y, w, h, stroke);
  s += `<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + 16}" y="${y + 22}" font-size="${ts}" style="fill:${ink}">${esc(title)}</text>`;
  s += `<text class="dia-sub" x="${x + 16}" y="${y + 40}" font-size="${ss}" style="fill:${faint}">${esc(sub)}</text>`;
  s += `<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="${ms}" fill="${mfill}" style="fill:${mfill}"${hot || light ? ' font-weight="650"' : ''}>${esc(metric)}</text>`;
  s += `<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="${ss}" style="fill:${faint}">${esc(msub)}</text>`;
  return s;
};

// 设计化 callout（取代密集 monospace dump）
const callout = (x, y, w, text, o = {}) => {
  const { tone = 'seal', size = 10, h = 26 } = o;
  const fill = tone === 'seal' ? 'var(--seal-wash)' : 'var(--paper-sunk)';
  const stroke = tone === 'seal' ? 'var(--seal)' : 'var(--rule)';
  const color = tone === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)';
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-opacity="0.35"/>` +
    cap(x + 12, y + h / 2 + 4, text, { size, color, weight: tone === 'sunk' ? '650' : undefined });
};

// 生长条（sig-bar）
const hbar = (x, y, w, h, fill, i = 0) =>
  `<rect class="sig-bar" style="--i:${i}" x="${x}" y="${y}" width="${Math.max(2, w).toFixed(1)}" height="${h}" rx="3" fill="${fill}"/>`;

const head = (t, size = 12.5) => cap(36, 28, t, { size, color: 'var(--ink-soft)' });

/* ============================================================
 * 8.1 §2（block 0）— TP serving 前向归约位点：每层 2 次 × L
 * 每层恰 2 处、每步 2L=80；M_msg=614,400 B；τ_TP=80×16.19≈1.30 ms，带宽项 7.4%
 * ============================================================ */
function tpForwardSites() {
  const UID = 'i8a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(head('serving 只跑前向：每层归约位点恰 2 处，每步 2L = 80 次 all-reduce', 12.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10.5, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  const chain = (arr, delays, eid) => arr.forEach((n, i) => {
    if (i === 0) return;
    body.push(edge(arr[i - 1], n, { nodes, pulse: true, dur: 1, delay: delays[i - 1], uid: UID, eid: `${eid}${i}` }));
    body.push(arrowHead(n.left[0], n.left[1], 1, 0));
  });

  body.push(zone({ x: 36, y: 44, w: 648, h: 164, label: '每层前向位置图（每卡视角 · decode 每序列 1 token · 残差/RMSNorm 各卡全量复制）' }));
  const x = mk('x', 48, 112, 72, 52, 'data', 'x', '[B, d_model]', 12, 8);
  const f1 = mk('f1', 136, 78, 34, 44, 'plain', 'f', '恒等', 11, 8);
  const qkv = mk('qkv', 182, 78, 86, 44, 'proj', 'QKV 列切', '逐 head 分', 10.5, 8.5);
  const attn = mk('attn', 280, 78, 102, 44, 'attn', '逐 head attention', 'H_kv=1 latent 共享', 9.5, 8);
  const out = mk('out', 394, 78, 96, 44, 'proj', 'out proj 行切', '部分和', 10, 8.5);
  const g1 = mk('g1', 502, 78, 42, 44, 'op', 'g', 'AR①', 11, 8);
  const p1 = mk('p1', 556, 78, 76, 44, 'norm', '(+残差)', null, 10);
  body.push(sealDash(502, 78, 42, 44));
  const f2 = mk('f2', 136, 146, 34, 44, 'plain', 'f', '恒等', 11, 8);
  const w1 = mk('w1', 182, 146, 86, 44, 'proj', 'W1 列切', 'gate/up', 10.5, 8.5);
  const phi = mk('phi', 280, 146, 102, 44, 'op', 'φ 逐位置', 'SwiGLU / MoE 路由', 9.5, 8);
  const w2 = mk('w2', 394, 146, 96, 44, 'proj', 'W2/MoE down', '行切 · 部分和', 9.5, 8.5);
  const g2 = mk('g2', 502, 146, 42, 44, 'op', 'g', 'AR②', 11, 8);
  const p2 = mk('p2', 556, 146, 76, 44, 'norm', '(+残差)', null, 10);
  body.push(sealDash(502, 146, 42, 44));

  body.push(edge(x, f1, { nodes, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'a0' }));
  body.push(arrowHead(f1.left[0], f1.left[1], 1, 0));
  chain([f1, qkv, attn, out, g1, p1], [0.2, 0.4, 0.6, 0.8, 1.0], 'a');
  body.push(edge(x, f2, { nodes, pulse: true, dur: 1.1, delay: 0.1, uid: UID, eid: 'b0' }));
  body.push(arrowHead(f2.left[0], f2.left[1], 1, 0));
  chain([f2, w1, phi, w2, g2, p2], [0.3, 0.5, 0.7, 0.9, 1.1], 'b');
  body.push(cap(52, 224, '反向通信：无（推理不执行反向图）—— f 的归约永不触发，前向只有 g 触发；朱砂虚框 = 关键路径上的归约位点', { size: 9.5 }));

  body.push(zone({ x: 36, y: 238, w: 648, h: 106, label: 'decode 延迟计算（t=8 · B=60 · L=40 · NVLink 900 GB/s · τ_lat=15 μs 教学值）' }));
  body.push(dual(UID, 'warm', 52, 264, 196, 52, '#cbb98d', '每步 80 次归约', 'M_msg 614,400 B', '2L=80', '0.61 MB/次', { ts: 12, ss: 9, ms: 11 }));
  body.push(dual(UID, 'cool', 262, 264, 196, 52, '#aebcd2', '每步 ≈1.30 ms', '80×16.19 μs', '1295.6 μs', '延迟项 1.2 ms', { ts: 12, ss: 9, ms: 10.5 }));
  body.push(dual(UID, 'ok', 472, 264, 196, 52, '#a9bfa9', '延迟项主导', 'B=1：时间只降 7.25%', '92.6%', '带宽项 7.4%', { ts: 12, ss: 9, ms: 11, hot: true }));
  // 时间构成条：按 1.2 ms : 0.0956 ms 比例（92.6% : 7.4%）
  body.push(`<rect x="52" y="326" width="552" height="10" rx="3" fill="var(--ink)"/>`);
  body.push(`<rect x="607" y="326" width="44" height="10" rx="3" fill="var(--seal)"/>`);
  body.push(cap(328, 334, '延迟项 1.2 ms（92.6%）', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(629, 334, '7.4%', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(660, 334, '条宽按时间比例', { size: 8, color: 'var(--ink-faint)' }));

  body.push(callout(36, 356, 648, '坑：写成「每层 1 次归约」低估 2× —— 训练 4 次 = 前向 2 + 反向 2，去掉 backward 剩前向的 2，不是 1'));
  body.push(cap(36, 400, 'SP：原语换 reduce-scatter + all-gather 对，次数翻倍但位点仍每层 2 处；vocab parallel embedding 另加 1 处前向归约（本命题不计）', { size: 9.5 }));
  body.push(cap(36, 418, '跨节点 IB 50 GB/s：带宽项 21.5 μs 超延迟项 → TP 留 scale-up domain 内；DeepInfer 装得下 + SLA 可达就不付 TP（doc L69）', { size: 9.5 }));
  return scene(720, 436, body, { label: 'TP serving 前向位置图：复制区段经 f 恒等分出 attention 与 MLP 两条支路，各在行切投影后贴一个 g 前向 all-reduce，每层两处每步八十次；延迟计算带宽项仅百分之七点四，延迟项主导' }).svg();
}

/* ============================================================
 * 8.1 §3（block 1）— decode PP token 级流水：层间 p−1 次 vs TP 层内 2L 次
 * TPOT_PP = p·t_s+(p−1)τ_p2p，开销 5 μs vs TP 1.30 ms；命题 2 KV 读切分/复制
 * ============================================================ */
function ppTokenPipeline() {
  const UID = 'i8b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(head('decode PP token 级流水：层间只送 p−1 个边界，TP 层内归约 2L 次 —— PP 买的是容量', 12));

  body.push(zone({ x: 36, y: 44, w: 648, h: 150, label: 'p=2 · 在飞 mb1/mb2 · 每格 t_s（满流水两 stage 同忙）' }));
  const tx = [120, 230, 340, 450, 560];
  tx.forEach((x, i) => body.push(cap(x + 50, 78, `t${i}`, { size: 9, anchor: 'middle', mono: true })));
  body.push(cap(40, 96, 'stage1', { size: 9.5, weight: '650' }));
  body.push(cap(40, 110, 'L/2 层', { size: 8 }));
  body.push(cap(40, 156, 'stage2', { size: 9.5, weight: '650' }));
  body.push(cap(40, 170, 'L/2 层', { size: 8 }));
  const cell = (x, y, mb, tone) => {
    body.push(`<rect class="dia-bar dia-bar-${tone}" x="${x}" y="${y}" width="100" height="30" rx="4"/>`);
    body.push(cap(x + 50, y + 19, mb, { size: 9, anchor: 'middle', mono: true, color: 'var(--paper-raised)' }));
  };
  ['mb1', 'mb2', 'mb1', 'mb2', 'mb1'].forEach((mb, i) => cell(tx[i], 82, mb, mb === 'mb1' ? 'seal' : 'ink'));
  ['mb1', 'mb2', 'mb1', 'mb2'].forEach((mb, i) => cell(tx[i + 1], 142, mb, mb === 'mb1' ? 'seal' : 'ink'));
  for (let i = 0; i < 4; i++) {
    const a = [tx[i] + 50, 112], b = [tx[i + 1] + 50, 142];
    const d = `M${a[0]} ${a[1]} C${a[0]} ${a[1] + 14}, ${b[0]} ${b[1] - 14}, ${b[0]} ${b[1]}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, 0.2 + i * 0.3, 1));
    body.push(arrowHead(b[0], b[1], 0, 1));
  }
  body.push(cap(40, 132, 'P2P', { size: 8, mono: true }));
  body.push(cap(390, 190, 'mb1 每 token 关键路径 = 2·t_s + 1·τ_p2p（遍历 p 段 + p−1 次边界送）', { size: 9, anchor: 'middle' }));

  body.push(dual(UID, 'warm', 36, 208, 208, 56, '#cbb98d', 'TPOT_PP 式 (3)', 'p·t_s + (p−1)·τ_p2p', 'p=2：5 μs', '开销 = 1×5 μs', { ts: 12, ms: 11 }));
  body.push(dual(UID, 'cool', 260, 208, 196, 56, '#aebcd2', 'vs TP 1.30 ms/step', '层间 1 跳 vs 层内 80 次', '≈260×', '差两个量级', { ts: 12, ss: 9, ms: 11, hot: true }));
  body.push(dual(UID, 'ok', 472, 208, 212, 56, '#a9bfa9', 'PP 买容量', '每卡持 1/p 权重+KV', 'p·BW', '聚合带宽用满', { ts: 12, ss: 9, ms: 11 }));
  body.push(cap(36, 284, 'τ_p2p = τ_hop + 2Bd/BW：B=64 消息 655,360 B、带宽项 0.73 μs，教学值 ≈5 μs（1 跳、无 ring 的 2(t−1) 跳）', { size: 9 }));

  body.push(zone({ x: 36, y: 300, w: 648, h: 84, label: '命题 2：KV 读的切分 vs 复制（V4.1 bf16 κ=1024 B/token/层 · L=40 · T=4096 · B=64）' }));
  body.push(dual(UID, 'cool', 52, 326, 196, 44, '#aebcd2', 'PP 按层切', '(B/m)κ(L/p)T', '2.5 GiB', '每 stage（p=2,m=2）', { ts: 11.5, ss: 8.5, ms: 11 }));
  body.push(dual(UID, 'ok', 264, 326, 196, 44, '#a9bfa9', 'DP 按请求切', '(B/d)κLT', '1.34 GB', '每 rank（d=8）', { ts: 11.5, ss: 8.5, ms: 11 }));
  body.push(dual(UID, 'warm', 476, 326, 192, 44, '#cbb98d', 'TP（MLA）复制', 'BκLT 与 t 无关', '10.74 GB', '每 rank 全量', { ts: 11.5, ss: 8.5, ms: 11, hot: true }));

  body.push(cap(36, 404, 'prefill PP 气泡 (p−1)/(m+p−1) 与训练 GPipe 结构相同；无 backward 激活驻留、m 可开大 —— 气泡 vs tail TTFT 是同一枚硬币', { size: 9.5 }));
  return scene(720, 422, body, { label: 'decode PP token 级流水：两个 stage 交替处理 mb1 mb2，stage 边界点对点送中间张量，每 token 关键路径两段步时加一次边界传输仅五微秒，远小于 TP 每步一点三毫秒；PP 按层切 KV 读而 TP 在 MLA 上复制' }).svg();
}
/* ============================================================
 * 8.1 §4（afterHeading）— EP dispatch/combine 延迟 × 可重叠上界
 * 每 MoE 层 2 次 a2a、每步 80；逐 peer 30 KiB / 共享出口 4.30 μs（FP8/IB）；
 * bf16/NVLink 0.48 μs → 未重叠上界 1.24 ms；Mega MoE/TBO 重叠；EPLB moe_lb
 * ============================================================ */
function epDispatchCombine() {
  const UID = 'i8c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(head('EP serving：每 MoE 层 dispatch + combine 两次 all-to-all —— 逐 peer KB 级延迟主导，且可融合重叠', 11.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 400, h: 240, label: 'MoE 层数据流（B=64 · d=e=8 · k=6 · E=384+1）' }));
  const tok = mk('tok', 52, 72, 160, 40, 'data', 'hidden [B/d, d_model]', '8 请求/rank', 9.5, 8.5);
  const disp = mk('disp', 52, 128, 360, 30, 'op', 'dispatch（all-to-all）：每 token 发往 k=6 个 expert 所在 rank', null, 9.5);
  const ex = [mk('e0', 52, 174, 110, 40, 'proj', 'r0 experts', '48 + EPLB 副本', 9.5, 8),
              mk('e3', 182, 174, 110, 40, 'proj', 'r3 experts', '48 + EPLB 副本', 9.5, 8),
              mk('e7', 312, 174, 110, 40, 'proj', 'r7 experts', '48 + EPLB 副本', 9.5, 8)];
  const comb = mk('comb', 52, 230, 360, 30, 'op', 'combine（all-to-all）：输出发回 home rank（加权求和在接收后本地）', null, 9);
  body.push(edge(tok, disp, { nodes, portFrom: tok.bottom, portTo: disp.top, pulse: true, dur: 1, delay: 0, uid: UID, eid: 'd0' }));
  body.push(arrowHead(disp.top[0], disp.top[1], 0, 1));
  ex.forEach((n, i) => {
    body.push(edge(disp, n, { nodes, portFrom: [n.x + n.w / 2, disp.y + disp.h], portTo: n.top, pulse: true, dur: 1, delay: 0.3 + i * 0.2, uid: UID, eid: `d${i + 1}` }));
    body.push(arrowHead(n.top[0], n.top[1], 0, 1));
    body.push(edge(n, comb, { nodes, portFrom: n.bottom, portTo: [n.x + n.w / 2, comb.y], pulse: true, dur: 1, delay: 0.9 + i * 0.2, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(n.x + n.w / 2, comb.y, 0, 1));
  });
  body.push(cap(52, 276, 'EPLB 冗余副本承载热 expert · 木桶 max_j R_j 落成 tail TPOT', { size: 8.5 }));

  body.push(zone({ x: 452, y: 44, w: 232, h: 240, label: '每步暴露延迟' }));
  body.push(dual(UID, 'warm', 468, 72, 200, 44, '#cbb98d', '逐 peer 30 KiB', '245,760/8 B', '0.61 μs', '单份 chunk 过链路', { ts: 11, ss: 8.5, ms: 10.5 }));
  body.push(dual(UID, 'cool', 468, 124, 200, 44, '#aebcd2', '共享出口 BW 项', 'FP8/IB 50 GB/s', '4.30 μs', 'τ_a2a 15 μs 主导（22%）', { ts: 11, ss: 8.5, ms: 10.5 }));
  body.push(dual(UID, 'seal', 468, 176, 200, 44, '#a83228', '每步 80 次 a2a', 'bf16/NVLink 0.48 μs', '1.24 ms', '未重叠上界', { ts: 11, ss: 8.5, ms: 10.5, light: true }));
  body.push(dual(UID, 'ok', 468, 228, 200, 44, '#a9bfa9', '重叠 → 暴露压向 0', 'Mega MoE 融合 · TBO/SBO', '可藏', 'vs TP 全暴露', { ts: 11, ss: 8.5, ms: 10.5 }));

  body.push(zone({ x: 36, y: 300, w: 648, h: 92, label: 'EPLB 残差偏斜 moe_lb（slowest rank / mean · EPLB 已生效 · 7.4 §3）' }));
  body.push(`<line x1="180" y1="322" x2="180" y2="380" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 4"/>`);
  body.push(cap(180, 390, '1.0 理想', { size: 8, anchor: 'middle' }));
  [['prefill EP4DP4', 1.074, 328], ['prefill EP2DP2', 1.045, 348], ['decode EP64', 1.090, 368]].forEach(([lab, v, y], i) => {
    body.push(cap(52, y + 10, lab, { size: 9 }));
    const w = (v - 1) * 2000;
    body.push(hbar(180, y, w, 12, 'var(--seal)', 0.2 + i * 0.2));
    body.push(cap(180 + w + 6, y + 10, v.toFixed(3), { size: 9, mono: true, color: 'var(--seal-deep)' }));
  });
  body.push(cap(420, 348, '条长 = (moe_lb − 1) × 2000，偏斜越短越好', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 406, 648, '两种链路读数勿混：0.61 μs = 逐 peer 单份 chunk；4.30 μs = 每 rank 全部字节过共享出口聚合（fabric 各 peer 并行，不乘 e−1）'));
  body.push(cap(36, 448, 'TP 1.30 ms 基本全暴露（层内屏障）vs EP 1.24 ms 未重叠上界可融合重叠 —— §5 DP attention 选 EP 而非 MoE TP 的理由之一', { size: 9.5 }));
  body.push(cap(36, 466, '拓扑：EP 域收进 scale-up NVLink；Wide-EP decode e=64–128 跨超节点（整超节点单 EP 组）；跨域 RDMA low-latency kernel 绕两阶段转发', { size: 9.5 }));
  return scene(720, 484, body, { label: 'EP serving 数据流：hidden 经 dispatch all-to-all 发往六个 expert 所在 rank，专家计算后 combine 发回 home rank；每步八十次未重叠上界一点二四毫秒可融合重叠压向零；EPLB 残差偏斜一点零七四到一点零九零' }).svg();
}

/* ============================================================
 * 8.1 §5（block 2）— DP attention × #DP=#EP 边界对齐
 * world=8 d=e=8 a=1；attention 0 次；dispatch/combine 2 次；home rank 对齐边界 0；
 * 三形式字节 91.8:45.9:39.3；KV 读 10.74→1.34 GB（8×）；T=131072 320 GiB
 * ============================================================ */
function dpAttentionBoundary() {
  const UID = 'i8d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(head('DP attention × #DP=#EP：attention 按请求切（KV 本地）、MoE 按 expert 切 —— home rank 对齐，边界 0 次额外通信', 11));

  const mk = (id, x, y, w, h, role, title, sub, ts = 11, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 648, h: 72, label: 'attention（DP, a=1）：各 rank 独立算 B/8=8 条请求 · KV 本地不复制 —— 0 次集合通信' }));
  for (let i = 0; i < 8; i++) mk(`a${i}`, 48 + i * 80, 70, 72, 36, 'attn', `r${i}`, '8 reqs', 11, 8.5);

  body.push(`<rect x="48" y="144" width="632" height="32" rx="10" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(cap(364, 164, 'EP all-to-all ×2：dispatch（每 token 发往 k=6 expert rank）↓ · combine（输出发回 home rank）↑', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  for (let i = 0; i < 8; i++) {
    const cx = 48 + i * 80 + 36;
    body.push(`<path class="dia-edge" d="M${cx} 106 V144"/>`);
    body.push(`<path class="dia-edge" d="M${cx} 176 V204"/>`);
    if (i % 2 === 0) body.push(easePulse(`M${cx} 106 V144`, 0.2 + i * 0.12, 1));
    if (i % 2 === 1) body.push(easePulse(`M${cx} 204 V176`, 1.2 + i * 0.12, 1));
  }

  body.push(zone({ x: 36, y: 204, w: 648, h: 72, label: 'MoE（EP）：expert 切 8 份 · 每 rank E/e=48 + EPLB 冗余副本 —— dispatch + combine 2 次 a2a' }));
  for (let i = 0; i < 8; i++) mk(`e${i}`, 48 + i * 80, 230, 72, 36, 'proj', `e${i}`, '48 experts', 11, 8);
  body.push(cap(360, 292, 'combine 目的 = home rank = 下一层 attention 所在 rank → 边界 0 次额外 all-gather / reduce-scatter（命题 3）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 306, w: 220, h: 92, label: '每 rank 每步字节（MB）' }));
  [['纯 TP', 91.8, 'var(--ink)', 340, 0.2], ['DP+MoE TP', 45.9, '#c9c4b8', 362, 0.4], ['DP+EP', 39.3, 'var(--seal)', 384, 0.6]].forEach(([lab, v, fill, y, di]) => {
    body.push(cap(52, y - 3, `${lab} ${v}`, { size: 8.5 }));
    body.push(hbar(52, y, v * 1.6, 11, fill, di));
  });
  body.push(zone({ x: 272, y: 306, w: 200, h: 92, label: 'KV 读/步（T=4096）' }));
  body.push(cap(288, 340, 'TP: 10.74 GB → 3.21 ms', { size: 9.5, mono: true }));
  body.push(cap(288, 358, 'DP: 1.34 GB → 0.40 ms', { size: 9.5, mono: true, color: 'var(--seal-deep)' }));
  body.push(cap(288, 378, '每卡 KV 读降 8×', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(288, 392, 'T=131072: 320 GiB TP 超 HBM / DP 40 GiB', { size: 8 }));
  body.push(zone({ x: 488, y: 306, w: 196, h: 92, label: '暴露延迟（ms）' }));
  body.push(cap(504, 340, '纯 TP 1.30 全暴露', { size: 9.5 }));
  body.push(cap(504, 358, 'DP+MoE TP 0.65 减半', { size: 9.5 }));
  body.push(cap(504, 376, 'DP+EP 1.24 未重叠上界', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(504, 392, '次数不减，赢在重叠 + KV', { size: 8.5 }));

  body.push(cap(36, 418, 'MoE TP 形式边界 all-gather + reduce-scatter = 1 次 all-reduce 等价（SGLang v0.4 原始形态：MoE 前 AG / MoE 后 redistribute）', { size: 9.5 }));
  body.push(cap(36, 436, '#DP=#EP（doc L33 逐字）：prefill EP2–8/DP2–8（HBM 最小）· decode EP64–128/DP64–128（Wide-EP 最大）—— 耦合扩张 B=d·B_local', { size: 9.5 }));
  body.push(cap(36, 454, 'SGLang v0.4 实测：8×H100 DeepSeek-Coder-V2-Instruct-FP8 decode 吞吐 1.9× —— 三项收益（KV 容量 / KV 读 BW / 可重叠通信）的经验兑现', { size: 9.5 }));
  return scene(720, 472, body, { label: 'DP attention 边界对齐：八个 rank 各自独立算八条请求的 attention 零集合通信，经 dispatch 与 combine 两次 all-to-all 穿过 MoE 专家层，home rank 全程一致边界零额外通信；每卡 KV 读降八倍，三形式字节比九十一点八比四十五点九比三十九点三' }).svg();
}

/* ============================================================
 * 8.1 §6（afterHeading）— CP 三义 + LoongServe ESP 弹性机制（新增）
 * 训练 ring CP ≠ LoongServe ESP（DoP 每 iteration 变）≠ DeepInfer balanced CP
 * （release 支持 vs 生产不用，主因 V4.1 足够快）；proactive migration / multi-master
 * ============================================================ */
function cpThreeMeanings() {
  const UID = 'i8t';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('「CP」至少指三个不同的东西：训练 ring ≠ LoongServe 弹性 ≠ DeepInfer balanced', 12.5));

  body.push(dual(UID, 'warm', 36, 52, 648, 56, '#cbb98d', '训练 CP · ring attention', 'training 5.2 · 顺着序列维切 KV、环状流通', '固定度', '含反向 · striped/zigzag 均衡 causal', { ts: 13.5 }));
  body.push(dual(UID, 'cool', 36, 124, 648, 56, '#aebcd2', 'LoongServe ESP · 弹性序列并行', 'arXiv:2404.09526 [A] · DoP 每 iteration 动态决定', '弹性度', 'prefill 全集群加速 · decode 降 DoP 释放资源', { ts: 13.5 }));
  body.push(dual(UID, 'bad', 36, 196, 648, 56, '#cf9d92', 'DeepInfer balanced CP', 'README L12 release 支持 · parallel_utils/cp.py CPManager L9', '生产不用', 'doc L67：V4.1 足够快，tail TTFT 已可接受', { ts: 13.5, hot: true }));

  body.push(zone({ x: 36, y: 272, w: 648, h: 108, label: 'LoongServe 两个弹性机制：各消一项迁移成本（论文 §4）' }));
  body.push(dual(UID, 'ok', 52, 298, 300, 60, '#a9bfa9', 'scale-down = proactive migration', '缩组时 KV 随 ring 流通留存', '零额外迁移', 'buffer 仅单层', { ts: 11.5, ss: 8.5, ms: 10.5 }));
  body.push(dual(UID, 'cool', 368, 298, 300, 60, '#aebcd2', 'scale-up = multi-master decoding', '加 instance 不迁现有 KV', 'Q 交换重叠', 'Q 发组内并行算 local attention', { ts: 11.5, ss: 8.5, ms: 10.5 }));
  body.push(cap(52, 372, 'prefill 算完时 KV 已在新组各 instance 的 pool；多 master 各持自己负责请求的 KV，进一步破碎片、提计算效率', { size: 8.5 }));

  body.push(callout(36, 396, 648, '坑：release 支持 ≠ 生产在用；不用 CP 的主因是「收益不必要」，不是「慢 5%」（5% 是 doc 称合理交换的代价面）'));
  body.push(cap(36, 438, '对照 reactive migration：1M-token 7B 模型 KV 超 488 GB，单请求迁移数秒；碎片约束可让总量够但首 instance OOM（600K 请求 DoP=3 例）', { size: 9 }));
  body.push(cap(36, 456, '弹性走 SP 维而非 TP 维：改 TP 度要重启 runtime（分钟级），改 DoP 不重切参数。评估：吞吐至多 3.85× vs chunked prefill / 5.81× vs DistServe / 4.64× vs vLLM', { size: 9 }));
  return scene(720, 474, body, { label: 'CP 三义区分：训练 ring attention 固定度含反向，LoongServe ESP 每 iteration 动态 DoP 配 proactive migration 与 multi-master 两个弹性机制，DeepInfer balanced CP release 支持但生产不用主因 V4.1 足够快 tail TTFT 已可接受' }).svg();
}

/* ============================================================
 * 8.1 §7（afterHeading）— 组合决策：模型规模 × 上下文 × SLO × 拓扑 → t/p/e/d（新增）
 * world 乘积约束 + TP 域内 + MLA attention DP；DeepInfer 生产实例 t=1 c=1 p=1
 * ============================================================ */
function comboDecision() {
  const UID = 'i8u';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['q', '#eef1f4', '#e2e7ec'], ['a', '#f7edde', '#f0e1c8'], ['b', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(head('组合决策：模型规模 × 上下文 × SLO × 拓扑 → t/p/e/d，不是拍脑袋常数', 12.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 11, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  const row = (y, q, a1, a2, eid) => {
    const qn = mk(`q${y}`, 36, y, 180, 52, 'proj', q.t, q.s, 11, 8.5);
    const n1 = mk(`a${y}`, 268, y, 200, 52, 'norm', a1.t, a1.s, 10.5, 8.5);
    const n2 = mk(`b${y}`, 484, y, 200, 52, 'cache', a2.t, a2.s, 10.5, 8.5);
    body.push(edge(qn, n1, { nodes, pulse: true, dur: 1.1, delay: 0.2, uid: UID, eid: `${eid}1` }));
    body.push(arrowHead(n1.left[0], n1.left[1], 1, 0));
    const route = `M ${qn.x + qn.w / 2} ${y + 52} V ${y + 62} H ${n2.x + n2.w / 2} V ${y + 52}`;
    body.push(`<path class="dia-edge dash" d="${route}"/>`);
    body.push(easePulse(route, 0.6, 1.3));
    body.push(arrowHead(n2.x + n2.w / 2, y + 52, 0, -1));
    body.push(cap(qn.x + qn.w / 2 + 8, y + 60, '否', { size: 8.5 }));
  };
  row(52, { t: '单卡装得下？', s: '显存动机还在吗' },
    { t: '小 dense：t=1 p=1 d=8', s: '纯 DP 副本免层内归约' },
    { t: '大 dense：t=8（域内）', s: 'TPOT 紧再 t=2–4 · t ≤ 域内卡数' }, 'r1');
  row(124, { t: 'MLA（H_kv=1）？', s: 'KV 切得动吗' },
    { t: 'attention 用 DP：d=e', s: 't=1 · KV 不复制（命题 2/3）' },
    { t: '宽 GQA H_kv≥t：TP 可选', s: 'KV head 可切 · DP 必要性降' }, 'r2');
  row(196, { t: '长上下文 + TTFT 敏感？', s: 'prefill 慢不慢' },
    { t: 'CP/ESP 切序列', s: 'LoongServe 适用域 · 或 chunked prefill' },
    { t: 'V4.1 类足够快：c=1', s: 'CP 收益不必要 + worsens EP balance' }, 'r3');
  body.push(cap(232, 74, '是', { size: 9 }));
  body.push(cap(232, 146, '是', { size: 9 }));
  body.push(cap(232, 218, '是', { size: 9 }));

  body.push(zone({ x: 36, y: 268, w: 648, h: 80, label: 'DeepInfer 生产组合 = 决策表的一个实例（doc L31/L47-53/L73）' }));
  body.push(dual(UID, 'a', 52, 294, 196, 44, '#cbb98d', 't=1 · c=1 · p=1', 'PD 分离替代 PP 切阶段', '不用 TP/CP', '装得下 + SLA 可达', { ts: 11, ss: 8, ms: 9.5 }));
  body.push(dual(UID, 'b', 264, 294, 196, 44, '#a9bfa9', 'prefill e=d=2–8', 'HBM 允许的最小', 'EP2–8', '每 expert batch 已够大', { ts: 11, ss: 8, ms: 9.5 }));
  body.push(dual(UID, 'seal', 476, 294, 192, 44, '#a83228', 'decode e=d=64–128', 'Wide-EP 最大域', '#DP=#EP', '减每卡权重流量', { ts: 10.5, ss: 8, ms: 9.5, light: true }));

  body.push(callout(36, 360, 648, '约束：world = t·c·p·d（dense）/ t′·p·e·d_e（MoE），相容 tcd = t′ed_e；TP 进节点、PP/DP/EP 可跨节点', { tone: 'sunk' }));
  body.push(cap(36, 404, 'MLA 两套划分铺满 world：attention 族 d·c·a、MoE 族 e·d_moe（SGLang 派生面 attn_tp_size = tp_size/(attn_dp_size·attn_cp_size)，6.3 §1）', { size: 9.5 }));
  body.push(cap(36, 422, 'PD 分离再引入 n_P/n_D 实例配比（8.2）；选择原则 doc L73：maximize utilization while meeting reasonable TTFT and TPS targets', { size: 9.5 }));
  return scene(720, 440, body, { label: '组合决策三问：单卡装得下选纯 DP 否则域内 TP，MLA 用 attention DP 宽 GQA 可选 TP，长上下文 TTFT 敏感用 CP 或 chunked prefill 而 V4.1 类足够快取 c 等于一；DeepInfer 生产实例 t c p 全一 prefill EP 二到八 decode Wide-EP 六十四到一百二十八' }).svg();
}
/* ============================================================
 * 8.2 §1（block 0）— 干扰时序：colocated TBT 尖刺 52× vs PD 两池无尖刺
 * 32768 tok prefill 781 ms vs decode 15.1 ms（52×）；4096 tok 66.5 ms（4.4×）；
 * P 池 compute-bound 小 batch / D 池 memory-bound 大 batch；决策耦合；命题 1 min
 * ============================================================ */
function pdInterference() {
  const UID = 'i8e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('一张卡伺候不了两个 SLO：32768-token prefill 劫持同批 decode —— TBT 尖刺 52×', 12.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10.5, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 648, h: 118, label: 'colocated：prefill 与 decode 共享同一组 GPU（迭代级调度 · batch 是执行原子单位）' }));
  // 时间条按 15.1 : 781 : 15.1 ms 比例（总 584 px）
  body.push(`<rect class="dia-bar dia-bar-soft" x="52" y="76" width="11" height="26" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="66" y="76" width="562" height="26" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="631" y="76" width="11" height="26" rx="3"/>`);
  body.push(cap(347, 93, '新请求整条 prefill 781 ms（32768 tok · 计算下界）', { size: 9, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(57, 114, '15.1', { size: 7.5, anchor: 'middle' }));
  body.push(cap(636, 114, '15.1', { size: 7.5, anchor: 'middle' }));
  body.push(cap(52, 134, 'r1 TBT:', { size: 9.5 }));
  mk('t1', 110, 112, 80, 32, 'plain', '15.1 ms', null, 10.5);
  const spike = mk('t2', 260, 108, 130, 40, 'attn', '781 ms', '尖刺 52×', 12, 8.5);
  body.push(sealDash(260, 108, 130, 40));
  mk('t3', 460, 112, 80, 32, 'plain', '15.1 ms', null, 10.5);
  body.push(`<path class="dia-edge" d="M190 128 H260"/>`);
  body.push(`<path class="dia-edge" d="M390 128 H460"/>`);
  body.push(easePulse('M110 128 H540', 0.3, 2.6));
  body.push(cap(560, 134, '4096 tok 也 4.4×', { size: 8.5 }));
  body.push(cap(560, 150, '条宽按时间比例', { size: 8, color: 'var(--ink-faint)' }));

  body.push(zone({ x: 36, y: 178, w: 648, h: 130, label: 'PD 分离：两池各自迭代 —— P compute-bound 小 batch · D memory-bound 大 batch' }));
  body.push(cap(52, 226, 'P 池', { size: 9.5, weight: '650' }));
  [['prefill r2', 100], ['prefill r3', 246], ['prefill r4', 392]].forEach(([t, x]) => {
    body.push(`<rect class="dia-bar dia-bar-ink" x="${x}" y="210" width="140" height="24" rx="4"/>`);
    body.push(cap(x + 70, 226, t, { size: 9, anchor: 'middle', mono: true, color: 'var(--paper-raised)' }));
  });
  const kv = 'M170 234 C170 248, 170 252, 170 266';
  body.push(`<path class="dia-edge strong" d="${kv}"/>`);
  body.push(easePulse(kv, 0.6, 1.2));
  body.push(arrowHead(170, 266, 0, 1));
  body.push(cap(180, 254, 'KV(r2) + 首 token 元数据（传输计算 §5）', { size: 8.5 }));
  body.push(cap(52, 282, 'D 池', { size: 9.5, weight: '650' }));
  [['decode r1,r2 · 15.1 ms', 100, 180], ['15.1 ms', 286, 100], ['15.1 ms', 392, 100], ['15.1 ms', 498, 100]].forEach(([t, x, w]) => {
    body.push(`<rect class="dia-bar dia-bar-seal" x="${x}" y="266" width="${w}" height="24" rx="4"/>`);
    body.push(cap(x + w / 2, 282, t, { size: 8.5, anchor: 'middle', mono: true, color: 'var(--paper-raised)' }));
  });
  body.push(cap(52, 304, 'r1 TBT: 无尖刺', { size: 9.5, color: 'var(--seal-deep)' }));
  [190, 336, 442, 548].forEach((x) => body.push(cap(x, 304, '15.1', { size: 8.5, anchor: 'middle', mono: true })));

  body.push(zone({ x: 36, y: 324, w: 648, h: 68, label: '决策耦合：两相偏好相反 —— 配置只能按更严的 SLO 选，另一相被迫 over-provision' }));
  mk('cp', 52, 350, 290, 32, 'proj', 'prefill：compute-bound → TP intra-op 压 TTFT', null, 9.5);
  mk('cd', 360, 350, 308, 32, 'attn', 'decode：memory-bound → 大 batch + inter-op 扩 TPOT', null, 9.5);

  body.push(callout(36, 406, 648, '命题 1：G_co = min(G_TTFT, G_TPOT)；优先级调度也救不了（prefill 优先 → decode 排队 / decode 优先 → prefill 等待 + 算力闲置）'));
  body.push(cap(36, 448, '分离同时攻击两层：物理隔离消干扰（代价 KV 传输 §5）+ 两相各自独立选并行度与 batch（解除决策耦合）—— 实例 = 一份完整权重的资源单元', { size: 9.5 }));
  return scene(720, 466, body, { label: '干扰时序对照：colocated 一条七百八十一毫秒 prefill 劫持同批 decode 造成五十二倍 TBT 尖刺；PD 分离后 P 池连续 prefill 经 KV 传输喂 D 池混合批，r1 的 TBT 恒为十五点一毫秒无尖刺；两相并行度偏好相反决策耦合' }).svg();
}

/* ============================================================
 * 8.2 §2（afterHeading）— goodput 分解：min 约束 → 调和形 → 整数 replication
 * G_co=1.6（13B/A100/θ=90%）；g_P=5.6 g_D=10；G*=3.59；2P+1D 3.33（2.1×）；1P+2D 1.87
 * ============================================================ */
function goodputDecomp() {
  const UID = 'i8f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('goodput 分解：解除 min 约束 → 两相各达单 SLO 极限 → 调和容量 3.59 → 整数 2P+1D 3.33（2.1×）', 11.5));

  body.push(zone({ x: 36, y: 44, w: 400, h: 230, label: 'attainment 示意（13B/A100 · θ=90% · 教学曲线非实测）' }));
  const X = (l) => 70 + l * 28.3;
  body.push(`<line x1="70" y1="90" x2="410" y2="90" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 4"/>`);
  body.push(cap(74, 86, 'θ = 90%', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge" x1="70" y1="234" x2="410" y2="234"/>`);
  body.push(`<line class="dia-edge" x1="70" y1="74" x2="70" y2="234"/>`);
  body.push(cap(66, 78, 'Attain', { size: 9, anchor: 'end' }));
  body.push(cap(410, 262, 'λ (req/s)', { size: 9, anchor: 'end' }));
  const curves = [
    { pts: [[0, 99], [1, 97], [1.6, 90], [2.6, 70], [4.1, 44], [6.1, 20], [8.1, 8]], tone: 'var(--ink-soft)', name: 'colocate', nx: 298, ny: 226 },
    { pts: [[0, 99], [3, 97], [5.6, 90], [7.1, 78], [9.1, 56], [11.1, 31]], tone: 'var(--seal)', name: 'P-only', nx: 383, ny: 200 },
    { pts: [[0, 99], [6, 98], [10, 90], [11.1, 81], [12, 72]], tone: '#aebcd2', name: 'D-only', nx: 410, ny: 126 },
  ];
  curves.forEach((c) => {
    const pts = c.pts.map(([l, a]) => `${X(l).toFixed(1)},${(74 + (100 - a) * 1.6).toFixed(1)}`).join(' ');
    body.push(`<polyline class="dia-edge strong" points="${pts}" style="stroke:${c.tone}"/>`);
    body.push(cap(c.nx, c.ny, c.name, { size: 9, anchor: 'end', color: c.tone }));
  });
  [[1.6, 'G_co=1.6', 0.3], [5.6, 'g_P=5.6', 0.6], [10, 'g_D=10', 0.9]].forEach(([l, lab, di]) => {
    body.push(`<g class="sig-cell" style="--i:${di}"><circle cx="${X(l).toFixed(1)}" cy="90" r="4" fill="var(--seal)" stroke="var(--seal-wash)" stroke-width="1.5"/></g>`);
    body.push(`<line x1="${X(l).toFixed(1)}" y1="234" x2="${X(l).toFixed(1)}" y2="239" stroke="var(--ink-faint)" stroke-width="1"/>`);
    body.push(cap(X(l), 250, lab, { size: 8.5, anchor: 'middle', mono: true, color: 'var(--seal-deep)' }));
  });

  body.push(zone({ x: 452, y: 44, w: 232, h: 230, label: 'per-GPU goodput（rps/GPU · 条按比例）' }));
  [['colocate 1.6', 1.6, '#c9c4b8', 82], ['2P+1D 3.33（2.1×）', 3.33, 'var(--seal)', 122], ['连续最优 G* 3.59', 3.59, 'var(--ink)', 162], ['1P+2D 1.87（瓶颈翻 P）', 1.87, '#cbb98d', 202]].forEach(([lab, v, fill, y], i) => {
    body.push(cap(468, y - 6, lab, { size: 9 }));
    body.push(hbar(468, y, v * 38, 15, fill, 0.2 + i * 0.2));
  });
  body.push(cap(468, 240, 'G* = g_P·g_D/(g_P+g_D) = 56/15.6', { size: 9, mono: true }));
  body.push(cap(468, 256, '调和形：< min(g_P,g_D)、不低于其一半', { size: 8.5 }));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 290, w: 648, h: 74, label: '两级分解（Algorithm 1）+ 整数取整' }));
  const s1 = mk('s1', 52, 314, 180, 36, 'op', '每相枚举可行配置', 'simulator 二分搜 max goodput', 9.5, 8);
  const s2 = mk('s2', 252, 314, 180, 36, 'proj', 'replication 向上取整', '⌈R/(a_P·g_P)⌉ + ⌈R/(a_D·g_D)⌉', 9.5, 8);
  const s3 = mk('s3', 452, 314, 216, 36, 'cache', '2P+1D：R=10 rps / 3 GPU', '取整损失 ~7% · 仍 colocate 2.1×', 9.5, 8);
  [[s1, s2, 0.4], [s2, s3, 0.8]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1, delay: dl, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(52, 358, '传输可略前提：OPT-66B 512tok KV 1.13 GB × 10 rps = 90 Gbps ≪ IB 800 Gbps / NVLink 600 GB/s（带宽计算的结论非假设）', { size: 8.5 }));

  body.push(cap(36, 384, '配比是优化变量不是常数：1P+2D → R=min(5.6,20)=5.6、per-GPU 掉到 1.87 —— 瓶颈切到 prefill 侧（§4 xPyD 推导入口）', { size: 9.5 }));
  body.push(cap(36, 402, '低节点亲和（Algorithm 2）：placement 约束耦合两相可行集、分解前提失效须联合枚举；175B 一对 P+D 700 GB > 单节点 640 GB 显存约束', { size: 9.5 }));
  return scene(720, 420, body, { label: 'goodput 分解：attainment 曲线上 colocate 被更严 SLO 约束在一点六 rps，分离后 prefill 与 decode 各达五点六与十；调和容量三点五九，整数 2P+1D 三点三三为 colocate 二点一倍，反向 1P+2D 瓶颈翻转' }).svg();
}

/* ============================================================
 * 8.2 §4（afterHeading）— xPyD 配比：λ 与 TPOT 相消
 * n_P≥1.55（算力）；C=153.6 → n_D≥1.09（KV 带宽）；1.4:1 取整 1:1；
 * 命题 4 双重无关；扫描 agent 32.8 / MLA 0.29 / H200 0.76；doc L91 ~1:1 + 64P+64D
 * ============================================================ */
function xpydRatio() {
  const UID = 'i8g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('xPyD 配比：λ 与 TPOT 精确相消 —— 只剩 workload 形状 × 硬件参数，不是 1:1 常数', 12));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  const chain = (arr, delays, eid) => arr.forEach((n, i) => {
    if (i === 0) return;
    body.push(edge(arr[i - 1], n, { nodes, pulse: true, dur: 1, delay: delays[i - 1], uid: UID, eid: `${eid}${i}` }));
    body.push(arrowHead(n.left[0], n.left[1], 1, 0));
  });

  body.push(zone({ x: 36, y: 44, w: 648, h: 76, label: 'P 侧：算力需求 → n_P（本章参数 8B bf16 @ H100 · λ=10 · T_in=4096 · MFU 0.5 · ρ=0.8）' }));
  chain([
    mk('p1', 52, 70, 150, 36, 'data', 'λ·2N_act·T_in', '6.144e14 FLOPs/s', 10, 8.5),
    mk('p2', 222, 70, 150, 36, 'op', '÷ F_P·ρ_P', '3.958e14 FLOPs/s', 10, 8.5),
    mk('p3', 392, 70, 130, 36, 'cache', 'n_P ≥ 1.55', 'μ_P = 8.05 req/s/GPU', 11, 8.5),
  ], [0, 0.3], 'p');
  body.push(cap(540, 92, 'prefix 命中折减 T_in（本节全 miss）', { size: 8.5 }));

  body.push(zone({ x: 36, y: 136, w: 648, h: 76, label: 'D 侧：Little 并发 → KV 带宽需求 → n_D（T_out=512 · TPOT SLO 30 ms · κL=131072 B/token）' }));
  chain([
    mk('d1', 52, 162, 150, 36, 'data', 'C = λ·T_out·TPOT', '153.6 并发序列', 10, 8.5),
    mk('d2', 222, 162, 170, 36, 'op', 'C·κL·T̄ / TPOT', '2.92 TB/s（T̄=4352）', 10, 8.5),
    mk('d3', 412, 162, 130, 36, 'cache', 'n_D ≥ 1.09', '÷ β_D·ρ_D = 2.68 TB/s', 11, 8.5),
  ], [0.6, 0.9], 'd');
  body.push(cap(548, 184, '核对: 24.0+4.8=28.8 ≤ 30 ms', { size: 8 }));

  body.push(zone({ x: 36, y: 228, w: 648, h: 72, label: '配比 + 两个相消（命题 4：KV 流量主导时与 λ、TPOT 无关）' }));
  body.push(cap(114, 262, 'n_P 1.55', { size: 9, anchor: 'middle' }));
  body.push(hbar(52, 266, 124, 16, 'var(--ink)', 0.2));
  body.push(cap(222, 262, 'n_D 1.09', { size: 9, anchor: 'middle' }));
  body.push(hbar(179, 266, 87, 16, 'var(--seal)', 0.4));
  body.push(cap(300, 278, '≈ 1.4:1 → 向上取整 2P+2D（1:1）', { size: 10, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 292, 'λ 相消：两池需求同 ∝λ', { size: 8.5 }));
  body.push(cap(250, 292, 'TPOT 相消：C ∝TPOT × 读取频率 ∝1/TPOT', { size: 8.5 }));
  body.push(cap(560, 278, '条宽 ∝ 机数（80 px/台）', { size: 8, color: 'var(--ink-faint)' }));

  body.push(zone({ x: 36, y: 316, w: 648, h: 96, label: 'workload × 硬件扫描（n_P=1.55 不变 · n_D 条按比例 11 px/台）' }));
  [['chatbot 4096/512', 1.09, '1.09（1:1）', 342], ['agent 4096/8192', 32.8, '32.8（1:21）', 360], ['MLA 几何 chatbot', 0.29, '0.29', 378], ['H200 chatbot', 0.76, '0.76', 396]].forEach(([lab, v, val, y], i) => {
    body.push(cap(52, y + 9, lab, { size: 8.5 }));
    const w = Math.max(2, v * 11);
    body.push(hbar(180, y, w, 10, i === 1 ? 'var(--seal)' : '#c9c4b8', 0.3 + i * 0.2));
    body.push(cap(180 + w + 6, y + 9, val, { size: 8.5, mono: true, color: i === 1 ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });

  body.push(cap(36, 430, 'T_out ×16 → n_D ×30（T_out 与 T̄ 双因子）；MLA κL ×0.268 → n_D 同因子；H200 β ×1.43 → n_D ×0.70 —— 两池可配不同卡（Splitwise 异构）', { size: 9.5 }));
  body.push(cap(36, 448, 'DeepInfer ~1:1 = 生产流量经验（doc L91）、64P+64D = EP64 最小高效单元量子化；需求配比→部署配比阶梯取整；Beyond-buzz 动态 rate matching（3.5/0.5）', { size: 9.5 }));
  return scene(720, 466, body, { label: 'xPyD 配比推导：P 侧算力需求得一点五五，D 侧 Little 并发折 KV 带宽需求得一点零九，约一点四比一取整一比一；lambda 与 TPOT 相消只剩 workload 形状与硬件；agent 长输出使 D 池涨到三十二点八，MLA 压缩与 H200 带宽使 D 池便宜' }).svg();
}

/* ============================================================
 * 8.2 §5（afterHeading）— 传输 vs 重算：带宽阈值 BW*
 * 两边同 ∝T → T 相消；BW*=0.376 GB/s≈3 Gbps（V3 FP8）；跨 DC 6.25=16.6×；
 * V4.1 512 元素 FP4 κL=11520（0.328×）；二次项 T=32768→0.271（72%）；命题 6 同阈值
 * ============================================================ */
function bwThreshold() {
  const UID = 'i8h';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf']]));
  body.push(head('传输 vs 重算：两边同 ∝T → T 相消，临界是带宽阈值 BW* = 0.376 GB/s ≈ 3 Gbps —— 不是临界长度', 11.5));

  body.push(zone({ x: 36, y: 44, w: 300, h: 150, label: 'per-token 计算（V3 MLA FP8 @ H100 FP8）' }));
  body.push(cap(52, 76, '传输每 token：κL = 35136 B', { size: 9.5, mono: true }));
  body.push(cap(52, 94, '重算每 token：2N_act = 7.4e10 FLOPs', { size: 9.5, mono: true }));
  body.push(cap(52, 112, '→ 93.5 μs/token（F_eff = 791.6 TFLOPS）', { size: 9.5, mono: true, color: 'var(--seal-deep)' }));
  body.push(cap(52, 134, '两边 ×T → T 相消（T>0 同除不等号不变）', { size: 9 }));
  body.push(cap(52, 156, 'BW* = κL·F_eff/(2N_act) = 0.376 GB/s', { size: 9.5, mono: true, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 176, 'T=4096：传输 23.0 ms vs 重算 382.9 ms', { size: 8.5 }));

  body.push(zone({ x: 352, y: 44, w: 332, h: 150, label: '带宽轴（log · GB/s）—— 阈值左重算赢 / 右传输赢' }));
  const LX = (v) => 368 + (Math.log10(v) + 1) * 71.4;
  body.push(`<rect x="368" y="94" width="${(LX(0.376) - 368).toFixed(0)}" height="40" fill="#f3ecdc" opacity="0.6"/>`);
  body.push(`<rect x="${LX(0.376).toFixed(0)}" y="94" width="${(668 - LX(0.376)).toFixed(0)}" height="40" fill="var(--seal-wash)" opacity="0.5"/>`);
  body.push(`<line class="dia-edge strong" x1="368" y1="134" x2="668" y2="134"/>`);
  [[0.1, '0.1'], [1, '1'], [10, '10'], [100, '100'], [1000, '1000']].forEach(([v, lab]) => {
    body.push(`<line x1="${LX(v).toFixed(0)}" y1="134" x2="${LX(v).toFixed(0)}" y2="139" stroke="var(--ink-faint)" stroke-width="1"/>`);
    body.push(cap(LX(v), 150, lab, { size: 8.5, anchor: 'middle', mono: true }));
  });
  body.push(`<line x1="${LX(0.376).toFixed(0)}" y1="94" x2="${LX(0.376).toFixed(0)}" y2="134" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(`<g class="sig-cell" style="--i:0.3"><circle cx="${LX(0.376).toFixed(0)}" cy="94" r="4" fill="var(--seal)"/></g>`);
  body.push(cap(LX(0.376), 86, 'BW* 0.376', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(`<line x1="${LX(6.25).toFixed(0)}" y1="104" x2="${LX(6.25).toFixed(0)}" y2="134" stroke="var(--ink)" stroke-width="1.3"/>`);
  body.push(cap(LX(6.25), 100, '跨 DC 6.25', { size: 8.5, anchor: 'middle' }));
  body.push(cap((LX(0.376) + LX(6.25)) / 2, 116, '16.6×', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<line x1="${LX(50).toFixed(0)}" y1="108" x2="${LX(50).toFixed(0)}" y2="134" stroke="var(--ink-faint)" stroke-width="1"/>`);
  body.push(cap(LX(50), 112, 'IB 50', { size: 8, anchor: 'middle' }));
  body.push(`<line x1="${LX(900).toFixed(0)}" y1="104" x2="${LX(900).toFixed(0)}" y2="134" stroke="var(--ink-faint)" stroke-width="1"/>`);
  body.push(cap(LX(900), 100, 'NVLink 900', { size: 8, anchor: 'middle' }));
  body.push(cap(388, 166, '重算便宜', { size: 8.5, anchor: 'middle' }));
  body.push(cap(538, 166, '传输便宜', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(easePulse(`M ${LX(0.376).toFixed(0)} 134 H 668`, 0.5, 2.6));

  body.push(zone({ x: 36, y: 210, w: 300, h: 120, label: 'V4.1 方向更强（MLA 512 元素）' }));
  body.push(cap(52, 242, 'MLA = 512 元素（448 latent + 64 rope）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 258, 'V3 的 576 元素不适用 V4.1（1.2 §3 坑注）', { size: 8.5 }));
  body.push(cap(52, 278, '主 KV per-16 FP4：288 B/token/层', { size: 9.5, mono: true }));
  body.push(cap(52, 296, 'κL = 288×40 = 11520 = V3 的 0.328×', { size: 9.5, mono: true }));
  body.push(cap(52, 314, 'BW* 同比例更低 · 传输优势更大', { size: 9 }));

  body.push(zone({ x: 352, y: 210, w: 332, h: 120, label: '长度依赖三渠道 + 双重身份' }));
  body.push(cap(368, 242, '① 二次项：BW*(T) = κL·F_eff/(2N_act+2LTd)', { size: 9 }));
  body.push(cap(368, 258, 'T=32768 → 0.271 GB/s（线性项的 72%）', { size: 9, mono: true }));
  body.push(cap(368, 278, '② TTFT 预算：绝对传输时间 ∝T 须装进份额', { size: 9 }));
  body.push(cap(368, 296, '③ 重算干扰：塞回 D 池 = TPOT 尖刺回归', { size: 9 }));
  body.push(cap(368, 314, '命题 6：layer-wise 全重叠条件也是 BW*', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 350, '每层 KV 2.36 MB @6.25 GB/s = 0.38 ms ≪ 每层计算 6.28 ms → 完全藏住；暴露 ≈ max(0, t_xfer − t_hideable)（式 13）', { size: 9.5 }));
  body.push(callout(36, 364, 648, '坑：临界写成「临界上下文长度」在所有长度上同向错误 —— 长度只从二次项 / TTFT 预算 / 重算干扰三条渠道进入'));
  body.push(cap(36, 408, '重算 = 传输失败的 fallback 不是常态路径（隔离重算资源设定）；小 T 固定延迟主导传输时间，per-token 计算须加回', { size: 9.5 }));
  return scene(720, 426, body, { label: '传输与重算都线性于上下文长，相消后临界只剩带宽阈值零点三七六 GB/s；对数带宽轴上跨 DC 每 GPU 六点二五 GB/s 是阈值十六点六倍传输远优；V4.1 五百一十二元素 FP4 使阈值更低；layer-wise 全重叠条件同为该阈值' }).svg();
}
/* ============================================================
 * 8.2 §3（afterHeading）— Splitwise 三池 × 两档传输 × Mooncake KVCache-centric（新增）
 * H100 3.43× 算力用不上 / 1.75× 功耗；三池借机；serialized 64% vs layer-wise 16.5%；
 * 残余 A100 ~8 / H100 ~5 ms；<512 tok 切换；1.4×/2.35×；Mooncake 525%/75%
 * ============================================================ */
function splitwiseMooncake() {
  const UID = 'i8v';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));
  body.push(head('Splitwise 按硬件分相、Mooncake 以 KV 为中心 —— 同一分离形态的两个生产变体', 12.5));

  body.push(zone({ x: 36, y: 44, w: 320, h: 176, label: 'Splitwise 三池调度（§IV-A）' }));
  const mk = (id, x, y, w, h, role, title, sub, ts = 10.5, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  const pp = mk('pp', 52, 72, 130, 40, 'proj', 'prompt pool', '专职算力 · prefill', 10.5, 8.5);
  const tp = mk('tp', 208, 72, 130, 40, 'attn', 'token pool', '专职攒 batch · decode', 10.5, 8.5);
  const mp = mk('mp', 120, 140, 150, 40, 'norm', 'mixed pool', '队列超阈值从对侧借机', 10.5, 8.5);
  body.push(edge(pp, mp, { nodes, portFrom: pp.bottom, portTo: [mp.left[0] + 30, mp.top[1]], pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'b1', dash: true }));
  body.push(edge(tp, mp, { nodes, portFrom: tp.bottom, portTo: [mp.left[0] + 120, mp.top[1]], pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'b2', dash: true }));
  body.push(cap(52, 200, 'CLS 同时指派 prompt 机 + token 机：KV 传输与计算重叠', { size: 8.5 }));
  body.push(cap(52, 214, '借机清空即回原池；re-purposing 粗粒度、不频繁', { size: 8.5 }));

  body.push(zone({ x: 372, y: 44, w: 312, h: 176, label: 'KV 传输两档（§IV-C / §VI-A）' }));
  body.push(dual(UID, 'bad', 388, 72, 280, 48, '#cf9d92', 'serialized 整块传', 'prompt 算完才传 · 顶高 max TBT', '64%', '第二 token 延迟开销', { ts: 11.5, ss: 8.5, ms: 11, hot: true }));
  body.push(dual(UID, 'ok', 388, 128, 280, 48, '#a9bfa9', 'layer-wise 逐层异步传', '传输藏进计算 · token 相早启动', '16.5%', '残余 A100 ~8 / H100 ~5 ms', { ts: 11.5, ss: 8.5, ms: 11 }));
  body.push(cap(388, 196, 'H100 <512 tok 用 serialized；>512 用 layer-wise（小 KV 同步不值）', { size: 8.5 }));

  body.push(zone({ x: 36, y: 236, w: 648, h: 92, label: '为什么 decode 相能用上一代卡 + Mooncake 的另一条杠杆' }));
  body.push(dual(UID, 'warm', 52, 262, 300, 52, '#cbb98d', 'H100 vs A100（Table I）', 'decode memory-bound：算力优势用不上', '3.43× / 1.75×', '算力倍率 / 功耗倍率', { ts: 11.5, ss: 8.5, ms: 10.5 }));
  body.push(dual(UID, 'cool', 368, 262, 300, 52, '#aebcd2', 'Mooncake KVCache-centric', '闲置 CPU/DRAM/SSD 池化', '525% / 75%', '模拟吞吐 / Kimi 多服务请求', { ts: 11.5, ss: 8.5, ms: 10.5 }));

  body.push(callout(36, 344, 648, '三个正交杠杆：DistServe 优化 placement（goodput）· Splitwise 优化硬件构成（成本/功耗）· Mooncake 优化 KV 复用（有效吞吐）', { tone: 'sunk' }));
  body.push(cap(36, 388, 'Splitwise 集群结果：1.4× 吞吐 @ 低 20% 成本，或 2.35× 吞吐 @ 同成本同功耗；Azure coding trace：token 相超 20% 时间在跑单 token batch', { size: 9.5 }));
  body.push(cap(36, 406, 'Mooncake 调度中心从 GPU 换成 KV，过载用 prediction-based early rejection 保已接请求达标率；transfer engine 多网卡池化归 8.3、分层命中成本归 2.4', { size: 9.5 }));
  return scene(720, 424, body, { label: 'Splitwise 三池调度 prompt token mixed 按需借机，KV 传输 serialized 第二 token 开销百分之六十四对 layer-wise 百分之十六点五，H100 五百一十二 token 阈值切换；decode 用上一代卡因 H100 三点四三倍算力用不上功耗一点七五倍；Mooncake 以 KV 为中心池化闲置 DRAM SSD 三个正交杠杆' }).svg();
}

/* ============================================================
 * 8.2 §6（afterHeading）— 何时分离：净收益 = 干扰消除 − 传输成本 − 池碎片（新增）
 * 收益两项 / 成本三项 / chunked prefill 三项残留 / 适用域互补
 * ============================================================ */
function whenToDisaggregate() {
  const UID = 'i8w';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec']]));
  body.push(head('何时分离：净收益 = 干扰消除 − KV 传输成本 − 池碎片，持续负载两相争抢时才为正', 12));

  body.push(zone({ x: 36, y: 44, w: 316, h: 180, label: '收益侧两项' }));
  body.push(dual(UID, 'ok', 52, 72, 284, 48, '#a9bfa9', 'min 约束解除', '每相逼近自己 SLO 的容量极限', '5.6 / 10', 'vs colocate 1.6 rps', { ts: 11.5, ss: 8.5, ms: 10.5 }));
  body.push(dual(UID, 'ok', 52, 128, 284, 48, '#a9bfa9', 'decode 大 batch 不再冲突', '多个 P 实例喂一个 D 实例', '专职攒 batch', 'colocate 时加 batch 挤占 prefill', { ts: 11.5, ss: 8.5, ms: 10 }));

  body.push(zone({ x: 368, y: 44, w: 316, h: 180, label: '成本侧三项' }));
  body.push(dual(UID, 'bad', 384, 70, 284, 44, '#cf9d92', '① 传输带宽 + TTFT 份额', '跨 DC / 低带宽按式 (11)(12) 核', '通常小', '现代互联下', { ts: 10.5, ss: 8, ms: 9.5 }));
  body.push(dual(UID, 'bad', 384, 120, 284, 44, '#cf9d92', '② 两池碎片', '每池各留各的余量', '低并发亏', 'aggregated 反而省', { ts: 10.5, ss: 8, ms: 9.5 }));
  body.push(dual(UID, 'bad', 384, 170, 284, 44, '#cf9d92', '③ P 池 KV 占 HBM', 'decode 容量瓶颈时加 P 副本降总容量', '容量挤占', '除非延迟收益补偿', { ts: 10.5, ss: 8, ms: 9.5 }));

  body.push(zone({ x: 36, y: 240, w: 648, h: 96, label: '替代方案 chunked prefill（Sarathi-Serve）：stall-free 给 TBT 上界，但三项残留' }));
  body.push(dual(UID, 'warm', 52, 266, 196, 52, '#cbb98d', 'TTFT 仍付', 'chunk 串行 + piggyback 竞争', '残留 ①', 'TTFT 换 TPOT', { ts: 11, ss: 8, ms: 9.5 }));
  body.push(dual(UID, 'warm', 264, 266, 196, 52, '#cbb98d', '前缀 KV 重读', '∝ T²/c_chunk（4.3 式 (4)）', '残留 ②', '两头堵', { ts: 11, ss: 8, ms: 9.5 }));
  body.push(dual(UID, 'warm', 476, 266, 192, 52, '#cbb98d', '并行度决策仍耦合', '一份配置伺候两个 SLO', '残留 ③', '耦合未解', { ts: 11, ss: 8, ms: 9.5 }));

  body.push(callout(36, 352, 648, '适用域互补：prefill-heavy + 大模型（>10B）+ 双 SLO 紧 → 分离；generation-heavy + relaxed latency → colocate + chunking', { tone: 'sunk' }));
  body.push(cap(36, 396, '低并发 / 小规模 → colocate（aggregated）省传输与池碎片；跨节点带宽受限 → 分离 + 同节点 placement（Algorithm 2）', { size: 9.5 }));
  body.push(cap(36, 414, 'decode KV 容量瓶颈 → 先扩 D 池 / KV 分层；chunk 太小 GPU 饱和不了、太大 piggyback 槽位没了；MLA chunk 另有冗余 down/up projection（可缓存缓解）', { size: 9.5 }));
  return scene(720, 432, body, { label: '何时分离：收益两项 min 约束解除与大 batch 不冲突，成本三项传输份额两池碎片 P 池 KV 占 HBM；chunked prefill 替代有三项残留 TTFT 仍付前缀重读并行度耦合；prefill-heavy 大模型双 SLO 紧选分离 generation-heavy relaxed 选 colocate 加 chunking' }).svg();
}

/* ============================================================
 * 8.3 §1（block 0）— serialized vs layer-wise：暴露 85.9 → 2.68 ms（÷L=32）
 * t_P=1.060 s、t_xfer=85.9 ms（4.295 GB @50 GB/s）、τ_c=33.1 τ_x=2.68；
 * NIC 实际占用 32×2.68=85.9ms（与 serialized 同总量），按同比例分散为 32 短划（≈1.09px/划），非连续满条（S2 修）；
 * 命题 1 r_L=τ_c+τ_x+(L−1)max；BW=1 GB/s 反例 3.27 s；Splitwise <512 切换；首 token aux
 * ============================================================ */
function layerwisePipeline() {
  const UID = 'i8i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('P2D 时序：layer-wise 把传输藏进 prefill 计算 —— 暴露 85.9 → 2.68 ms，恰 ÷L=32（计算主导区）', 11.5));

  body.push(zone({ x: 36, y: 44, w: 648, h: 96, label: 'serialized（full 一次性）：KV 全部算完才存在、才能传 —— 暴露全量 85.9 ms' }));
  body.push(cap(52, 89, 'prefill SM', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="110" y="74" width="430" height="22" rx="4"/>`);
  body.push(cap(325, 89, '全部 L=32 层 · t_P = 1.060 s', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(52, 113, 'RDMA NIC', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="543" y="102" width="35" height="14" rx="3"/>`);
  body.push(`<line x1="580" y1="74" x2="580" y2="116" stroke="var(--ink-faint)" stroke-width="1" stroke-dasharray="3 3"/>`);
  body.push(cap(584, 89, 'DECODE →', { size: 8, mono: true }));
  body.push(cap(543, 132, '全部 KV 4.295 GB · 暴露 85.9 ms', { size: 8 }));
  body.push(easePulse('M 543 109 H 578', 0.4, 1.2));

  body.push(zone({ x: 36, y: 156, w: 648, h: 130, label: 'layer-wise（逐层流式）：每层算完即传，NIC 与 SM 两种资源重叠 —— 暴露只剩末层尾巴' }));
  body.push(cap(52, 203, 'prefill SM', { size: 8.5 }));
  const cw = 12.43, pitch = 13.43; // 32 格 × 13.43 = 430 px = t_P 1.060 s（与 serialized 同比例）
  for (let i = 0; i < 32; i++) {
    body.push(`<rect class="dia-bar dia-bar-ink" x="${(110 + i * pitch).toFixed(1)}" y="192" width="${cw}" height="22" rx="2"/>`);
  }
  body.push(cap(116, 188, 'L0', { size: 8, mono: true }));
  body.push(cap(110 + 31 * pitch + cw / 2, 188, 'L31', { size: 8, anchor: 'middle', mono: true }));
  body.push(cap(52, 231, 'RDMA NIC', { size: 8.5 }));
  // NIC 每层只忙 τ_x=2.68ms，按 430px=1.060s 同比例 ≈1.09px/划，分散为 32 短划（总占用 85.9ms，与 serialized 同总量），非连续满条
  const nicW = 2.68 * 430 / 1060;
  for (let i = 0; i < 32; i++) {
    body.push(`<rect class="dia-bar dia-bar-seal" x="${(110 + cw + i * pitch).toFixed(2)}" y="222" width="${nicW.toFixed(2)}" height="10" rx="0.5"/>`);
  }
  body.push(easePulse('M 122 227 H 540', 0.3, 2.8));
  body.push(`<line x1="543" y1="192" x2="543" y2="232" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="3 3"/>`);
  body.push(cap(548, 207, '末层到齐 → DECODE', { size: 8 }));
  body.push(cap(325, 254, '暴露仅末层尾巴 2.68 ms（= τ_x = 85.9/32）—— serialized 的 1/32', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(325, 272, '每层计算 33.1 ms ≫ 传输 2.68 ms：NIC 每层只占一短划，实际占用 32×2.68 = 85.9 ms（与 serialized 同总量，非全程饱和）', { size: 8.5, anchor: 'middle' }));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 302, w: 648, h: 76, label: '命题 1：r_L = τ_c + τ_x + (L−1)·max(τ_c, τ_x) · 暴露 = max(τ_x, t_xfer − (L−1)τ_c)' }));
  mk('c1', 52, 330, 190, 40, 'cache', '计算主导 τ_c ≥ τ_x', 'τ_c=33.1 ≫ τ_x=2.68 ms → 暴露 τ_x', 9.5, 8);
  mk('c2', 258, 330, 190, 40, 'attn', '传输主导反例', 'BW=1 GB/s：τ_x=134.2 → 暴露 3.27 s', 9.5, 8);
  mk('c3', 464, 330, 204, 40, 'proj', '分界 τ_c = τ_x', '即 t_P = t_xfer ⟺ BW = BW*（§6）', 10, 8);

  body.push(cap(36, 396, 'Splitwise 裁定：H100 <512 tok serialized / 大 prompt layer-wise；第二 token 开销 64% → 16.5%（3.9×），E2E 3% → 0.8%', { size: 9.5 }));
  body.push(cap(36, 414, '实测尾巴近似常数（A100 ~8 / H100 ~5 ms）= 同步 + 启动 + 对齐固定开销 —— 勿反推拟合 τ_x（坑）；结构计算用命题 1', { size: 9.5 }));
  body.push(cap(36, 432, '首 token 在 prefill 侧采样，id/logprobs 经 aux 通道随 KV 传；decode PREBUILT 只填 metadata，第一次真实 forward = 第二 token 的 DECODE 步', { size: 9.5 }));
  return scene(720, 450, body, { label: 'P2D 两种时序：serialized 全部算完再传暴露八十五点九毫秒；layer-wise 逐层流式 NIC 每层一短划藏在 SM 宽格计算下（实际占用三十二乘二点六八等于八十五点九毫秒与 serialized 同总量非全程饱和），暴露只剩末层二点六八毫秒恰为层数三十二分之一；计算主导与传输主导两情形分界即带宽阈值' }).svg();
}

/* ============================================================
 * 8.3 §3（block 1）— NIXL 双平面：控制面 metadata × 数据面 RDMA
 * getLocalMD→blob→loadRemoteMD；registerMem(reg_dlist)；postXferReq(xfer_dlist)；
 * NIXL_WRITE/READ initiator 视角；18 插件含 mooncake；GDR 非独立插件 = UCX GPU 直写
 * ============================================================ */
function nixlPlanes() {
  const UID = 'i8j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('NIXL 双平面：metadata 控制面（小字节）协商地址，KV 数据面（大字节）RDMA 直传 —— KV 不走控制通道', 11.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 320, h: 150, label: '控制面（metadata · 小字节）' }));
  const pa = mk('pa', 52, 74, 120, 40, 'op', 'prefill agent', 'nixlAgent L35', 10, 8.5);
  const blob = mk('blob', 210, 74, 120, 40, 'data', 'MD blob', 'getLocalMD L512', 10, 8.5);
  const da = mk('da', 210, 134, 120, 40, 'op', 'decode agent', 'loadRemoteMD L543', 9.5, 8);
  body.push(edge(pa, blob, { nodes, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'm0' }));
  body.push(arrowHead(blob.left[0], blob.left[1], 1, 0));
  body.push(edge(blob, da, { nodes, portFrom: blob.bottom, portTo: da.top, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'm1' }));
  body.push(arrowHead(da.top[0], da.top[1], 0, 1));
  body.push(cap(52, 130, 'registerMem(reg_dlist) L118', { size: 8, mono: true }));
  body.push(cap(52, 146, 'side-channel / etcd / Redis', { size: 8 }));
  body.push(cap(52, 162, '加 agent = 提供 MD · 删 = invalidate', { size: 8 }));
  body.push(cap(52, 178, 'Metadata Handler 缓存 · 控制非数据', { size: 8 }));

  body.push(zone({ x: 372, y: 44, w: 312, h: 150, label: '数据面（KV · 大字节）' }));
  const pv = mk('pv', 388, 80, 120, 48, 'cache', 'prefill VRAM', 'KV buffer（HBM）', 10, 8.5);
  const dv = mk('dv', 548, 80, 120, 48, 'cache', 'decode VRAM', '预分配槽位', 10, 8.5);
  body.push(edge(pv, dv, { nodes, pulse: true, dur: 1.4, delay: 0.4, strong: true, uid: UID, eid: 'k0' }));
  body.push(arrowHead(dv.left[0], dv.left[1], 1, 0));
  body.push(cap(528, 74, 'RDMA', { size: 9, anchor: 'middle', mono: true, color: 'var(--seal-deep)' }));
  body.push(cap(528, 144, 'NIXL_WRITE / READ', { size: 8.5, anchor: 'middle', mono: true }));
  body.push(cap(388, 162, 'postXferReq(xfer_dlist) L345 异步', { size: 8, mono: true }));
  body.push(cap(388, 178, 'getXferStatus L355 poll · IN_PROG → SUCCESS', { size: 8 }));

  body.push(zone({ x: 36, y: 210, w: 648, h: 96, label: 'src/plugins/ —— 18 插件目录（2026-11-23 tarball 逐目录核实）· 核心 backend UCX + GDS' }));
  const chip = (x, y, w, name, hot = false) => {
    body.push(`<rect x="${x}" y="${y}" width="${w}" height="20" rx="5" fill="${hot ? 'var(--seal-wash)' : 'var(--paper-raised)'}" stroke="${hot ? 'var(--seal)' : '#c6c0af'}" stroke-width="${hot ? 1.3 : 0.9}"/>`);
    body.push(cap(x + w / 2, y + 14, name, { size: 8, anchor: 'middle', mono: true, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  };
  let cx = 52;
  [['ucx', 36], ['cuda_gds', 58], ['mooncake', 62, true], ['hf3fs', 40], ['obj', 30], ['posix', 38], ['libfabric', 56], ['gpunetio', 56], ['gpudirect_tcpxo', 92]].forEach(([n, w, hot]) => {
    chip(cx, 240, w, n, hot); cx += w + 8;
  });
  cx = 52;
  [['doca_memos', 68], ['azure_blob', 66], ['redis', 38], ['uccl', 34], ['rocm_ais', 54], ['infinia', 46], ['gusli', 38], ['telemetry', 58], ['tracing', 50]].forEach(([n, w]) => {
    chip(cx, 268, w, n); cx += w + 8;
  });
  body.push(cap(52, 300, 'NIXL 经 mooncake 插件可用 Mooncake TE 作 backend —— 可组合上下层，非互斥竞争（§4）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 326, 'descriptor 三型：Basic（addr+len+devId）/ Stride（stride==len 即连续）/ Blob（带 MD）；xfer_dlist=Basic vs reg_dlist=Blob 不可互代（坑）', { size: 9.5 }));
  body.push(cap(36, 344, 'GDR 非独立 backend：核心 UCX+GDS（NVMe）；GDR 是 UCX 下 GPU 直写路径 —— 按旧文档「UCX/GDR/RDMA」并列找插件会落空', { size: 9.5 }));
  body.push(cap(36, 362, 'initiator 视角：谁 post 谁发起、与数据流向无关 —— WRITE=push / READ=pull；引擎侧 vLLM NixlPush L415 / NixlPull L374、SGLang NixlKVManager L531', { size: 9.5 }));
  body.push(cap(36, 380, 'conductor 进程管理 agent（每 agent 可管多 GPU、全局唯一 name）；memory（CPU/GPU）+ storage（file/block/object）统一抽象', { size: 9.5 }));
  return scene(720, 398, body, { label: 'NIXL 双平面：控制面 prefill agent 导出元数据 blob 经 side-channel 交 decode agent 加载，数据面 prefill VRAM 经 RDMA 直写 decode VRAM；十八个插件目录含 mooncake 可组合，GDR 是 UCX 下 GPU 直写路径非独立插件' }).svg();
}
/* ============================================================
 * 8.3 §4（block 2）— Mooncake TE：topology matrix × 多 NIC 池化
 * cpu:0→mlx5_0/1、cpu:1→mlx5_2/3、gpu:0→mlx5_4（本地 PCIe switch）；
 * >64 KB 切 slice；BW_pool=Σ NIC BW=4×50=200 GB/s；每层 134.2 MB→2048 slice→0.67 ms
 * ============================================================ */
function mooncakeTopology() {
  const UID = 'i8k';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('Mooncake TE：topology matrix 选路 × >64 KB 切 slice 多 NIC 池化 —— 聚合 BW = Σ NIC BW，4×400G = 200 GB/s', 11));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  const nic = (x, y, name, hot = false) => {
    body.push(`<rect x="${x}" y="${y}" width="64" height="22" rx="6" fill="${hot ? 'var(--seal-wash)' : 'var(--paper-raised)'}" stroke="${hot ? 'var(--seal)' : '#b6b6c4'}" stroke-width="${hot ? 1.3 : 1}"/>`);
    body.push(cap(x + 32, y + 15, name, { size: 8.5, anchor: 'middle', mono: true, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  };
  body.push(zone({ x: 36, y: 44, w: 300, h: 180, label: '本地节点（topology matrix 广播集群）' }));
  body.push(cap(52, 83, 'cpu:0', { size: 9, mono: true }));
  nic(110, 68, 'mlx5_0'); nic(182, 68, 'mlx5_1');
  body.push(cap(52, 117, 'cpu:1', { size: 9, mono: true }));
  nic(110, 102, 'mlx5_2'); nic(182, 102, 'mlx5_3');
  body.push(cap(52, 151, 'gpu:0', { size: 9, mono: true }));
  nic(110, 136, 'mlx5_4', true);
  body.push(cap(182, 151, '本地 PCIe switch（GDR）', { size: 8 }));
  body.push(cap(52, 180, 'preferred = 本地 NUMA / PCIe switch · secondary 故障备选', { size: 8 }));
  body.push(cap(52, 196, 'NIC 暂不可用 → 自动选替代路径重提交', { size: 8 }));

  body.push(zone({ x: 352, y: 44, w: 332, h: 180, label: '请求 > 64 KB → 切 slice 多路径（全 NIC 协同）' }));
  const req = mk('req', 368, 74, 300, 40, 'data', 'KV 请求 134.2 MB/层（κT）', '> 64 KB → 2048 个 slice', 10, 8.5);
  const slices = [['mlx5_0', 'slice0', 368], ['mlx5_1', 'slice1', 446], ['mlx5_4', 'slice2', 524], ['mlx5_2', 'slice3', 602]];
  slices.forEach(([name, sl, x], i) => {
    const n = mk(`s${i}`, x, 134, 70, 36, 'op', name, sl, 9, 8);
    body.push(edge(req, n, { nodes, portFrom: [x + 35, req.y + req.h], portTo: n.top, pulse: true, dur: 1, delay: 0.2 + i * 0.2, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(n.top[0], n.top[1], 0, 1));
  });
  body.push(cap(368, 186, 'BW_pool = Σ BW_j = 4×50 = 200 GB/s', { size: 9.5, mono: true, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(368, 204, '每层传输 2.68 → 0.67 ms（单 NIC → 4 NIC）', { size: 9 }));

  body.push(zone({ x: 36, y: 240, w: 648, h: 84, label: '两个核心抽象 + endpoint 管理' }));
  mk('seg', 52, 266, 190, 44, 'cache', 'Segment（进程级）', '每进程一个 · name=hostname', 10, 8);
  mk('buf', 258, 266, 190, 44, 'proj', 'Buffer（注册级）', 'registerLocalMemory · rkey+NIC 亲和', 9.5, 8);
  mk('bat', 464, 266, 204, 44, 'op', 'BatchTransfer', 'READ/WRITE 请求数组 · 异步 poll', 10, 8);
  body.push(cap(52, 318, 'endpoint pooling + SIEVE 驱逐 · waiting_list ~1 Hz heartbeat 回收 —— Segment≠Buffer（坑：注册粒度是 Buffer）', { size: 8.5 }));

  body.push(cap(36, 344, '拓扑感知避开共同瓶颈（PCIe switch / UPI 不超限）—— 聚合计算前提：slice 足够分散 + 各路径无共同瓶颈', { size: 9.5 }));
  body.push(cap(36, 362, 'NIXL mooncake 插件把 Mooncake TE 接成一个 backend：选型 =「引擎接口层用谁 / 传输底座用谁」两层决策，非互斥竞争', { size: 9.5 }));
  body.push(cap(36, 380, '版本漂移（HEAD）：新增 getTaskCongestionState / Ascend Direct Transport / disconnect_all_peers；核心 Segment/BatchTransfer/topology 语义不变', { size: 9.5 }));
  return scene(720, 398, body, { label: 'Mooncake 拓扑感知多网卡池化：topology matrix 按内存类型分 preferred 与 secondary NIC 列表，大于六十四 KB 的请求切两千零四十八个 slice 分散到四张网卡，聚合带宽二百 GB/s 每层传输降到零点六七毫秒；Segment 进程级 Buffer 注册级' }).svg();
}

/* ============================================================
 * 8.3 §6.3（block 3）— 跨 DC P/D：压缩使可行、可靠性付代价
 * doc L97 ~400 Gbps/8 GPU、每 GPU 6.25 GB/s；V4.1 FP4 377.5 MB→60.4 ms（余量 3.31×）；
 * bf16 214.7 / 8B GQA 687.2 ms 超预算；V3 FP8 184.2 ms < 200 ms 预算 → 达标（余量 1.09×；章表 judgment 原误标「超」，图按算术同步，S2 修）；压缩比 3.56×；BW* 的 16.6×；相邻 DC
 * ============================================================ */
function crossDC() {
  const UID = 'i8l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(head('跨 DC P/D：压缩使可行（V4.1 FP4 60.4 ms 预算余量 3.31×），可靠性付代价 —— 光纤易断、部署相邻 DC', 11.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 11, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 48, w: 200, h: 100, label: 'DC-A（prefill）' }));
  mk('pa', 52, 80, 168, 52, 'proj', 'P 实例 ×n_P', 'V4.1 L=40 · FP4 288 B/token/层', 11, 8);
  body.push(zone({ x: 484, y: 48, w: 200, h: 100, label: 'DC-B（decode）' }));
  mk('db', 500, 80, 168, 52, 'attn', 'D 实例 ×n_D', 'Wide-EP · EP64–128', 11, 8.5);
  body.push(`<path class="dia-edge strong" d="M236 106 H484" style="stroke:var(--seal);stroke-width:2"/>`);
  body.push(easePulse('M236 106 H484', 0.3, 1.6));
  body.push(arrowHead(484, 106, 1, 0));
  body.push(cap(360, 96, '~400 Gbps / 8 GPU', { size: 9.5, anchor: 'middle', mono: true, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(360, 122, '压缩 KV（FP4）· 每 GPU 6.25 GB/s', { size: 9, anchor: 'middle' }));
  body.push(cap(360, 138, '可靠性代价：光纤易被施工挖断', { size: 8.5, anchor: 'middle', color: 'var(--seal)' }));

  body.push(zone({ x: 36, y: 164, w: 648, h: 140, label: 'T=32768 · 每 GPU 6.25 GB/s · TTFT 传输预算 0.2 s（条按比例 0.72 px/ms）' }));
  body.push(`<line x1="324" y1="204" x2="324" y2="290" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="4 4"/>`);
  body.push(cap(324, 300, '预算 200 ms', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  [['V4.1 FP4（生产）', 60.4, 'var(--seal)', '60.4 ms ✓ 余量 3.31×', 202], ['V4.1 bf16（反事实）', 214.7, '#c9c4b8', '214.7 ms 超', 226], ['V3 系 FP8（对照）', 184.2, '#cbb98d', '184.2 ms ✓ 余量 1.09×', 250], ['8B GQA bf16（本章参数）', 687.2, '#c9c4b8', '687.2 ms 超', 274]].forEach(([lab, v, fill, val, y], i) => {
    body.push(cap(52, y + 11, lab, { size: 8.5 }));
    const w = v * 0.72;
    body.push(hbar(180, y, w, 14, fill, 0.2 + i * 0.2));
    if (i >= 2) body.push(cap(180 + w - 6, y + 11, val, { size: 8, anchor: 'end', mono: true, color: 'var(--ink)' }));
    else if (i === 0) body.push(cap(180, y - 4, val, { size: 8.5, mono: true, color: 'var(--seal-deep)' }));
    else body.push(cap(180 + w + 6, y + 11, val, { size: 8.5, mono: true, color: 'var(--ink-faint)' }));
  });

  body.push(dual(UID, 'warm', 36, 310, 310, 56, '#cbb98d', '压缩比 3.56×', 'bf16 40960 / FP4 11520 B/token', '直接除数', '压缩是带宽需求的除数', { ts: 12, ss: 8.5, ms: 10.5 }));
  body.push(dual(UID, 'cool', 362, 310, 322, 56, '#aebcd2', 'BW* 对照：6.25 / 0.376', 'V3 FP8 BW*=0.376 GB/s ≈ 3 Gbps', '16.6×', '传输远优于重算（doc L97 自洽）', { ts: 12, ss: 8.5, ms: 10.5, hot: true }));

  body.push(cap(36, 386, 'doc L97 逐字："compresses the KV cache substantially → splitting P and D across data centers is technically feasible (at some cost in reliability)"', { size: 9 }));
  body.push(cap(36, 404, 'DeepSeek 推理节点部署在不同但相邻的 DC（缩短光纤路径）；layer-wise 重叠 + 压缩共同压低暴露 —— 带宽计算与可靠性代价并列（8.5 容错）', { size: 9.5 }));
  return scene(720, 422, body, { label: '跨数据中心 PD：DC-A prefill 经约四百 Gbps 每八 GPU 的相邻 DC 光纤把 FP4 压缩 KV 送到 DC-B decode，每 GPU 六点二五 GB/s；四设定传输时间条对照二百毫秒预算，FP4 六十点四毫秒达标余量三点三倍、V3 FP8 一百八十四点二毫秒也在预算内余量一点零九倍，bf16 反事实与 8B GQA 超预算；压缩比三点五六倍，可靠性代价光纤易断' }).svg();
}

/* ============================================================
 * 8.3 §5（afterHeading）— GDR：RDMA NIC 直写 HBM 不占 SM
 * 三条拷贝路径 SM kernel / copy engine / GDR；doc L191 逐字；
 * VRAM→VRAM 不经 host（Dynamo）；bounce buffer ≥1024 desc ∧ ≤16 KiB，2048×8KiB→1 chunk
 * ============================================================ */
function gdrPaths() {
  const UID = 'i8m';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));
  body.push(head('谁付搬运成本：GDR 让 RDMA NIC 直写 HBM 不占 SM —— copy engine 细粒度差、SM kernel 与计算争资源', 11.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 648, h: 190, label: '三条拷贝路径（2.4 §4 复述 × P2D 语境）' }));
  const lane = (idx, y, lab, mid, midRole, midSub, warn, hot = false) => {
    body.push(cap(52, y + 22, lab, { size: 9.5, weight: '650', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    const a = mk(`l${idx}a`, 150, y, 90, 36, 'cache', 'GPU HBM', null, 10);
    const m = mk(`l${idx}m`, 280, y, 120, 36, midRole, mid, midSub, 9.5, 8);
    const b = mk(`l${idx}b`, 440, y, 90, 36, 'cache', hot ? '远端 HBM' : 'GPU HBM', null, 10);
    if (hot) body.push(sealDash(280, y, 120, 36));
    body.push(edge(a, m, { nodes, pulse: true, dur: 1.1, delay: hot ? 0.2 : 0.6, strong: hot, uid: UID, eid: `l${idx}0` }));
    body.push(arrowHead(m.left[0], m.left[1], 1, 0));
    body.push(edge(m, b, { nodes, pulse: true, dur: 1.1, delay: hot ? 0.5 : 0.9, strong: hot, uid: UID, eid: `l${idx}1` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
    body.push(cap(560, y + 22, warn, { size: 8 }));
  };
  lane(0, 74, 'SM kernel', 'SM copy kernel', 'attn', '占 SM · 与计算争资源', '灵活但挤占计算');
  lane(1, 126, 'copy engine', 'CUDA copy engine', 'op', '不占 SM · 逐描述符开销', '细粒度差（开销主导）');
  lane(2, 178, 'GDR', 'RDMA NIC 直写', 'proj', '不占 SM · 饱和 PCIe', 'VRAM→VRAM 不经 host', true);

  body.push(cap(36, 252, 'doc L191 逐字："an RDMA NIC saturates PCIe bandwidth without consuming SMs" —— swap-in 用 GDR 而非 copy engine', { size: 9, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 268, w: 648, h: 96, label: 'bounce buffer：小 fragment 聚合成大拷贝（TRT-LLM · ctx TP ≠ gen TP / attention DP）' }));
  const b1 = mk('b1', 52, 296, 150, 44, 'data', '2048 descriptor × 8 KiB', '= 16 MiB 小 fragment write', 9, 8);
  const b2 = mk('b2', 222, 296, 130, 44, 'op', 'sender gather', '连续缓冲', 10, 8.5);
  const b3 = mk('b3', 372, 296, 130, 44, 'proj', 'chunk 32 MiB 发送', 'descriptor 2048 → 1', 9.5, 8);
  const b4 = mk('b4', 522, 296, 146, 44, 'cache', 'receiver scatter', '回 KV cache', 10, 8.5);
  [[b1, b2, 0.2], [b2, b3, 0.5], [b3, b4, 0.8]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1, delay: dl, uid: UID, eid: `bb${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(52, 356, '默认启用：≥1024 descriptor ∧ 平均 ≤16 KiB（head-matched 布局如 MLA / 对称 TP 走标准 NIXL）', { size: 8.5 }));

  body.push(cap(36, 382, 'DeepInfer swap-in = host shm → HBM 的 H2D，同样 GDR 逐层重叠 forward（2.4 三段流水）；Dynamo P2D = VRAM→VRAM 直传不经 host', { size: 9.5 }));
  body.push(cap(36, 400, '小片段问题：ctx 与 gen attention 切分不同 → 一次 KV write = 大量小 fragment 各 1 descriptor、描述符开销主导 —— bounce 是「小块聚合」的 P2D 版', { size: 9.5 }));
  body.push(cap(36, 418, '硬件协议层（RDMA RC/UC/QP、NIC、PCIe 拓扑、NVLink 域、NCCL）归 gpu 9.1 / 7.2 / 7.1 / 10.1 / 8.4 —— 本章只讲传输语义与带宽计算', { size: 9.5 }));
  return scene(720, 436, body, { label: '三条拷贝路径对比：SM kernel 占 SM 与计算争资源，CUDA copy engine 不占 SM 但细粒度逐描述符开销差，GDR 让 RDMA NIC 直写 HBM 不占 SM 饱和 PCIe 为最优；bounce buffer 把两千零四十八个八 KiB 小 fragment 聚合成一个三十二 MiB chunk 描述符降为一' }).svg();
}

/* ============================================================
 * 8.3 §6（afterHeading）— TTFT 预算 × egress=BW* × ingress∝1/OSL（新增）
 * 式 (4) 五段；t_budget 0.2 s → BW_req 21.5 GB/s；layer-wise 暴露 2.68 ms ≪ 预算；
 * 式 (6) per-GPU egress 4.05 = BW*（FTL 132.5 ms）；式 (7) ingress 2.10 → OSL 64 时 33.6
 * ============================================================ */
function ttftBudgetEgress() {
  const UID = 'i8x';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(head('预算约束的是暴露时间而非裸传输时间 —— egress 需求恒等于 BW*，ingress 随输出长反比', 12));

  body.push(zone({ x: 36, y: 44, w: 648, h: 118, label: 'TTFT 五段分解（式 4 · 首 token 在 prefill 侧采样 · 段宽示意非按数值比例）' }));
  const segs = [['排队', 't_queue,P', 120, '#c9c4b8'], ['prefill 计算', 't_P', 220, 'var(--ink)'], ['暴露传输', 't_exposed', 90, 'var(--seal)'], ['aux 首token', '~14.4 KB', 70, '#cbb98d'], ['准入', 't_admit,D', 80, '#aebcd2']];
  let sx = 52;
  segs.forEach(([lab, mono, w, fill], i) => {
    body.push(`<rect x="${sx}" y="76" width="${w}" height="24" rx="4" fill="${fill}"/>`);
    body.push(cap(sx + w / 2, 92, lab, { size: 8.5, anchor: 'middle', color: i === 1 || i === 2 ? 'var(--paper-raised)' : 'var(--ink)' }));
    body.push(cap(sx + w / 2, 114, mono, { size: 8, anchor: 'middle', mono: true, color: 'var(--ink-faint)' }));
    sx += w + 8;
  });
  body.push(cap(52, 138, '传输份额 t_budget = 0.2 s（TTFT SLO 2 s 的 10%）→ BW_req = 4.295 GB / 0.2 s = 21.5 GB/s；单 NIC 50 GB/s 满足（余量 2.3×）', { size: 9 }));
  body.push(cap(52, 154, '跨 DC 6.25 GB/s < 21.5：full serialized 要 687.2 ms 超预算；但 layer-wise 暴露仅 2.68 ms ≪ 0.2 s —— 预算约束的是暴露时间', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 178, w: 316, h: 150, label: 'egress（式 6 · 完全重叠所需 · 命题 2）' }));
  body.push(cap(52, 208, 'TP8 prefill 实例：B_P=8 · ISL=4096', { size: 9, mono: true }));
  body.push(cap(52, 226, 'FTL = 132.5 ms → 聚合 32.4 GB/s', { size: 9, mono: true }));
  body.push(cap(52, 244, 'per-GPU = 32.4/8 = 4.05 GB/s = BW*', { size: 9.5, mono: true, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 266, '与 B_P、ISL、GPU 数无关（分子分母同含 B_P·ISL）', { size: 8.5 }));
  body.push(cap(52, 284, '跨 DC 6.25 > 4.05 → 完全隐藏可行，余量 1.54×', { size: 9 }));
  body.push(cap(52, 302, '二次项使 FTL 超线性 → 长 prompt 需求更低（保守上界）', { size: 8.5 }));

  body.push(zone({ x: 368, y: 178, w: 316, h: 150, label: 'ingress（式 7 · 按生成时长摊销 · 命题 3）' }));
  body.push(cap(384, 208, 'decode TP8：B_D=64 · ISL=4096 · TTL=2 ms', { size: 9, mono: true }));
  body.push(cap(384, 226, 'OSL=1024 → 2.10 GB/s per GPU', { size: 9, mono: true }));
  body.push(cap(384, 244, 'OSL=64 → ×16 = 33.6 GB/s > 6.25 跨 DC', { size: 9.5, mono: true, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 266, 'KV 读主导：TTL ∝ ISL → ingress 与 ISL 无关、∝ 1/OSL', { size: 8.5 }));
  body.push(cap(384, 284, '短输出 workload 的 ingress 才是跨 DC 的真约束', { size: 9 }));
  body.push(cap(384, 302, 'TTL roofline 校验：2 + 4.83 = 6.83 GB @3.35 TB/s = 2.04 ms', { size: 8.5 }));

  body.push(callout(36, 344, 648, '三个读法同一个不等式：8.2 传输 vs 重算阈值 = 本章流水主导区（τ_c ≥ τ_x）= egress 完全隐藏需求（BW ≥ BW*）', { tone: 'sunk' }));
  body.push(cap(36, 388, 'offload 取回没有计算可重叠（取回前无法开算），P2D 传输可以藏进 prefill 后续层 —— 这是 2.4 §3 与本章预算计算的关键差异', { size: 9.5 }));
  body.push(cap(36, 406, 'DistServe sanity check（实例级聚合）：OPT-66B 512-token KV 1.13 GB × 10 rps = 90.4 Gbps ≪ IB 800 Gbps；聚合需求 = per-GPU × 分片 GPU 数', { size: 9.5 }));
  return scene(720, 424, body, { label: 'TTFT 五段分解排队计算暴露传输 aux 准入，传输份额零点二秒需求带宽二十一点五 GB/s，layer-wise 暴露二点六八毫秒远小于预算；egress 每 GPU 四点零五恒等于带宽阈值与 batch 长度无关，ingress 随输出长反比短输出升到三十三点六超跨 DC 份额' }).svg();
}
/* ============================================================
 * 8.4 §4.1（block 0）— Dynamo disagg 编排：KV-aware 路由 → NIXL 直传
 * Client→Frontend→Router→Prefill→Decode；disaggregated_params；NIXL VRAM→VRAM；
 * 成本模型 A 820 vs B 300（命题 1）；runtime xPyD；backend 握手时序
 * ============================================================ */
function dynamoFlow() {
  const UID = 'i8n';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('Dynamo = 引擎之上的编排层（不替换 vLLM/SGLang/TRT-LLM）：KV-aware 路由 → prefill → NIXL 直传 → decode', 11));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 648, h: 150, label: 'disagg 编排流程（disagg-serving.md）' }));
  const cl = mk('cl', 52, 76, 80, 40, 'data', 'Client', null, 10.5);
  const fr = mk('fr', 152, 76, 90, 40, 'norm', 'Frontend', null, 10.5);
  const ro = mk('ro', 262, 76, 130, 40, 'op', 'Router（KV-aware）', '成本模型选最低 cost', 9.5, 8);
  const pf = mk('pf', 412, 76, 120, 40, 'proj', 'Prefill worker', '算 KV → disagg_params', 9.5, 8);
  const de = mk('de', 552, 76, 116, 40, 'attn', 'Decode worker', 'generate → stream', 9.5, 8);
  [[cl, fr, 0], [fr, ro, 0.2], [ro, pf, 0.4], [pf, de, 0.6]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1, delay: dl, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(402, 70, 'select P worker', { size: 8, anchor: 'middle' }));
  body.push(cap(542, 70, 'select D + 注入 MD', { size: 8, anchor: 'middle' }));
  const kv = 'M472 116 C472 144, 610 144, 610 116';
  body.push(`<path class="dia-edge strong" d="${kv}" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(easePulse(kv, 0.8, 1.4));
  body.push(arrowHead(610, 116, 0, -1));
  body.push(cap(541, 156, 'KV transfer：NIXL VRAM→VRAM 直传 · non-blocking', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 180, 'Decode → Frontend → Client（stream 回程）；握手元数据走控制面、KV 数据面不经握手通道', { size: 8.5 }));

  body.push(zone({ x: 36, y: 210, w: 320, h: 130, label: 'KV-aware 成本模型（式 1 · block 当量 · 教学构造值）' }));
  body.push(cap(52, 244, 'cost = s_P·max(0, A_P+I_P−C_ov) + (A_D+I_D) + w_R·R', { size: 8.5, mono: true }));
  body.push(cap(52, 262, 'A：cache-hot 但重载', { size: 8.5 }));
  body.push(hbar(52, 268, 230, 12, '#c9c4b8', 0.3));
  body.push(cap(288, 278, '820', { size: 8.5, mono: true }));
  body.push(cap(52, 294, 'B：cache-cold 但轻载', { size: 8.5 }));
  body.push(hbar(52, 300, 84, 12, 'var(--seal)', 0.5));
  body.push(cap(142, 310, '300 ✓ B 胜出', { size: 8.5, mono: true, color: 'var(--seal-deep)' }));
  body.push(cap(52, 330, '命中信用 80 只折 prefill 项，被活跃负载 220+600=820 压倒（条宽 ∝ cost）', { size: 8 }));

  body.push(zone({ x: 372, y: 210, w: 312, h: 130, label: 'runtime-reconfigurable xPyD + backend 握手' }));
  body.push(cap(388, 244, '加入：register discovery + 发布 RuntimeConfig（KV capacity）', { size: 8.5 }));
  body.push(cap(388, 260, '移除：drain 活跃请求 + deregister · router 自动发现', { size: 8.5 }));
  body.push(cap(388, 280, 'SGLang bootstrap_info：decode 立即开始 + KV 并行', { size: 8.5 }));
  body.push(cap(388, 296, 'vLLM kv_transfer_params：decode 等 prefill 完', { size: 8.5 }));
  body.push(cap(388, 312, 'TRT-LLM opaque_state：prefill 同步（同 vLLM）', { size: 8.5 }));
  body.push(cap(388, 330, '配比不是部署时定死 —— 8.2 xPyD 原理的运行态实现', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 360, '控制面握手元数据（小字节）/ 数据面 NIXL 直传不经握手通道 —— 与 NIXL MD「控制非数据」、SGLang bootstrap「纯控制面」同一设计原则', { size: 9.5 }));
  body.push(cap(36, 378, '「decode 立即开始」= 控制面准入与预分配立即，生成仍须 KV 到齐才进 DECODE（PREBUILT 不跑 forward）—— 时序差异非数据面正确性', { size: 9.5 }));
  body.push(cap(36, 396, '命题 1：cache-hot 不保证选中（A 820 vs B 300）；命题 2：零信用 + 等负载退化为纯 LB —— index 的价值全在信用项', { size: 9.5 }));
  body.push(cap(36, 414, 'planner 双模：throughput 设副本下界 + load FPM 在线回归反应式修正（SLA-driven，8.5 对照）；KV hit rate + spec decode accept 预测器', { size: 9.5 }));
  return scene(720, 432, body, { label: 'Dynamo disagg 编排：Client 经 Frontend 到 KV-aware Router 选 prefill worker，prefill 算 KV 返回传输元数据，Router 选 decode 注入元数据，KV 经 NIXL VRAM 到 VRAM 直传不经路由；成本模型 cache-hot 重载八百二十输给 cache-cold 轻载三百；runtime xPyD 运行时加入移除' }).svg();
}

/* ============================================================
 * 8.4 §8（afterHeading）— 六系统对照：KV 路径三型 × 编排三型 × 开源完整度
 * 直传 vLLM/SGLang/Dynamo/TRT-LLM / 存储中转 DeepInfer / pool MemServe；
 * DeepInfer 引擎在编排外 vs MemServe 无 repo 两种「不全」
 * ============================================================ */
function pdSystemsCompare() {
  const UID = 'i8o';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));
  body.push(head('六系统对照：KV 路径三型决定性能计算形态，开源完整度决定落地成本 —— 不是功能清单打勾选型', 11.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 12, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 648, h: 120, label: '点对点直传 —— 适用 8.3 egress/ingress 计算 + 命题 1 暴露时间' }));
  const direct = [
    ['vLLM', 'NIXL push/pull + MultiConnector', 'connector 插件 + 外部编排', '引擎+connector 全 [A]'],
    ['SGLang', 'mooncake/nixl 引擎内置', '内置 bootstrap 纯控制面', '引擎+disagg 全 [A]'],
    ['Dynamo', 'NIXL VRAM→VRAM 直传', '外部 PrefillRouter 编排', '编排层全 · 引擎用上游'],
    ['TRT-LLM', 'Python V2 + NIXL + bounce', '外部 orchestrator / Dynamo', '引擎+disagg 全'],
  ];
  direct.forEach(([name, path, orch, rel], i) => {
    const x = 52 + i * 160;
    mk(`d${i}`, x, 72, 148, 60, 'proj', name, path, 12, 8);
    body.push(cap(x + 74, 146, rel, { size: 8, anchor: 'middle' }));
    body.push(cap(x + 74, 160, orch, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  });

  body.push(zone({ x: 36, y: 180, w: 648, h: 84, label: '存储中转 —— 适用 2.4 offload 取回计算（无计算可重叠）+ 三段流水' }));
  mk('di', 52, 208, 300, 44, 'cache', 'DeepInfer — 3FS kvcache-store 中转', '3FS 读 → host shm → GDR H2D · 引擎侧在 release / 编排外', 9.5, 8);
  mk('ve', 372, 208, 296, 44, 'plain', 'VE / PE / CE 三角色 + 专用存储', '任何机命中任何前缀 · 存储计算 autoscaling 解耦 · 故障域隔离', 9.5, 8);

  body.push(zone({ x: 36, y: 280, w: 648, h: 76, label: 'pool 统一传输 —— layer-by-layer 与直传同构但经 pool 分配' }));
  mk('ms', 52, 308, 300, 40, 'data', 'MemServe — MemPool（NCCL/socket）', 'allocation → transmission → insertion · 无官方 repo [B]', 9.5, 8);
  mk('gt', 372, 308, 296, 40, 'plain', 'global prompt tree locality 路由', '与 Dynamo KV-aware 同目标不同实现（论文树 vs 生产 index）', 9.5, 8);

  body.push(zone({ x: 36, y: 372, w: 648, h: 72, label: '选型：两种「不全」不可混为一谈', tone: 'seal' }));
  body.push(cap(52, 406, 'DeepInfer：引擎侧在 release、编排侧仅 doc → 「自建编排」决策（成本已知）', { size: 9.5 }));
  body.push(cap(52, 424, 'MemServe：无官方 repo → 「是否值得复现论文」决策（机制参照，非生产部署选项）', { size: 9.5 }));

  body.push(cap(36, 462, '选型主轴 = KV 路径（延迟跳数）+ 开源完整度（自建成本）；弹性：Dynamo runtime xPyD / SGLang ScaleCohort / DeepInfer grace + EP failover（8.5）', { size: 9.5 }));
  return scene(720, 480, body, { label: '六系统按 KV 路径分三型：vLLM SGLang Dynamo TRT-LLM 点对点直传适用 egress ingress 计算，DeepInfer 三FS 存储中转适用 offload 取回计算，MemServe MemPool 统一传输；编排分内置插件外部三型；DeepInfer 引擎在编排外与 MemServe 无 repo 是两种不同的不全' }).svg();
}

/* ============================================================
 * 8.4 §6（afterHeading）— DeepInfer 存储为中心：三段流水 + release 边界（新增）
 * 3FS 读（网络+SSD）→ host shm → GDR H2D 逐层重叠 forward；Entrypoint CHECK hash-chain；
 * 引擎侧在 release（PE/CE + StateBlock + EPLB）/ 编排侧不在；适用 2.4 式 (3) offload 计算
 * ============================================================ */
function deepinferStorage() {
  const UID = 'i8y';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));
  body.push(head('DeepInfer：KV 走专用 3FS 存储集群中转 —— 六系统里唯一的存储为中心路线', 12.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10.5, ss = 8.5) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 648, h: 130, label: '取 KV 三段流水（2.4 §4）：相对点对点直传多一跳网络 + 独立存储硬件' }));
  const ck = mk('ck', 52, 72, 170, 44, 'op', 'Entrypoint CHECK', 'hash-chain 前缀匹配 · metadata only', 9.5, 8);
  const s1 = mk('s1', 252, 72, 130, 44, 'cache', '3FS 读', '网络 + SSD · 异步取', 10.5, 8.5);
  const s2 = mk('s2', 412, 72, 120, 44, 'data', 'host shm', '共享内存缓冲', 10.5, 8.5);
  const s3 = mk('s3', 562, 72, 106, 44, 'proj', 'GDR H2D', 'NIC 直写不占 SM', 10, 8);
  body.push(edge(ck, s1, { nodes, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'k' }));
  body.push(arrowHead(s1.left[0], s1.left[1], 1, 0));
  body.push(edge(s1, s2, { nodes, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'a' }));
  body.push(arrowHead(s2.left[0], s2.left[1], 1, 0));
  body.push(edge(s2, s3, { nodes, pulse: true, dur: 1.1, delay: 0.8, uid: UID, eid: 'b' }));
  body.push(arrowHead(s3.left[0], s3.left[1], 1, 0));
  body.push(cap(52, 138, 'hit length 路由前必算、不可隐藏（doc L191）；swap-in 引擎线程逐层 H2D 与 forward 重叠', { size: 9 }));
  body.push(cap(52, 156, 'VE 单 GPU 一般够、推荐更便宜的 GPU（doc L51）；attention #DP=#EP（L33）；~1:1 + 64P+64D（L91，8.2）', { size: 9 }));

  body.push(zone({ x: 36, y: 190, w: 648, h: 84, label: '代价换收益（6.3 §10 论断）' }));
  body.push(dual(UID, 'ok', 52, 216, 196, 48, '#a9bfa9', '跨集群前缀共享', '任何 prefill 机命中任何前缀', '收益 ①', '直传做不到', { ts: 10.5, ss: 8, ms: 9.5 }));
  body.push(dual(UID, 'ok', 264, 216, 196, 48, '#a9bfa9', '存储计算解耦', 'autoscaling 各缩各的', '收益 ②', '故障域隔离', { ts: 10.5, ss: 8, ms: 9.5 }));
  body.push(dual(UID, 'bad', 476, 216, 192, 48, '#cf9d92', '多一跳 + 存储硬件', '无计算可重叠', '代价', '2.4 式 (3) 取回', { ts: 10.5, ss: 8, ms: 9.5, hot: true }));

  body.push(zone({ x: 36, y: 290, w: 648, h: 96, label: 'release 边界（README L38-42 · 7.1 命题 1）：引擎侧在、编排侧不在' }));
  body.push(dual(UID, 'cool', 52, 316, 300, 52, '#aebcd2', '引擎侧在 release', 'PE/CE engine type + StateBlock + EPLB', '已实现', '引擎功能已实现', { ts: 11.5, ss: 8.5, ms: 10 }));
  body.push(dual(UID, 'bad', 368, 316, 300, 52, '#cf9d92', '编排侧不在 release', 'Entrypoint / 三 DP LB / store 编排 / 弹性', '仅 doc', '自建编排是选型代价', { ts: 11.5, ss: 8.5, ms: 10, hot: true }));

  body.push(callout(36, 402, 648, '带宽计算形态是 2.4 式 (3) 的 offload 取回（无计算可重叠），不是 8.3 式 (6)(7) 的 P2D egress/ingress —— 存储路线与直传路线的本质差异'));
  body.push(cap(36, 444, '「DeepInfer 开源了 PD 分离」须收窄为「引擎侧功能已实现、编排层未开源」——与 MemServe 无 repo 是两种不同的「不全」（§8）', { size: 9.5 }));
  return scene(720, 462, body, { label: 'DeepInfer 存储为中心：Entrypoint CHECK hash-chain 前缀匹配后三段流水 3FS 读经 host 共享内存到 GDR H2D 逐层重叠 forward；收益跨集群前缀共享存储计算解耦故障域隔离，代价多一跳与独立存储硬件；引擎侧在 release 编排侧仅 doc 披露' }).svg();
}
/* ============================================================
 * 8.5 §2（afterHeading）— 伸缩触发：non-cached tokens × running requests
 * doc L251；R_nc=λ(1−h)T_in=2.048M → n_P=⌈7.761⌉=8；C=λT_outτ=10,240 → n_D=⌈11.33⌉=12；
 * 命题 1 n_P∝(1−h)、h=1 decode 仍>0；rate-limit clip Δ_up=2 → 4 周期；配比 1:1.5 教学
 * ============================================================ */
function autoscaleTriggers() {
  const UID = 'i8p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('autoscaling 触发（doc L251）：prefill 看 non-cached token 率、decode 看 running request 数 —— 两信号分离', 11.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  const chain = (arr, delays, eid) => arr.forEach((n, i) => {
    if (i === 0) return;
    body.push(edge(arr[i - 1], n, { nodes, pulse: true, dur: 1, delay: delays[i - 1], uid: UID, eid: `${eid}${i}` }));
    body.push(arrowHead(n.left[0], n.left[1], 1, 0));
  });

  body.push(zone({ x: 36, y: 44, w: 648, h: 76, label: 'prefill：non-cached token 率定机数（算力需求 · 命中不耗 prefill 算力）' }));
  chain([
    mk('p1', 52, 70, 160, 36, 'data', 'R_nc = λ(1−h)T_in', '1000×0.5×4096 = 2.048M tok/s', 9.5, 8),
    mk('p2', 232, 70, 150, 36, 'op', '÷ C_P（单机）', '263,867 tok/s（8 GPU）', 10, 8),
    mk('p3', 402, 70, 120, 36, 'cache', '7.761 → ⌈⌉ = 8 台', null, 10.5),
  ], [0, 0.3], 'p');
  body.push(cap(540, 92, 'h=1 → R_nc=0、n_P=0', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 136, w: 648, h: 76, label: 'decode：running request 数定机数（Little 并发 · KV HBM 容量闸）' }));
  chain([
    mk('d1', 52, 162, 160, 36, 'data', 'C = λ·T_out·τ', '1000×512×0.02 = 10,240 reqs', 9.5, 8),
    mk('d2', 232, 162, 150, 36, 'op', '÷ C_D（单机）', '903.5 reqs（60 GiB/GPU）', 10, 8),
    mk('d3', 402, 162, 120, 36, 'cache', '11.33 → ⌈⌉ = 12 台', null, 10.5),
  ], [0.6, 0.9], 'd');
  body.push(cap(540, 184, 'h=1 decode 仍 n_D>0', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 228, w: 320, h: 120, label: '命题 1：n_P ∝ (1−h)（取整前 · 条宽 22 px/台）' }));
  [['h=0.5', 8, '8 台', 256], ['h=0.8', 4, '4 台', 280], ['h=1.0', 0, '0（decode 仍 12）', 304]].forEach(([lab, v, val, y], i) => {
    body.push(cap(52, y + 10, lab, { size: 8.5, mono: true }));
    const w = Math.max(2, v * 22);
    body.push(hbar(110, y, w, 12, i === 2 ? '#c9c4b8' : 'var(--seal)', 0.2 + i * 0.2));
    body.push(cap(110 + w + 6, y + 10, val, { size: 8.5, mono: true, color: i === 2 ? 'var(--ink-faint)' : 'var(--seal-deep)' }));
  });
  body.push(cap(52, 334, '命中省 prefill 算力，不省 decode 并发', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 372, y: 228, w: 312, h: 120, label: 'rate-limit + 上下界（式 5 · 防抖防越界）' }));
  const steps = [8, 10, 12, 14, 16];
  const sn = steps.map((v, i) => mk(`st${i}`, 388 + i * 58, 260, 50, 28, i === 4 ? 'attn' : 'norm', String(v), null, 10));
  sn.forEach((n, i) => {
    if (i === 0) return;
    body.push(edge(sn[i - 1], n, { nodes, pulse: true, dur: 0.8, delay: 0.3 + i * 0.25, uid: UID, eid: `r${i}` }));
    body.push(arrowHead(n.left[0], n.left[1], 1, 0));
  });
  body.push(cap(388, 310, '目标 16 · Δ_up=2 → 4 个周期才到位', { size: 8.5 }));
  body.push(cap(388, 326, 'clip(target, n−Δ_down, n+Δ_up) · n_min≤n≤n_max', { size: 8, mono: true }));
  body.push(cap(388, 342, '代价：响应滞后，尖峰前几周期靠冗余（§5）', { size: 8 }));

  body.push(cap(36, 368, '本章参数配比 n_P:n_D = 8:12 = 1:1.5 = 容量闸主导的教学负载，非 DeepInfer 生产配比（生产 ~1:1 经验、64P+64D 最小单元，doc L91）', { size: 9.5 }));
  body.push(cap(36, 386, 'decode 第二道闸 = HBM 带宽：并发高到每步 KV 读逼近带宽上限，TPOT 先于容量撞 SLO —— 生产 sizing 取两道闸较小者', { size: 9.5 }));
  body.push(cap(36, 404, 'C_P = F_eff/(2N_act)·g_P = 32,983×8；每请求 KV = T̄·κL = 4352×128 KiB ≈ 0.531 GiB，每 GPU 并发 60/0.531 ≈ 112.9', { size: 9.5 }));
  body.push(cap(36, 422, '负载信号不直接保证延迟 —— 负载到延迟隔着排队与干扰，靠冗余余量吸收（§3/§5）；Dynamo SLA planner 直接闭环对照', { size: 9.5 }));
  return scene(720, 440, body, { label: '伸缩触发：prefill 由 non-cached token 率二百零四万八千除以单机容量得八台，decode 由 Little 并发一万零二百四十除以单机并发容量得十二台；命中率线性消减 prefill 需求但不省 decode 并发；rate-limit 每周期最多增两台目标十六需四周期' }).svg();
}

/* ============================================================
 * 8.5 §4（afterHeading）— grace 1 min：长尾请求连同 KV 一次性转发
 * doc L253；t_fwd=κL·T_rem/β_net≈10.7 ms vs 重算 133 ms（12×）；
 * Llumnix 多阶段尾段 2.7 ms；命题 3 一次性∝T_rem vs 多阶段常数；>3000 token 超 60 s
 * ============================================================ */
function graceMigration() {
  const UID = 'i8q';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('grace 1 min（doc L253）：放短请求自然收尾，窗口末把长尾请求连同 KV 一次性转发 —— 暴露 10.7 ms、释放整机', 11.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 648, h: 140, label: 'CE 收到 shutdown 通知 → grace 窗口 → 一次性转发 → 释放整台 64 GPU 实例' }));
  body.push(`<line class="dia-edge strong" x1="60" y1="114" x2="660" y2="114"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="80" y="100" width="400" height="14" rx="7"/>`);
  body.push(cap(280, 92, 'grace 1 min：短请求自然结束（s 级）', { size: 9, anchor: 'middle' }));
  [150, 220, 300].forEach((x) => {
    body.push(`<circle cx="${x}" cy="107" r="3.5" fill="var(--ink)"/>`);
    body.push(`<path class="dia-edge" d="M${x} 114 V126"/>`);
    body.push(arrowHead(x, 126, 0, 1));
  });
  body.push(cap(200, 140, '短请求自然走 ↓', { size: 8, anchor: 'middle' }));
  [420, 440, 460].forEach((x) => body.push(`<circle cx="${x}" cy="107" r="3.5" fill="var(--seal)"/>`));
  body.push(cap(440, 140, '长尾几条仍在', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<path class="dia-edge strong" d="M480 107 H560" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(easePulse('M480 107 H560', 1.2, 1));
  body.push(arrowHead(560, 107, 1, 0));
  mk('ce', 560, 88, 90, 38, 'cache', '其他 CE', 'KV 一次性', 10, 8);
  body.push(cap(520, 82, 't_fwd 10.7 ms', { size: 8.5, anchor: 'middle', mono: true, color: 'var(--seal-deep)' }));
  body.push(cap(620, 140, '释放整机', { size: 8.5, anchor: 'middle' }));
  body.push(cap(80, 162, '通知', { size: 8, anchor: 'middle' }));
  body.push(cap(480, 162, '窗口末', { size: 8, anchor: 'middle' }));
  body.push(cap(605, 162, '续 decode', { size: 8, anchor: 'middle' }));

  body.push(zone({ x: 36, y: 200, w: 648, h: 96, label: '暴露 downtime 对照（T_rem=4096 · KV 0.5 GiB · β_net=50 GB/s · 条按比例 3 px/ms）' }));
  [['Llumnix 多阶段', 2.7, 'var(--seal)', '2.7 ms（尾段常数）', 228], ['grace 一次性', 10.7, 'var(--ink)', '10.7 ms（∝T_rem）', 252], ['重算（fallback）', 133, '#cbb98d', '133 ms（12× 一次性）', 276]].forEach(([lab, v, fill, val, y], i) => {
    body.push(cap(52, y + 11, lab, { size: 8.5 }));
    const w = v * 3;
    body.push(hbar(180, y, w, 14, fill, 0.2 + i * 0.2));
    body.push(cap(180 + w + 6, y + 11, val, { size: 8.5, mono: true, color: i === 1 ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });

  body.push(dual(UID, 'warm', 36, 312, 310, 56, '#cbb98d', '1 min 窗口为何宽裕', '自然结束 >60 s 须 T_out_rem > 3000 token', 'τ=20 ms', '转发 ms ≪ 自然结束 s', { ts: 11.5, ss: 8.5, ms: 10 }));
  body.push(dual(UID, 'cool', 362, 312, 322, 56, '#aebcd2', '窗口主作用：放短请求走、少迁几条', '迁走即释放整机（EP64 长尾浪费）', 'ms 级', '转发不丢已生成 token', { ts: 11, ss: 8.5, ms: 10 }));

  body.push(cap(36, 390, '命题 3：一次性暴露 ∝ T_rem（全量 KV/带宽）；多阶段批量段被持续 decode 掩盖、只暴露尾段 ≤16 块 ≈ 2.7 ms（常数）—— 量纲不同', { size: 9.5 }));
  body.push(callout(36, 404, 648, '坑：grace 一次性 ≠ Llumnix 多阶段 live migration —— grace = scale-in 计划性动作；多阶段服务在线 LB/碎片整理（延迟敏感）'));
  return scene(720, 448, body, { label: 'grace 迁移时序：CE 收到 shutdown 通知进入一分钟窗口，短请求自然结束长尾几条留下，窗口末把剩余 KV 一次性转发到其他 CE 暴露十点七毫秒后释放整机；对照多阶段尾段二点七毫秒与重算一百三十三毫秒，一次性比重算便宜十二倍且不丢已生成 token' }).svg();
}

/* ============================================================
 * 8.5 §5（afterHeading）— 冗余 quota：u>0.8 禁 scale-in × f_max≥0.2
 * doc L257 ready 机池 + 在线>需求；u=n_demand/n_online；n_online≥1.25×；
 * 命题 4 f_max=1−u≥0.2；100/80 u=0.8：f=0.2 剩 80 ✓ / f=0.21 剩 79 ✗；u=0.5→f_max 0.5
 * ============================================================ */
function redundancyQuota() {
  const UID = 'i8r';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('冗余 quota（doc L257）：u > 0.8 禁 scale-in —— 利用率上界 = 容错余量下界，同一份 20% 既是伸缩缓冲也是故障落点', 11));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 648, h: 96, label: 'n_online = 100 · n_demand = 80 · u = 0.8（最坏情形 · 条宽 6 px/台）' }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="52" y="80" width="480" height="24" rx="4"/>`);
  body.push(`<rect x="532" y="80" width="120" height="24" rx="4" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(cap(292, 96, '需求 80 台（u=0.8）', { size: 9.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(592, 96, 'spare 20', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<line x1="532" y1="74" x2="532" y2="110" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="4 4"/>`);
  body.push(cap(532, 70, 'u_max=0.8 禁 scale-in 线', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 126, 'n_online ≥ n_demand/0.8 = 1.25× —— 至少多备 25%（相对需求）余量', { size: 9 }));

  body.push(zone({ x: 36, y: 156, w: 320, h: 130, label: '命题 4：f_max = 1−u ≥ 0.2（下界 · 条宽 2.4 px/台）' }));
  body.push(cap(52, 190, 'f=0.2：剩 80 = 需求 ✓（边界取等）', { size: 8.5 }));
  body.push(hbar(52, 196, 192, 12, 'var(--ink)', 0.3));
  body.push(cap(52, 226, 'f=0.21：剩 79 < 80 缺口 ✗', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(hbar(52, 232, 190, 12, '#cbb98d', 0.5));
  body.push(`<line x1="244" y1="192" x2="244" y2="248" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3"/>`);
  body.push(cap(248, 210, '需求线 80', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 264, 'u=0.5（需求 50）→ f_max=0.5：可吸收比例随冗余增大', { size: 8.5 }));
  body.push(cap(52, 280, '0.8 保证的是下界 0.2 而非上界', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 372, y: 156, w: 312, h: 130, label: '冗余两形态（doc L257）' }));
  mk('r1', 388, 184, 280, 40, 'cache', 'ready 机池（unoccupied）', 'scale-out 库存 · 就绪机即时上线（免冷启动分钟级）', 9.5, 8);
  mk('r2', 388, 232, 280, 40, 'attn', '在线实例 > 计算需求', '故障缺口由 rerouting 填（ms）· 重启在后台慢慢做', 9.5, 8);

  body.push(cap(36, 306, '冗余成本实打实：多备 20 台闲置/低载；收益 = 免冷启动延迟 + 免 SLO 违约 —— 把分钟级不可用换成 ms 级迁移 + 一份闲置成本', { size: 9.5 }));
  body.push(cap(36, 324, '策略（何时缩）与机制（故障怎么接）分离：缩容策略留余量，rerouting 机制用余量 —— 0.8 把容错余量写进伸缩策略护栏', { size: 9.5 }));
  body.push(cap(36, 342, '故障 f > f_max 落点不足：缺口须含等待重启项（练习 4b）；训推共调度（doc L119）ready 池被训练借走 = 风险（§7）', { size: 9.5 }));
  body.push(cap(36, 360, '成本计算（USD/M tokens 与冗余定价）归 9.1；quota 按机数计，大 EP 实例内部 GPU 组成与 failover 见 §6 —— 两层粒度不混', { size: 9.5 }));
  return scene(720, 378, body, { label: '冗余 quota：在线一百台中需求八十台利用率零点八，spare 二十台既是伸缩缓冲也是故障落点；命题四可吸收故障比例下界零点二，故障二十台剩八十恰等于需求二十一台则缺口；ready 机池免冷启动在线余量接 rerouting' }).svg();
}
/* ============================================================
 * 8.5 §6（afterHeading）— EP failover：重定 EP size × rerouting 保 SLO
 * doc L265 单通信域单 GPU 故障整实例不可用、重启重定 EP size；EP64→EP56 ×1.143；
 * doc L261 重启分钟级、容错靠冗余+rerouting；命题 5 缺口 10.7 ms<20 ms vs 60 s=3000×
 * ============================================================ */
function epFailover() {
  const UID = 'i8s';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));
  body.push(head('EP failover（doc L265）：单通信域单 GPU 故障 → 整实例不可用 —— 重启重定 EP size，SLO 靠 rerouting 而非缩短重启', 11));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 320, h: 210, label: '大 EP 实例：全部 GPU 单通信域（all-to-all 须全员）' }));
  body.push(cap(60, 76, 'EP64（64 GPU）', { size: 9, mono: true }));
  for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
    const cx = 60 + j * 18, cy = 82 + i * 18;
    const failed = i === 2 && j === 3;
    body.push(`<circle cx="${cx}" cy="${cy}" r="4.5" fill="${failed ? 'var(--seal)' : 'var(--ink)'}"/>`);
    if (failed) {
      body.push(`<path d="M${cx - 6} ${cy - 6} L${cx + 6} ${cy + 6} M${cx + 6} ${cy - 6} L${cx - 6} ${cy + 6}" stroke="var(--seal-deep)" stroke-width="1.6"/>`);
    }
  }
  body.push(`<path class="dia-edge strong" d="M190 144 H236"/>`);
  body.push(easePulse('M190 144 H236', 0.5, 1));
  body.push(arrowHead(236, 144, 1, 0));
  body.push(cap(213, 136, '重启重定', { size: 8, anchor: 'middle' }));
  body.push(cap(240, 86, 'EP56（实收）', { size: 9, mono: true, color: 'var(--seal-deep)' }));
  for (let i = 0; i < 7; i++) for (let j = 0; j < 8; j++) {
    body.push(`<circle cx="${240 + j * 14}" cy="${94 + i * 14}" r="3.5" fill="var(--ink)"/>`);
  }
  body.push(cap(60, 222, '红 ✗ = 故障卡 → 整实例不可用', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 236, '384/64 = 6 → 384/56 ≈ 6.857 experts/GPU', { size: 8.5, mono: true }));
  body.push(cap(52, 250, '每卡权重流量 ×64/56 ≈ 1.143（+14.3%）· EPLB 重排 expert', { size: 8 }));

  body.push(zone({ x: 372, y: 44, w: 312, h: 210, label: '命题 5：SLO 缺口与重启时间解耦' }));
  const rp1 = mk('rp1', 388, 76, 130, 36, 'cache', '请求 rerouting', 'ms 级 · 健康落点', 9.5, 8);
  const rp2 = mk('rp2', 540, 76, 128, 36, 'attn', '续 decode', '缺口 10.7 ms < 20 ms SLO ✓', 9, 8);
  body.push(edge(rp1, rp2, { nodes, pulse: true, dur: 1, delay: 0.3, uid: UID, eid: 'rr' }));
  body.push(arrowHead(rp2.left[0], rp2.left[1], 1, 0));
  const rs1 = mk('rs1', 388, 136, 130, 36, 'plain', '等待重启', 'T_restart ≈ 60 s', 9.5, 8);
  const rs2 = mk('rs2', 540, 136, 128, 36, 'data', 'stall 3000× SLO', '60 s / 20 ms ✗ 量纲走不通', 9, 8);
  body.push(edge(rs1, rs2, { nodes, dash: true, uid: UID, eid: 'rs' }));
  body.push(arrowHead(rs2.left[0], rs2.left[1], 1, 0));
  body.push(cap(388, 196, '缩短 60→30 s 仍 1500× —— 这条路量纲上走不通', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(388, 212, '容错 = PE/CE quota 冗余 + 请求级 rerouting（doc L261）', { size: 8.5 }));
  body.push(cap(388, 228, '重启 = 容量恢复（慢后台）· rerouting = 请求保活（快前台）', { size: 8 }));

  body.push(zone({ x: 36, y: 260, w: 648, h: 84, label: '两层分工：引擎侧 elastic EP 状态机（6.3）vs 平台层 failover（doc）' }));
  mk('e1', 52, 288, 300, 44, 'proj', '引擎侧：运行时扩缩不靠重启', 'SGLang ScaleCohort L30 / StateManager L132 + expert 备份', 9.5, 8);
  mk('e2', 372, 288, 296, 44, 'op', '平台侧：故障后实收 GPU 数为 EP', '重启重定 + EPLB 重排（分钟级一部分）· vLLM elastic_ep 对照', 9, 8);

  body.push(cap(36, 364, '重定 size 代价：每卡负载升、整实例聚合吞吐降（卡少了）；收益 = 实例仍可用 —— 健康 GPU 继续服务，而非整机停摆等齐 64 张', { size: 9.5 }));
  body.push(cap(36, 382, '式 (8) 是每卡权重流量结构性比例（∝E/e），非实测吞吐比 —— 吞吐还受通信/同步与 EP 拐点影响（EP>32 递减，7.4）', { size: 9.5 }));
  body.push(cap(36, 400, '机制-策略分离：目标不是让慢机制变快，而是让快机制不必等慢机制 —— 冗余 quota 是两者之间的缓冲（§5）', { size: 9.5 }));
  return scene(720, 418, body, { label: 'EP failover：六十四卡单通信域一张卡故障整实例不可用，重启从健康 GPU 重定 EP 为五十六每卡专家六点八五七流量升一点一四三倍；SLO 靠请求级 rerouting 缺口十点七毫秒小于二十毫秒而非等待六十秒重启三千倍 SLO；引擎侧运行时状态机与平台层重启重定两层分工' }).svg();
}

/* ============================================================
 * 8.5 §3（afterHeading）— SLO-aware 伸缩：负载信号 vs 延迟信号两条闭环（新增）
 * DeepInfer 负载信号 + rate-limit + 冗余余量（命题 2 u≤u_max）；
 * Dynamo throughput-based 副本下界 + load-based FPM 在线回归
 * ============================================================ */
function sloAwareScaling() {
  const UID = 'i8z';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('两条闭环：负载信号 + 余量间接保 SLO，延迟信号 + 性能模型直接闭环', 12.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(zone({ x: 36, y: 44, w: 316, h: 170, label: 'DeepInfer：负载信号（doc L251）' }));
  const l1 = mk('l1', 52, 72, 130, 40, 'data', 'non-cached tokens', 'running requests', 9, 8);
  const l2 = mk('l2', 206, 72, 130, 40, 'op', '机数（式 2/4）', 'rate-limit + 上下界', 9.5, 8);
  const l3 = mk('l3', 120, 140, 160, 40, 'cache', '在线容量 ≥ 需求/u_max', '余量吸收排队与干扰', 9, 8);
  body.push(edge(l1, l2, { nodes, pulse: true, dur: 1.1, delay: 0.2, uid: UID, eid: 'l' }));
  body.push(arrowHead(l2.left[0], l2.left[1], 1, 0));
  body.push(edge(l2, l3, { nodes, portFrom: l2.bottom, portTo: [l3.right[0] - 30, l3.top[1]], pulse: true, dur: 1.1, delay: 0.6, uid: UID, eid: 'm' }));
  body.push(arrowHead(l3.right[0] - 30, l3.top[1], 0, 1));
  body.push(cap(52, 200, '反应式 · 测量成本低且 robust；不直接测延迟，靠冗余余量兜底（§5）', { size: 8.5 }));

  body.push(zone({ x: 368, y: 44, w: 316, h: 170, label: 'Dynamo：SLO 信号（planner-design.md）' }));
  const r1 = mk('r1', 384, 72, 130, 40, 'data', '流量预测 + 性能模型', 'throughput-based', 9, 8);
  const r2 = mk('r2', 538, 72, 130, 40, 'op', '副本数下界', '保 TTFT/ITL SLA', 9.5, 8);
  const r3 = mk('r3', 452, 140, 160, 40, 'attn', 'FPM 实测延迟', 'load-based 在线回归修正', 9.5, 8);
  body.push(edge(r1, r2, { nodes, pulse: true, dur: 1.1, delay: 0.2, uid: UID, eid: 'r' }));
  body.push(arrowHead(r2.left[0], r2.left[1], 1, 0));
  body.push(edge(r2, r3, { nodes, portFrom: r2.bottom, portTo: [r3.right[0] - 30, r3.top[1]], pulse: true, dur: 1.1, delay: 0.6, uid: UID, eid: 'f' }));
  body.push(arrowHead(r3.right[0] - 30, r3.top[1], 0, 1));
  body.push(cap(384, 200, '闭环对准目标量；依赖性能模型与预测，模型误差直接进伸缩决策', { size: 8.5 }));

  body.push(zone({ x: 36, y: 230, w: 648, h: 96, label: '命题 2：负载信号 + 余量间接保 SLO（u_max = 0.8 生产取值见 §5）' }));
  body.push(cap(52, 262, '在线容量 ≥ 需求 × 1/u_max → spare 比例 ≥ 1 − u_max；由 1.3 排队计算，u → 1 逗留时间发散', { size: 9.5 }));
  body.push(cap(52, 282, '把 u 压在 u_max < 1 即把排队等待压在有限值，余量 1 − u_max 同时吸收流量摆动与故障缺口（§5）', { size: 9.5 }));
  body.push(cap(52, 302, '结构论证不给 u_max 到具体 TTFT 分位的定量映射 —— 那要性能模型，正是 Dynamo 路线补的环节', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 342, 648, '主要风险对照：负载信号 —— 余量不足时尖峰撞 SLO；SLO 信号 —— 性能模型/预测误差进决策', { tone: 'sunk' }));
  body.push(cap(36, 386, '两路线差别不在「要不要 SLO」，而在「用什么信号闭环」：负载信号直接测需求，SLO 信号直接测目标量（TTFT/ITL）', { size: 9.5 }));
  return scene(720, 404, body, { label: 'SLO-aware 伸缩两条闭环：DeepInfer 负载信号 non-cached tokens 与 running requests 定机数加 rate-limit 靠冗余余量间接保 SLO，Dynamo 流量预测加性能模型设副本下界再用 FPM 实测延迟在线回归修正；命题二利用率上界留出 spare 吸收排队与干扰' }).svg();
}

/* ============================================================
 * 8.5 §7（afterHeading）— 故障三分：crash / hang / SDC × 训推共调度（新增）
 * 健康检查检前两类；SDC 间接统计判据归 training 7.3；doc L119 集群间配额动态调整
 * ============================================================ */
function faultClasses() {
  const UID = 'i8aa';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(head('故障按可检性分三类：crash 与 hang 健康检查可检，SDC 只能间接统计', 12.5));

  const mk = (id, x, y, w, h, role, title, sub, ts = 10, ss = 8) => {
    const n = node({ id, x, y, w, h, role, title, sub, titleSize: ts, subSize: ss });
    nodes.push(n); body.push(n.svg);
    return n;
  };
  body.push(dual(UID, 'bad', 36, 52, 648, 56, '#cf9d92', 'crash（崩溃）', 'GPU 掉卡 / 进程退出 / NCCL 通信域断裂', '可检', '健康检查 / heartbeat 失联 → 标记 down → rerouting', { ts: 13.5 }));
  body.push(dual(UID, 'warm', 36, 124, 648, 56, '#cbb98d', 'hang（挂起）', 'NCCL 集合卡死 / 死锁：进程活着但不产出', '可检', 'watchdog 超时（步时无进展）→ 判故障 → rerouting', { ts: 13.5 }));
  body.push(dual(UID, 'cool', 36, 196, 648, 56, '#aebcd2', 'SDC（静默数据损坏）', '硬件状态正常、输出错，无日志预警', '检不出', '间接统计判据 + 定点硬件测试 → training 7.3', { ts: 13.5, hot: true }));

  body.push(zone({ x: 36, y: 272, w: 648, h: 84, label: '检测面共同点：实例是否还在正常产出；检出后把请求摘走（§6 rerouting 触发端）' }));
  body.push(cap(52, 306, 'Llumnix：Ray actor liveness + heartbeat，故障 instance 请求 abort 后 Ray 重启 actor（论文 §5）', { size: 9 }));
  body.push(cap(52, 324, 'MemServe：cluster manager heartbeat + 广播 cluster info + 释放故障 instance 的 memory block 防泄漏（§4.4）', { size: 9 }));
  body.push(cap(52, 342, 'Dynamo：worker register/deregister + discovery 做 readiness（runtime xPyD，8.4）', { size: 9 }));

  body.push(zone({ x: 36, y: 364, w: 648, h: 76, label: '训推集群共调度（doc L119）：集群间资源配额随流量动态调整' }));
  const t1 = mk('t1', 52, 390, 190, 44, 'norm', '推理低谷', '让 GPU 给训练 · 缩容机器进训练池', 9.5, 8);
  const t2 = mk('t2', 262, 390, 190, 44, 'attn', '推理高峰', '从 ready 池即时取机收回', 9.5, 8);
  const t3 = mk('t3', 472, 390, 196, 44, 'cache', '缓冲 = ready 池 + 在线余量', '§5 冗余让动态分配可行', 9, 8);
  body.push(edge(t1, t2, { nodes, pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'sw' }));
  body.push(arrowHead(t2.left[0], t2.left[1], 1, 0));
  body.push(edge(t2, t3, { nodes, dash: true, uid: UID, eid: 'bf' }));

  body.push(callout(36, 456, 648, '坑：「训推共调度」是集群间配额（平台层），不是引擎内训推混部 —— 后者是 RL rollout colocate（9.3 / training 8.5）'));
  body.push(cap(36, 498, '边界：训练侧弹性算法/checkpoint 数学归 training 7.4，K8S 作业调度/弹性编排归 cluster 3.1/3.2；本章只讲 serving 侧资源分配视角', { size: 9.5 }));
  return scene(720, 516, body, { label: '故障三分：crash 掉卡进程退出通信域断裂 heartbeat 可检，hang 集合卡死进程活着不产出 watchdog 可检，SDC 硬件正常输出错健康检查检不出走间接统计归 training 7.3；训推共调度是集群间配额随流量动态调整 ready 池与在线余量是缓冲' }).svg();
}
/* ============================================================
 * 注册表：dim:'inference'，slug=08-distributed-and-pd/<file-stem>
 * replacesBlock 序号经 census 核实（无语言围栏 0 计）；afterHeading 各命中唯一一行。
 * ============================================================ */
export const FIGURES = [
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/01-serving-parallelism',
    replacesBlock: 0,
    title: 'TP serving：每层 2 次前向归约 × L，每步 2L = 80 次（非 4 非 1）',
    svg: tpForwardSites,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/01-serving-parallelism',
    replacesBlock: 1,
    title: 'decode PP token 级流水：层间 p−1 次 P2P vs TP 层内 2L 次归约',
    svg: ppTokenPipeline,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/01-serving-parallelism',
    afterHeading: /^## 4\. /,
    title: 'EP serving：dispatch/combine 延迟与可重叠上界 1.24 ms',
    svg: epDispatchCombine,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/01-serving-parallelism',
    replacesBlock: 2,
    title: 'DP attention × #DP=#EP：边界 0 次额外通信，KV 读降 8×',
    svg: dpAttentionBoundary,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/01-serving-parallelism',
    afterHeading: /^## 6\. /,
    title: 'CP 三义：训练 ring ≠ LoongServe ESP ≠ DeepInfer balanced CP（release 支持 / 生产不用）',
    svg: cpThreeMeanings,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/01-serving-parallelism',
    afterHeading: /^## 7\. /,
    title: '组合决策：模型规模 × 上下文 × SLO × 拓扑 → t/p/e/d（DeepInfer 生产实例）',
    svg: comboDecision,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/02-pd-disaggregation',
    replacesBlock: 0,
    title: '干扰时序：32768-token prefill 劫持同批 decode，TBT 尖刺 52×',
    svg: pdInterference,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/02-pd-disaggregation',
    afterHeading: /^## 2\. /,
    title: 'goodput 分解：min 约束 → 调和形 3.59 → 整数 2P+1D 3.33 rps/GPU',
    svg: goodputDecomp,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/02-pd-disaggregation',
    afterHeading: /^## 3\. /,
    title: 'Splitwise 三池与两档传输 × Mooncake KVCache-centric：三个正交杠杆',
    svg: splitwiseMooncake,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/02-pd-disaggregation',
    afterHeading: /^## 4\. /,
    title: 'xPyD 配比：λ 与 TPOT 相消，只剩 workload 形状 × 硬件参数',
    svg: xpydRatio,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/02-pd-disaggregation',
    afterHeading: /^## 5\. /,
    title: '传输 vs 重算：临界是带宽阈值 BW* = 0.376 GB/s，不是长度',
    svg: bwThreshold,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/02-pd-disaggregation',
    afterHeading: /^## 6\. /,
    title: '何时分离：净收益 = 干扰消除 − 传输成本 − 池碎片，chunked prefill 替代',
    svg: whenToDisaggregate,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/03-kv-transfer',
    replacesBlock: 0,
    title: 'P2D 时序：layer-wise 暴露 85.9 → 2.68 ms（÷L=32，计算主导）',
    svg: layerwisePipeline,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/03-kv-transfer',
    replacesBlock: 1,
    title: 'NIXL 双平面：metadata 控制面 × KV 数据面 RDMA 直传（18 插件）',
    svg: nixlPlanes,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/03-kv-transfer',
    replacesBlock: 2,
    title: 'Mooncake TE：topology matrix 选路 × >64 KB 切 slice 多 NIC 池化 200 GB/s',
    svg: mooncakeTopology,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/03-kv-transfer',
    afterHeading: /^## 5\. /,
    title: 'GDR：RDMA NIC 直写 HBM 不占 SM × bounce buffer 聚合小 fragment',
    svg: gdrPaths,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/03-kv-transfer',
    afterHeading: /^## 6\. /,
    title: 'TTFT 预算约束暴露时间：egress 恒等于 BW* 4.05 GB/s，ingress ∝ 1/OSL',
    svg: ttftBudgetEgress,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/03-kv-transfer',
    replacesBlock: 3,
    title: '跨 DC P/D：FP4 压缩使可行（60.4 ms 余量 3.31×），可靠性付代价',
    svg: crossDC,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/04-pd-systems',
    replacesBlock: 0,
    title: 'Dynamo disagg 编排：KV-aware 路由 → prefill → NIXL 直传 → decode',
    svg: dynamoFlow,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/04-pd-systems',
    afterHeading: /^## 6\. /,
    title: 'DeepInfer 存储为中心：3FS → host shm → GDR 三段流水，引擎侧在 release / 编排侧外',
    svg: deepinferStorage,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/04-pd-systems',
    afterHeading: /^## 8\. /,
    title: '六系统对照：KV 路径三型 × 编排三型 × 开源完整度',
    svg: pdSystemsCompare,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/05-elasticity-and-fault-tolerance',
    afterHeading: /^## 2\. /,
    title: '伸缩触发：prefill non-cached tokens（8 台）× decode running reqs（12 台）',
    svg: autoscaleTriggers,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/05-elasticity-and-fault-tolerance',
    afterHeading: /^## 3\. /,
    title: 'SLO-aware 伸缩：负载信号 + 余量 vs 延迟信号 + 性能模型，两条闭环',
    svg: sloAwareScaling,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/05-elasticity-and-fault-tolerance',
    afterHeading: /^## 4\. /,
    title: 'grace 1 min：长尾请求连同 KV 一次性转发，暴露 10.7 ms ≪ 重算 133 ms',
    svg: graceMigration,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/05-elasticity-and-fault-tolerance',
    afterHeading: /^## 5\. /,
    title: '冗余 quota：u > 0.8 禁 scale-in，f_max = 1−u ≥ 0.2 故障落点',
    svg: redundancyQuota,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/05-elasticity-and-fault-tolerance',
    afterHeading: /^## 6\. /,
    title: 'EP failover：单卡故障整实例不可用 → 重定 EP size × rerouting 保 SLO',
    svg: epFailover,
  },
  {
    dim: 'inference',
    slug: '08-distributed-and-pd/05-elasticity-and-fault-tolerance',
    afterHeading: /^## 7\. /,
    title: '故障三分：crash / hang 健康检查可检，SDC 间接统计；训推共调度是集群间配额',
    svg: faultClasses,
  },
];