// gpu P7（07-nvlink-nvswitch）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+sig-bar+朱砂 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；reduced-motion 由 CSS 给静态终态。
// 方向硬规则（7.1 §1）：头条 900/1800 = 双向总和；per-link 25/50 = 单向；per-GPU 单向 = 头条 ÷ 2。
// census：7.1 block0 NVSwitch 8-GPU crossbar / block1 三层互连；7.2 block0 HGX 拓扑（bash 围栏不计）；
//         7.3 block0 peer 地址映射 / block1 bounce vs P2P / block2 cuFile 调用序列（伪代码，不画）。
//         签名：7.1 §2 五代乘法链、§4 域聚合+NVL72、§6 NVLS、§7 vs PCIe；
//               7.2 §3 每对上界、§4 ring 映射、§5 NUMA min、§6 矩阵读法、§7 节点 vs 机间；
//               7.3 §2 家族、§5 三道门、§6 GDS。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse。
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 渐变 defs + 软阴影（沿 gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 朱砂 callout 条（取代密集 monospace dump）
const sealCallout = (x, y, w, text, h = 26) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size: 10, color: 'var(--seal-deep)' });

/* ============================================================
 * 7.1 §2（afterHeading）— NVLink 五代乘法链 + 方向硬规则
 * ============================================================ */
function nvlinkGenerations() {
  const UID = 'g7a';
  const body = [];
  body.push(gradDefs(UID, [['fac', '#f7edde', '#f0e1c8'], ['mul', '#eef1f4', '#e2e7ec'], ['res', '#c4503f', '#a83228'], ['soft', '#e9edf2', '#d9e1ea'], ['warm', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, 'NVLink 五代：带宽是乘出来的 —— link 数是 per-GPU 涨幅主因子，头条 = 双向总和', { size: 12.5, color: 'var(--ink-soft)' }));

  // H100 乘法链：信令几何 → ×links → ×2 方向 → 头条
  body.push(gradCard(UID, 'fac', 36, 52, 180, 56, '#cbb98d'));
  body.push(cap(126, 74, '2 lanes × 100G PAM4', { mono: true, size: 11, anchor: 'middle' }));
  body.push(cap(126, 92, '÷ 8 = 25 GB/s per-link 单向（式 1）', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'mul', 252, 52, 150, 56, '#aebcd2'));
  body.push(cap(327, 74, '× 18 links', { mono: true, size: 12, anchor: 'middle' }));
  body.push(cap(327, 92, '= 450 GB/s per-GPU 单向', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'mul', 438, 52, 120, 56, '#aebcd2'));
  body.push(cap(498, 74, '× 2 方向', { mono: true, size: 12, anchor: 'middle' }));
  body.push(cap(498, 92, '全双工同时满载', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'res', 594, 52, 90, 56, '#a83228'));
  body.push(cap(639, 76, '900', { mono: true, size: 16, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(639, 94, 'GB/s 头条（式 2）', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  [[216, 252, '×'], [402, 438, '×'], [558, 594, '=']].forEach(([a, b, sym], i) => {
    body.push(edge([a, 80], [b, 80], { pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(b, 80, 1, 0));
    body.push(cap((a + b) / 2, 70, sym, { size: 10, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(cap(36, 126, '每 link 两方向各一组独立差分对，可同时满载 —— 因子 2 不是营销取整；V100 raw 25.78 → 有效 25（编码约 3%）', { size: 9.5, color: 'var(--ink-faint)' }));

  // 五代表：左几何 / 中 per-link / 右单向生长条 + 双向头条
  body.push(cap(36, 156, '代际 · GPU', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(130, 156, 'links × lanes × 信令', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(320, 156, 'per-link', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(cap(340, 156, 'per-GPU 单向（GB/s）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(700, 156, '双向头条', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  const gens = [
    ['1.0 · P100', '4 × 8 × 20 Gbps', '20', 80, '160', 'soft'],
    ['2.0 · V100', '6 × 8 × 25.78', '25', 150, '300', 'soft'],
    ['3.0 · A100', '12 × 4 × 50', '25', 300, '600', 'soft'],
    ['4.0 · H100', '18 × 2 × 100 PAM4', '25', 450, '900', 'warm'],
    ['5.0 · B200', '18 × 2 × 200 PAM4', '50', 900, '1.8 TB/s', 'res'],
  ];
  gens.forEach(([name, geo, pl, uni, bidir, tone], i) => {
    const y = 180 + i * 34;
    body.push(cap(36, y, name, { mono: true, size: 10 }));
    body.push(cap(130, y, geo, { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
    body.push(cap(320, y, pl, { mono: true, size: 9.5, anchor: 'end' }));
    const fill = tone === 'res' ? `url(#${UID}-res)` : tone === 'warm' ? '#cbb98d' : '#aebcd2';
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="340" y="${y - 12}" width="${uni * 0.26}" height="16" rx="3" fill="${fill}"/>`);
    body.push(cap(340 + uni * 0.26 + 6, y, String(uni), { mono: true, size: 9 }));
    body.push(cap(700, y, bidir, { mono: true, size: 10, anchor: 'end', color: i >= 3 ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: i >= 3 ? '650' : undefined }));
  });

  body.push(cap(36, 352, '信令近似逐代翻倍、lane 数 A100 起减半，两者相消 → per-link 停 25 三代；link 数 4→6→12→18→18 才是涨幅主因子', { size: 9.5 }));
  body.push(cap(36, 370, '核对：NVLink4/3 = 900/600 = 1.5×（Hopper wp 逐字）；NVLink5/4 = 1800/900 = 2×（brief 逐字）；P100 vs PCIe Gen3 = 5×', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 386, 648, '坑：头条 900 当单向代入 → 带宽高估 2×、通信时间低估 2×；per-GPU 单向 = 头条 ÷ 2 = 450，per-link 25 已是单向'));

  return scene(720, 424, body, { label: 'NVLink 五代乘法链：H100 两 lane 乘 100G PAM4 除 8 得 25 GB/s per-link 单向，乘 18 links 得 450 单向，乘 2 得 900 双向头条；五代表 link 数 4 到 18 是涨幅主因子' }).svg();
}

/* ============================================================
 * 7.1 §3（block 0）— NVSwitch 非阻塞 crossbar：8-GPU 全互连
 * ============================================================ */
function nvswitchCrossbar() {
  const UID = 'g7b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['gpu', '#e9edf2', '#d9e1ea'], ['sw', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'NVSwitch 非阻塞 crossbar：链路不再按 peer 切死 —— 任意单对可达满注入带宽（HGX H100 8-GPU）', { size: 12.5, color: 'var(--ink-soft)' }));

  // 8 GPU 行（渐变卡）
  const gpus = [];
  for (let i = 0; i < 8; i++) {
    const n = node({ id: `g${i}`, x: 36 + i * 82, y: 52, w: 76, h: 44, role: 'data', title: `GPU${i}`, sub: '18 links', mono: true, titleSize: 11, subSize: 8 });
    nodes.push(n); body.push(n.svg); gpus.push(n);
  }
  for (let i = 1; i <= 6; i++) {
    const cx = 36 + i * 82 + 38;
    body.push(`<line class="dia-edge" x1="${cx}" y1="96" x2="${cx}" y2="166"/>`);
    body.push(arrowHead(cx, 168, 0, 1));
  }

  // 4 颗 NVSwitch + crossbar
  body.push(zone({ x: 36, y: 168, w: 648, h: 118, label: '4 × 第三代 NVSwitch · 非阻塞 crossbar' }));
  for (let i = 0; i < 4; i++) {
    const n = node({ id: `s${i}`, x: 52 + i * 152, y: 204, w: 140, h: 44, role: 'op', title: `NVSwitch${i}`, sub: '64 ports · 3.2 TB/s 双向', mono: true, titleSize: 10.5, subSize: 8 });
    nodes.push(n); body.push(n.svg);
    body.push(`<line class="dia-edge" x1="${122 + i * 152}" y1="248" x2="${122 + i * 152}" y2="262"/>`);
  }
  body.push(`<line class="dia-edge strong" x1="52" y1="262" x2="648" y2="262"/>`);
  body.push(cap(360, 278, '任意输入端口 ↔ 任意输出端口线速接通（每端口至多出现一次）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 高亮单对路径：GPU0 → NVSwitch0 → crossbar → NVSwitch3 → GPU7
  const pIn = 'M 74 96 C 74 140, 122 152, 122 204';
  body.push(`<path class="dia-edge strong" d="${pIn}"/>`);
  body.push(easePulse(pIn, 0, 1.4));
  body.push(arrowHead(122, 204, 0, 1));
  body.push(easePulse('M 122 262 H 578', 0.5, 1.6));
  const pOut = 'M 578 204 C 578 150, 648 140, 648 96';
  body.push(`<path class="dia-edge strong" d="${pOut}"/>`);
  body.push(easePulse(pOut, 1.0, 1.4));
  body.push(arrowHead(648, 96, 0, -1));
  body.push(cap(360, 302, '单对路径：GPU0 → NVSwitch crossbar → GPU7 · 单对峰值 900 GB/s 双向', { size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  // 端口清点 + 128 vs 900 对照
  body.push(cap(36, 324, '端口清点：8×18 = 144 links 占 144 交换端口（4×64 = 256 总，平均 36/chip）；4 chips × 3.2 = 12.8 TB/s 双向容量', { size: 9.5 }));
  body.push(cap(36, 348, '2-GPU 通信单对双向：', { size: 10 }));
  body.push(cap(140, 367, '无 switch', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="150" y="356" width="${128 * 0.55}" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(228, 367, '直连均分 900/7 ≈ 128 GB/s 每对', { mono: true, size: 9.5 }));
  body.push(cap(140, 391, 'NVSwitch', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="150" y="380" width="${900 * 0.55}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(645, 376, 'NVSwitch 单对 900 GB/s —— 7×', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(sealCallout(36, 404, 648, '全对总注入两者相同（7×128 ≈ 900）—— 增益在单对峰值与调度灵活性；「任意对同时各 900」需 6300 注入，超上限不成立'));

  return scene(720, 442, body, { label: 'HGX H100 八 GPU 各 18 links 汇入四颗第三代 NVSwitch 非阻塞 crossbar，单对路径 GPU0 经交换矩阵到 GPU7 峰值 900 GB/s 双向，直连均分每对仅 128' }).svg();
}

/* ============================================================
 * 7.1 §4（afterHeading）— 域聚合恒等式 + GB200 NVL72 域
 * ============================================================ */
function nvlinkDomain() {
  const UID = 'g7c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['data', '#e9edf2', '#d9e1ea'], ['proj', '#f7edde', '#f0e1c8'], ['res', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'NVLink 域聚合带宽：域内全部 GPU 注入带宽之和 —— 不是「任意两卡同时跑满」（命题 1 恒等式）', { size: 12.5, color: 'var(--ink-soft)' }));

  // 恒等式链
  const d1 = node({ id: 'd1', x: 36, y: 52, w: 170, h: 56, role: 'data', title: 'n_GPU 个 GPU', sub: '各带 n_link 条 link', titleSize: 12, subSize: 8.5 });
  const d2 = node({ id: 'd2', x: 250, y: 52, w: 220, h: 56, role: 'proj', title: 'per-GPU 双向', sub: '2·n_link·BW_link（式 2）', mono: true, titleSize: 12, subSize: 8.5 });
  const d3 = node({ id: 'd3', x: 514, y: 52, w: 170, h: 56, role: 'attn', title: 'BW_domain', sub: '域聚合（双向 · 式 4）', mono: true, titleSize: 12, subSize: 8.5 });
  nodes.push(d1, d2, d3); body.push(d1.svg, d2.svg, d3.svg);
  body.push(cap(228, 72, '×', { size: 15, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(492, 72, '=', { size: 15, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge(d1, d2, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'i0', arrow: false }));
  body.push(arrowHead(d2.left[0], d2.left[1], 1, 0));
  body.push(edge(d2, d3, { nodes, pulse: true, dur: 1.3, delay: 0.4, uid: UID, eid: 'i1', arrow: false }));
  body.push(arrowHead(d3.left[0], d3.left[1], 1, 0));

  // 域表
  body.push(cap(36, 130, '域', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(262, 130, 'GPU 数', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(352, 130, 'per-GPU 双向', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(470, 130, '域聚合（双向）', { size: 9, color: 'var(--ink-faint)' }));
  const domains = [
    ['HGX H100/H200 8-GPU', '8', '900 GB/s', '7.2 TB/s', '产品页 + blog'],
    ['HGX B200 8-GPU', '8', '1.8 TB/s', '14.4 TB/s', 'datasheet + brief'],
    ['GB200 NVL72', '72', '1.8 TB/s', '129.6 ≈ 130 TB/s', 'brief Table 2'],
    ['NVLink5 最大域', '576', '1.8 TB/s', '1036.8 TB/s（>1 PB/s）', 'brief + blog'],
  ];
  domains.forEach(([name, ng, per, agg, src], i) => {
    const y = 152 + i * 22;
    body.push(cap(36, y, name, { size: 10 }));
    body.push(cap(262, y, ng, { mono: true, size: 10, anchor: 'middle' }));
    body.push(cap(352, y, per, { mono: true, size: 9.5, anchor: 'middle' }));
    body.push(cap(470, y, agg, { mono: true, size: 10, color: 'var(--seal-deep)', weight: '650' }));
    body.push(cap(640, y, src, { size: 8.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(36, 246, '2×8×18×25 = 7200 GB/s = 7.2 TB/s —— 每条物理 link 恰一个 GPU 端点，按 GPU 求和每 link 恰计一次（无重无漏）', { size: 9.5, color: 'var(--ink-faint)' }));

  // NVL72 机架构图：18 compute trays ↔ 9 switch trays
  body.push(zone({ x: 36, y: 264, w: 280, h: 150, label: '18 compute trays（4 GPU+2 Grace）' }));
  for (let i = 0; i < 18; i++) {
    const y = 288 + i * 7;
    for (let j = 0; j < 4; j++) body.push(`<rect x="${52 + j * 46}" y="${y}" width="44" height="5" rx="1.5" fill="#ecf0f6" stroke="#aebcd2" stroke-width="0.8"/>`);
    for (let k = 0; k < 2; k++) body.push(`<rect x="${236 + k * 30}" y="${y}" width="28" height="5" rx="1.5" fill="#ecf2ec" stroke="#a9bfa9" stroke-width="0.8"/>`);
  }
  body.push(zone({ x: 404, y: 264, w: 280, h: 150, label: '9 switch trays（144 ports/tray）' }));
  for (let i = 0; i < 9; i++) body.push(`<rect x="420" y="${288 + i * 14}" width="248" height="9" rx="2" fill="#f5efe2" stroke="#cbb98d" stroke-width="0.8"/>`);
  [['M 316 292 C 350 292, 370 294, 404 294', 0.3], ['M 316 390 C 350 390, 370 392, 404 392', 0.7], ['M 316 406 C 350 406, 370 408, 404 408', 1.1]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.8));
  });
  body.push(cap(360, 322, '72×18', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(360, 336, '= 1296', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(360, 350, '= 9×144 全连接', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(360, 368, '铜缆互连', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(36, 438, 'NVL72 = 72 Blackwell + 36 Grace · 9 trays × 144 ports × 100 GB/s 双向 = 129.6 ≈ 130 TB/s；液冷机架，跨 tray 仍在域内', { size: 9.5 }));
  body.push(sealCallout(36, 452, 648, '提点：聚合把每字节发送端计一次、接收端计一次；任意单对仍受每 GPU 注入上限约束；跨机经 NIC 不是同一域'));

  return scene(720, 490, body, { label: '域聚合恒等式 GPU 数乘 per-GPU 双向得域聚合，四域 7.2 到 1036.8 TB/s；GB200 NVL72 十八 compute trays 经铜缆连九 switch trays，1296 端口恰好全连接' }).svg();
}

/* ============================================================
 * 7.1 §5（block 1）— 三层互连：NV-HBI / NVLink-C2C / NVLink5
 * ============================================================ */
function threeLayerInterconnect() {
  const UID = 'g7d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['die', '#f7edde', '#f0e1c8'], ['grace', '#ecf2ec', '#dfe9df'], ['data', '#e9edf2', '#d9e1ea'], ['plain', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'B200 一颗芯片身上的三条 chip-to-chip 互连：三层三对象，带宽差一个量级 —— 勿混（见 1.1 §5）', { size: 12.5, color: 'var(--ink-soft)' }));

  // B200 封装内 die-to-die
  body.push(zone({ x: 36, y: 48, w: 430, h: 120, label: 'B200 封装（die-to-die）' }));
  const die0 = node({ id: 'die0', x: 60, y: 88, w: 150, h: 56, role: 'proj', title: 'die 0', sub: 'reticle-limit · 4NP', titleSize: 12.5, subSize: 9 });
  const die1 = node({ id: 'die1', x: 292, y: 88, w: 150, h: 56, role: 'proj', title: 'die 1', sub: 'reticle-limit · 4NP', titleSize: 12.5, subSize: 9 });
  nodes.push(die0, die1); body.push(die0.svg, die1.svg);
  body.push(edge(die0, die1, { nodes, strong: true, pulse: true, dur: 1.6, delay: 0.2, uid: UID, eid: 'hbi', arrow: false }));
  body.push(edge(die1, die0, { nodes, portFrom: die1.left, portTo: die0.right, strong: true, uid: UID, eid: 'hbi2', arrow: false }));
  body.push(arrowHead(die1.left[0], die1.left[1], 1, 0));
  body.push(arrowHead(die0.right[0], die0.right[1], -1, 0));
  body.push(cap(251, 80, 'NV-HBI 10 TB/s', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(251, 132, '（方向未披露）', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(251, 152, '单一致芯片', { size: 9, anchor: 'middle' }));

  // Grace ↔ die0：NVLink-C2C
  const grace = node({ id: 'grace', x: 60, y: 240, w: 150, h: 56, role: 'norm', title: 'Grace CPU', sub: 'GB200：1 Grace + 2 B200', titleSize: 12, subSize: 8.5 });
  nodes.push(grace); body.push(grace.svg);
  const c2c = 'M 135 144 C 135 180, 135 204, 135 240';
  body.push(`<path class="dia-edge strong" d="${c2c}"/>`);
  body.push(easePulse(c2c, 0.8, 1.5));
  body.push(arrowHead(135, 240, 0, 1));
  body.push(arrowHead(135, 144, 0, -1));
  body.push(cap(145, 190, 'NVLink-C2C', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(145, 206, '900 GB/s 双向', { mono: true, size: 9.5 }));
  body.push(cap(145, 222, 'CPU↔GPU · 一致统一内存', { size: 9 }));

  // die1 ↔ 另一颗 B200：NVLink5
  const other = node({ id: 'other', x: 520, y: 88, w: 164, h: 56, role: 'data', title: '另一颗 B200', sub: 'GPU↔GPU · 入 NVLink 域', titleSize: 12, subSize: 8.5 });
  nodes.push(other); body.push(other.svg);
  body.push(edge(die1, other, { nodes, strong: true, pulse: true, dur: 1.6, delay: 1.2, uid: UID, eid: 'nvl', arrow: false }));
  body.push(edge(other, die1, { nodes, portFrom: other.left, portTo: die1.right, strong: true, uid: UID, eid: 'nvl2', arrow: false }));
  body.push(arrowHead(other.left[0], other.left[1], 1, 0));
  body.push(arrowHead(die1.right[0], die1.right[1], -1, 0));
  body.push(cap(493, 80, 'NVLink5', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(493, 94, '1.8 TB/s', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(493, 106, '双向', { size: 8, anchor: 'middle' }));

  // PCIe 对照
  const pcie = node({ id: 'pcie', x: 520, y: 240, w: 164, h: 56, role: 'plain', title: 'PCIe Gen5 x16', sub: '128 GB/s 双向 · 非一致 DMA', titleSize: 11.5, subSize: 8.5 });
  nodes.push(pcie); body.push(pcie.svg);
  body.push(`<path class="dia-edge dash" d="M 602 144 C 602 180, 602 204, 602 240"/>`);
  body.push(arrowHead(602, 240, 0, 1));
  body.push(cap(612, 190, 'GPU↔host CPU', { size: 9 }));
  body.push(cap(612, 206, '对照：NVLink5 的 1/14', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 322, '三层排序：NV-HBI 10 TB/s（方向未披露按原值引）> NVLink5 1.8 TB/s 双向 > C2C 900 GB/s 双向 > PCIe 128 GB/s 双向', { size: 9.5 }));
  body.push(cap(36, 340, 'NV-HBI 高于 HBM 7.7 TB/s：跨 die 访问不先于本地 HBM 成瓶颈；C2C 支持 CHI/CXL，对 PCIe Gen6 PHY 6× 能效', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 352, 648, '坑：「双 die 经 NVLink-C2C 连接」「C2C 10 TB/s」式转述把三层混为一谈 —— die↔die / CPU↔GPU / GPU↔GPU 各连各的对象'));

  return scene(720, 390, body, { label: '三层互连：B200 封装内双 die 经 NV-HBI 10 TB/s 成单一致芯片，Grace 经 NVLink-C2C 900 GB/s 双向一致统一内存，GPU 间经 NVLink5 1.8 TB/s 双向入域，PCIe 128 对照' }).svg();
}

/* ============================================================
 * 7.1 §6（afterHeading）— NVLS：把归约搬进交换芯片
 * ============================================================ */
function nvlsReduction() {
  const UID = 'g7h';
  const body = [];
  body.push(gradDefs(UID, [['send', '#e9edf2', '#d9e1ea'], ['sw', '#c4503f', '#a83228'], ['back', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, 'NVLS：把归约搬进交换芯片 —— 每 rank 发送 M 而非 2(n-1)/n·M，流量比值趋于 2', { size: 12.5, color: 'var(--ink-soft)' }));

  // 机制三步：发送 M → 交换芯片归约 → 回送全和 M
  body.push(gradCard(UID, 'send', 36, 52, 180, 56, '#9fb0c6'));
  body.push(cap(126, 74, '每 GPU 发送 M', { size: 12, anchor: 'middle' }));
  body.push(cap(126, 92, '写入 multicast 组', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'sw', 270, 52, 180, 56, '#a83228'));
  body.push(cap(360, 74, 'NVSwitch 网内归约', { size: 12, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(360, 92, '交换芯片算，不占 SM', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(gradCard(UID, 'back', 504, 52, 180, 56, '#a9bfa9'));
  body.push(cap(594, 74, '回送全和 M', { size: 12, anchor: 'middle' }));
  body.push(cap(594, 92, '每 GPU 接收 M', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  [[216, 270], [450, 504]].forEach(([a, b], i) => {
    body.push(edge([a, 80], [b, 80], { pulse: true, dur: 1.2, delay: i * 0.4, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(b, 80, 1, 0));
  });
  body.push(cap(36, 126, 'ring 要走 2(n-1) 跳、每跳 SM 做 load/reduce/store；NVLS 发送-归约-回送约 2 跳，小消息延迟显著下降、SM 占用下降', { size: 9.5, color: 'var(--ink-faint)' }));

  // 流量与时间对比（n=8, M=1 GB）
  body.push(cap(36, 156, '每 rank 发送量（n=8, M=1 GB）：', { size: 10 }));
  body.push(cap(150, 177, 'ring 1.75 GB', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="166" width="175" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(150, 199, 'NVLS 1 GB', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="188" width="100" height="14" rx="3" fill="url(#${UID}-sw)"/>`);
  body.push(cap(380, 188, '比值 1.75 = 2(n-1)/n；n→∞ 趋于 2', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 228, '带宽项时间（单向有效 370.8 GB/s = 18×20.6，教学推导）：', { size: 10 }));
  body.push(cap(150, 249, 'ring 4.72 ms', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="160" y="238" width="236" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(150, 271, 'NVLS 2.70 ms', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.45" x="160" y="260" width="135" height="14" rx="3" fill="url(#${UID}-sw)"/>`);
  body.push(cap(420, 260, '「up to 2x throughput gain」的流量侧来源', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 300, '可用：第三代 NVSwitch（NVLink4）+ Hopper 及以后；Blackwell SHARP FP8「4X bandwidth efficiency」；IB 交换机版本 SHARP 归 10.2', { size: 9.5 }));
  body.push(sealCallout(36, 314, 648, '「up to」是上界披露非保证值；增益以 GPU 注入带宽为瓶颈，交换侧 multicast 复制流量由非阻塞端口容量承担'));

  return scene(720, 352, body, { label: 'NVLS 网内归约：每 GPU 发送 M 经 NVSwitch 归约后回送全和 M，每 rank 发送从 ring 的 1.75 GB 降到 1 GB，带宽项 4.72 降到 2.70 ms，比值趋于 2' }).svg();
}

/* ============================================================
 * 7.1 §7（afterHeading）— vs PCIe：7× 与 14× 同向相除
 * ============================================================ */
function vsPcie() {
  const UID = 'g7i';
  const body = [];
  body.push(gradDefs(UID, [['pcie', '#eef1f4', '#e2e7ec'], ['nvl4', '#f7edde', '#f0e1c8'], ['nvl5', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'vs PCIe Gen5 x16：7× 与 14× 是同方向相除 —— 跨方向混比会再差 2 倍', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 60, 'PCIe Gen5 x16 = 128 GB/s 双向 = 64 GB/s 单向（Hopper wp p.49 逐字）', { size: 10 }));
  const rows = [
    ['PCIe Gen5 双向', 128, 'pcie', '128', '基准'],
    ['NVLink4 双向', 900, 'nvl4', '900', '900/128 ≈ 7.03 ≈ wp「7x」'],
    ['NVLink5 双向', 1800, 'nvl5', '1800', '1800/128 ≈ 14.06 ≈ brief「over 14X」'],
  ];
  rows.forEach(([lab, v, g, val, note], i) => {
    const y = 84 + i * 30;
    body.push(cap(170, y + 11, lab, { size: 9.5, anchor: 'end' }));
    const fill = g === 'nvl5' ? `url(#${UID}-nvl5)` : g === 'nvl4' ? '#cbb98d' : '#aebcd2';
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="180" y="${y}" width="${v * 0.14}" height="16" rx="3" fill="${fill}"/>`);
    body.push(cap(180 + v * 0.14 + 8, y + 12, val, { mono: true, size: 9.5, weight: '650', color: g === 'nvl5' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(480, y + 12, note, { size: 9, color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 196, '单向比值相同：450/64 ≈ 7.03、900/64 ≈ 14.06 —— 同向相除因子 2 消去；跨方向混比（900 双向 ÷ 64 单向）再差 2 倍', { size: 9.5 }));
  body.push(cap(36, 216, '更早代际：NVLink1 vs PCIe Gen3 x16（32 双向）= 160/32 = 5×；NVLink-C2C vs PCIe Gen5 = 900/128 ≈ 7×', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 240, '功能分工：PCIe = GPU↔host CPU 通道（NIC/NVMe 也挂 PCIe）；NVLink = GPU↔GPU 域内；C2C = CPU↔GPU 一致 —— 分层协作非替代', { size: 9.5 }));
  body.push(sealCallout(36, 254, 648, '比值先统一方向再除：头条对头条随意比、或双向除单向，都会差 2 倍——不是官方比值的算法'));

  return scene(720, 292, body, { label: 'vs PCIe Gen5 x16 128 双向：NVLink4 900 除 128 约 7.03 即 7 倍，NVLink5 1800 除 128 约 14.06 即 14 倍，同向相除因子 2 消去' }).svg();
}

/* ============================================================
 * 7.2 §2（block 0）— HGX 拓扑：ring 一跳映射
 * ============================================================ */
function hgxTopologyRing() {
  const UID = 'g7e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['gpu', '#e9edf2', '#d9e1ea'], ['fab', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, 'HGX H100 8-GPU：144 links 全汇 NVSwitch —— ring 每跳 = GPU→crossbar→GPU；PCIe 另走 root complex（§5）', { size: 12, color: 'var(--ink-soft)' }));

  const gpus = [];
  for (let i = 0; i < 8; i++) {
    const n = node({ id: `g${i}`, x: 36 + i * 82, y: 52, w: 76, h: 40, role: 'data', title: `GPU${i}`, sub: '18 links', mono: true, titleSize: 10.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg); gpus.push(n);
  }
  for (let i = 0; i < 8; i++) {
    if (i === 5 || i === 6) continue;
    const cx = 36 + i * 82 + 38;
    body.push(`<line class="dia-edge" x1="${cx}" y1="92" x2="${cx}" y2="138"/>`);
    body.push(arrowHead(cx, 140, 0, 1));
  }

  body.push(zone({ x: 36, y: 140, w: 648, h: 76 }));
  const fab = node({ id: 'fab', x: 52, y: 170, w: 616, h: 32, role: 'op', title: '非阻塞 crossbar · 任意排列线速接通', mono: true, titleSize: 11 });
  nodes.push(fab); body.push(fab.svg);

  // ring 一跳高亮：GPU5 → crossbar → GPU6
  body.push(`<path class="dia-edge strong" d="M 484 92 V 196"/>`);
  body.push(easePulse('M 484 92 V 196', 0, 1.2));
  body.push(arrowHead(484, 196, 0, 1));
  body.push(easePulse('M 484 196 H 566', 0.4, 1.0));
  body.push(`<path class="dia-edge strong" d="M 566 196 V 96"/>`);
  body.push(easePulse('M 566 196 V 96', 0.8, 1.2));
  body.push(arrowHead(566, 96, 0, -1));
  body.push(cap(525, 128, 'ring 一跳', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(360, 232, '每跳单向 raw 450 / NCCL 模型有效 370.8 GB/s（18×20.6，η = 82.4%；SM100 40.1 → 721.8）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(36, 252, '聚合清点：4 × 第三代 NVSwitch = 256 ports · 12.8 TB/s 双向；每 GPU 18 links 逐颗分布闭源未披露，只做聚合计算', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 274, 'SKU 边界：4-GPU HGX 无 NVSwitch（直连 P2P 均分）；H100 PCIe 版 NVLink = 600 GB/s 双向（bridge）≠ SXM 900', { size: 9.5 }));

  return scene(720, 292, body, { label: 'HGX 八 GPU 全汇 NVSwitch，ring 一跳 GPU5 经 crossbar 到 GPU6 每跳有效 370.8 GB/s；SKU 边界 4-GPU 无 switch、PCIe 版 600 勿混 SXM 900' }).svg();
}

/* ============================================================
 * 7.2 §3（afterHeading）— 每对 P2P 上界 + 方向语义 + 有效折扣
 * ============================================================ */
function p2pPairBound() {
  const UID = 'g7j';
  const body = [];
  body.push(gradDefs(UID, [['direct', '#f7edde', '#f0e1c8'], ['switch', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['cool', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, '单对 P2P 峰值：900 / 450 / 128 三个数各是一个读法 —— 上界由两端注入决定', { size: 12.5, color: 'var(--ink-soft)' }));

  // 两种拓扑面板：左名/右值双栏
  body.push(gradCard(UID, 'direct', 36, 52, 316, 96, '#cbb98d'));
  body.push(cap(52, 76, '直连全互连 · 均分', { size: 11.5, weight: '650' }));
  body.push(cap(52, 96, '18 links 分给 7 个 peer，每对得 1/7', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 116, '总注入仍 900（7×128 ≈ 900）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(336, 80, '≈ 128', { mono: true, size: 16, anchor: 'end', color: 'var(--ink-soft)', weight: '650' }));
  body.push(cap(336, 100, 'GB/s 双向每对', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(cap(336, 118, '900 ÷ 7', { mono: true, size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'switch', 368, 52, 316, 96, '#a9bfa9'));
  body.push(cap(384, 76, 'NVSwitch 非阻塞 · 单对', { size: 11.5, weight: '650' }));
  body.push(cap(384, 96, 'crossbar 接通，占满两端全部 link', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(384, 116, '增益在单对峰值与调度灵活性', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(668, 80, '900', { mono: true, size: 16, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(668, 100, 'GB/s 双向单对', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(cap(668, 118, '= 每 GPU 满注入', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 162, 648, '「任意对同时各跑 900」不成立：7 peer × 900 = 6300 GB/s 注入，超出 900 上限——非阻塞承诺总注入不随对数缩水'));

  // 方向语义
  body.push(cap(36, 210, 'read/write 方向语义：payload 只占一个方向 → 单向拷贝峰值 450 GB/s', { size: 10.5, weight: '650' }));
  body.push(gradCard(UID, 'cool', 36, 222, 316, 60, '#aebcd2', 8));
  body.push(cap(52, 244, 'write：发起方写进目标 HBM', { size: 10 }));
  body.push(cap(52, 264, 'payload 发起方 → 目标 · 单向 450', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'cool', 368, 222, 316, 60, '#aebcd2', 8));
  body.push(cap(384, 244, 'read：发起方读目标 HBM', { size: 10 }));
  body.push(cap(384, 264, '请求去、payload 回 · 同样单向 450', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 300, '双向并发拷贝 = 2 × 450 = 900 GB/s（两方向同时满载）；nvbandwidth 双向报值是每方向、非总和，核对头条须 ×2', { size: 9.5, color: 'var(--ink-faint)' }));

  // 有效折扣
  body.push(cap(36, 328, '有效带宽折扣：raw 是信令上限，通信库扣除协议/编码开销（NCCL SM90 per-link 20.6）', { size: 10.5, weight: '650' }));
  body.push(cap(150, 351, 'raw 25', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="340" width="250" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(150, 373, '模型 20.6', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="362" width="206" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(420, 362, 'η = 20.6/25 = 82.4% → 18×20.6 = 370.8 GB/s 单向', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 398, 'raw 25 与模型 20.6 是两层计算：时间计算用模型值，规格核对用 raw 值；B200 SM100 40.1 → 721.8 GB/s', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 414, body, { label: '每对 P2P 上界：直连均分 128 对 NVSwitch 单对 900，总注入相同；write/read payload 单向 450 双向并发 900；NCCL 模型 per-link 20.6 对 raw 25 效率 82.4% 得 370.8' }).svg();
}

/* ============================================================
 * 7.2 §4（afterHeading）— ring / all-to-all / NVLS 映射 + 时间
 * ============================================================ */
function ringMapping() {
  const UID = 'g7k';
  const body = [];
  body.push(gradDefs(UID, [['gpu', '#e9edf2', '#d9e1ea'], ['sw', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, '集合通信映射到 NVLink 域：ring 每跳是一条 switch 路径；NVLS 把归约搬进交换芯片', { size: 12.5, color: 'var(--ink-soft)' }));

  // 三列通信图：ring / all-to-all / NVLS
  const cols = [
    [144, 'ring 环', '每 rank 发 2(n-1)/n·M'],
    [360, 'all-to-all 完全图', '每 rank 发 (n-1)/n·M'],
    [576, 'NVLS 星型', '每 rank 发 M'],
  ];
  const R = 62;
  const pts = (cx, cy) => Array.from({ length: 8 }, (_, i) => {
    const a = (-90 + i * 45) * Math.PI / 180;
    return [cx + R * Math.cos(a), cy + R * Math.sin(a)];
  });
  cols.forEach(([cx, title, sub], ci) => {
    const cy = 130;
    const P = pts(cx, cy);
    body.push(cap(cx, 56, title, { size: 10.5, anchor: 'middle', weight: '650' }));
    if (ci === 0) {
      for (let i = 0; i < 8; i++) {
        const [x1, y1] = P[i], [x2, y2] = P[(i + 1) % 8];
        body.push(`<line class="dia-edge strong" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"/>`);
      }
      body.push(easePulse(`M ${P[0][0].toFixed(1)} ${P[0][1].toFixed(1)} L ${P[1][0].toFixed(1)} ${P[1][1].toFixed(1)} L ${P[2][0].toFixed(1)} ${P[2][1].toFixed(1)}`, 0, 2.0));
    } else if (ci === 1) {
      for (let i = 0; i < 8; i++) for (let j = i + 1; j < 8; j++) {
        body.push(`<line class="dia-edge" x1="${P[i][0].toFixed(1)}" y1="${P[i][1].toFixed(1)}" x2="${P[j][0].toFixed(1)}" y2="${P[j][1].toFixed(1)}" stroke-opacity="0.35"/>`);
      }
    } else {
      for (let i = 0; i < 8; i++) body.push(`<line class="dia-edge strong" x1="${P[i][0].toFixed(1)}" y1="${P[i][1].toFixed(1)}" x2="${cx}" y2="${cy}" stroke-opacity="0.6"/>`);
      body.push(`<g filter="url(#${UID}-sh)"><rect x="${cx - 30}" y="${cy - 14}" width="60" height="28" rx="7" fill="url(#${UID}-sw)" stroke="#a83228" stroke-width="1"/></g>`);
      body.push(cap(cx, cy + 4, 'NVSwitch', { mono: true, size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
      body.push(easePulse(`M ${P[0][0].toFixed(1)} ${P[0][1].toFixed(1)} L ${cx} ${cy}`, 0.4, 1.6));
    }
    if (ci !== 2) P.forEach(([x, y]) => body.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9" fill="url(#${UID}-gpu)" stroke="#9fb0c6" stroke-width="0.9"/>`));
    else P.forEach(([x, y]) => body.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="9" fill="url(#${UID}-gpu)" stroke="#9fb0c6" stroke-width="0.9"/>`));
    body.push(cap(cx, 212, sub, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(cap(144, 228, '每跳 GPU→crossbar→GPU', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(360, 228, '任意排列线速接通', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(576, 228, '网内归约，不逐 peer P2P', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 时间对比条
  body.push(cap(36, 258, '时间计算（n=8, M=1 GB, β=1/370.8, α=2 μs 教学假设）：带宽项主导', { size: 10.5, weight: '650' }));
  body.push(cap(150, 281, 'ring 带宽项', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="270" width="236" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(404, 281, '4.72 ms', { mono: true, size: 9.5 }));
  body.push(cap(150, 303, 'NVLS 带宽项', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="292" width="135" height="14" rx="3" fill="url(#${UID}-sw)"/>`);
  body.push(cap(303, 303, '2.70 ms（1.75×）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 325, '延迟项', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="160" y="314" width="3" height="14" rx="1.5" fill="#cbb98d"/>`);
  body.push(cap(171, 325, '0.028 ms —— 带宽项是其约 169 倍，大消息牢固带宽主导', { size: 9, color: 'var(--ink-faint)' }));

  // 路径类型
  [['PATH_NVL', 'NVLink 直连，带宽最高', 36], ['PATH_PHB', '经 root complex，受 PCIe/NUMA 约束', 252], ['PATH_PXN', '经中间 GPU 到 NIC，亲和优化', 468]].forEach(([t, s, x], i) => {
    body.push(gradCard(UID, 'warm', x, 344, 204, 34, '#cbb98d', 8));
    body.push(cap(x + 10, 358, t, { mono: true, size: 9, weight: '650' }));
    body.push(cap(x + 10, 372, s, { size: 7.5, color: 'var(--ink-faint)' }));
  });

  return scene(720, 392, body, { label: 'ring 环每跳 GPU 经 crossbar 到 GPU、all-to-all 完全图任意排列线速、NVLS 星型网内归约；n=8 M=1GB 带宽项 ring 4.72 对 NVLS 2.70 ms，延迟项 0.028 带宽主导' }).svg();
}

/* ============================================================
 * 7.2 §5（afterHeading）— PCIe H2D 路径 + NUMA min 瓶颈
 * ============================================================ */
function numaMin() {
  const UID = 'g7l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['host', '#f7edde', '#f0e1c8'], ['rc', '#eef1f4', '#e2e7ec'], ['pcie', '#e9edf2', '#d9e1ea'], ['gpu', '#ecf2ec', '#dfe9df'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'PCIe H2D 路径：带宽取路径各段最小值 —— 跨 socket 多一跳 inter-socket，只剩本地 62.5%', { size: 12.5, color: 'var(--ink-soft)' }));

  // H2D 路径链
  const h1 = node({ id: 'h1', x: 36, y: 52, w: 130, h: 48, role: 'cache', title: 'host DRAM', sub: 'NUMA node 0', titleSize: 11, subSize: 8 });
  const rc = node({ id: 'rc', x: 206, y: 52, w: 190, h: 48, role: 'op', title: 'CPU 内存控制器 / root complex', titleSize: 9.5 });
  const px = node({ id: 'px', x: 436, y: 52, w: 130, h: 48, role: 'proj', title: 'PCIe Gen5 x16', sub: '64 GB/s 单向', mono: true, titleSize: 10.5, subSize: 8 });
  const gd = node({ id: 'gd', x: 606, y: 52, w: 78, h: 48, role: 'data', title: 'GPU', titleSize: 11 });
  nodes.push(h1, rc, px, gd); body.push(h1.svg, rc.svg, px.svg, gd.svg);
  [[h1, rc, 0.2], [rc, px, 0.5], [px, gd, 0.8]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `p${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  // 本地 vs 跨 socket 两面板
  body.push(gradCard(UID, 'ok', 36, 124, 316, 96, '#a9bfa9'));
  body.push(cap(52, 148, '本地 NUMA 绑定', { size: 11.5, weight: '650' }));
  body.push(cap(52, 168, '不经 inter-socket link', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 188, 'host buffer 与 GPU 同 socket', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(336, 152, '64', { mono: true, size: 16, anchor: 'end', color: 'var(--ink-soft)', weight: '650' }));
  body.push(cap(336, 172, 'GB/s 理论上限', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 368, 124, 316, 96, '#cf9d92'));
  body.push(cap(384, 148, '跨 socket（buffer 在另一 NUMA node）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 168, '路径多一跳 inter-socket link', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(384, 188, 'min(64, 40) = 40（40 为教学假设）', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(668, 152, '40', { mono: true, size: 16, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(668, 172, 'GB/s = 本地 62.5%', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));

  body.push(cap(36, 244, 'H2D 密集负载（数据加载、checkpoint 写回）把 host buffer 绑到 GPU 本地 NUMA node：numactl --membind，拓扑查询 nvidia-smi topo -m', { size: 9.5 }));
  body.push(cap(36, 266, '同一 PCIe switch 下的 GPU/NIC 可不经 root complex 直通；ACS 强制 P2P 上行经 root complex、bisection 降（详见 7.3）；NIC 亲和 min(NIC, PCIe)（9.2）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 282, 648, '瓶颈不在 PCIe 本身，在路径上多出来的那一跳 inter-socket —— min 取各段最小值'));

  return scene(720, 320, body, { label: 'PCIe H2D 路径 host DRAM 经 root complex 与 Gen5 x16 到 GPU；本地 NUMA 绑定 64 GB/s，跨 socket min(64,40)=40 只剩 62.5%，瓶颈在多出的 inter-socket 一跳' }).svg();
}

/* ============================================================
 * 7.2 §6（afterHeading）— nvbandwidth 8×8 矩阵读法
 * ============================================================ */
function nvbandwidthMatrix() {
  const UID = 'g7m';
  const body = [];
  body.push(gradDefs(UID, [['diag', '#f7edde', '#f0e1c8'], ['off', '#e9edf2', '#d9e1ea'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'nvbandwidth 8×8 P2P 矩阵：对角线是同卡 HBM，非对角 NVLink ≈ 450×效率 —— 报值先问方向', { size: 12, color: 'var(--ink-soft)' }));

  // 8×8 矩阵热图
  const cell = 22, gap = 3, x0 = 60, y0 = 64;
  for (let i = 0; i < 8; i++) {
    body.push(cap(x0 + i * (cell + gap) + cell / 2, y0 - 8, `G${i}`, { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
    body.push(cap(x0 - 8, y0 + i * (cell + gap) + cell / 2 + 3, `G${i}`, { mono: true, size: 7.5, anchor: 'end', color: 'var(--ink-faint)' }));
    for (let j = 0; j < 8; j++) {
      const diag = i === j;
      const anim = diag ? ` class="sig-diag" style="--i:${(i * 0.12).toFixed(2)}"` : '';
      body.push(`<rect${anim} x="${x0 + j * (cell + gap)}" y="${y0 + i * (cell + gap)}" width="${cell}" height="${cell}" rx="3" fill="url(#${UID}-${diag ? 'diag' : 'off'})" stroke="${diag ? '#cbb98d' : '#9fb0c6'}" stroke-width="0.7"/>`);
    }
  }
  body.push(cap(60, 276, '对角线（暖）= 同卡 HBM 拷贝', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(60, 290, '非对角（冷）= 跨卡 P2P', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右侧三条读法
  const reads = [
    ['对角线 = 同卡 HBM', 'payload M → HBM 读 M + 写 M = 2M', '核对 HBM 峰值须 ×2'],
    ['非对角（NVLink 域内）= P2P', '单向期望 ≈ 450 GB/s × 效率', '教学期望，非实测报告'],
    ['非对角（PCIe 路径）显著更低', '上限 64 GB/s 单向', '再扣协议开销与 NUMA 折扣'],
  ];
  reads.forEach(([t, s1, s2], i) => {
    const y = 64 + i * 72;
    body.push(gradCard(UID, 'cool', 280, y, 404, 62, '#aebcd2', 8));
    body.push(cap(296, y + 20, t, { size: 10.5, weight: '650' }));
    body.push(cap(296, y + 38, s1, { mono: true, size: 9, color: 'var(--ink-soft)' }));
    body.push(cap(296, y + 54, s2, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  body.push(cap(280, 282, 'CE 用 memcpy API、SM 用 kernel；spin kernel + events 排除入队', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(280, 296, '3 采样取中位数；延迟用 pointer chasing 防 prefetch/防 cache', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 306, 648, '坑：单向报值 ≈450×效率 核对头条 900 得「利用率 50%」假象；双向报值是每方向非总和 —— 先统一方向再比'));

  return scene(720, 344, body, { label: 'nvbandwidth 8×8 矩阵：对角暖色同卡 HBM 拷贝核对须乘 2，非对角冷色 NVLink P2P 约 450 乘效率，PCIe 路径更低；报值先问 payload 还是总流量、单向还是双向' }).svg();
}

/* ============================================================
 * 7.2 §7（afterHeading）— 节点内 vs 机间：9× 数量级差
 * ============================================================ */
function nodeVsMachine() {
  const UID = 'g7n';
  const body = [];
  body.push(gradDefs(UID, [['nvl', '#f7edde', '#f0e1c8'], ['nvl5', '#c4503f', '#a83228'], ['nic', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, '节点内 vs 机间：NVLink 单向 450 对 400G NIC 线速 50 —— 9× 数量级差决定放置', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 60, '每 GPU 单向带宽对比（GB/s）：', { size: 10.5, weight: '650' }));
  const per = [
    ['NVLink4 单向', 450, 'nvl', '450', '9× NIC'],
    ['B200 NVLink5 单向', 900, 'nvl5', '900', '18× NIC'],
    ['400G NIC 线速', 50, 'nic', '50', '400 ÷ 8'],
  ];
  per.forEach(([lab, v, g, val, note], i) => {
    const y = 76 + i * 28;
    body.push(cap(170, y + 11, lab, { size: 9.5, anchor: 'end' }));
    const fill = g === 'nvl5' ? `url(#${UID}-nvl5)` : g === 'nvl' ? '#cbb98d' : '#aebcd2';
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="180" y="${y}" width="${v * 0.5}" height="16" rx="3" fill="${fill}"/>`);
    body.push(cap(180 + v * 0.5 + 8, y + 12, val, { mono: true, size: 9.5, weight: '650' }));
    body.push(cap(180 + v * 0.5 + 48, y + 12, note, { size: 9, color: g === 'nic' ? 'var(--ink-faint)' : 'var(--seal-deep)' }));
  });

  body.push(cap(36, 178, '节点聚合对比（rail-optimized 每 GPU 一张 NIC，单向 GB/s）：', { size: 10.5, weight: '650' }));
  const agg = [
    ['节点内 NVLink 注入 8×450', 3600, 'nvl', '3600'],
    ['节点出口 8 NIC × 50', 400, 'nic', '400'],
  ];
  agg.forEach(([lab, v, g, val], i) => {
    const y = 194 + i * 28;
    body.push(cap(170, y + 11, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.4 + i * 0.2).toFixed(2)}" x="180" y="${y}" width="${v * 0.1}" height="16" rx="3" fill="${g === 'nvl' ? '#cbb98d' : '#aebcd2'}"/>`);
    body.push(cap(180 + v * 0.1 + 8, y + 12, val, { mono: true, size: 9.5, weight: '650' }));
  });
  body.push(cap(668, 205, '比值仍 9×', { size: 10, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));

  body.push(cap(36, 262, '域聚合（双向）7.2 TB/s 折单向 3.6 TB/s = 3600 GB/s，与节点注入逐数闭合（方向先统一再比）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 276, 648, '高频集合（TP 逐层 all-reduce）留 NVLink 域内；DP/PP 跨机按 rail 与分层 ring 组织；NVL72 把域边界推到 72 GPU'));

  return scene(720, 314, body, { label: '节点内对机间：每 GPU NVLink4 单向 450 对 NIC 50 为 9 倍、B200 900 为 18 倍；节点注入 3600 对出口 400 仍 9 倍，高频集合留域内' }).svg();
}

/* ============================================================
 * 7.3 §2（afterHeading）— GPUDirect 家族四成员
 * ============================================================ */
function gpudirectFamily() {
  const UID = 'g7o';
  const body = [];
  body.push(gradDefs(UID, [['p2p', '#c4503f', '#a83228'], ['rdma', '#e9edf2', '#d9e1ea'], ['storage', '#f7edde', '#f0e1c8'], ['video', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'GPUDirect 四成员：按直连路径的两端区分 —— 都消掉中间拷贝', { size: 12.5, color: 'var(--ink-soft)' }));

  const members = [
    ['p2p', 'P2P', 'GPU ↔ GPU', 'PCIe / NVLink', '消 host bounce buffer', '本章 §3–5', true],
    ['rdma', 'RDMA', 'NIC ↔ GPU HBM', 'PCIe', '消 CPU 与缓冲拷贝', '9.2', false],
    ['storage', 'Storage', 'NVMe ↔ GPU HBM', 'PCIe / NVMe-oF', '消 CPU 内存 bounce', '本章 §6', false],
    ['video', 'Video', '帧采集设备 ↔ HBM', '仅 Windows', '消帧传输中间环节', '本书不展开', false],
  ];
  members.forEach(([g, name, ends, via, elim, owner, hot], i) => {
    const x = 36 + i * 168;
    body.push(gradCard(UID, g, x, 52, 156, 128, hot ? '#a83228' : g === 'storage' ? '#cbb98d' : '#aebcd2'));
    const tc = hot ? 'var(--paper-raised)' : 'var(--ink)';
    const sc = hot ? 'var(--paper-raised)' : 'var(--ink-faint)';
    body.push(cap(x + 78, 78, name, { size: 14, anchor: 'middle', weight: '650', color: tc }));
    body.push(cap(x + 78, 100, ends, { size: 9.5, anchor: 'middle', color: tc }));
    body.push(cap(x + 78, 116, via, { mono: true, size: 8, anchor: 'middle', color: sc }));
    body.push(cap(x + 78, 138, elim, { size: 8.5, anchor: 'middle', color: sc }));
    body.push(cap(x + 78, 162, owner, { size: 9, anchor: 'middle', color: tc, weight: '650' }));
  });

  body.push(cap(36, 204, 'P2P = GPU 之间不经 host 内存中转、直接经 PCIe/NVLink 的拷贝与 load/store；CUDA Driver 原生支持', { size: 10 }));
  body.push(cap(36, 226, '两个层次：bulk 拷贝（copy engine 搬整块，cudaMemcpyPeer 族）vs fine-grained 访问（kernel 直接解引用 peer 指针）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 242, 648, 'API 名不保证路径：peer access 未启用时 cudaMemcpyPeer 仍经 host 中转 —— 是不是 P2P 由启用状态与拓扑决定'));

  return scene(720, 280, body, { label: 'GPUDirect 四成员 P2P GPU 对 GPU、RDMA NIC 对 HBM、Storage NVMe 对 HBM、Video 帧设备仅 Windows，各消掉中间拷贝；P2P 不经 host 中转 CUDA Driver 原生' }).svg();
}

/* ============================================================
 * 7.3 §3（block 0）— peer access 地址映射：同一指针两卡通用
 * ============================================================ */
function peerAddressMapping() {
  const UID = 'g7f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['va', '#f7edde', '#f0e1c8'], ['kn', '#e9edf2', '#d9e1ea'], ['hbm', '#ecf2ec', '#dfe9df'], ['plain', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'Peer access 地址映射：启用后 peer 分配映射进本设备地址空间 —— 同一指针值，两卡通用（UVA）', { size: 12, color: 'var(--ink-soft)' }));

  // 启用前
  body.push(cap(36, 66, '启用前：', { size: 10.5, weight: '650' }));
  const b0 = node({ id: 'b0', x: 110, y: 48, w: 200, h: 36, role: 'plain', title: 'GPU0 kernel 解引用 p1', titleSize: 10.5 });
  const b1 = node({ id: 'b1', x: 380, y: 48, w: 250, h: 36, role: 'plain', title: '无效：p1 不在 GPU0 地址空间', titleSize: 10.5 });
  nodes.push(b0, b1); body.push(b0.svg, b1.svg);
  body.push(`<path class="dia-edge dash" d="M 310 66 H 380"/>`);
  body.push(cap(345, 60, '✗', { size: 13, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 启用后：GPU0 虚拟地址空间 ↔ GPU1 HBM
  body.push(zone({ x: 36, y: 110, w: 300, h: 170, label: 'GPU0（当前设备）' }));
  const va = node({ id: 'va', x: 52, y: 140, w: 268, h: 44, role: 'proj', title: '虚拟地址空间（UVA）', sub: 'p1 → 映射到 GPU1 物理页', titleSize: 11, subSize: 8.5 });
  const kn = node({ id: 'kn', x: 52, y: 210, w: 268, h: 44, role: 'attn', title: 'GPU0 kernel', sub: 'load/store/atomic 解引用 p1', titleSize: 11, subSize: 8.5 });
  nodes.push(va, kn); body.push(va.svg, kn.svg);
  body.push(`<path class="dia-edge" d="M 186 210 V 184"/>`);
  body.push(easePulse('M 186 210 V 184', 0.2, 1.2));
  body.push(arrowHead(186, 184, 0, -1));
  body.push(cap(196, 202, '解引用 p1', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(zone({ x: 420, y: 110, w: 264, h: 170, label: 'GPU1（peer 设备）' }));
  const hbm = node({ id: 'hbm', x: 436, y: 140, w: 232, h: 44, role: 'cache', title: 'HBM 物理页', sub: 'p1 所指的物理数据', titleSize: 11, subSize: 8.5 });
  nodes.push(hbm); body.push(hbm.svg);

  body.push(edge(va, hbm, { nodes, strong: true, pulse: true, dur: 1.6, delay: 0.6, uid: UID, eid: 'map', arrow: false }));
  body.push(arrowHead(hbm.left[0], hbm.left[1], 1, 0));
  body.push(cap(378, 152, '映射', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(378, 178, 'peer access', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));

  const tx = 'M 320 232 H 552 V 184';
  body.push(`<path class="dia-edge strong" d="${tx}"/>`);
  body.push(easePulse(tx, 1.2, 1.8));
  body.push(arrowHead(552, 184, 0, -1));
  body.push(cap(436, 250, 'load/store → NVLink/PCIe 事务 → GPU1 HBM', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 302, '启用三步：cudaDeviceCanAccessPeer（查可行）→ cudaDeviceEnablePeerAccess（单向，双向各一次）→ 拷贝/解引用', { size: 9.5 }));
  body.push(cap(36, 320, '全局生效：对 peer 全部先前与后续分配生效，开销随 peer 数乘性涨 → 改用 VMM API 按需显式分配 peer-accessible 区域', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 338, '8-peer 上限：非 NVSwitch 系统每设备 ≤8 peer 连接 → 全互连 n−1 ≤ 8 即 n ≤ 9；NVSwitch 系统不受此限', { size: 9.5 }));
  body.push(sealCallout(36, 352, 648, '一致性 scope：跨卡同步用 thread_scope_system；peer atomic 仅在单个 GPU 访问该对象时保证原子性'));

  return scene(720, 390, body, { label: 'peer access 地址映射：启用前 GPU0 解引用 p1 无效，启用后 GPU0 虚拟地址空间映射到 GPU1 HBM 物理页，kernel load store 经 NVLink 事务到达，同一指针两卡通用' }).svg();
}

/* ============================================================
 * 7.3 §4（block 1）— P2P vs bounce buffer：省两跳的带宽计算
 * ============================================================ */
function p2pVsBounce() {
  const UID = 'g7g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['hbm', '#ecf2ec', '#dfe9df'], ['host', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['soft', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, 'P2P vs host bounce：同一条 cudaMemcpyPeer，路径决定 14 倍差 —— API 名不保证路径', { size: 12.5, color: 'var(--ink-soft)' }));

  // bounce 路径
  body.push(cap(36, 60, 'bounce 路径（peer access 未启用 / 不可行）：串行两跳', { size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  const a1 = node({ id: 'a1', x: 36, y: 72, w: 130, h: 48, role: 'cache', title: 'GPU A HBM', sub: '读 M', titleSize: 11, subSize: 8.5 });
  const hb = node({ id: 'hb', x: 268, y: 72, w: 170, h: 48, role: 'data', title: 'host DRAM buffer', sub: '写 M + 读 M = 2M', titleSize: 11, subSize: 8.5 });
  const b1 = node({ id: 'b1', x: 540, y: 72, w: 144, h: 48, role: 'cache', title: 'GPU B HBM', sub: '写 M', titleSize: 11, subSize: 8.5 });
  nodes.push(a1, hb, b1); body.push(a1.svg, hb.svg, b1.svg);
  body.push(edge(a1, hb, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'd2h', arrow: false }));
  body.push(arrowHead(hb.left[0], hb.left[1], 1, 0));
  body.push(cap(202, 86, 'D2H · PCIe 跳 1', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge(hb, b1, { nodes, pulse: true, dur: 1.4, delay: 0.5, uid: UID, eid: 'h2d', arrow: false }));
  body.push(arrowHead(b1.left[0], b1.left[1], 1, 0));
  body.push(cap(489, 86, 'H2D · PCIe 跳 2', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(36, 138, 'CPU/copy engine 参与中转 · host DRAM 流量 2M · 串行端到端 = 半谐波均值 (1/BW₁ + 1/BW₂)⁻¹', { size: 9.5, color: 'var(--ink-faint)' }));

  // P2P 路径
  body.push(cap(36, 164, 'P2P 路径（启用，NVLink 域内）：单跳', { size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  const a2 = node({ id: 'a2', x: 36, y: 176, w: 130, h: 48, role: 'cache', title: 'GPU A HBM', sub: '读 M', titleSize: 11, subSize: 8.5 });
  const b2 = node({ id: 'b2', x: 540, y: 176, w: 144, h: 48, role: 'cache', title: 'GPU B HBM', sub: '写 M', titleSize: 11, subSize: 8.5 });
  nodes.push(a2, b2); body.push(a2.svg, b2.svg);
  body.push(edge(a2, b2, { nodes, strong: true, pulse: true, dur: 1.6, delay: 1.0, uid: UID, eid: 'p2p', arrow: false }));
  body.push(arrowHead(b2.left[0], b2.left[1], 1, 0));
  body.push(cap(353, 188, 'NVLink 单跳 M · 450 GB/s 单向', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(353, 218, 'host DRAM 流量 = 0 · 省 D2H + H2D 两跳', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 时间对比条
  body.push(cap(36, 250, 'M = 1 GB 时间对比（raw 峰值）：', { size: 10.5, weight: '650' }));
  const rows = [
    ['bounce 串行 32 GB/s', 31.25, 'soft', '31.25 ms'],
    ['bounce 流水 64 GB/s', 15.625, 'host', '15.625 ms'],
    ['NVLink P2P 450 GB/s', 2.22, 'seal', '2.22 ms · 对串行 14.06× / 对流水 7.03×'],
  ];
  rows.forEach(([lab, t, g, val], i) => {
    const y = 262 + i * 24;
    body.push(cap(170, y + 11, lab, { size: 9.5, anchor: 'end' }));
    const fill = g === 'seal' ? `url(#${UID}-seal)` : g === 'host' ? '#cbb98d' : '#aebcd2';
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="180" y="${y}" width="${t * 13}" height="14" rx="3" fill="${fill}"/>`);
    body.push(cap(180 + t * 13 + 8, y + 11, val, { mono: true, size: 9.5, color: g === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(cap(36, 348, '增益两层：路径增益（NVLink 换 PCIe 450/64 ≈ 7×）× 跳数增益（单跳换两跳，串行 2×）= 14.06×', { size: 10, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 366, 'PCIe P2P（同 root complex、ACS 关）64 GB/s → 15.625 ms：只拿跳数增益 2×，与流水 bounce 稳态持平', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 380, 648, '坑：API 报值 ≠ 必然 P2P —— 未启用 / IOMMU 挡经 host（~32 GB/s），ACS 开绕行 root complex；nvbandwidth 核对路径'));

  return scene(720, 418, body, { label: 'bounce 路径 GPU A 经 D2H 到 host DRAM 再 H2D 到 GPU B，host 流量 2M 串行 31.25 ms；P2P 单跳 NVLink 450 GB/s 2.22 ms，host 零流量，快 14.06 倍' }).svg();
}

/* ============================================================
 * 7.3 §5（afterHeading）— PCIe P2P 三道门
 * ============================================================ */
function pcieThreeGates() {
  const UID = 'g7p';
  const body = [];
  body.push(gradDefs(UID, [['topo', '#f7edde', '#f0e1c8'], ['iommu', '#f8ebe6', '#f1d8cf'], ['acs', '#f4f0e3', '#ece4d0'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'PCIe P2P 三道门：拓扑门挡路径、IOMMU 门挡正确性、ACS 门挡性能', { size: 12.5, color: 'var(--ink-soft)' }));

  const gates = [
    ['topo', '① 拓扑门', '同上游 root complex', '跨 root complex（跨 socket）', '无直通，退化 host 中转', '或 inter-socket 路径', '#cbb98d', false],
    ['iommu', '② IOMMU 门', 'Linux bare-metal 必须关', '后果：静默数据损坏', '不是变慢、不是报错', 'VM VFIO / Windows 例外', '#cf9d92', true],
    ['acs', '③ ACS 门', '强制 P2P 上行 root complex', '直通变绕行', 'bisection 带宽下降', '性能问题，非正确性', '#c6c0af', false],
  ];
  gates.forEach(([g, name, l1, l2, l3, l4, stroke, hot], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, g, x, 52, 204, 128, stroke));
    body.push(cap(x + 16, 76, name, { size: 12, weight: '650', color: hot ? 'var(--seal-deep)' : 'var(--ink)' }));
    body.push(cap(x + 16, 98, l1, { size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(x + 16, 118, l2, { size: 9, color: 'var(--ink-faint)' }));
    body.push(cap(x + 16, 136, l3, { size: 9, color: 'var(--ink-faint)' }));
    body.push(cap(x + 16, 156, l4, { size: 9, color: 'var(--ink-faint)' }));
  });

  // 判定表
  body.push(cap(36, 206, '配置', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(300, 206, '可行性', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(430, 206, '实际路径', { size: 9, color: 'var(--ink-faint)' }));
  const table = [
    ['bare-metal + IOMMU 开', '不支持（静默损坏）', '须关 IOMMU 方可 P2P', true],
    ['IOMMU 关 + ACS 开', '可行但绕行', '经 root complex，bisection 降', false],
    ['IOMMU 关 + ACS 关 + 同 RC', '直通', 'switch 本地 / RC 内交换', false],
    ['跨 root complex（跨 socket）', '无直通 P2P', 'host 中转或 inter-socket', false],
    ['VM passthrough（VFIO）', '支持', 'IOMMU 开为合法配置', false],
  ];
  table.forEach(([cfg, feas, path, hot], i) => {
    const y = 226 + i * 20;
    body.push(cap(36, y, cfg, { size: 9 }));
    body.push(cap(300, y, feas, { size: 9, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: hot ? '650' : undefined }));
    body.push(cap(430, y, path, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  body.push(sealCallout(36, 330, 648, '坑：把 IOMMU 当性能问题 —— bare-metal 开 IOMMU 跑 PCIe P2P 会静默损坏数据且无报错；关 IOMMU 或改 VM passthrough'));

  return scene(720, 368, body, { label: 'PCIe P2P 三道门：拓扑门要求同 root complex，IOMMU 门 bare-metal 必须关否则静默损坏，ACS 门强制绕行降 bisection；判定表五行配置对应可行性与实际路径' }).svg();
}

/* ============================================================
 * 7.3 §6（afterHeading）— GDS：NVMe 直连 HBM
 * ============================================================ */
function gdsDirect() {
  const UID = 'g7q';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['nvme', '#f7edde', '#f0e1c8'], ['host', '#e9edf2', '#d9e1ea'], ['hbm', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'GPUDirect Storage：NVMe 直连 HBM 摘掉 host bounce —— 带宽增益有限，主战场在多卡聚合与 CPU 卸载', { size: 12, color: 'var(--ink-soft)' }));

  // 传统 bounce 路径
  body.push(cap(36, 58, '传统路径：两跳 · host DRAM 流量 2M · CPU 参与', { size: 10, color: 'var(--seal-deep)', weight: '650' }));
  const n1 = node({ id: 'n1', x: 36, y: 70, w: 130, h: 44, role: 'proj', title: 'NVMe SSD', titleSize: 11 });
  const h1 = node({ id: 'h1', x: 268, y: 70, w: 170, h: 44, role: 'data', title: 'host DRAM', sub: 'page cache / bounce', titleSize: 11, subSize: 8 });
  const g1 = node({ id: 'g1', x: 540, y: 70, w: 144, h: 44, role: 'cache', title: 'GPU HBM', titleSize: 11 });
  nodes.push(n1, h1, g1); body.push(n1.svg, h1.svg, g1.svg);
  body.push(edge(n1, h1, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'b1', arrow: false }));
  body.push(arrowHead(h1.left[0], h1.left[1], 1, 0));
  body.push(edge(h1, g1, { nodes, pulse: true, dur: 1.4, delay: 0.5, uid: UID, eid: 'b2', arrow: false }));
  body.push(arrowHead(g1.left[0], g1.left[1], 1, 0));

  // GDS 直路
  body.push(cap(36, 140, 'GDS 直路：单跳 · host 零流量 · CPU 卸载（存储侧 DMA 引擎直搬）', { size: 10, color: 'var(--seal-deep)', weight: '650' }));
  const n2 = node({ id: 'n2', x: 36, y: 152, w: 130, h: 44, role: 'proj', title: 'NVMe SSD', titleSize: 11 });
  const g2 = node({ id: 'g2', x: 540, y: 152, w: 144, h: 44, role: 'cache', title: 'GPU HBM', titleSize: 11 });
  nodes.push(n2, g2); body.push(n2.svg, g2.svg);
  body.push(edge(n2, g2, { nodes, strong: true, pulse: true, dur: 1.6, delay: 1.0, uid: UID, eid: 'direct', arrow: false }));
  body.push(arrowHead(g2.left[0], g2.left[1], 1, 0));
  body.push(cap(353, 166, 'DMA 直路 · min(NVMe, PCIe)', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 带宽对比
  body.push(cap(36, 222, '带宽与耗时（教学假设：Gen5 x4 NVMe 14 GB/s，GPU 侧 Gen5 x16 = 64 GB/s，M = 1 GB）：', { size: 10 }));
  body.push(cap(150, 245, 'GDS 直路 14', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="234" width="140" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(308, 245, '71.43 ms', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 267, 'bounce 串行 11.49', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="256" width="115" height="14" rx="3" fill="#aebcd2"/>`);
  body.push(cap(283, 267, '87.05 ms · 增益仅 1.22×（NVMe 本就是瓶颈）', { mono: true, size: 9, color: 'var(--ink-faint)' }));

  // 两处结构性收益
  body.push(gradCard(UID, 'hbm', 36, 288, 316, 40, '#a9bfa9', 8));
  body.push(cap(52, 304, 'host 流量摘掉', { size: 10, weight: '650' }));
  body.push(cap(52, 320, '多卡并发读不再争抢 host 内存带宽', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'nvme', 368, 288, 316, 40, '#cbb98d', 8));
  body.push(cap(384, 304, 'CPU 卸载', { size: 10, weight: '650' }));
  body.push(cap(384, 320, '让出 CPU 给数据预处理', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 340, 648, 'cuFileRead 与 null stream kernel 无排序语义 —— 须显式 stream/event 同步，或用带 stream 参数的 async 变体'));

  return scene(720, 378, body, { label: 'GDS 传统路径 NVMe 经 host DRAM 两跳到 GPU HBM 流量 2M，直路单跳 DMA host 零流量；教学假设 14 对 bounce 11.49 GB/s 增益 1.22 倍，主战场在多卡聚合与 CPU 卸载' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/01-nvlink-nvswitch-architecture',
    afterHeading: /^## 2\. /,
    title: 'NVLink 五代乘法链：18×25 = 450 单向 → ×2 = 900 双向头条',
    svg: nvlinkGenerations,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/01-nvlink-nvswitch-architecture',
    replacesBlock: 0,
    title: 'NVSwitch 非阻塞 crossbar：8-GPU 全互连，单对 900 对直连均分 128',
    svg: nvswitchCrossbar,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/01-nvlink-nvswitch-architecture',
    afterHeading: /^## 4\. /,
    title: 'NVLink 域聚合恒等式 + GB200 NVL72：7.2 / 14.4 / 130 TB/s',
    svg: nvlinkDomain,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/01-nvlink-nvswitch-architecture',
    replacesBlock: 1,
    title: '三层互连勿混：NV-HBI 10 TB/s / C2C 900 双向 / NVLink5 1.8 双向',
    svg: threeLayerInterconnect,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/01-nvlink-nvswitch-architecture',
    afterHeading: /^## 6\. /,
    title: 'NVLS 网内归约：每 rank 发送 M，流量比值 →2（4.72 → 2.70 ms）',
    svg: nvlsReduction,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/01-nvlink-nvswitch-architecture',
    afterHeading: /^## 7\. /,
    title: 'vs PCIe Gen5：7× / 14× 同向相除（900/128、1800/128）',
    svg: vsPcie,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/02-node-topology-bandwidth',
    replacesBlock: 0,
    title: 'HGX 拓扑：ring 每跳 = GPU→NVSwitch→GPU（有效 370.8 GB/s）',
    svg: hgxTopologyRing,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/02-node-topology-bandwidth',
    afterHeading: /^## 3\. /,
    title: '每对 P2P 上界：直连 128 / switch 900 / 单向 450；有效折扣 82.4%',
    svg: p2pPairBound,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/02-node-topology-bandwidth',
    afterHeading: /^## 4\. /,
    title: 'ring / all-to-all / NVLS 映射：带宽项 4.72 → 2.70 ms（带宽主导）',
    svg: ringMapping,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/02-node-topology-bandwidth',
    afterHeading: /^## 5\. /,
    title: 'PCIe H2D + NUMA min：本地 64 / 跨 socket 40 GB/s（62.5%）',
    svg: numaMin,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/02-node-topology-bandwidth',
    afterHeading: /^## 6\. /,
    title: 'nvbandwidth 8×8 矩阵：对角同卡 HBM ×2，非对角 NVLink ≈450×效率',
    svg: nvbandwidthMatrix,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/02-node-topology-bandwidth',
    afterHeading: /^## 7\. /,
    title: '节点内 vs 机间：450 / 50 = 9×（B200 18×），高频集合留域内',
    svg: nodeVsMachine,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/03-gpudirect-p2p',
    afterHeading: /^## 2\. /,
    title: 'GPUDirect 四成员：P2P / RDMA / Storage / Video，按直连两端区分',
    svg: gpudirectFamily,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/03-gpudirect-p2p',
    replacesBlock: 0,
    title: 'Peer access 地址映射：UVA 同一指针两卡通用（8-peer 上限 n≤9）',
    svg: peerAddressMapping,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/03-gpudirect-p2p',
    replacesBlock: 1,
    title: 'P2P vs bounce：单跳 2.22 ms 对串行两跳 31.25 ms（14.06×）',
    svg: p2pVsBounce,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/03-gpudirect-p2p',
    afterHeading: /^## 5\. /,
    title: 'PCIe P2P 三道门：拓扑 / IOMMU（静默损坏）/ ACS（降 bisection）',
    svg: pcieThreeGates,
  },
  {
    dim: 'gpu',
    slug: '07-nvlink-nvswitch/03-gpudirect-p2p',
    afterHeading: /^## 6\. /,
    title: 'GDS：NVMe→HBM 直路 min(14,64)，增益 1.22×，主战场多卡聚合 + CPU 卸载',
    svg: gdsDirect,
  },
];