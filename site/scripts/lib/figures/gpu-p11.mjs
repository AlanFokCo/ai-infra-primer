// gpu P11（11-system-integration）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉基准 gpu-p02.mjs（渐变卡 + 软阴影 + 左名右值 + sig-bar + 缓动脉冲 + 设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；只用 dia-pulse（reduced-motion CSS 隐藏 → 静态终态）。
// 内容硬规则（图须晚于章 fix）：
//   11.2 gap/wall = 33.3%（busy 3960 / wall 5934 / duty 0.667 / graph 1.50×）；roofline latency 点标 D（非 C，避并发符号 C）；
//   B200 SM = 148 [B] 微基准值（官方 datasheet 不印）；MIG L2 随 memory slice 方向，H100 1g.20gb L2=1/8 例外 vs B200 1g.45gb 2/8；
//   XID 74 Blackwell 不适用 → 149 NETIR；ECC row remap 512 = 8× legacy 64；thermal HW slowdown ÷2 → compute-bound 上界 ÷2（memory-bound 不变）；
//   NVLink 18 link 断 1 → 425/450 = 94.4%；PCIe H2D = min(64,40) = 40（62.5%）；域聚合 7.2/14.4/130 TB/s。
// census：11.1 block0 形态层级 / block1 PCIe NUMA 拓扑 / block2 MIG 切片几何；签名 §3 域边界 / §4 供电散热 / §7 vGPU / §8 选型 TCO；
//         11.2 block0 nsys timeline / block1 三区判定 / block2 调优决策树 / block3 achieved roofline；签名 §3 五面板 / §7 开销 / §8 通信基准 / §9 DCGM；
//         11.3 block0 故障链 / block1 XID 树 / block2 健康四层；签名 §3 ECC / §5.2 thermal / §6 链路 / §8 预防维护。

import { scene, node, edge, zone, cap as kitCap, bars, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

// 渐变 defs + 软阴影（沿 gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 设计化 callout（取代密集 monospace dump）：seal-wash 底 + 朱砂字
const callout = (x, y, w, text, { h = 26, size = 10 } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size, color: 'var(--seal-deep)' });

// 左名 / 右值双栏扫读行
const dualRow = (UID, g, x, y, w, h, stroke, name, sub, val, valSub, hot = false) => {
  let s = gradCard(UID, g, x, y, w, h, stroke);
  s += `<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13">${name}</text>`;
  if (sub) s += `<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="9.5">${sub}</text>`;
  s += `<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="12" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${val}</text>`;
  if (valSub) s += `<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9">${valSub}</text>`;
  return s;
};

/* ============================================================
 * 11.1 §2（block 0）— 形态层级：HGX 基板 → DGX 整机 → NVL72 机架
 * ============================================================ */
function serverForms() {
  const UID = 'g11a';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['mid', '#f4f0e3', '#ece4d0'], ['cool', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '三种形态：基板 → 整机 → 机架 —— NVLink 域 8 → 8 → 72 卡，铭牌功率 10.2 → 14.3 → ≈120 kW', { size: 12.5, color: 'var(--ink-soft)' }));

  // 三形态渐变卡（暖→冷递进，NVL72 朱砂强调代价）
  const forms = [
    [36, 'warm', '#cbb98d', 'HGX 基板', '交给 OEM 装整机', ['8×SXM GPU + NVSwitch 板上互连', 'H100：4 颗 / B200：2 颗', '无 CPU / 主机内存', 'host 侧是 OEM 设计自由度']],
    [258, 'mid', '#c6c0af', 'DGX 整机', 'NVIDIA 自有品牌', ['H100：8U / 10.2 kW / 风冷', 'B200：10U / 14.3 kW / 风冷', '+ 2 Xeon + 2 TB + 8 CX7', 'NVLink 域 = 8 卡（机箱内）']],
    [480, 'cool', '#9fb0c6', 'GB200 NVL72', '机架超节点 · 液冷', ['18 compute tray = 72 GPU', '+ 36 Grace · 9 switch tray', '8 power shelf · 铜缆背板', 'NVLink 域 = 72 卡']],
  ];
  forms.forEach(([x, g, stroke, name, sub, lines]) => {
    body.push(gradCard(UID, g, x, 52, 204, 176, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="76" font-size="14">${name}</text>`);
    body.push(`<text class="dia-sub" x="${x + 16}" y="94" font-size="9.5">${sub}</text>`);
    lines.forEach((t, i) => body.push(cap(x + 16, 120 + i * 24, t, { size: 9, color: i === 3 ? 'var(--seal-deep)' : 'var(--ink-soft)' })));
  });
  // 递进箭头 + 缓动脉冲
  [['M 240 140 H 258', 0], ['M 462 140 H 480', 0.4]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.2));
  });
  body.push(arrowHead(258, 140, 1, 0)); body.push(arrowHead(480, 140, 1, 0));
  body.push(cap(249, 244, '+ CPU/内存/NIC/电源/机箱', { size: 8, anchor: 'middle' }));
  body.push(cap(471, 244, 'switch tray 把域扩到机架级', { size: 8, anchor: 'middle' }));

  // 域聚合生长条
  body.push(cap(36, 270, 'NVLink 域聚合（双向总和）—— GPU 数 9×，域聚合 18×（NVL72 对 H100）', { size: 10.5 }));
  const dom = [['DGX H100（8 卡）', 7.2, '7.2 TB/s', false], ['DGX B200（8 卡）', 14.4, '14.4 TB/s', false], ['NVL72（72 卡）', 129.6, '130 TB/s（129.6）', true]];
  dom.forEach(([lab, v, val, hot], i) => {
    const y = 282 + i * 24;
    body.push(cap(176, y + 11, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="186" y="${y}" width="${v * 3}" height="15" rx="3" fill="${hot ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(186 + v * 3 + 8, y + 12, val, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: hot ? '650' : undefined }));
  });

  body.push(cap(36, 372, 'GPU-only TDP ≠ 铭牌：5.6/10.2 = 54.9% · 8/14.3 = 55.9% · 86.4/120 = 72% —— 供电散热设计一律取铭牌', { size: 10 }));
  body.push(cap(36, 390, '每 GPU 系统级功率：H100 1.275 / B200 1.7875 / NVL72 1.667 kW —— 机架摊薄基础设施，每 GPU 反低于 B200', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(callout(36, 402, 648, '液冷是物理必然：水/空气体积热容差 ≈3483 倍；120 kW @15 K 需风 6.67 m³/s（≈14100 CFM）vs 水 1.9 L/s', { size: 9.5 }));
  body.push(cap(36, 446, '跨机箱同机架 ≠ 同域：流量下 NIC 走 RDMA（节点出口 8×CX7 = 400 GB/s 单向）；TP/EP > 8 → NVL72 或跨机', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 462, body, { label: '服务器三形态递进：HGX 基板八 SXM GPU 加 NVSwitch 无 CPU 交给 OEM，DGX 整机加 CPU 内存 NIC 电源机箱成八卡域十点二至十四点三千瓦风冷，GB200 NVL72 机架十八 compute tray 加九 switch tray 成七十二卡域约一百二十千瓦液冷；域聚合七点二至十四点四至一百三十 TB/s，GPU-only 占铭牌五十四点九至七十二百分比，液冷因水空气体积热容差三千四百八十三倍' }).svg();
}

/* ============================================================
 * 11.1 §3（afterHeading）— NVLink 域边界 + switch tray 端口清点
 * ============================================================ */
function nvlinkDomain() {
  const UID = 'g11c';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'NVLink 域 = 经 NVLink/NVSwitch 直接互访 HBM 的一组 GPU；域内不下 NIC，跨机箱即使同机架也出域', { size: 12, color: 'var(--ink-soft)' }));

  // 三个域卡：8 卡机箱 / 72 卡机架 / 跨机箱对照
  const doms = [
    [36, 'warm', '#cbb98d', '8 卡机箱（HGX）', '域内 8 GPU', '450 GB/s 单向/卡', '4×NVSwitch（H100）'],
    [258, 'cool', '#9fb0c6', '72 卡机架（NVL72）', '域内 72 GPU', '900 GB/s 单向/卡', '9 tray×2 chip×72 port'],
    [480, 'soft', '#aebcd2', '跨机箱（对照）', '每机箱 8 卡', '出域走 NIC', '8×CX7 = 400 GB/s 单向'],
  ];
  doms.forEach(([x, g, stroke, name, sub, v1, v2]) => {
    body.push(gradCard(UID, g, x, 52, 204, 96, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="76" font-size="12.5">${name}</text>`);
    body.push(`<text class="dia-sub" x="${x + 16}" y="94" font-size="9.5">${sub}</text>`);
    body.push(cap(x + 16, 116, v1, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 134, v2, { size: 8.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(36, 168, '域内每 GPU 单向 450 GB/s（H100）对 NIC 线速 50 GB/s 是 9 倍（B200 18 倍）—— 高频集合（TP 逐层 all-reduce）留在域内', { size: 9.5 }));

  // switch tray 端口清点链
  body.push(cap(36, 196, 'NVL72 switch tray 端口清点（guide 逐字「2x NVLink NVSwitches, each … 72 NVLink ports」）：', { size: 10.5 }));
  const chain = [[36, 110, '每 chip', '72 port × 100 GB/s'], [186, 110, '= 7.2 TB/s', '57.6 Tbps ÷ 8'], [336, 110, '每 tray 2 chip', '= 14.4 TB/s'], [486, 198, '9 trays', '= 129.6 ≈ 130 TB/s']];
  chain.forEach(([x, w, t, s], i) => {
    const hot = i === 3;
    body.push(gradCard(UID, hot ? 'seal' : 'warm', x, 208, w, 50, hot ? '#a83228' : '#cbb98d', 8));
    body.push(cap(x + w / 2, 228, t, { mono: !hot, size: 11.5, anchor: 'middle', color: hot ? 'var(--paper-raised)' : 'var(--ink)', weight: hot ? '650' : undefined }));
    body.push(cap(x + w / 2, 246, s, { mono: true, size: 8.5, anchor: 'middle', color: hot ? 'var(--paper-raised)' : 'var(--ink-faint)' }));
  });
  [[146, 186], [296, 336], [446, 486]].forEach(([a, b], i) => {
    body.push(edge([a, 233], [b, 233], { pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(b, 233, 1, 0));
  });

  body.push(callout(36, 278, 648, '坑：57.6 Tbps 只算单 chip（7.2 TB/s），当 tray 级用会把域聚合算成 9×7.2 = 64.8 TB/s，低估一半', { size: 9.5 }));
  body.push(cap(36, 322, '互证：DGX B200 user guide「2 switches … 14.4 TB/s aggregate」= 2×7.2 TB/s，单 chip 7.2 TB/s 两处闭合', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 340, 'TP 度 ≤8 单机箱够用；TP/EP >8 上 NVL72（all-reduce 仍走 NVLink）或跨机 RDMA 承受一个量级带宽落差', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 356, body, { label: 'NVLink 域边界：八卡机箱域内四百五十 GB/s 单向每卡，七十二卡机架 NVL72 域内九百，跨机箱出域走 NIC 四百 GB/s 单向；switch tray 端口清点每 chip 七十二端口乘一百 GB/s 等于七点二 TB/s，每 tray 两 chip 十四点四，九 tray 一百二十九点六约一百三十；五十七点六 Tbps 只算单 chip 当 tray 级用低估一半' }).svg();
}

/* ============================================================
 * 11.1 §4（afterHeading）— 供电散热三项计算：GPU-only/铭牌、N+N、风 vs 水
 * ============================================================ */
function powerCooling() {
  const UID = 'g11d';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['cool', '#e9edf2', '#d9e1ea'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '供电散热分三项算：GPU-only TDP 对铭牌、N+N 冗余可用功率、冷却介质风量 —— 设计一律取铭牌', { size: 12, color: 'var(--ink-soft)' }));

  // 第一项：GPU-only vs 铭牌（双条）
  body.push(cap(36, 56, '① GPU-only 乘积只占铭牌一半多 —— 多出的是 CPU/内存/NIC/NVSwitch/PSU 损耗/风扇', { size: 10.5 }));
  const pw = [['DGX H100', 5.6, 10.2, '54.9%'], ['DGX B200', 8, 14.3, '55.9%'], ['NVL72', 86.4, 120, '72%']];
  pw.forEach(([lab, gpu, rack, pct], i) => {
    const y = 68 + i * 30;
    body.push(cap(150, y + 12, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="160" y="${y}" width="${gpu * 3.4}" height="13" rx="3" fill="#cbb98d"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.15).toFixed(2)}" x="160" y="${y}" width="${rack * 3.4}" height="13" rx="3" fill="none" stroke="#9fb0c6" stroke-width="1.2"/>`);
    body.push(cap(160 + rack * 3.4 + 8, y + 11, `${gpu} / ${rack} kW = ${pct}`, { mono: true, size: 9, color: 'var(--ink-soft)' }));
  });
  body.push(cap(160, 168, '实条 = GPU-only TDP 乘积；空框 = 整机/机架铭牌 max', { size: 8.5, color: 'var(--ink-faint)' }));

  // 第二项：N+N 冗余
  body.push(gradCard(UID, 'soft', 36, 186, 320, 96, '#aebcd2'));
  body.push(`<text class="dia-title" x="52" y="208" font-size="12">② N+N 冗余：可用 = 装机之半</text>`);
  body.push(cap(52, 230, 'NVL72：0.5×8 shelf×6 PSU×5.5 kW', { mono: true, size: 9.5 }));
  body.push(cap(52, 250, '= 132 kW ≥ 120 kW 机架负载 ✓', { mono: true, size: 10, color: 'var(--ink-soft)', weight: '650' }));
  body.push(cap(52, 270, 'DGX 4×3.3 = 13.2 ≥ 10.2 / 5×3.3 = 16.5 ≥ 14.3', { size: 8.5, color: 'var(--ink-faint)' }));

  // 第三项：风 vs 水
  body.push(gradCard(UID, 'cool', 372, 186, 312, 96, '#9fb0c6'));
  body.push(`<text class="dia-title" x="388" y="208" font-size="12">③ 冷却介质：水体积热容 ≈3483× 空气</text>`);
  body.push(cap(388, 230, '120 kW @15 K 需风 6.67 m³/s', { mono: true, size: 9.5 }));
  body.push(cap(388, 250, '≈14100 CFM（H100 的 12.8 倍）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(388, 270, '换水仅 1.9 L/s —— 流量降约 3500 倍', { size: 9, color: 'var(--ink-soft)' }));

  body.push(callout(36, 300, 648, '坑：拿 GPU-only 乘积做供电散热设计 —— 5.6 kW 当 10.2 kW 低估 45%、86.4 当 120 低估 28%，PSU/线缆/冷量全配错', { size: 9.5 }));
  body.push(cap(36, 344, '100 kW 级机架靠风冷工程量上不可行 → 液冷是物理必然而非营销选项；compute tray 冷板 + 歧管液冷，网络/存储仍风冷 + 漏液检测', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 362, 'DGX H100 官方 1105 CFM @80% fan PWM 与物理计算闭合（反推温升 ≈16.3 K）；≥3 PSU 可 boot 是降级阈值，满载须 4 颗承重', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 378, body, { label: '供电散热三项计算：GPU-only TDP 乘积占铭牌五十四点九至七十二百分比实条对空框，N+N 冗余可用功率装机之半 NVL72 一百三十二大于等于一百二十千瓦，冷却介质水体积热容约三千四百八十三倍空气一百二十千瓦需风六点六七立方米每秒换水一点九升每秒；拿 GPU-only 做设计低估四十五百分比液冷是物理必然' }).svg();
}

/* ============================================================
 * 11.1 §5（block 1）— DGX H100 PCIe/NUMA 拓扑 + affinity 三规则
 * ============================================================ */
function pcieNuma() {
  const UID = 'g11b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cpu', '#eef1f4', '#e2e7ec'], ['dram', '#f5efe2', '#ece0c8'], ['sw', '#ecf0f6', '#dfe6ef'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'DGX H100 PCIe/NUMA 拓扑（教学示意，非官方接线）：每 socket 4 GPU + 4 NIC，H2D 取路径各段最小值', { size: 12, color: 'var(--ink-soft)' }));

  // 两个 NUMA socket 分区
  body.push(zone({ x: 36, y: 52, w: 300, h: 210, label: 'NUMA node 0 · CPU0（Xeon 8480C）' }));
  body.push(zone({ x: 384, y: 52, w: 300, h: 210, label: 'NUMA node 1 · CPU1（Xeon 8480C）' }));

  const dram0 = node({ id: 'dram0', x: 52, y: 86, w: 128, h: 44, role: 'cache', title: '本地 DRAM', sub: 'NUMA node 0', titleSize: 10, subSize: 8 });
  const cpu0 = node({ id: 'cpu0', x: 196, y: 86, w: 124, h: 44, role: 'op', title: 'CPU0 · 8480C', sub: 'root complex', mono: true, titleSize: 9, subSize: 8 });
  const dram1 = node({ id: 'dram1', x: 544, y: 86, w: 124, h: 44, role: 'cache', title: '本地 DRAM', sub: 'NUMA node 1', titleSize: 10, subSize: 8 });
  const cpu1 = node({ id: 'cpu1', x: 400, y: 86, w: 124, h: 44, role: 'op', title: 'CPU1 · 8480C', sub: 'root complex', mono: true, titleSize: 9, subSize: 8 });
  nodes.push(dram0, cpu0, dram1, cpu1); body.push(dram0.svg, cpu0.svg, dram1.svg, cpu1.svg);
  body.push(`<line class="dia-edge" x1="180" y1="108" x2="196" y2="108"/>`);
  body.push(`<line class="dia-edge" x1="524" y1="108" x2="544" y2="108"/>`);

  // inter-socket link（教学假设 40 GB/s）
  const isd = 'M 320 108 H 400';
  body.push(`<path class="dia-edge strong" d="${isd}"/>`);
  body.push(easePulse(isd, 0.2, 1.4));
  body.push(arrowHead(400, 108, 1, 0)); body.push(arrowHead(320, 108, -1, 0));
  body.push(cap(360, 98, '跨 socket', { size: 8, anchor: 'middle' }));
  body.push(cap(360, 126, '40 GB/s', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  // PCIe switch + GPU/NIC 扇出
  const sw0 = node({ id: 'sw0', x: 52, y: 158, w: 268, h: 30, role: 'proj', title: 'PCIe switch（Gen5 lane 扇出 · 教学示意）', titleSize: 8.5 });
  const sw1 = node({ id: 'sw1', x: 400, y: 158, w: 268, h: 30, role: 'proj', title: 'PCIe switch（Gen5 lane 扇出 · 教学示意）', titleSize: 8.5 });
  nodes.push(sw0, sw1); body.push(sw0.svg, sw1.svg);
  body.push(`<line class="dia-edge" x1="258" y1="130" x2="258" y2="158"/>`);
  body.push(`<line class="dia-edge" x1="462" y1="130" x2="462" y2="158"/>`);
  body.push(cap(266, 148, 'PCIe Gen5', { mono: true, size: 7.5 }));
  body.push(cap(470, 148, 'PCIe Gen5', { mono: true, size: 7.5 }));
  for (let j = 0; j < 4; j++) {
    const x0 = 52 + j * 68, x1 = 400 + j * 68;
    body.push(`<line class="dia-edge" x1="${x0 + 30}" y1="188" x2="${x0 + 30}" y2="200"/>`);
    body.push(`<line class="dia-edge" x1="${x1 + 30}" y1="188" x2="${x1 + 30}" y2="200"/>`);
    body.push(`<rect x="${x0}" y="200" width="60" height="20" rx="4" fill="url(#${UID}-warm)" stroke="#c6c0af" stroke-width="1"/>`);
    body.push(cap(x0 + 30, 214, `GPU${j}`, { mono: true, size: 8, anchor: 'middle' }));
    body.push(`<rect x="${x0}" y="226" width="60" height="18" rx="4" fill="url(#${UID}-sw)" stroke="#aebcd2" stroke-width="1"/>`);
    body.push(cap(x0 + 30, 239, `NIC${j}`, { mono: true, size: 8, anchor: 'middle' }));
    body.push(`<rect x="${x1}" y="200" width="60" height="20" rx="4" fill="url(#${UID}-warm)" stroke="#c6c0af" stroke-width="1"/>`);
    body.push(cap(x1 + 30, 214, `GPU${j + 4}`, { mono: true, size: 8, anchor: 'middle' }));
    body.push(`<rect x="${x1}" y="226" width="60" height="18" rx="4" fill="url(#${UID}-sw)" stroke="#aebcd2" stroke-width="1"/>`);
    body.push(cap(x1 + 30, 239, `NIC${j + 4}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(52, 254, 'CX7 400G · GPU-NIC 同侧 rail 对齐（10.1）', { size: 7.5 }));
  body.push(cap(400, 254, 'CX7 400G · GPU-NIC 同侧 rail 对齐', { size: 7.5 }));

  // H2D 本地路径脉冲
  [['M 180 108 H 196', 0], ['M 258 130 V 158', 0.3], ['M 82 188 V 200', 0.6]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(easePulse(d, dl, 0.9));
  });
  body.push(arrowHead(196, 108, 1, 0)); body.push(arrowHead(258, 158, 0, 1)); body.push(arrowHead(82, 200, 0, 1));

  // affinity 规则 1：H2D min 生长条
  body.push(cap(36, 286, '规则 1 · host buffer 绑 GPU 本地 NUMA node：H2D = min(PCIe, inter-socket)（7.2 式 (4)）', { size: 10 }));
  body.push(cap(176, 309, '本地 Gen5 x16', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="186" y="298" width="${64 * 3.5}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(418, 309, '64 GB/s', { mono: true, size: 9.5 }));
  body.push(cap(176, 331, '跨 socket（教学假设）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="186" y="320" width="${40 * 3.5}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(334, 331, 'min(64, 40) = 40 GB/s —— 只剩本地 62.5%', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 356, '规则 2 · GPU 与 NIC 同 switch → GDR 最优：min(NIC 50, PCIe 64) = 50 GB/s NIC 线速限（9.2）；绑定用 numactl --membind', { size: 9 }));
  body.push(cap(36, 374, '规则 3 · nvidia-smi topo -m 核对逐对路径（NVLink / 同 switch / 经 root complex / 跨 socket）；GPU↔GPU 走 NVLink 不走 PCIe 树', { size: 9 }));

  body.push(callout(36, 388, 648, 'GB200 增量：Grace↔Blackwell 走 NVLink-C2C 900 GB/s 双向 = 7× PCIe Gen5 128 GB/s，H2D 不再受 PCIe/NUMA 约束', { size: 9.5 }));
  body.push(cap(36, 432, 'PCIe 退到 NIC/NVMe 通道（每 compute tray 4×CX7 + 2×BF3）；「PCIe 带宽」约束在 x86+HGX 是硬约束，在 GB200 退到存储侧', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 448, body, { label: 'DGX H100 PCIe NUMA 教学拓扑：两 Xeon 各成 NUMA node 挂本地 DRAM 与 root complex，经 PCIe Gen5 switch 扇出四 GPU 四 NIC 同侧 rail 对齐，inter-socket link 教学假设四十 GB/s；H2D 取路径 min 跨 socket min 六十四四十得四十只剩本地六十二点五百分比，GPU NIC 同 switch GDR 最优五十 GB/s，GB200 C2C 九百 GB/s 七倍 PCIe 免此约束' }).svg();
}

/* ============================================================
 * 11.1 §6（block 2）— MIG 切片几何：8 memory slice + 7 SM slice
 * ============================================================ */
function migSlices() {
  const UID = 'g11e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['mem', '#f7edde', '#f0e1c8'], ['sm', '#ecf0f6', '#dfe6ef'], ['idle', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'MIG 切片几何（H100 7×1g.10gb）：memory slice 1/8 × 8 + SM slice 1/7 × 7，GI_k = mem_k + SM sl_k', { size: 12, color: 'var(--ink-soft)' }));

  // 显存侧 8 片（渐变卡，mem7 空闲朱砂）
  body.push(cap(36, 56, '显存侧：8 个 memory slice，每片 1/8（容量 10 GB + 带宽 1/8 + MC + L2 1/8）', { size: 10 }));
  const memW = (640 - 7 * 4) / 8;
  for (let k = 0; k < 8; k++) {
    const x = 36 + k * (memW + 4);
    const idle = k === 7;
    body.push(gradCard(UID, idle ? 'idle' : 'mem', x, 64, memW, 44, idle ? '#cf9d92' : '#cbb98d', 7));
    body.push(`<text class="dia-title dia-mono" x="${x + memW / 2}" y="82" text-anchor="middle" font-size="9.5"${idle ? ' style="fill:var(--seal-deep)" fill="var(--seal-deep)"' : ''}>mem${k}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + memW / 2}" y="98" text-anchor="middle" font-size="7.5">${idle ? '空闲 1/8' : '10 GB · 1/8'}</text>`);
  }
  // SM 侧 7 片（配对连线在 108–146 空带内，说明文字放在 SM 行下方避免压线）
  const smW = (640 - 6 * 4) / 7;
  for (let k = 0; k < 7; k++) {
    const x = 36 + k * (smW + 4);
    body.push(gradCard(UID, 'sm', x, 146, smW, 44, '#aebcd2', 7));
    body.push(`<text class="dia-title dia-mono" x="${x + smW / 2}" y="164" text-anchor="middle" font-size="9">SM sl${k}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + smW / 2}" y="180" text-anchor="middle" font-size="7.5">1/7 · ≈18.9</text>`);
  }
  // GI 配对连线
  for (let k = 0; k < 7; k++) {
    const mx = 36 + k * (memW + 4) + memW / 2;
    const sx = 36 + k * (smW + 4) + smW / 2;
    const d = `M ${mx.toFixed(1)} 108 C ${mx.toFixed(1)} 128, ${sx.toFixed(1)} 128, ${sx.toFixed(1)} 146`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    if (k === 3) body.push(easePulse(d, 0.2, 1.4));
  }
  body.push(`<path class="dia-edge dash" d="M ${(36 + 7 * (memW + 4) + memW / 2).toFixed(1)} 108 V 126"/>`);
  body.push(cap(660, 138, '无 SM 可配', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 206, 'SM 侧：7 个 SM slice，每片 1/7（roughly ≈18.9 SM，132/7 = 18.86 按分数计）', { size: 10 }));

  body.push(cap(36, 228, 'GI_k = mem_k + SM sl_k → 7 实例：SM 7/7 用满、显存 7/8 —— mem7 = 1/8 显存（10 GB）必然空闲（命题 2）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 246, '实例上界 = min(SM 切片, memory 切片) = min(7, 8) = 7（A30 两类各 4 → 上界 4）；分区守恒：合法组合分数和 ≤ 1', { size: 9.5 }));

  // GI/CI 两级 + 资源分数
  body.push(gradCard(UID, 'soft', 36, 262, 324, 110, '#aebcd2'));
  body.push(`<text class="dia-title" x="52" y="284" font-size="11.5">两级分区：GI = 内存 QoS 边界 / CI = SM 子集</text>`);
  body.push(cap(52, 306, 'GI = GPU 切片 + 引擎（DMA/NVDEC）', { size: 8.5 }));
  body.push(cap(52, 322, '—— 内存保护 + 带宽 QoS（邻居抢不走 1/8）', { size: 8.5 }));
  body.push(cap(52, 342, 'CI = GI 内 SM 切片子集，共享 GI 显存/引擎', { size: 8.5 }));
  body.push(cap(52, 358, 'MPS ≠ 物理分区：百分比逻辑共享、无错误隔离', { size: 8, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'mem', 384, 262, 300, 110, '#cbb98d'));
  body.push(`<text class="dia-title" x="400" y="284" font-size="11.5">1g.10gb 资源分数（式 3，H100）</text>`);
  body.push(cap(400, 306, 'f_SM = s_SM/7 · f_mem = s_mem/8', { mono: true, size: 9 }));
  body.push(cap(400, 324, 'SM：132/7 ≈ 18.9 · 容量：80/8 = 10 GB', { mono: true, size: 8.5 }));
  body.push(cap(400, 342, '带宽：3350/8 = 418.75 GB/s', { mono: true, size: 8.5 }));
  body.push(cap(400, 360, 'L2：50/8 = 6.25 MB（随 memory 方向）', { mono: true, size: 8.5 }));

  body.push(callout(36, 388, 648, 'L2 随 memory slice 方向切，但数值以官方 profile 表为准：H100 1g.20gb（2 slice）L2 = 1/8 例外，B200 1g.45gb 印 2/8', { size: 9.5 }));
  body.push(cap(36, 432, '按 memory slice 数反推 L2 会错成 12.5 MB（§6 坑注）；B200 1g.23gb：SM 148/7 ≈ 21.1 [B]、180/8 = 22.5 GB（名 23gb 舍入）、7700/8 = 962.5 GB/s', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 448, body, { label: 'MIG 切片几何 H100 七乘 1g.10gb：显存侧八 memory slice 每片八分之一含十 GB 容量带宽 MC 与 L2，SM 侧七 slice 每片七分之一约十八点九 SM，GI_k 配 mem_k 加 SM sl_k 得七实例 SM 用满显存七分之八，mem7 十 GB 必然空闲；实例上界 min 七八得七，GI 内存 QoS 边界 CI 共享显存引擎，L2 随 memory 方向但 H100 1g.20gb 八分之一例外对 B200 1g.45gb 八分之二，B200 SM 一百四十八为 B 值' }).svg();
}

/* ============================================================
 * 11.1 §7（afterHeading）— vGPU 两模式 + SR-IOV PF/VF 直通链
 * ============================================================ */
function vgpuSriov() {
  const UID = 'g11f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'MIG 把 GPU 物理切开，vGPU 把切好的（或未切的）GPU 交付给虚拟机；SR-IOV 是 PCIe 层的硬件直通', { size: 12, color: 'var(--ink-soft)' }));

  // 两种 backing 模式对比卡
  body.push(dualRow(UID, 'warm', 36, 52, 320, 92, '#cbb98d', 'time-sliced vGPU', '物理 GPU 未分区', '逻辑隔离', '共享引擎 · 序列化调度'));
  body.push(cap(52, 116, '所有 vGPU 共享引擎，运行时独占', { size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(52, 132, 'FRL 限帧：B 系列 45 FPS / Q-A 系列 60 FPS', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(dualRow(UID, 'cool', 364, 52, 320, 92, '#9fb0c6', 'MIG-backed vGPU', '每 GI 一个 vGPU/VM', '物理隔离', 'SM/内存/带宽/错误', true));
  body.push(cap(380, 116, '继承 MIG 物理隔离，多租户 AI 推理', { size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(380, 132, '仅 NVIDIA AI Enterprise 支持（许可注）', { size: 8.5, color: 'var(--seal-deep)' }));

  // SR-IOV 直通链：PF → VF → mdev → VM
  body.push(cap(36, 172, 'SR-IOV：一个物理 PCIe 设备暴露 PF + 多个 VF，VF 经 IOMMU 直通给 VM（Ampere 起支持）', { size: 10.5 }));
  const chain = [
    node({ id: 'pf', x: 36, y: 186, w: 140, h: 52, role: 'op', title: 'PF 物理功能', sub: '完整 PCIe 功能', titleSize: 11, subSize: 8.5 }),
    node({ id: 'vf', x: 216, y: 186, w: 140, h: 52, role: 'proj', title: 'VF 虚拟功能', sub: '轻量 · sriov-manage 启', titleSize: 11, subSize: 8 }),
    node({ id: 'mdev', x: 396, y: 186, w: 140, h: 52, role: 'cache', title: 'mdev mediated', sub: '每 VF 仅一个', titleSize: 11, subSize: 8.5 }),
    node({ id: 'vm', x: 576, y: 186, w: 108, h: 52, role: 'norm', title: 'VM 直通', sub: 'VFIO', titleSize: 11, subSize: 8.5 }),
  ];
  chain.forEach((n) => { nodes.push(n); body.push(n.svg); });
  [[176, 216], [356, 396], [536, 576]].forEach(([a, b], i) => {
    body.push(edge([a, 212], [b, 212], { pulse: true, dur: 1.2, delay: i * 0.35, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(b, 212, 1, 0));
  });
  body.push(cap(36, 262, 'BIOS 须启 VT-d/IOMMU + SR-IOV + ARI；启 VF 只用官方脚本 sriov-manage（禁手动 sysfs，否则 Manager 状态不一致）', { size: 9 }));
  body.push(cap(36, 280, '正例：virtfn0 → 0000:41:00.4，一个 VF 一个 mdev 一个 vGPU；MIG-backed 的 mdev 不跨 reboot 持久（GI 消失即失效）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(callout(36, 296, 648, '边界：硬件怎么切、hypervisor 怎么接归本章；K8S device plugin / 调度 / 多租户配额 / 多机编排归 cluster 1.1/1.2/2.x', { size: 9.5 }));

  return scene(720, 340, body, { label: 'vGPU 两模式：time-sliced 物理未分区共享引擎序列化调度逻辑隔离 FRL 限帧四十五六十 FPS，MIG-backed 每 GI 一个 VM 继承物理隔离仅 AI Enterprise；SR-IOV 直通链 PF 物理功能到 VF 虚拟功能经 sriov-manage 启到 mdev 每 VF 一个到 VM VFIO 直通，BIOS 须 VT-d IOMMU SR-IOV ARI，平台编排归 cluster' }).svg();
}

/* ============================================================
 * 11.1 §8（afterHeading）— 选型四约束 + TCO 电力成分
 * ============================================================ */
function selectionTco() {
  const UID = 'g11g';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '选型四约束各有数值依据；TCO 电力成分 = 功率 × PUE × 8760 h × 电价（只计电费，教学假设）', { size: 12, color: 'var(--ink-soft)' }));

  // 四约束卡（2×2）
  const cons = [
    [36, 52, 'NVLink 域大小', '域内 450 vs NIC 50 GB/s（9×）', 'TP/EP ≤8 → 8 卡；更大 → NVL72'],
    [364, 52, '功率与散热', '机箱 10.2–14.3 kW 风冷', '机架 ≈120 kW 须液冷改造'],
    [36, 128, 'PCIe 与 NUMA', 'Gen5 x16 64 GB/s 单向', 'H2D 密集核 NUMA；GB200 C2C 免此'],
    [364, 128, '容量与分区', '单卡 80→180 GB · MIG 1/8 粒度', '多租户用 MIG；大模型整卡/NVL72'],
  ];
  cons.forEach(([x, y, t, s1, s2]) => {
    body.push(gradCard(UID, 'soft', x, y, 320, 64, '#aebcd2', 8));
    body.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="11.5">${t}</text>`);
    body.push(cap(x + 16, y + 40, s1, { mono: true, size: 8.5, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, y + 55, s2, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  // TCO 每 GPU 年电费生长条
  body.push(cap(36, 216, '每 GPU 年电费（PUE 风冷 1.3 / 液冷 1.15、电价 0.1 USD/kWh、8760 h 满载上界）：', { size: 10.5 }));
  const tco = [['DGX H100', 1452, '10.2 kW × 1.3', false], ['DGX B200', 2036, '14.3 kW × 1.3', true], ['NVL72', 1679, '120 kW × 1.15', false]];
  tco.forEach(([lab, v, f, hot], i) => {
    const y = 228 + i * 26;
    body.push(cap(150, y + 9, lab, { size: 9.5, anchor: 'end' }));
    body.push(cap(150, y + 21, f, { mono: true, size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="160" y="${y}" width="${v * 0.16}" height="15" rx="3" fill="${hot ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(160 + v * 0.16 + 8, y + 12, `${v} USD/年`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: hot ? '650' : undefined }));
  });
  body.push(cap(36, 322, '液冷低 PUE 部分抵消高 TDP：折设施侧每 GPU 功率 NVL72 1.917 kW < B200 2.324 kW —— B200 每 GPU 电费最高', { size: 9.5 }));
  body.push(callout(36, 336, 648, '电力约为租金的十分之一量级：年租金 2×8760 = 17520 USD/GPU，电费占 8.3%（H100）/ 9.6%（NVL72）/ 11.6%（B200）', { size: 9.5 }));
  body.push(cap(36, 380, '电价与 PUE 是地域/设施变量，本表为教学假设非披露值；完整 TCO 与 USD/M tokens 成本模型归 inference 9.1 §7', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 396, body, { label: '服务器选型四约束：NVLink 域大小域内四百五十 GB/s 对 NIC 五十 GB/s 是九倍，功率散热机箱十点二至十四点三千瓦风冷机架约一百二十液冷，PCIe NUMA Gen5 六十四 GB/s，容量分区单卡八十至一百八十 GB MIG 八分之一粒度；TCO 每 GPU 年电费 H100 一千四百五十二 B200 两千零三十六 NVL72 一千六百七十九 USD，电力约租金十分之一占八至十二百分比' }).svg();
}

/* ============================================================
 * 11.2 §2（block 0）— Nsight Systems timeline：间隙归因 + 三段计算
 * ============================================================ */
function nsysTimeline() {
  const UID = 'g11h';
  const body = [];
  body.push(gradDefs(UID, [['k', '#f8ebe6', '#f1d8cf'], ['cpu', '#eef1f4', '#e2e7ec'], ['nvtx', '#f7edde', '#f0e1c8'], ['copy', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'Nsight Systems timeline：CPU 提交间隔 18 μs > kernel 12 μs —— GPU 等 CPU，间隙占墙钟 33.3%（教学假设）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 648, h: 180, label: '单 pass trace（不 replay / 不 flush / 不锁频，接近生产态）' }));
  body.push(cap(52, 96, 'CPU 线程行', { size: 8.5 }));
  body.push(cap(52, 130, 'NVTX 行', { size: 8.5 }));
  body.push(cap(52, 166, 'GPU kernel 行', { size: 8.5 }));
  body.push(cap(52, 206, 'GPU copy 行', { size: 8.5 }));

  const x0 = 160, pitch = 72, kw = 48, off = 12;
  // CPU 行：连续忙碌底条 + launch 刻度 + 缓动脉冲
  body.push(`<rect x="${x0}" y="84" width="${pitch * 6}" height="16" rx="3" fill="url(#${UID}-cpu)" stroke="#aebcd2" stroke-width="0.9"/>`);
  for (let i = 0; i < 6; i++) body.push(`<rect x="${x0 + i * pitch}" y="84" width="6" height="16" rx="2" fill="#a83228"/>`);
  body.push(cap(x0 + 10, 78, 'launch', { mono: true, size: 7.5 }));
  body.push(cap(x0 + pitch * 6 + 8, 96, 'CPU 连轴转', { size: 7.5 }));
  body.push(easePulse(`M ${x0} 92 H ${x0 + pitch * 6}`, 0, 2.0));
  // NVTX 行
  body.push(`<rect x="${x0}" y="118" width="${pitch * 6}" height="16" rx="4" fill="url(#${UID}-nvtx)" stroke="#cbb98d" stroke-width="1"/>`);
  body.push(cap(x0 + pitch * 3, 130, 'decode_step N（NVTX range → 投影到 GPU timeline）', { size: 8, anchor: 'middle' }));
  // GPU kernel 行：间隙底衬 + 渐变 kernel 卡
  for (let i = 0; i < 6; i++) {
    if (i < 5) body.push(`<rect x="${x0 + i * pitch + off + kw}" y="152" width="${pitch - kw}" height="20" fill="#f3ecdc"/>`);
    body.push(gradCard(UID, 'k', x0 + i * pitch + off, 152, kw, 20, '#cf9d92', 5));
    body.push(`<text class="dia-title dia-mono" x="${x0 + i * pitch + off + kw / 2}" y="166" text-anchor="middle" font-size="8">K${i + 1}</text>`);
  }
  body.push(cap(x0 + off + kw + (pitch - kw) / 2, 186, '间隙 6 μs', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(x0 + pitch * 6 + 8, 166, 'GPU 有隙', { size: 7.5, color: 'var(--seal-deep)' }));
  // GPU copy 行
  body.push(`<rect x="${x0}" y="198" width="60" height="14" rx="3" fill="url(#${UID}-copy)" stroke="#a9bfa9" stroke-width="1"/>`);
  body.push(cap(x0 + 30, 209, 'H2D', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(`<rect x="${x0 + pitch * 5 + 12}" y="198" width="60" height="14" rx="3" fill="url(#${UID}-copy)" stroke="#a9bfa9" stroke-width="1"/>`);
  body.push(cap(x0 + pitch * 5 + 42, 209, 'D2H', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(x0 + 80, 209, 'CE 引擎 · 区分 H2D/D2H/D2D', { size: 7.5 }));
  body.push(`<path class="dia-edge dash" d="M ${x0 + 3} 100 C ${x0 + 3} 126, ${x0 + off + kw / 2} 126, ${x0 + off + kw / 2} 152"/>`);
  body.push(cap(x0 + 34, 140, 'correlation', { mono: true, size: 7 }));
  body.push(cap(52, 222, 'memcpy 行区分 copy engine · CUDA graph trace 三档 graph/node/host-only（node 档开销高）', { size: 7.5 }));

  // 三段计算生长条
  body.push(cap(36, 252, '三段计算（330 kernel × 12 μs、dispatch 18 μs；式 (1)(2)(3)）：busy 3960 · wall 329×18+12 = 5934 · duty 0.667', { size: 10 }));
  const sc = 0.06;
  body.push(cap(176, 277, '修复前（CPU-bound）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="186" y="266" width="${3960 * sc}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="${186 + 3960 * sc}" y="266" width="${1974 * sc}" height="14" rx="3" fill="#cbb98d"/>`);
  body.push(cap(550, 277, '5934 μs · duty 0.667', { mono: true, size: 9 }));
  body.push(cap(186 + 3960 * sc + 1974 * sc / 2, 292, 'gap 1974 μs = 33.3%', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(176, 313, 'graph 修复后', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="186" y="302" width="${3960 * sc}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(`<rect x="${186 + 3960 * sc}" y="302" width="3" height="14" rx="1.5" fill="#cbb98d"/>`);
  body.push(cap(432, 313, '≈3965 μs · 加速 1.50×', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));

  body.push(callout(36, 330, 648, 'CPU-bound 确诊：GPU 行有隙、CPU 行连轴转、无 sync API → CUDA Graph 整段录图一次重放；1.50× 来自提交路径，kernel 一个没动', { size: 9.5 }));
  body.push(cap(36, 374, '间隙归因三类：CPU 忙无 sync → CPU-bound / cudaStreamSynchronize·event wait → 同步等待 / CPU 闲 GPU 等前序 → GPU 侧依赖', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 390, body, { label: 'Nsight Systems 四行 timeline：CPU 线程行连轴转每十八微秒 launch 一次，NVTX range 投影 GPU 时间轴，GPU kernel 行 K1 到 K6 各十二微秒间有六微秒间隙，copy 行 H2D D2H 走 CE；三百三十 kernel 三段计算 busy 三千九百六十 wall 五千九百三十四 duty 零点六六七间隙百分之三十三点三，CUDA Graph 修复后墙钟约三千九百六十五加速一点五倍 kernel 一个没动' }).svg();
}

/* ============================================================
 * 11.2 §3（afterHeading）— NCU 五面板交叉读 + strideCopy 实例
 * ============================================================ */
function ncuPanels() {
  const UID = 'g11i';
  const body = [];
  body.push(gradDefs(UID, [['p1', '#f8ebe6', '#f1d8cf'], ['p2', '#f7edde', '#f0e1c8'], ['p3', '#f4f0e3', '#ece4d0'], ['p4', '#eef1f4', '#e2e7ec'], ['p5', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'Nsight Compute 五面板各答一问，要交叉读：SOL 给方向、memory chart 给浪费、stall 给并发、occupancy 给库存', { size: 12, color: 'var(--ink-soft)' }));

  const panels = [
    ['p1', '#cf9d92', 'SpeedOfLight（SOL）', '哪个资源先到顶？', 'u_F / u_B 两个利用率；都低 → 并发问题'],
    ['p2', '#cbb98d', 'Roofline chart', '点落在哪条 roof 下？', '点到 roof 距离 = 改进机会；层级 L1/L2/DRAM'],
    ['p3', '#c6c0af', 'Warp Scheduler / stall', 'warp 卡在哪？', 'long_scoreboard / wait / barrier / not_selected'],
    ['p4', '#aebcd2', 'Memory Workload', '字节搬得值不值？', 'Sectors/Req achieved/ideal/excessive'],
    ['p5', '#9fb0c6', 'Occupancy', '驻留库存够不够？', '理论 vs achieved；绑定约束看 unallocated'],
  ];
  panels.forEach(([g, stroke, name, q, note], i) => {
    const y = 52 + i * 52;
    body.push(gradCard(UID, g, 36, y, 648, 46, stroke, 8));
    body.push(`<text class="dia-title" x="52" y="${y + 20}" font-size="12">${name}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 37}" font-size="9">${note}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 28}" text-anchor="end" font-size="11" fill="var(--ink-soft)">${q}</text>`);
  });

  // strideCopy 实例：u_B 100% 但 7/8 浪费
  body.push(cap(36, 330, 'strideCopy 实例（stride-16 fp32，教学假设）：带宽打满，但 7/8 的 sector 是浪费 —— coalescing 问题，不是带宽不够', { size: 10.5 }));
  body.push(cap(176, 355, 'SOL u_B', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="186" y="344" width="300" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(494, 355, '100%（看似到顶）', { mono: true, size: 9 }));
  body.push(cap(176, 379, '有用字节占比', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="186" y="368" width="37.5" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(232, 379, '12.5%（Sectors/Req 32 对 ideal 4）', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(callout(36, 396, 648, '只看 u_B = 100% 就判「无优化空间」，恰好漏掉 8 倍收益 —— 浪费要靠 Sectors/Req 与 excessive 定位，面板交叉读', { size: 9.5 }));

  return scene(720, 440, body, { label: 'Nsight Compute 五面板各答一问：SOL 哪个资源先到顶 uF uB，roofline 点落哪条 roof 下距离即机会，stall warp 卡在哪 long_scoreboard，memory 字节搬得值不值 Sectors/Req，occupancy 驻留库存够不够；strideCopy 实例 SOL uB 百分之百但有用字节十二点五百分比 Sectors/Req 三十二对 ideal 四，只看 uB 到顶漏掉八倍收益要面板交叉读' }).svg();
}

/* ============================================================
 * 11.2 §4（block 1）— Bottleneck 三区判定流程 + 四因子分解
 * ============================================================ */
function bottleneckFlow() {
  const UID = 'g11j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['dec', '#eef1f4', '#e2e7ec'], ['cb', '#ecf2ec', '#dfe9df'], ['mb', '#f7edde', '#f0e1c8'], ['lb', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'Bottleneck 三区判定：nsys 先拆三段，NCU 读数接进判定每个输入 —— I_ach 对 R、C 对 L_req（208）', { size: 12, color: 'var(--ink-soft)' }));

  const n1 = node({ id: 'n1', x: 60, y: 52, w: 180, h: 32, role: 'op', title: 'nsys 三段分解', titleSize: 10.5 });
  const d1 = node({ id: 'd1', x: 60, y: 104, w: 180, h: 32, role: 'proj', title: 'duty 低？', titleSize: 10.5 });
  const n2 = node({ id: 'n2', x: 50, y: 156, w: 200, h: 48, role: 'op', title: '按时间贡献取 top kernel → NCU', sub: 'I_ach=FLOPs/bytes · u_B/u_F←SOL · C←O×ILP×s_warp', titleSize: 9, subSize: 6.5 });
  const d2 = node({ id: 'd2', x: 60, y: 224, w: 180, h: 32, role: 'proj', title: 'I_ach ≥ R？', mono: true, titleSize: 10.5 });
  const d3 = node({ id: 'd3', x: 60, y: 276, w: 180, h: 32, role: 'proj', title: 'C ≥ L_req（208）？', mono: true, titleSize: 10 });
  nodes.push(n1, d1, n2, d2, d3); body.push(n1.svg, d1.svg, n2.svg, d2.svg, d3.svg);
  [['M 150 84 V 104', 0, 104], ['M 150 136 V 156', 0.2, 156], ['M 150 204 V 224', 0.4, 224], ['M 150 256 V 276', 0.6, 276]].forEach(([d, dl, ey]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.0));
    body.push(arrowHead(150, ey, 0, 1));
  });
  body.push(cap(158, 148, '否：时间都在 kernel 里', { size: 7.5 }));
  body.push(cap(158, 268, '否', { size: 7.5 }));

  // 右侧三区结果渐变卡 + 系统级分支
  body.push(gradCard(UID, 'dec', 440, 52, 244, 56, '#aebcd2', 8));
  body.push(`<text class="dia-title" x="562" y="74" text-anchor="middle" font-size="11">系统级分支（duty 低）</text>`);
  body.push(`<text class="dia-sub" x="562" y="94" text-anchor="middle" font-size="8.5">CUDA Graph / fusion / stream 重组（§5）</text>`);
  body.push(gradCard(UID, 'cb', 440, 146, 244, 60, '#a9bfa9', 8));
  body.push(`<text class="dia-title" x="562" y="170" text-anchor="middle" font-size="11">compute-bound（I ≥ R）</text>`);
  body.push(`<text class="dia-sub" x="562" y="190" text-anchor="middle" font-size="8">上限 F_peak · 看 u_F 与指令 mix（5.2/6.1）</text>`);
  body.push(gradCard(UID, 'mb', 440, 236, 244, 60, '#cbb98d', 8));
  body.push(`<text class="dia-title" x="562" y="260" text-anchor="middle" font-size="10.5">memory-bound（I < R，C ≥ L_req）</text>`);
  body.push(`<text class="dia-sub" x="562" y="280" text-anchor="middle" font-size="8">上限 I·BW · 看 Sectors/Req 与流量（4.1/4.3/5.4）</text>`);
  body.push(gradCard(UID, 'lb', 440, 326, 244, 60, '#cf9d92', 8));
  body.push(`<text class="dia-title" x="562" y="350" text-anchor="middle" font-size="10.5" style="fill:var(--seal-deep)" fill="var(--seal-deep)">latency-bound（C < L_req）</text>`);
  body.push(`<text class="dia-sub" x="562" y="370" text-anchor="middle" font-size="8">F_ach = I·BW·min(1, C/L_req) · stall 签名交叉验证</text>`);
  [['M 240 120 C 340 120, 340 80, 440 80', 0.1], ['M 240 240 C 340 240, 340 176, 440 176', 0.3], ['M 240 292 C 340 292, 340 266, 440 266', 0.5]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.3));
  });
  body.push(arrowHead(440, 80, 1, 0)); body.push(arrowHead(440, 176, 1, 0)); body.push(arrowHead(440, 266, 1, 0));
  body.push(cap(300, 108, '是', { size: 8 })); body.push(cap(300, 228, '是', { size: 8 })); body.push(cap(300, 282, '是', { size: 8 }));
  const elb = 'M 150 308 V 356 H 440';
  body.push(`<path class="dia-edge" d="${elb}"/>`);
  body.push(easePulse(elb, 0.7, 1.5));
  body.push(arrowHead(440, 356, 1, 0));
  body.push(cap(158, 330, '否', { size: 7.5 }));

  body.push(cap(36, 406, 'stall 签名 = 交叉验证非替代：long_scoreboard 主导 + not_selected ≈ 0 = 延迟没藏住；occupancy 已高仍 long_scoreboard → 查 coalescing/带宽打满', { size: 9 }));

  // 四因子分解生长条
  body.push(cap(36, 428, '命题 1 · 端到端四因子：BW_e2e = BW·u_B·η·duty（式 4）—— 哪个因子离 1 最远先修哪个', { size: 10 }));
  body.push(cap(176, 451, '修复前（duty 0.667）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="186" y="440" width="${1901 * 0.12}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(422, 451, '1901 GB/s（56.7%）', { mono: true, size: 9 }));
  body.push(cap(176, 473, 'graph 后（duty 0.999）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="186" y="462" width="${2846 * 0.12}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(536, 473, '2846 GB/s（84.9%）', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 496, 'u_B 0.85→1 只有 1.18×，修间隙有 1.50× —— 四因子哪个离 1 最远先修哪个（下钻的定量依据）', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 512, body, { label: 'Bottleneck 三区判定流程：nsys 三段分解判 duty 低走系统级分支 graph 融合 stream，否则取 top kernel NCU 采集 I_ach u_B u_F 与并发 C，I_ach 不小于 R 为 compute-bound 看 u_F 指令 mix，否则 C 不小于 L_req 二百零八为 memory-bound 看 Sectors/Req，否则 latency-bound 用 stall 签名交叉验证；命题一四因子 BW_e2e 等于 BW 乘 u_B 乘 eta 乘 duty，修复前一千九百零一 GB/s 五十六点七百分比 graph 后二千八百四十六八十四点九百分比' }).svg();
}

/* ============================================================
 * 11.2 §5（block 2）— 调优决策树：从区到手段 + 命题 2 核对
 * ============================================================ */
function tuningTree() {
  const UID = 'g11k';
  const body = [];
  body.push(gradDefs(UID, [['l1', '#eef1f4', '#e2e7ec'], ['l2', '#f7edde', '#f0e1c8'], ['l3', '#f8ebe6', '#f1d8cf'], ['l4', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '调优决策树：从区到手段 —— 先系统级后 kernel 级；每手段有机制章，本节给出选择与核对', { size: 12, color: 'var(--ink-soft)' }));

  const lanes = [
    { y: 48, h: 72, g: 'l1', stroke: '#aebcd2', label: 'duty 低（系统级）—— 承接 §2', rows: [
      ['CPU-bound', 'CUDA Graph（3.3）/ fusion 减 kernel 数（5.4）'],
      ['sync/依赖', 'stream/event 重组（3.3）/ copy-compute 重叠（3.3/4.4）'],
    ] },
    { y: 132, h: 124, g: 'l2', stroke: '#cbb98d', label: 'memory-bound（I < R，u_B 高）', rows: [
      ['Sectors/Req > 最优', 'coalescing / 向量化 / SoA 布局（4.1）'],
      ['mio_throttle + shared k 路冲突', 'padding / swizzle（4.2）'],
      ['复用低、HBM 流量大', 'tiling（4.3）/ fusion 免中间 tensor（5.4）'],
      ['字节本身大', '低精度格式 / 量化（6.1/6.2）'],
    ] },
    { y: 268, h: 72, g: 'l3', stroke: '#cf9d92', label: 'latency-bound（C < L_req，long_scoreboard + not_selected≈0）', rows: [
      ['occupancy 绑定', 'register/shared 预算、launch_bounds（3.4）'],
      ['ILP 不足', '展开独立链（1.4）/ 异步搬运（4.4）'],
    ] },
    { y: 352, h: 72, g: 'l4', stroke: '#a9bfa9', label: 'compute-bound（I ≥ R，u_F 高）', rows: [
      ['MMA 占比低', '指令 mix / tile 几何（5.2/6.1）'],
      ['精度未用满', 'FP8/FP4 路径（6.1）'],
    ] },
  ];
  lanes.forEach((ln) => {
    body.push(gradCard(UID, ln.g, 36, ln.y, 648, ln.h, ln.stroke, 8));
    body.push(`<text class="dia-title" x="52" y="${ln.y + 22}" font-size="11">${ln.label}</text>`);
    ln.rows.forEach(([sig, tech], i) => {
      const ry = ln.y + 44 + i * 22;
      body.push(cap(52, ry, sig, { size: 8.5 }));
      body.push(`<path class="dia-edge" d="M 215 ${ry - 4} H 245"/>`);
      body.push(arrowHead(245, ry - 4, 1, 0));
      body.push(cap(252, ry, tech, { size: 8.5 }));
    });
  });
  body.push(easePulse('M 215 172 H 245', 0.3, 1.2));

  // 命题 2：流量比 = 加速上界
  body.push(cap(36, 446, '命题 2 · 带宽饱和调优加速 = 流量比 V_before/V_after（式 5）：strideCopy 1024→128 MiB、320.33→40.04 μs、8×', { size: 9.5 }));
  body.push(callout(36, 458, 648, 'u_B 前后均 100% —— 带宽利用率没变，变的是有用字节占比；「u_B 到顶」≠「优化到顶」（靠 Sectors/Req 与 excessive 定位）', { size: 9.5 }));

  return scene(720, 502, body, { label: '调优决策树四泳道：duty 低系统级分 CPU-bound 走 CUDA Graph 融合与 sync 依赖走 stream 重组重叠；memory-bound 按 Sectors/Req 超最优走 coalescing 向量化 SoA、mio_throttle shared 冲突走 padding swizzle、复用低走 tiling fusion、字节大走低精度量化；latency-bound occupancy 绑定走 register 预算 launch_bounds、ILP 不足走展开独立链异步搬运；compute-bound MMA 占比低走指令 mix tile 几何、精度未用满走 FP8 FP4；命题二带宽饱和加速等于流量比 strideCopy 八倍 u_B 前后均百分之百' }).svg();
}

/* ============================================================
 * 11.2 §6（block 3）— Achieved roofline：A/B/D/E 四点 + D→B 轨迹
 * ============================================================ */
function achievedRoofline() {
  const UID = 'g11l';
  const body = [];
  const X = (I) => 90 + (Math.log10(I) + 1.3) / 4.3 * 570;
  const Y = (F) => 360 - (Math.log10(F) + 1) / 4.3 * 300;
  body.push(`<defs><linearGradient id="${UID}-area" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e9edf2"/><stop offset="1" stop-color="#f7edde"/></linearGradient><filter id="${UID}-sh" x="-40%" y="-40%" width="180%" height="180%"><feDropShadow dx="0" dy="1" stdDeviation="1.6" flood-color="#181b20" flood-opacity="0.18"/></filter></defs>`);

  body.push(cap(36, 28, 'Achieved roofline（H100 BF16，log-log，示意非按比例）：点到 roof 距离 = 改进机会（2.4 §7）', { size: 12, color: 'var(--ink-soft)' }));

  // roof 之下区域淡渐变
  body.push(`<path d="M ${X(0.05).toFixed(1)} 360 L ${X(0.05).toFixed(1)} ${Y(0.05 * 3.35).toFixed(1)} L ${X(295).toFixed(1)} ${Y(989.5).toFixed(1)} L 660 ${Y(989.5).toFixed(1)} L 660 360 Z" fill="url(#${UID}-area)" opacity="0.45"/>`);

  body.push(`<line class="dia-edge strong" x1="90" y1="360" x2="90" y2="60"/>`);
  body.push(`<line class="dia-edge strong" x1="90" y1="360" x2="660" y2="360"/>`);
  body.push(arrowHead(90, 60, 0, -1)); body.push(arrowHead(660, 360, 1, 0));
  body.push(cap(90, 52, 'F_ach（TFLOPS，log）', { size: 9 }));
  body.push(cap(660, 388, 'I_ach（FLOP/byte，log）', { size: 9, anchor: 'end' }));
  [0.1, 1, 10, 100, 1000].forEach((v) => {
    body.push(`<line class="dia-edge" x1="${X(v).toFixed(1)}" y1="360" x2="${X(v).toFixed(1)}" y2="365"/>`);
    body.push(cap(X(v), 376, String(v), { mono: true, size: 8, anchor: 'middle' }));
    body.push(`<line class="dia-edge" x1="85" y1="${Y(v).toFixed(1)}" x2="90" y2="${Y(v).toFixed(1)}"/>`);
    body.push(cap(82, Y(v) + 3, String(v), { mono: true, size: 8, anchor: 'end' }));
  });

  const ridge = 295;
  body.push(`<path class="dia-edge strong" d="M ${X(0.05).toFixed(1)} ${Y(0.05 * 3.35).toFixed(1)} L ${X(ridge).toFixed(1)} ${Y(989.5).toFixed(1)}"/>`);
  body.push(`<path class="dia-edge strong" d="M ${X(ridge).toFixed(1)} ${Y(989.5).toFixed(1)} H 660"/>`);
  body.push(`<path class="dia-edge dash" d="M ${X(ridge).toFixed(1)} 360 V ${Y(989.5).toFixed(1)}"/>`);
  body.push(cap(X(ridge), 376, 'R ≈ 295', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(656, 74, 'F_peak = 989.5', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(150, 246, '斜线 = I × BW', { size: 8.5 }));
  body.push(cap(150, 260, 'BW = 3.35 TB/s', { mono: true, size: 8 }));

  const pts = [
    { I: 400, F: 700, fill: '#a83228', r: 5 },
    { I: 2.5, F: 7.125, fill: '#5a7099', r: 5 },
    { I: 2.5, F: 2.58, fill: '#cbb98d', r: 5 },
    { I: 0.083, F: 0.238, fill: '#8b867a', r: 4 },
  ];
  pts.forEach((p) => body.push(`<g filter="url(#${UID}-sh)"><circle cx="${X(p.I).toFixed(1)}" cy="${Y(p.F).toFixed(1)}" r="${p.r}" fill="${p.fill}" stroke="#fff" stroke-width="1"/></g>`));
  const db = `M ${X(2.5).toFixed(1)} ${(Y(2.58) - 5).toFixed(1)} V ${(Y(7.125) + 5).toFixed(1)}`;
  body.push(`<path class="dia-edge strong" d="${db}"/>`);
  body.push(easePulse(db, 0.3, 1.2));
  body.push(arrowHead(X(2.5), Y(7.125) + 5, 0, -1));
  body.push(cap(305, 276, 'ILP 1→4', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(305, 290, 'C 64→256 sectors', { mono: true, size: 7.5, anchor: 'end' }));
  body.push(cap(600, 112, 'A (400, 700)', { mono: true, size: 8 }));
  body.push(cap(600, 126, 'compute-bound', { size: 8 }));
  body.push(cap(600, 140, 'u_F 70.7%（算力侧）', { size: 7.5 }));
  body.push(cap(325, 226, 'B (2.5, 7.125) memory-bound', { mono: true, size: 8.5 }));
  body.push(cap(325, 240, 'u_B 85.1% · 顺斜线向 roof = u_B 收窄', { size: 8 }));
  body.push(cap(325, 262, 'D (2.5, 2.58) latency-bound', { mono: true, size: 8.5 }));
  body.push(cap(325, 276, 'loss 69.2% · ILP 修复拉回斜线', { size: 8 }));
  body.push(cap(128, 338, 'E (0.083, 0.238) elementwise', { mono: true, size: 8 }));

  body.push(cap(36, 412, '三条轨迹：D→B 垂直上移（强度不变、并发补齐）· B 顺斜线向 roof（u_B 收窄，η 因子）· tiling 提复用 → 换更高 L2/L1 ceiling', { size: 9 }));
  body.push(callout(36, 424, 648, '点标 D 取 2.4 §5 表第三行（64 sectors、O 0.25 配 ILP 1 → 2.58 TFLOPS、loss 69.2%），非 2.4 §7 的点 C（104 sectors、4.19、50%）', { size: 9 }));
  body.push(cap(36, 468, '端到端核对（式 6）：MFU_step = duty × 忙碌加权 u_F = 0.667×0.551% = 0.368% —— decode MFU 天然低，优化目标是 u_B 与 duty 不是 MFU', { size: 9.5 }));
  body.push(cap(36, 486, '两类 kernel 都贴斜线（u_B 85.1%）：GEMV 类 30×100 μs（75.8%）+ elementwise 300×3.2 μs（24.2%）；剩余 14.9% 带宽损失由 memory chart 分解', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 502, body, { label: 'Achieved roofline H100 BF16 log-log：水平 roof F_peak 九百八十九点五 TFLOPS 斜线 I 乘 BW 三点三五 TB/s ridge 约二百九十五；A 四百七百 compute-bound u_F 七十点七百分比，B 二点五七点一二五 memory-bound u_B 八十五点一百分比，D 二点五二点五八 latency-bound loss 六十九点二百分比，E 零点零八三零点二三八 elementwise；D 到 B 垂直上移 ILP 一到四 C 六十四到二百五十六 sectors，点标 D 非 C 避并发符号冲突，MFU_step 零点三六八百分比目标是 u_B 与 duty' }).svg();
}

/* ============================================================
 * 11.2 §7（afterHeading）— Profiling 四读数差 + 采样偏差三源
 * ============================================================ */
function profilingOverhead() {
  const UID = 'g11m';
  const body = [];
  body.push(gradDefs(UID, [['ncu', '#f8ebe6', '#f1d8cf'], ['nsys', '#ecf2ec', '#dfe9df'], ['soft', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '测量本身改变被测量：NCU 默认冷 cache + 锁频 + 串行，不是生产态；跨工具比时长先统一设定', { size: 12, color: 'var(--ink-soft)' }));

  // 四读数差对比表卡
  body.push(gradCard(UID, 'ncu', 36, 52, 320, 30, '#cf9d92', 6));
  body.push(`<text class="dia-title" x="196" y="72" text-anchor="middle" font-size="11.5">Nsight Compute（kernel replay）</text>`);
  body.push(gradCard(UID, 'nsys', 364, 52, 320, 30, '#a9bfa9', 6));
  body.push(`<text class="dia-title" x="524" y="72" text-anchor="middle" font-size="11.5">Nsight Systems（单 pass）</text>`);
  const diffs = [
    ['时钟', 'locks SM clocks（锁到 boost）', 'does not lock clocks'],
    ['cache', 'flushes all caches between passes', 'does not flush any caches'],
    ['串行化', 'serializes launches（除非专用 replay）', 'does not serialize launches'],
    ['时长测法', 'gpu__time_duration（单 kernel）', 'CUPTI workload 时长（含间隙）'],
  ];
  diffs.forEach(([k, a, b], i) => {
    const y = 90 + i * 34;
    body.push(cap(36, y + 12, k, { size: 9.5, weight: '650' }));
    body.push(gradCard(UID, 'ncu', 100, y, 256, 28, '#cf9d92', 5));
    body.push(cap(112, y + 18, a, { size: 8, color: 'var(--ink-soft)' }));
    body.push(gradCard(UID, 'nsys', 364, y, 320, 28, '#a9bfa9', 5));
    body.push(cap(376, y + 18, b, { size: 8, color: 'var(--ink-soft)' }));
  });

  body.push(cap(36, 246, '采样偏差三源：① 短 kernel 多 pass 误差（稳态 generally > 20 µs，3.2 μs elementwise 落在敏感区）', { size: 9.5 }));
  body.push(cap(36, 264, '② 异步引擎干扰（copy engine 与 SM 共享 L2/DRAM/PCIe/NVLink，空闲 GPU 上 profiling）', { size: 9.5 }));
  body.push(cap(36, 282, '③ 时间采样混叠（nsys GPU metrics 默认 10000 Hz、CPU IP 统计采样；周期合拍系统性偏读）', { size: 9.5 }));
  body.push(callout(36, 296, 648, '坑：拿 NCU 时长直接减 nsys 时长当「开销」—— 差值混着时钟态/冷 cache/串行化三个读数差，可能为负也可能数倍', { size: 9.5 }));
  body.push(cap(36, 340, '两条边界：热节流硬件主导，工具锁频压不住（诊断归 11.3）；MIG 分区上 --clock-control 失败或被静默忽略', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 358, '对策：cache 敏感用 --replay-mode application --cache-control none；对比实验采集设置逐次相同；NCU 期间不能用 host 计时/CUDA event 推时长', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 374, body, { label: 'Profiling 四读数差 NCU 对 nsys：时钟锁 boost 对不锁，cache flush 对不 flush，串行化对不串行，时长 gpu__time_duration 单 kernel 对 CUPTI 含间隙；采样偏差三源短 kernel 多 pass 误差稳态大于二十微秒、异步引擎干扰、时间采样混叠一万 Hz；拿 NCU 减 nsys 当开销混三个读数差可能为负，热节流锁频压不住 MIG 上锁频失效' }).svg();
}

/* ============================================================
 * 11.2 §8（afterHeading）— 通信基准：nvbandwidth 天花板 vs nccl-tests 达成值
 * ============================================================ */
function commBench() {
  const UID = 'g11n';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '两个工具两个数：nvbandwidth 测拷贝天花板（硬件库存），nccl-tests 测集合达成值（负载）—— 先确认天花板再算利用率', { size: 12, color: 'var(--ink-soft)' }));

  body.push(dualRow(UID, 'warm', 36, 52, 320, 76, '#cbb98d', 'nvbandwidth', 'CE / SM 两类拷贝', '天花板', 'spin kernel + events · 3 采样中位数'));
  body.push(cap(52, 116, 'D2D 同卡报值对 HBM 峰值须 ×2（读+写）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(dualRow(UID, 'cool', 364, 52, 320, 76, '#9fb0c6', 'nccl-tests', 'algbw / busbw 两个带宽', '达成值', 'busbw 对硬件瓶颈段，可与峰值直比'));
  body.push(cap(380, 116, 'bidirectional 报值是每方向、非双向总和', { size: 8.5, color: 'var(--ink-faint)' }));

  // algbw → busbw 链
  body.push(cap(36, 156, '全数字核对（n=8、M=1 GB、t=4.75 ms，教学假设；式 7）：', { size: 10.5 }));
  const chain = [[36, 150, 'algbw = M/t', '210.5 GB/s'], [226, 150, '× 2(n-1)/n', '= × 1.75'], [416, 268, 'busbw = 368.4 GB/s', '对模型 370.8 差 0.6%']];
  chain.forEach(([x, w, t, s], i) => {
    const hot = i === 2;
    body.push(gradCard(UID, hot ? 'seal' : 'soft', x, 168, w, 50, hot ? '#a83228' : '#aebcd2', 8));
    body.push(cap(x + w / 2, 188, t, { mono: true, size: 11, anchor: 'middle', color: hot ? 'var(--paper-raised)' : 'var(--ink)', weight: hot ? '650' : undefined }));
    body.push(cap(x + w / 2, 206, s, { mono: true, size: 8.5, anchor: 'middle', color: hot ? 'var(--paper-raised)' : 'var(--ink-faint)' }));
  });
  [[186, 226], [376, 416]].forEach(([a, b], i) => {
    body.push(edge([a, 193], [b, 193], { pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(b, 193, 1, 0));
  });

  body.push(cap(36, 240, 'busbw 368.4 对 NCCL 模型 370.8 差 0.6% —— 来自延迟项与 t 舍入（α 项确定性折扣），不是配置问题', { size: 9.5 }));
  body.push(cap(36, 258, '大消息极限 busbw 收敛到有效带宽；显著低于 370.8 才是配置问题（查 rail 映射/多 channel/GDR/拥塞）', { size: 9.5 }));
  body.push(callout(36, 272, 648, '已发表实测：NCCL 2.4 blog Summit 24,576 GPUs 双树对 ring 延迟最高 180× 改善（系统级实测，与纯延迟项理论比 731× 两个数勿混）', { size: 9.5 }));
  body.push(cap(36, 316, '读法：小消息段延迟项主导 busbw 低；NVLink 域内趋有效 370.8 GB/s，rail-optimized 跨机趋 per-rail NIC 线速 50 GB/s', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 332, body, { label: '通信基准两工具：nvbandwidth 测拷贝天花板 CE SM 两类 spin kernel events 三采样中位数 D2D 须乘二，nccl-tests 测集合达成值 algbw busbw busbw 对硬件瓶颈段；全数字核对 n 八 M 一 GB t 四点七五 ms algbw 二百一十点五乘一点七五得 busbw 三百六十八点四对模型三百七十点八差零点六百分比非配置问题，Summit 两万四千五百七十六 GPU 双树对 ring 一百八十倍改善' }).svg();
}

/* ============================================================
 * 11.2 §9（afterHeading）— DCGM 机群监控 vs profiling 分层 + diag
 * ============================================================ */
function dcgmMonitor() {
  const UID = 'g11o';
  const body = [];
  body.push(gradDefs(UID, [['dcgm', '#ecf2ec', '#dfe9df'], ['nsys', '#eef1f4', '#e2e7ec'], ['ncu', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '监控与 profiling 是两层工具：DCGM 机群常驻低开销筛查，异常触发后 nsys → NCU 下钻归因，不能互相替代', { size: 12, color: 'var(--ink-soft)' }));

  // 三层工具卡（左名/作用域，右开销/粒度）
  const tools = [
    ['dcgm', '#a9bfa9', 'DCGM', '机群常驻 · 采样时间平均', '低', '设备 / field'],
    ['nsys', '#aebcd2', 'nsys', '单进程 · 单 pass trace', '低–中', 'API / kernel / NVTX'],
    ['ncu', '#cf9d92', 'NCU', '单 kernel · replay 多 pass', '高', 'kernel / SASS'],
  ];
  tools.forEach(([g, stroke, name, scope, cost, gran], i) => {
    const y = 52 + i * 70;
    body.push(gradCard(UID, g, 36, y, 648, 50, stroke, 8));
    body.push(`<text class="dia-title" x="52" y="${y + 22}" font-size="13">${name}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 40}" font-size="9">${scope}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 22}" text-anchor="end" font-size="11.5" fill="${i === 2 ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${i === 2 ? ' font-weight="650"' : ''}>开销 ${cost}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 40}" text-anchor="end" font-size="9">${gran}</text>`);
  });
  // 下钻箭头
  body.push(`<path class="dia-edge strong" d="M 360 102 V 122"/>`);
  body.push(`<path class="dia-edge strong" d="M 360 172 V 192"/>`);
  body.push(cap(372, 116, '异常触发下钻', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 262, 'PROF 利用率族（active 周期占比）：GR_ENGINE 1001 / SM 1002 / OCCUPANCY 1003 / TENSOR 1004 / DRAM 1005 / FP32 1007 / FP16 1008', { size: 9 }));
  body.push(cap(36, 280, '设备状态族：SM_CLOCK 100 / GPU_TEMP 150 / MEMORY_TEMP 140 / ENERGY 156；field ID 版本化常量、名称随版本漂移', { size: 9, color: 'var(--ink-faint)' }));
  body.push(callout(36, 294, 648, '坑：DCGM DRAM active ratio（1005）≠ u_B —— active 周期占比 ≠ 字节÷峰值；u_B 权威读数在 NCU SOL，DCGM 只是筛查信号', { size: 9.5 }));
  body.push(cap(36, 338, 'diag run level（高级含低级）：r1 <2.5 s · r2 8GPU <10.5 min · r3 <35 min（内嵌 nvbandwidth/nccl_tests）· r4 <2.25 h；r2 vs r4 约 13× 成本差', { size: 9 }));
  body.push(cap(36, 356, '用法：DCGM 常驻筛查趋势 → 异常 nsys/NCU 下钻 → 故障确诊与恢复归 11.3；低于采样间隔的瞬时尖峰不可见，「监控没报」≠「没发生过」', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 372, body, { label: 'DCGM 机群监控对 profiling 分层：DCGM 机群常驻采样时间平均低开销设备 field，nsys 单进程单 pass 低中开销 API kernel NVTX，NCU 单 kernel replay 多 pass 高开销 kernel SASS，异常触发下钻；PROF 利用率族 active 周期占比 GR SM OCCUPANCY TENSOR DRAM，DCGM DRAM active 不等于 u_B 权威在 NCU SOL；diag r1 小于二点五秒 r2 八 GPU 小于十点五分 r3 小于三十五分内嵌 nvbandwidth nccl_tests r4 小于二点二五小时约十三倍成本差' }).svg();
}

/* ============================================================
 * 11.3 §2（block 0）— 故障检出-定位-处置链 → 系统层恢复 → 集群指针
 * ============================================================ */
function faultChain() {
  const UID = 'g11p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['ev', '#f8ebe6', '#f1d8cf'], ['det', '#f3f1ea', '#e8e4d8'], ['loc', '#ecf0f6', '#dfe6ef'], ['act', '#f0f0f4', '#e2e2ea'], ['rec', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'GPU 故障：检出 → 定位 → 处置（机制，本章）→ 系统层恢复（策略）→ 集群编排（另见 cluster）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'ev', 250, 52, 220, 32, '#cf9d92', 8));
  body.push(`<text class="dia-title" x="360" y="73" text-anchor="middle" font-size="11.5">故障事件（硬件侧）</text>`);

  body.push(zone({ x: 36, y: 100, w: 648, h: 64, label: '检出面（§3-7）' }));
  ['XID（kernel log）', 'ECC 计数', '链路计数器', '温度功率'].forEach((t, i) => {
    body.push(gradCard(UID, 'det', 52 + i * 158, 130, 140, 28, '#c6c0af', 6));
    body.push(`<text class="dia-title" x="${52 + i * 158 + 70}" y="148" text-anchor="middle" font-size="9">${t}</text>`);
  });

  body.push(gradCard(UID, 'loc', 250, 180, 220, 36, '#aebcd2', 8));
  body.push(`<text class="dia-title" x="360" y="196" text-anchor="middle" font-size="10.5">定位：哪个子系统？</text>`);
  body.push(`<text class="dia-sub" x="360" y="210" text-anchor="middle" font-size="7.5">app bug 还是 HW？（XID 分类 §4 + 归因表）</text>`);

  body.push(zone({ x: 36, y: 232, w: 648, h: 64, label: '处置（§3-7）' }));
  ['RESTART_APP', 'RESET_GPU（deferred）', 'Drain and Reset', 'RMA'].forEach((t, i) => {
    body.push(gradCard(UID, 'act', 52 + i * 158, 262, 140, 28, '#b6b6c4', 6));
    body.push(`<text class="dia-title dia-mono" x="${52 + i * 158 + 70}" y="280" text-anchor="middle" font-size="7.5">${t}</text>`);
  });

  body.push(zone({ x: 36, y: 312, w: 648, h: 72, label: '系统层恢复（直接用前面章节的结论）' }));
  body.push(gradCard(UID, 'rec', 52, 342, 300, 40, '#a9bfa9', 7));
  body.push(`<text class="dia-title" x="202" y="359" text-anchor="middle" font-size="9.5">serving：rerouting 到健康实例</text>`);
  body.push(`<text class="dia-sub" x="202" y="375" text-anchor="middle" font-size="7.5">ms 级缺口（inference 8.5 §6）</text>`);
  body.push(gradCard(UID, 'rec', 368, 342, 300, 40, '#a9bfa9', 7));
  body.push(`<text class="dia-title" x="518" y="359" text-anchor="middle" font-size="8.5">training：隔离坏卡 → 换卡 → checkpoint 续训</text>`);
  body.push(`<text class="dia-sub" x="518" y="375" text-anchor="middle" font-size="7.5">training 7.4 §5-6</text>`);

  body.push(gradCard(UID, 'det', 230, 400, 260, 40, '#c6c0af', 7));
  body.push(`<text class="dia-title" x="360" y="417" text-anchor="middle" font-size="10">集群级编排 → cluster 维度</text>`);
  body.push(`<text class="dia-sub" x="360" y="433" text-anchor="middle" font-size="7.5">节点 drain / 备机池 / 作业重调度</text>`);

  [['M 360 84 V 100', 0], ['M 360 164 V 180', 0.3], ['M 360 216 V 232', 0.6], ['M 360 296 V 312', 0.9], ['M 360 384 V 400', 1.2]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.0));
    body.push(arrowHead(360, parseFloat(d.split('V ')[1]), 0, 1));
  });

  body.push(callout(36, 452, 648, '三层各消费下一层结论：硬件侧给出「哪张卡、哪个子系统、什么动作」，系统层决定「何时迁请求/重启/续训」，集群编排节点级动作', { size: 9.5 }));
  body.push(cap(36, 496, '前提：故障已被检出并定位到具体卡与子系统 —— rerouting 要知道哪张卡坏，checkpoint 恢复要知道换哪张卡，SDC 判据要知道对哪个 rank 定点测试', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 512, body, { label: 'GPU 故障检出定位处置链：故障事件硬件侧经检出面 XID kernel log ECC 计数链路计数器温度功率，定位哪个子系统 app bug 还是 HW，处置 RESTART_APP RESET_GPU deferred Drain and Reset RMA，接系统层恢复 serving rerouting 到健康实例 ms 级缺口与 training 隔离坏卡换卡 checkpoint 续训，最后集群级编排节点 drain 备机池作业重调度归 cluster 维度；三层各消费下一层结论' }).svg();
}

/* ============================================================
 * 11.3 §4（block 1）— XID 分类处置树 + 154 五档 + 代际漂移
 * ============================================================ */
function xidTree() {
  const UID = 'g11q';
  const body = [];
  body.push(gradDefs(UID, [['app', '#ecf2ec', '#dfe9df'], ['ue', '#f5efe2', '#ece0c8'], ['remap', '#f5efe2', '#ece0c8'], ['fail', '#f8ebe6', '#f1d8cf'], ['link', '#ecf0f6', '#dfe6ef'], ['bus', '#f8ebe6', '#f1d8cf'], ['rec', '#f0f0f4', '#e2e2ea'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'XID 分类处置：先分类再动作 —— 31/43 多 app bug，48 HW only，74 Blackwell → 149（Release 620）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'rec', 36, 52, 160, 36, '#b6b6c4', 7));
  body.push(`<text class="dia-title dia-mono" x="116" y="74" text-anchor="middle" font-size="9.5">dmesg: NVRM: Xid</text>`);
  body.push(`<line class="dia-edge strong" x1="116" y1="88" x2="116" y2="363"/>`);

  const rows = [
    { y: 96, code: '13/31/43', g: 'app', stroke: '#a9bfa9', main: 'app 级：重启 app + memcheck 查代码', sub: '31 重复同一 GPU → dcgmi diag（EUD）排 HW' },
    { y: 138, code: '48/94', g: 'ue', stroke: '#cbb98d', main: 'contained UE：重启受影响 app，方便时 reset', sub: 'SRAM DBE → 查 sram_threshold_exceeded flag' },
    { y: 180, code: '63', g: 'remap', stroke: '#cbb98d', main: 'remap 记录：安排 reset（deferred）使 pending 生效', sub: '63/64/177 给定 ECC 事件只见三者之一' },
    { y: 222, code: '64/95', g: 'fail', stroke: '#cf9d92', main: 'remap 失败 / uncontained：立即 reset', sub: '64 才需立即 RESET_GPU / CONTACT_SUPPORT' },
    { y: 264, code: '74 / 149', g: 'link', stroke: '#aebcd2', main: '查 nvlink 计数器与对端（74 可远端同情错误）', sub: '74 Hopper 及更早 / 149 Blackwell NVLink5' },
    { y: 306, code: '79', g: 'bus', stroke: '#cf9d92', main: 'PCIe 不可达：查 kernel PCI log，CONTACT_SUPPORT', sub: '掉总线非重启 app 能解决，通常节点级干预' },
    { y: 348, code: '154', g: 'rec', stroke: '#b6b6c4', main: '读 recovery action 五档，定处置级别', sub: '先读 154 定级别，再回查触发它的具体 XID' },
  ];
  rows.forEach((r, i) => {
    body.push(`<line class="dia-edge" x1="116" y1="${r.y + 15}" x2="150" y2="${r.y + 15}"/>`);
    body.push(gradCard(UID, r.g, 150, r.y, 120, 30, r.stroke, 6));
    body.push(`<text class="dia-title dia-mono" x="210" y="${r.y + 19}" text-anchor="middle" font-size="9.5">${r.code}</text>`);
    body.push(`<path class="dia-edge" d="M 270 ${r.y + 15} H 286"/>`);
    body.push(arrowHead(286, r.y + 15, 1, 0));
    body.push(cap(292, r.y + 13, r.main, { size: 8.5 }));
    body.push(cap(292, r.y + 27, r.sub, { size: 7.5, color: 'var(--ink-faint)' }));
    if (i === 0) body.push(easePulse(`M 116 ${r.y + 15} H 150`, 0.2, 1.2));
  });

  body.push(cap(36, 396, 'XID 154 汇总 recovery action 五档：None / Drain P2P / Drain and Reset / GPU Reset Required / Node Reboot Required', { size: 8.5 }));
  body.push(cap(36, 412, '74 可能是远端故障「同情错误」：远端 GPU 挂掉本端也报 74 —— 先用 nvidia-smi nvlink 查链路状态与对端再定界', { size: 8.5 }));

  body.push(callout(36, 428, 648, '代际漂移：74 适用列 B-x00/GB-x00/Rubin = NO → Blackwell NVLink5 错误报 149 NETIR（按 144-150 decode 表解码再定处置）', { h: 60, size: 9 }));
  body.push(cap(52, 478, 'SXid 仅 Hopper 及更早；NVL72 交换侧错误走 Fabric Manager 机制，勿把 SXid 表套到 NVL72', { size: 9, color: 'var(--seal-deep)' }));

  return scene(720, 500, body, { label: 'XID 分类处置树：dmesg NVRM Xid 分七支，十三三十一四十三 app 级重启 app memcheck 查代码三十一重复同一 GPU 走 dcgmi diag EUD，四十八九十四 contained UE 重启受影响 app 方便时 reset，六十三 remap 记录安排 deferred reset，六十四九十五 remap 失败 uncontained 立即 reset，七十四 Hopper 一百四十九 Blackwell 查 nvlink 计数器与对端，七十九 PCIe 不可达 CONTACT_SUPPORT，一百五十四读 recovery action 五档；七十四 Blackwell 不适用报一百四十九 NETIR，SXid 仅 Hopper 及更早 NVL72 走 Fabric Manager' }).svg();
}

/* ============================================================
 * 11.3 §7（block 2）— 健康检查四层 + diag r1-r4 + RMA 边界
 * ============================================================ */
function healthLayers() {
  const UID = 'g11r';
  const body = [];
  body.push(gradDefs(UID, [['b1', '#ecf2ec', '#dfe9df'], ['b2', '#f7edde', '#f0e1c8'], ['b3', '#eef1f4', '#e2e7ec'], ['b4', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '健康检查四层（被动 → 主动 → 带外）：DCGM 常驻筛查 → 异常触发 nsys/NCU 下钻 → 故障确诊', { size: 12, color: 'var(--ink-soft)' }));

  const bands = [
    { y: 52, h: 72, g: 'b1', stroke: '#a9bfa9', label: '持续监控（in-band）：DCGM 字段 / nvidia-smi', lines: [
      'ECC 计数（volatile/aggregate）· row remap · NVLink CRC/replay/recovery',
      '温度功率 · throttle 计数器（μs）· PCIe replay（202）',
    ] },
    { y: 136, h: 64, g: 'b2', stroke: '#cbb98d', label: '事件驱动：XID（kernel log）→ 分类处置（§4）', lines: [
      'DCGM Field Value Watches / Active Health Checks / Policy Notification',
      '监控到动作的闭环不需要人盯日志',
    ] },
    { y: 212, h: 64, g: 'b3', stroke: '#aebcd2', label: '主动诊断：dcgmi diag r1-r4（作业前门 / 定位 / 体检）', lines: [
      'r1/r2 作业前快速门 · r3 故障定位（内嵌 nvbandwidth/nccl_tests）· r4 深度体检',
      'dcgmi diag -r 3 / -r "pcie,diagnostic" / -p diagnostic.test_duration=300.0',
    ] },
    { y: 288, h: 64, g: 'b4', stroke: '#cf9d92', label: '带外（out-of-band）：BMC / SMBPBI flag', lines: [
      'SRAM threshold 等 flag 经 in-band（NVML）+ out-of-band（SMBPBI）两路可读',
      'RMA 判定：Field Diagnostic（§3.4）—— DCGM diag 不服务 RMA',
    ] },
  ];
  bands.forEach((b, i) => {
    body.push(gradCard(UID, b.g, 36, b.y, 648, b.h, b.stroke, 8));
    body.push(`<text class="dia-title" x="52" y="${b.y + 22}" font-size="11">${b.label}</text>`);
    b.lines.forEach((t, j) => body.push(cap(52, b.y + 40 + j * 18, t, { size: 8.5, color: 'var(--ink-soft)' })));
    if (i < 3) {
      const d = `M 360 ${b.y + b.h} V ${bands[i + 1].y}`;
      body.push(`<path class="dia-edge strong" d="${d}"/>`);
      body.push(easePulse(d, i * 0.3, 1.0));
      body.push(arrowHead(360, bands[i + 1].y, 0, 1));
    }
  });

  body.push(cap(36, 372, 'diag run level（高级含低级）：r1 <2.5 s（software）· r2 8GPU <10.5 min（+pcie/memory）· r3 <35 min（+nvbandwidth/nccl_tests）· r4 <2.25 h（+memtest/pulse）', { size: 8.5 }));
  body.push(cap(36, 390, '用法分层：r1/r2 作业前快速门 · r3 故障定位（XID 31 重复同一 GPU → RUN_DCGMEUD）· r4 周期性维护；r2 vs r4 约 13× 成本差', { size: 9 }));
  body.push(callout(36, 402, 648, '边界（官方逐字）：DCGM diag 不提供全面硬件诊断、不主动修复、不替代 Field Diagnostic、不服务 RMA 流程 —— RMA 判定归 Field Diagnostic', { size: 9 }));

  return scene(720, 446, body, { label: '健康检查四层被动到主动到带外：持续监控 in-band DCGM 字段 nvidia-smi 盯 ECC 计数 row remap NVLink CRC replay recovery 温度功率 throttle 计数器，事件驱动 XID kernel log 分类处置加 DCGM watch policy 通知，主动诊断 dcgmi diag r1 到 r4 作业前门定位体检 r3 内嵌 nvbandwidth nccl_tests，带外 BMC SMBPBI flag RMA 判定 Field Diagnostic；diag r1 小于二点五秒 r2 八 GPU 小于十点五分钟 r3 小于三十五分钟 r4 小于二点二五小时约十三倍成本差，DCGM diag 不替代 Field Diagnostic 不服务 RMA' }).svg();
}

/* ============================================================
 * 11.3 §3（afterHeading）— ECC CE/UE + containment + remap 512/64 + RMA
 * ============================================================ */
function eccRemap() {
  const UID = 'g11s';
  const body = [];
  body.push(gradDefs(UID, [['ce', '#ecf2ec', '#dfe9df'], ['ue', '#f8ebe6', '#f1d8cf'], ['cont', '#ecf2ec', '#dfe9df'], ['unc', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'ECC 生产侧：CE = 趋势信号，UE = 事件信号 —— containment 限影响半径，row remap 512 = 8× legacy 64', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'soft', 250, 50, 220, 32, '#aebcd2', 7));
  body.push(`<text class="dia-title" x="360" y="71" text-anchor="middle" font-size="10.5">HBM bit flip（SECDED）</text>`);
  body.push(gradCard(UID, 'ce', 52, 100, 290, 56, '#a9bfa9', 8));
  body.push(`<text class="dia-title" x="197" y="122" text-anchor="middle" font-size="11">CE · 可纠正（SBE）</text>`);
  body.push(`<text class="dia-sub" x="197" y="142" text-anchor="middle" font-size="8">硬件修正 · 无 corruption · 计数累加作业无感</text>`);
  body.push(gradCard(UID, 'ue', 378, 100, 290, 56, '#cf9d92', 8));
  body.push(`<text class="dia-title" x="523" y="122" text-anchor="middle" font-size="11" style="fill:var(--seal-deep)" fill="var(--seal-deep)">UE · 不可纠正（DBE）</text>`);
  body.push(`<text class="dia-sub" x="523" y="142" text-anchor="middle" font-size="8">检得出、纠不了 · 数据不可信 → XID 48</text>`);
  body.push(cap(52, 172, '趋势信号（预防性维护输入 §8）', { size: 8.5, color: 'var(--ink-soft)' }));
  body.push(cap(378, 172, '事件信号（处置流程触发 §4）', { size: 8.5, color: 'var(--seal-deep)' }));
  [['M 300 82 C 250 82, 230 100, 197 100', 0], ['M 420 82 C 470 82, 490 100, 523 100', 0.3]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.2));
  });
  body.push(arrowHead(197, 100, 0, 1)); body.push(arrowHead(523, 100, 0, 1));

  body.push(cap(36, 192, '计数约定：volatile 自 driver load（无 persistence 每次 app 重置）/ aggregate 终身持久（Inforom）；breakdown Device Memory/Register File/L1/L2/Texture', { size: 8.5 }));

  body.push(zone({ x: 36, y: 206, w: 648, h: 68, label: 'Error containment（Ampere+）—— UE 影响限遭遇错误的 app，多数 UE 无需 reset' }));
  body.push(gradCard(UID, 'cont', 52, 236, 300, 28, '#a9bfa9', 6));
  body.push(`<text class="dia-title" x="202" y="254" text-anchor="middle" font-size="8.5">Contained（XID 94）· 限单 app → RESTART_APP</text>`);
  body.push(gradCard(UID, 'unc', 368, 236, 300, 28, '#cf9d92', 6));
  body.push(`<text class="dia-title" x="518" y="254" text-anchor="middle" font-size="8.5">Uncontained（XID 95）· 影响多 app → RESET_GPU</text>`);
  body.push(cap(36, 290, 'dynamic page offlining：driver 把 UE 所在 page 标不可用，当前与新 workload 不再分配 —— 可用容量可见地少一页（§7.3）', { size: 8.5 }));

  // row remap 容量生长条 + RAS Repair
  body.push(gradCard(UID, 'soft', 36, 306, 324, 110, '#aebcd2', 8));
  body.push(`<text class="dia-title" x="52" y="328" font-size="11">Row remapping（硬件换行）</text>`);
  body.push(cap(52, 348, '容量：row remap 512 vs legacy retirement 64 = 8×', { size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="356" width="${512 * 0.5}" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(314, 366, '512', { mono: true, size: 8.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="52" y="374" width="${64 * 0.5}" height="12" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(90, 384, '64（legacy）', { mono: true, size: 8.5 }));
  body.push(cap(52, 400, 'GPU reset 生效 · 终身持久 · 无软件空洞、容量不减', { size: 8 }));
  body.push(cap(52, 412, 'CE remap 可被 UE 替换（spare row 优先保 UE）', { size: 8 }));

  body.push(gradCard(UID, 'ue', 384, 306, 300, 110, '#cf9d92', 8));
  body.push(`<text class="dia-title" x="400" y="328" font-size="11" style="fill:var(--seal-deep)" fill="var(--seal-deep)">Blackwell RAS Repair（select 产品）</text>`);
  body.push(cap(400, 348, '同 bank 2 次 row remap 后，第 3 次 UE 触发', { size: 8.5 }));
  body.push(cap(400, 366, 'spare 粒度升级：DRAM channel 或 L2 slice', { size: 8.5 }));
  body.push(cap(400, 384, '成功标记 XID 160 · 需 reboot 生效', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(400, 400, '（比 row remap 的 GPU reset 更重一级）', { size: 8 }));
  body.push(cap(400, 412, 'repair 失败才继续 remap 直至 flag', { size: 8 }));

  body.push(`<rect x="36" y="432" width="648" height="44" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 450, 'RMA 触发 = 三条件析取（命题 1）：① bank 已 remap 8 UE rows 后再尝试 remap ② 对已 remap row 再尝试 remap（可总数 <8）③ 总数达 512 后再尝试 remap', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 466, '8 UE rows/bank 是充分路径非必要；SRAM threshold：parity >4 UCE/bank 或 SECDED >2/bank；Field Diagnostic 判 RMA（DCGM diag 不服务 RMA）', { size: 8.5, color: 'var(--seal-deep)' }));

  return scene(720, 486, body, { label: 'ECC 生产侧：HBM bit flip SECDED 分 CE 可纠正 SBE 硬件修正无 corruption 计数累加作业无感为趋势信号，UE 不可纠正 DBE 检得出纠不了数据不可信报 XID 四十八为事件信号；volatile 自 driver load aggregate 终身 Inforom；Ampere containment UE 限遭遇 app contained 九十四 RESTART_APP uncontained 九十五 RESET_GPU 多数无需 reset，page offlining 容量少一页；row remap 五百一十二对 legacy 六十四八倍 GPU reset 生效终身持久无软件空洞 CE 可被 UE 替换，Blackwell RAS Repair 同 bank 两次 remap 后第三次 UE 触发 channel 或 L2 slice 替换 XID 一百六十 reboot 生效；RMA 三条件析取八 UE rows per bank 充分非必要 SRAM parity 超四 SECDED 超二' }).svg();
}

/* ============================================================
 * 11.3 §5.2（afterHeading）— Thermal throttle：两级降频 + 吞吐上界
 * ============================================================ */
function thermalThrottle() {
  const UID = 'g11t';
  const body = [];
  body.push(gradDefs(UID, [['t1', '#ecf2ec', '#dfe9df'], ['t2', '#f5efe2', '#ece0c8'], ['t3', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'Thermal throttle：HW slowdown 核心频率 ÷2 或更多 → compute-bound 吞吐上界 ÷2，memory-bound 不变（命题 2）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：温度三档渐变卡
  const tiers = [
    ['t1', '#a9bfa9', 64, 'GPU Max Operating Temp', 'SW Thermal Slowdown 触发'],
    ['t2', '#cbb98d', 128, 'GPU Slowdown Temp', 'HW Thermal Slowdown 触发'],
    ['t3', '#cf9d92', 192, 'GPU Shutdown Temp', '关机保护'],
  ];
  tiers.forEach(([g, stroke, y, t, s]) => {
    body.push(gradCard(UID, g, 60, y, 210, 36, stroke, 7));
    body.push(`<text class="dia-title dia-mono" x="165" y="${y + 16}" text-anchor="middle" font-size="9">${t}</text>`);
    body.push(`<text class="dia-sub" x="165" y="${y + 30}" text-anchor="middle" font-size="7.5">${s}</text>`);
  });
  body.push(`<path class="dia-edge" d="M 165 100 V 128"/>`); body.push(arrowHead(165, 128, 0, 1));
  body.push(`<path class="dia-edge" d="M 165 164 V 192"/>`); body.push(arrowHead(165, 192, 0, 1));
  body.push(cap(172, 118, 'SW：软件算法降频低于 requested', { size: 7.5 }));
  body.push(cap(172, 182, 'HW：核心频率砍半或更多', { size: 7.5, color: 'var(--seal-deep)' }));
  body.push(cap(60, 244, '温度升高依次触发三档（nvidia-smi 温度字段）', { size: 8.5 }));

  // 右：频率/峰值生长条
  body.push(cap(340, 64, 'H100 FP32（1980 MHz 域，1.1 §3）：', { size: 9.5 }));
  body.push(cap(470, 87, '正常 boost', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="480" y="76" width="${1980 * 0.07}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(626, 87, '1980 MHz', { mono: true, size: 8.5 }));
  body.push(cap(470, 109, 'HW slowdown（边界值）', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="480" y="98" width="${990 * 0.07}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(556, 109, '990 MHz（÷2）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(470, 139, 'FP32 峰值上界', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="480" y="128" width="${66.9 * 2}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(620, 139, '66.9 TFLOPS', { mono: true, size: 8.5 }));
  body.push(cap(470, 161, '降频后', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="480" y="150" width="${33.45 * 2}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(554, 161, '33.45 TFLOPS（÷2）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(340, 190, 'compute-bound kernel 原跑 80% 峰值（53.5 TFLOPS）→ 上界掉到 26.8 TFLOPS', { size: 9 }));
  body.push(cap(340, 210, 'memory-bound kernel 上界 = I·BW（HBM 3352 GB/s）—— 不随核心频率变', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(340, 228, '「降频伤算力不伤带宽」的定量形式（roofline 水平支 ∝ f，斜支由 HBM 几何定）', { size: 8.5 }));

  // 底：φ 占比生长条
  body.push(cap(36, 268, 'throttle 时间占比 φ（教学模型：throttle 期间恰减半、kernel compute-bound）：X_eff ≤ X(1 − φ/2)（式 1）', { size: 10 }));
  body.push(cap(176, 291, 'φ = 0.10', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.5" x="186" y="280" width="${95 * 3}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(479, 291, '无 throttle 的 95%', { mono: true, size: 9 }));
  body.push(cap(176, 313, 'φ = 0.50', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.6" x="186" y="302" width="${75 * 3}" height="14" rx="3" fill="#cbb98d"/>`);
  body.push(cap(419, 313, '75%', { mono: true, size: 9 }));
  body.push(callout(36, 330, 648, '偶发 throttle 代价小，持续占比才是冷却系统问题的信号（§8 预防性维护）—— 查冷却而非查 GPU', { size: 9.5 }));
  body.push(cap(36, 374, '监控面：clocks_event_reasons_counters（μs）：sw_thermal / hw_thermal / sw_power_cap / hw_power_brake / sync_boost 各一路', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 392, '约定：假设降频后 kernel 仍处原 roofline 区；若降频把工作点推过 ridge 须用 min 式重判；「减半」取官方「factor of 2 or more」边界值', { size: 8.5, color: 'var(--ink-faint)' }));

  return scene(720, 408, body, { label: 'Thermal throttle 两级降频：温度三档 Max Operating Temp 触发 SW Thermal Slowdown 软件降频、Slowdown Temp 触发 HW Thermal Slowdown 核心频率砍半或更多、Shutdown Temp 关机保护；H100 FP32 一千九百八十 MHz 峰值六十六点九 TFLOPS，HW slowdown 边界值九百九十 MHz 峰值上界三十三点四五减半，原跑八十百分比峰值五十三点五的 compute-bound kernel 上界掉到二十六点八，memory-bound 上界 I 乘 BW 不随频率变；占比 φ 式 X_eff 不大于 X 乘一减 φ 除二，φ 零点一得九十五百分比 φ 零点五得七十五百分比，持续占比是冷却问题信号' }).svg();
}

/* ============================================================
 * 11.3 §6（afterHeading）— 链路三族计数器 + replay goodput + link 降级
 * ============================================================ */
function linkDegradation() {
  const UID = 'g11u';
  const body = [];
  body.push(gradDefs(UID, [['crc', '#ecf2ec', '#dfe9df'], ['rep', '#f5efe2', '#ece0c8'], ['rec', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['soft', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'NVLink/IB 链路错误：三族计数器严重度阶梯 —— replay goodput = BW(1−p)，link 降级按 link 计（18 断 1 → 94.4%）', { size: 12, color: 'var(--ink-soft)' }));

  // 三族阶梯渐变卡
  const fams = [
    ['crc', '#a9bfa9', 36, 'CRC flit error', '400 系列 / total 409 · 物理层误码', '轻：replay 消化'],
    ['rep', '#cbb98d', 260, 'replay error', '420 系列 / total 429 · 链路层重传', '中：误码率趋势信号'],
    ['rec', '#cf9d92', 484, 'recovery error', '430 系列 / total 439 · 重训练/重建链', '重：链路短暂不可用 → XID 74/149'],
  ];
  fams.forEach(([g, stroke, x, t, s, sev]) => {
    body.push(gradCard(UID, g, x, 56, 200, 64, stroke, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 100}" y="78" text-anchor="middle" font-size="10">${t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 100}" y="94" text-anchor="middle" font-size="7">${s}</text>`);
    body.push(`<text class="dia-sub" x="${x + 100}" y="110" text-anchor="middle" font-size="7.5"${g === 'rec' ? ' style="fill:var(--seal-deep)" fill="var(--seal-deep)"' : ''}>${sev}</text>`);
  });
  [['M 236 88 H 260', 0], ['M 460 88 H 484', 0.4]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.2));
    body.push(arrowHead(parseFloat(d.split('H ')[1]), 88, 1, 0));
  });
  body.push(cap(248, 80, '升级', { size: 7.5, anchor: 'middle' }));
  body.push(cap(472, 80, '升级', { size: 7.5, anchor: 'middle' }));
  body.push(cap(36, 140, 'flit = 链路层传输/检错最小单位；replay 与 IB link-level retry 结构相同（传输层不感知）；recovery = 链路级事件（重训练期间不可用）', { size: 8.5 }));

  // 左：goodput
  body.push(cap(36, 168, '命题 3 · 几何重传：BW_eff = BW(1−p)（式 2）', { size: 9.5 }));
  const gp = [['p = 10⁻⁶', '损失 0.0001%（可忽略）'], ['p = 0.01', '损失 1%'], ['p = 0.1', '损失 10%']];
  gp.forEach(([a, b], i) => {
    const y = 186 + i * 18;
    body.push(cap(52, y, a, { mono: true, size: 9 }));
    body.push(cap(150, y, b, { size: 9, color: i === 0 ? 'var(--ink-soft)' : 'var(--seal-deep)' }));
  });
  body.push(cap(36, 248, '偶发 CRC 不必惊慌 —— 威胁是误码率趋势（物理层劣化前兆）', { size: 8.5 }));
  body.push(cap(36, 264, '与 recovery 事件（集合 max 语义下全局停顿）', { size: 8.5, color: 'var(--seal-deep)' }));

  // 右：link 降级（18 格，断 1 朱砂）
  body.push(cap(384, 168, 'H100 NVLink 18 link × 25 GB/s 单向（7.1）', { size: 9.5 }));
  for (let j = 0; j < 18; j++) {
    const failed = j === 8;
    body.push(`<rect x="${384 + j * 15}" y="182" width="12" height="34" rx="2" fill="${failed ? '#a83228' : '#c9c4b8'}" stroke="${failed ? '#a83228' : '#a9a498'}" stroke-width="0.8"/>`);
    if (failed) body.push(cap(384 + j * 15 + 6, 230, '断 1', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  }
  body.push(cap(384, 248, 'k=1 → 17×25 = 425 GB/s = 满配 450 的 94.4%', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 264, 'k=2 → 400（88.9%）；双向同比例（850 对 900 GB/s）', { size: 8.5 }));

  body.push(cap(36, 292, '单 link 断只损失 ~5.6%，为何紧急？集合取 max（9.3 §7）：经过降级 link 的 rank 变慢，整个集合被它拖住', { size: 9.5 }));
  body.push(cap(36, 310, '9.3 IB 算例结构相同：n=16、M=1 GB，一条 rail 50→25 GB/s，集合完成 37.5→75 ms 翻倍 —— NVLink 域同样成立（粒度 rail→link）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(callout(36, 324, 648, '坑：偶发 CRC ≠ 链路故障（replay 消化，代价 ~p）；「无 XID」≠ 链路健康（计数器可在 XID 前持续上涨）—— 看趋势与 recovery，不看单点计数', { size: 9 }));
  body.push(cap(36, 368, '诊断：nvidia-smi nvlink -e 定位错误上涨 link → 查对端（74 同情错误 §4.2）→ 隔离/换缆（cable/connector/transceiver/seating/thermal）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 384, body, { label: 'NVLink IB 链路错误三族计数器严重度阶梯：CRC flit error 四百系列 total 四百零九物理层误码轻 replay 消化，replay error 四百二十系列 total 四百二十九链路层重传中误码率趋势信号，recovery error 四百三十系列 total 四百三十九重训练重建链重链路短暂不可用升级 XID 七十四一百四十九；命题三几何重传 goodput BW 乘一减 p，p 百万分之一损失零点零零零一百分比可忽略 p 零点零一损失一百分比 p 零点一损失十百分比；H100 十八 link 乘二十五 GB/s 单向断一 k 等于一十七乘二十五四百二十五满配四百五十的九十四点四百分比 k 二四百八百八十九百分比，集合取 max 降级 rank 拖住整体九点三算例三十七点五变七十五毫秒翻倍' }).svg();
}

/* ============================================================
 * 11.3 §8（afterHeading）— 预防性维护三趋势信号 + 处置-恢复衔接
 * ============================================================ */
function preventiveMaint() {
  const UID = 'g11v';
  const body = [];
  body.push(gradDefs(UID, [['ecc', '#f5efe2', '#ece0c8'], ['temp', '#f8ebe6', '#f1d8cf'], ['link', '#ecf0f6', '#dfe6ef'], ['seal', '#c4503f', '#a83228'], ['rec', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '事后处置不如事前换卡：三个趋势信号对应三个子系统，在升级成 XID / 作业中断之前介入', { size: 12, color: 'var(--ink-soft)' }));

  const trends = [
    ['ecc', '#cbb98d', 'ECC 趋势', 'aggregate 计数单调增（Inforom 终身）', 'CE remap 上涨 = bank 劣化前兆', 'UE remap 逼近 8/bank、512 total → 提前换卡'],
    ['temp', '#cf9d92', '温度趋势', 'throttle 占比 φ 持续上涨 = 散热劣化', '查冷却（风扇/冷板/气流）而非查 GPU', 'HW Power Brake 频发 → 查供电（§5.3）'],
    ['link', '#aebcd2', '链路质量', 'CRC/replay 错误率趋势上涨', '+ recovery 事件 = 物理层劣化', '升级成 XID 74/149 之前换缆'],
  ];
  trends.forEach(([g, stroke, t, s1, s2, s3], i) => {
    const x = 36 + i * 222;
    body.push(gradCard(UID, g, x, 52, 204, 130, stroke, 8));
    body.push(`<text class="dia-title" x="${x + 16}" y="76" font-size="13">${t}</text>`);
    body.push(cap(x + 16, 100, s1, { size: 8.5, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 122, s2, { size: 8.5, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 144, s3, { size: 8.5, color: 'var(--seal-deep)' }));
    body.push(`<text class="dia-sub" x="${x + 16}" y="168" font-size="8">诊断面：计数器趋势，不是单点 XID</text>`);
  });

  // 处置-恢复衔接
  body.push(cap(36, 208, '处置结论接回系统层恢复（诊断给精确输入，编排消费结论）：', { size: 10.5 }));
  const hand = [
    ['31/43 app 级', '重启 app 查代码', '作业/实例原地恢复'],
    ['48+94 contained', '重启 app + 方便时 reset', 'serving 摘请求 / training 续训'],
    ['63 remap pending', '安排 reset 使 remap 生效', 'drain 后 reset 容量恢复'],
    ['79 掉总线 / RMA', '节点级排查 / Field Diagnostic', '节点隔离换节点 / 备机替换'],
  ];
  hand.forEach(([a, b, c], i) => {
    const y = 220 + i * 30;
    body.push(gradCard(UID, 'rec', 36, y, 648, 26, '#a9bfa9', 5));
    body.push(cap(52, y + 17, a, { mono: true, size: 8.5, color: 'var(--ink-soft)' }));
    body.push(`<path class="dia-edge" d="M 200 ${y + 13} H 216"/>`);
    body.push(arrowHead(216, y + 13, 1, 0));
    body.push(cap(224, y + 17, b, { size: 8.5 }));
    body.push(`<path class="dia-edge" d="M 430 ${y + 13} H 446"/>`);
    body.push(arrowHead(446, y + 13, 1, 0));
    body.push(cap(454, y + 17, c, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  body.push(callout(36, 350, 648, 'Blackwell RAS engine 把预测性维护产品化：AI-powered reliability system monitoring thousands of parameters to predict failures', { size: 9 }));
  body.push(cap(36, 394, 'straggler（没坏但变慢）：throttle 占比高 / 链路降级拖慢同步训练，诊断面是计数器不是 XID；SDC 硬件正常输出错，须间接统计判据 + 定点测试', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 412, '集群级编排（节点 drain / 备机池 / 作业重调度 / K8S 健康上报）归 cluster 3.4/8.2，本章只给单卡/子系统级诊断结论与处置动作', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 428, body, { label: '预防性维护三趋势信号：ECC aggregate 计数单调增 CE remap 上涨 bank 劣化 UE remap 逼近八每 bank 五百一十二 total 提前换卡，温度 throttle 占比 φ 持续上涨散热劣化查冷却而非 GPU HW Power Brake 查供电，链路 CRC replay 错误率趋势上涨加 recovery 物理层劣化升级 XID 七十四一百四十九之前换缆；处置结论接回系统层恢复 app 级原地恢复 contained 摘请求续训 remap drain 后 reset 容量恢复掉总线节点隔离 RMA 备机替换；Blackwell RAS engine 预测性维护产品化' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '11-system-integration/01-server-forms-mig',
    replacesBlock: 0,
    title: '形态层级：HGX 基板 → DGX 整机 → NVL72 机架（域 8→8→72，10.2→14.3→≈120 kW）',
    svg: serverForms,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/01-server-forms-mig',
    afterHeading: /^## 3\. /,
    title: 'NVLink 域边界：8 卡机箱 / 72 卡机架 / 跨机箱出域；switch tray 端口清点（57.6 Tbps 是单 chip）',
    svg: nvlinkDomain,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/01-server-forms-mig',
    afterHeading: /^## 4\. /,
    title: '供电散热三项计算：GPU-only 对铭牌（54.9–72%）、N+N 132≥120、水/空气热容 3483×',
    svg: powerCooling,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/01-server-forms-mig',
    replacesBlock: 1,
    title: 'PCIe/NUMA 拓扑：每 socket 4 GPU+4 NIC，H2D = min(64,40) = 40（62.5%）',
    svg: pcieNuma,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/01-server-forms-mig',
    replacesBlock: 2,
    title: 'MIG 切片几何：memory 1/8×8 + SM 1/7×7，7 实例 SM 用满显存 7/8（L2 跨代例外）',
    svg: migSlices,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/01-server-forms-mig',
    afterHeading: /^## 7\. /,
    title: 'vGPU 两模式：time-sliced 逻辑隔离 vs MIG-backed 物理隔离；SR-IOV PF→VF→mdev→VM 直通',
    svg: vgpuSriov,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/01-server-forms-mig',
    afterHeading: /^## 8\. /,
    title: '选型四约束 + TCO 电力：每 GPU 年电费 1452/2036/1679 USD，约租金 8–12%',
    svg: selectionTco,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/02-profiling-tuning',
    replacesBlock: 0,
    title: 'Nsight timeline：busy 3960 / wall 5934 / gap 33.3%，graph 修复 1.50×（kernel 没动）',
    svg: nsysTimeline,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/02-profiling-tuning',
    afterHeading: /^## 3\. /,
    title: 'NCU 五面板交叉读：SOL 方向 / roofline 距离 / stall 并发 / memory 浪费 / occupancy 库存',
    svg: ncuPanels,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/02-profiling-tuning',
    replacesBlock: 1,
    title: 'Bottleneck 三区判定：I_ach 对 R、C 对 L_req(208) + 四因子 BW_e2e（1901→2846）',
    svg: bottleneckFlow,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/02-profiling-tuning',
    replacesBlock: 2,
    title: '调优决策树：从区到手段（六类）+ 命题 2 加速 = 流量比（strideCopy 8×）',
    svg: tuningTree,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/02-profiling-tuning',
    replacesBlock: 3,
    title: 'Achieved roofline：A/B/D/E 四点，D→B 垂直上移（ILP 1→4），点标 D 非 C',
    svg: achievedRoofline,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/02-profiling-tuning',
    afterHeading: /^## 7\. /,
    title: 'Profiling 四读数差：NCU 锁频/flush/串行 vs nsys 单 pass；采样偏差三源',
    svg: profilingOverhead,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/02-profiling-tuning',
    afterHeading: /^## 8\. /,
    title: '通信基准：nvbandwidth 天花板 vs nccl-tests 达成值；algbw 210.5→busbw 368.4（对模型差 0.6%）',
    svg: commBench,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/02-profiling-tuning',
    afterHeading: /^## 9\. /,
    title: 'DCGM 机群监控 vs profiling 分层：DCGM/nsys/NCU 开销递增；active ratio ≠ u_B',
    svg: dcgmMonitor,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/03-faults-reliability',
    replacesBlock: 0,
    title: '故障链：检出 → 定位 → 处置（机制）→ 系统层恢复（策略）→ 集群编排（另见 cluster）',
    svg: faultChain,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/03-faults-reliability',
    afterHeading: /^## 3\. /,
    title: 'ECC 生产侧：CE 趋势 / UE 事件（XID 48），containment 94/95，remap 512=8×64',
    svg: eccRemap,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/03-faults-reliability',
    replacesBlock: 1,
    title: 'XID 分类处置：31/43 app 级、48 HW、63 deferred、74 Blackwell→149、154 五档',
    svg: xidTree,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/03-faults-reliability',
    afterHeading: /^### 5\.2 /,
    title: 'Thermal throttle：HW slowdown ÷2 → compute-bound 上界 ÷2（66.9→33.45），φ 计算',
    svg: thermalThrottle,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/03-faults-reliability',
    afterHeading: /^## 6\. /,
    title: '链路错误：CRC/replay/recovery 阶梯，goodput BW(1−p)，18 link 断 1 → 94.4%',
    svg: linkDegradation,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/03-faults-reliability',
    replacesBlock: 2,
    title: '健康检查四层：监控 → 事件 → diag r1-r4 → 带外（RMA 归 Field Diagnostic）',
    svg: healthLayers,
  },
  {
    dim: 'gpu',
    slug: '11-system-integration/03-faults-reliability',
    afterHeading: /^## 8\. /,
    title: '预防性维护三趋势：ECC aggregate / throttle 占比 / 链路错误率；处置接回系统层恢复',
    svg: preventiveMaint,
  },
];
