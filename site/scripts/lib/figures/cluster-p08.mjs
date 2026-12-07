// cluster P8（08-observability-reliability）场景图：签名插入（afterHeading）
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+左名右值+设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6。
// census：P8 三章结构图均在 ```text 带语言围栏（8.1 §3 流水线 / 8.2 §4 故障域 / §5 goodput 时间轴 /
//   8.3 §1 容量-成本全链）→ 管线逐字保留代码面板，矢量签名全走 afterHeading；yaml/promql/python 带语言豁免。
// 签名插入：8.1 §2 field-ID 注册表 / §3 流水线+存储 / §4 双路径 / §5 MFU 加权 / §6 serving SLO / §7 误报率；
//           8.2 §2 中断统计 / §3 min-exponential / §4 fault domain / §5 goodput 分解 / §6 fleet 聚合 / §7 备机 SLO / §8 杠杆；
//           8.3 §2 统计复用 / §3 TCO / §4 quota 双约束 / §5 分摊激励 / §6 反比律+break-even。
// 图内文字讲人话：标签用日常描述，数字保留；机制（点亮/连线/条长）与标签一致。

import { scene, edge, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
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

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;
// 左名/右值双栏卡
const dualCard = (UID, g, x, y, w, h, stroke, name, sub, right, rsub, hot = false) =>
  gradCard(UID, g, x, y, w, h, stroke) +
  `<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="12.5">${name}</text>` +
  `<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="9">${sub}</text>` +
  `<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="11.5" style="fill:${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${right}</text>` +
  `<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="8.5">${rsub}</text>`;
const sealBox = (x, y, w, h, text, size = 9.5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, color: 'var(--seal-deep)' });
const sunkBox = (x, y, w, h, text, size = 9.5, mono = false) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, mono, weight: mono ? '650' : undefined });
// 生长条 + 左标签 + 右数值
const growBar = (x, y, w, h, fill, i, label, value, hot = false) =>
  (label ? cap(x - 10, y + h / 2 + 3, label, { size: 8.5, anchor: 'end' }) : '') +
  `<rect class="sig-bar" style="--i:${i}" x="${x}" y="${y}" width="${Math.max(2, w)}" height="${h}" rx="3" fill="${fill}"/>` +
  (value ? cap(x + Math.max(2, w) + 8, y + h / 2 + 3, value, { mono: true, size: 8.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }) : '');

/* ============================================================
 * 8.1 §2 — field-ID 主键注册表：名字漂移、ID 稳定 + XID gauge 有损
 * ============================================================ */
function fieldIdRegistry() {
  const UID = 'c8a';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['mid', '#f4f0e3', '#ece4d0'], ['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '认指标按 field-ID，不认名字：4.x 名字加了单位后缀，ID 才是稳定主键（179 行 CSV，27 行启用 = 26 指标 + 1 label）', { size: 11.5, color: 'var(--ink-soft)' }));

  // 左：两种漂移模式
  body.push(gradCard(UID, 'warm', 36, 48, 316, 150, '#cbb98d'));
  body.push(cap(52, 70, '同 ID 改名：只是别名，按 ID 查新旧名都通', { size: 9.5, weight: '650' }));
  const alias = [['POWER_USAGE → BOARD_POWER_WATTS', '155'], ['XID_ERRORS → XID_ERROR', '230'], ['GPU_TEMP → GPU_TEMP_CELSIUS', '150']];
  alias.forEach(([t, id], i) => {
    const y = 80 + i * 22;
    body.push(cap(52, y + 12, t, { mono: true, size: 7.8 }));
    body.push(gradCard(UID, 'mid', 300, y, 40, 17, '#c6c0af', 5));
    body.push(cap(320, y + 12, id, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(52, 156, 'ID 不变，header 里旧名是新名的别名', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 176, 'dashboard 按 ID 接线就不会静默缺数', { size: 8.5 }));

  body.push(gradCard(UID, 'bad', 368, 48, 316, 150, '#cf9d92'));
  body.push(cap(384, 70, '新 ID 替换：旧 field 弃用，必须换 ID + 换单位', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  const dep = [['GPU_UTIL(203, %) → GPU_UTIL_RATIO(1613, 0-1)', '差 100'], ['FB_USED(252, MiB) → FB_USED_BYTES(1627, B)', '差 2^20'], ['SM_CLOCK(100) → SM_CLOCK_HERTZ(1603)', 'Hz']];
  dep.forEach(([t, u], i) => {
    const y = 80 + i * 22;
    body.push(cap(384, y + 12, t, { mono: true, size: 7.2 }));
    body.push(cap(668, y + 12, u, { mono: true, size: 7.5, anchor: 'end', color: 'var(--seal-deep)' }));
  });
  body.push(cap(384, 156, '把 252 当 1627 的别名去查 → 显存算错 2^20 倍', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 176, '旧名查不到数据，不是「没采到」而是「名没了」', { size: 8.5 }));

  // 中：26 启用逐族 tally（左名右数双栏扫读）
  body.push(cap(36, 222, '默认启用的 26 个指标，按族数一遍：', { size: 9.5 }));
  const fam = [['利用率', 7], ['显存 FB', 4], ['温度', 2], ['功耗', 2], ['时钟', 2], ['XID', 1], ['NVLink 吞吐', 1], ['row remap', 3], ['PCIe', 3], ['vGPU', 1]];
  fam.forEach(([t, k], i) => {
    const x = 36 + (i % 5) * 132, y = 232 + Math.floor(i / 5) * 30;
    body.push(gradCard(UID, 'cool', x, y, 120, 24, '#aebcd2', 6));
    body.push(cap(x + 10, y + 16, t, { size: 8.5 }));
    body.push(cap(x + 110, y + 16, String(k), { mono: true, size: 9.5, anchor: 'end', weight: '650' }));
  });
  body.push(cap(36, 306, '默认关：ECC 计数 310-313、NVLink 错误 409/429/439、PROF 1002/1003/1007/1008 —— 要做 ECC 趋势告警须显式启用（§7）', { size: 8.8, color: 'var(--seal-deep)' }));

  // 底：XID gauge 有损机制（两次抓取之间只留末值 + latch）
  body.push(gradCard(UID, 'mid', 36, 320, 648, 96, '#c6c0af'));
  body.push(cap(52, 342, 'XID gauge（230）为什么有损：它存「最近一次」，不是计数器', { size: 9.5, weight: '650' }));
  const ty = 366;
  body.push(`<line class="dia-edge strong" x1="60" y1="${ty}" x2="400" y2="${ty}"/>`);
  [60, 230, 400].forEach((x, i) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="${ty - 5}" x2="${x}" y2="${ty + 5}"/>`);
    body.push(cap(x, ty + 18, i === 1 ? '抓取' : '抓取', { size: 7.5, anchor: 'middle' }));
  });
  // 两次抓取之间发生 3 个 XID，只有最后一个被留下
  [[110, 'XID 13', false], [160, 'XID 31', false], [205, 'XID 48', true]].forEach(([x, t, keep], i) => {
    body.push(`<circle class="sig-cell" style="--i:${(0.3 + i * 0.4).toFixed(2)}" cx="${x}" cy="${ty}" r="${keep ? 5 : 3.5}" fill="${keep ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(x, ty - 10, t, { mono: true, size: 7.5, anchor: 'middle', color: keep ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });
  body.push(easePulse(`M 60 ${ty} H 400`, 0.2, 2.2));
  body.push(cap(245, ty - 10, '中间两个丢了，只留末值 48', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(430, 358, '发生后值一直非零（latch）：', { size: 8.5 }));
  body.push(cap(430, 374, '按「!= 0」告警会一直响，', { size: 8.5 }));
  body.push(cap(430, 390, '直到被覆盖或重置', { size: 8.5 }));
  body.push(cap(52, 404, '所以故障检测走事件路径（NPD 逐条 log / NVSentinel 直连 health），gauge 只给 dashboard 看「最近出了什么事」（§4）', { size: 8.8 }));

  body.push(sealBox(36, 428, 648, 26, '坑：能耗 156 单位 mJ、1611 单位 J，是两个 field，差 1000 倍；能耗积分用 1611（J，counter，自 driver reload）', 9.5));
  return scene(720, 466, body, { label: 'DCGM exporter 4.9.0 field-ID 主键注册表：179 行 CSV 27 启用等于 26 指标加 1 label；同 ID 改名是别名 POWER_USAGE 到 BOARD_POWER_WATTS 155，新 ID 替换须换单位 GPU_UTIL 203 到 1613 差 100、FB_USED 252 MiB 到 1627 B 差 2 的 20 次方；26 指标逐族利用率 7 显存 4 温度 2 功耗 2 时钟 2 XID 1 NVLink 1 remap 3 PCIe 3 vGPU 1，ECC 310-313 与 NVLink 错误默认关；XID gauge 230 两次抓取间只留末值且 latch，故障检测走事件路径；能耗 156 mJ 与 1611 J 差 1000 倍' }).svg();
}

/* ============================================================
 * 8.1 §3 — 观测流水线三路分流 + 存储成本四因子
 * ============================================================ */
function observabilityPipeline() {
  const UID = 'c8b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['cool2', '#e9edf2', '#d9e1ea'], ['green', '#ecf2ec', '#dfe9df'], ['mid', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '监控数据走三条路：指标进时序库看趋势，事件进 K8S API 抓故障，健康直连给治理动作 —— 存储成本是四因子相乘', { size: 11.5, color: 'var(--ink-soft)' }));

  // 主链：指标路径
  const chain = [
    ['hw', 36, 'GPU 硬件计数器', 'field watches', 'warm'],
    ['dcgm', 172, 'DCGM', '1Hz 默认 / 100ms 最小', 'mid'],
    ['exp', 308, 'dcgm-exporter', '/metrics 端点', 'cool'],
    ['prom', 444, 'Prometheus', '每 15s 抓一次 · TSDB', 'cool2'],
    ['cons', 580, 'Grafana / 告警', 'KEDA/HPA（5.2）', 'green'],
  ].map(([id, x, title, sub, g]) => {
    const n = { id, x, y: 48, w: 116, h: 48, right: [x + 116, 72], left: [x, 72] };
    body.push(gradCard(UID, g, x, 48, 116, 48, g === 'warm' ? '#cbb98d' : g === 'green' ? '#a9bfa9' : '#aebcd2', 8));
    body.push(`<text class="dia-title" x="${x + 58}" y="68" text-anchor="middle" font-size="10">${title}</text>`);
    body.push(`<text class="dia-sub" x="${x + 58}" y="84" text-anchor="middle" font-size="7">${sub}</text>`);
    nodes.push(n);
    return n;
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, portFrom: chain[i].right, portTo: chain[i + 1].left, pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }
  body.push(cap(36, 112, '指标路径：数值采样，看趋势与容量；采样间隔内的尖峰会被漏掉（有损）', { size: 8.8, color: 'var(--ink-faint)' }));

  // 两条并行支路
  body.push(gradCard(UID, 'green', 36, 126, 316, 78, '#a9bfa9'));
  body.push(cap(52, 146, '事件路径：对 XID 一条不漏', { size: 9.5, weight: '650' }));
  body.push(cap(52, 164, 'kernel log / 自定义脚本 → NPD（kubernetes org）', { size: 8.3 }));
  body.push(cap(52, 180, '→ Event / NodeCondition → Descheduler/NHC 治理（3.4）', { size: 8.3 }));
  body.push(cap(52, 196, 'NPD 只报不治；上游无原生 GPU 检查，须自定义脚本', { size: 8, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'cool', 368, 126, 316, 78, '#aebcd2'));
  body.push(cap(384, 146, '健康直连：NVSentinel 不走 exporter', { size: 9.5, weight: '650' }));
  body.push(cap(384, 164, 'DCGM health 每 15s poll → health incident', { size: 8.3 }));
  body.push(cap(384, 180, 'fatal = 推荐动作非 NONE → cordon/drain/reset（3.4）', { size: 8.3 }));
  body.push(cap(384, 196, '治理要的是「该做什么」，不是 Prometheus 里的数值', { size: 8, color: 'var(--ink-faint)' }));
  // 事件路径源自 kernel log、健康直连源自 DCGM health，都不是指标链的下游——不画从主链分叉的连线，来源写在卡内

  // 存储成本：四因子链 → 结果卡
  body.push(cap(36, 232, '30 天磁盘怎么算：四个因子相乘（式 1，Prometheus 官方容量公式）', { size: 9.5 }));
  const fac = [[36, 118, '4096 卡 × 26 field', '= 106496 条序列'], [170, 104, '÷ 15s 抓取', '≈ 7100 样本/s'], [290, 104, '× 30 天', '保留期'], [410, 96, '× 1.5 B/样本', '官方 1-2 B']];
  fac.forEach(([x, w, t, s], i) => {
    body.push(gradCard(UID, 'mid', x, 244, w, 44, '#c6c0af', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="262" text-anchor="middle" font-size="9.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="278" text-anchor="middle" font-size="7.5">${s}</text>`);
    if (i < 3) { body.push(edge([x + w, 266], [fac[i + 1][0], 266], { pulse: true, dur: 1.0, delay: 0.4 + i * 0.3, uid: UID, eid: `f${i}` })); body.push(arrowHead(fac[i + 1][0], 266, 1, 0)); }
  });
  body.push(edge([506, 266], [540, 266], { pulse: true, dur: 1.0, delay: 1.3, uid: UID, eid: 'f3' }));
  body.push(arrowHead(540, 266, 1, 0));
  body.push(gradCard(UID, 'seal', 540, 244, 144, 44, '#a83228', 8));
  body.push(cap(612, 264, '≈ 27.6 GB', { mono: true, size: 14, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(612, 280, '30 天磁盘（下界估算）', { size: 7.5, anchor: 'middle', color: 'var(--paper-raised)' }));

  body.push(growBar(150, 302, 276, 12, '#c9c4b8', 0.2, 'field 翻倍或间隔减半', '55.2 GB（四因子各线性）'));
  body.push(cap(36, 336, 'label 维度（pod/namespace）还会再乘 —— 106496 只是设备×field 的下界（1.4 已注）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sunkBox(36, 348, 648, 26, '降磁盘优先减序列，不是放慢采样：官方说序列内样本压缩率高，减序列更省（metric_relabel 丢高基数 label + recording rule 预聚合）', 9.3));
  body.push(`<rect x="36" y="382" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 398, 'DCGM 硬约束：profiling 默认 1Hz、最小 100ms；硬件计数器 multiplexing 分组共采，冲突组同采会出 0', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(48, 414, '「启用全部 PROF + 100ms」不是免费选项；fleet 趋势 1Hz 够用，100ms 只给针对性短窗下钻（分组明细见正文）', { size: 9, color: 'var(--seal-deep)' }));
  return scene(720, 434, body, { label: 'GPU fleet 观测流水线三路分流：指标路径 GPU 硬件计数器经 DCGM 1Hz 默认 100ms 最小到 dcgm-exporter 到 Prometheus 每 15s 抓到 Grafana 告警 KEDA；事件路径 kernel log 经 NPD 报 Event NodeCondition 供治理只报不治对 XID 完整；健康直连 DCGM health 每 15s poll 到 NVSentinel 触发 cordon drain reset；存储成本四因子 4096 卡乘 26 field 等于 106496 序列除 15s 约 7100 样本每秒乘 30 天乘 1.5B 约 27.6GB，翻倍 55.2GB，减序列优于放慢采样，multiplexing 冲突组同采出 0' }).svg();
}

/* ============================================================
 * 8.1 §4（新增）— 指标路径 vs 事件路径：完整性对比 + 症状/原因分层
 * ============================================================ */
function dualPathSplit() {
  const UID = 'c8n';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['green', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['mid', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, '同一场故障，两条路看到的完全不同：指标路采样会漏尖峰，事件路逐条 log 一个不漏 —— 所以检故障走事件，看趋势走指标', { size: 11.5, color: 'var(--ink-soft)' }));

  // 上：同一段时间轴，两种记录方式
  body.push(gradCard(UID, 'bad', 36, 48, 648, 118, '#cf9d92'));
  body.push(cap(52, 70, '指标路径（每 15s 抓一次）：两次抓取之间的尖峰丢了', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  const ty = 104;
  body.push(`<line class="dia-edge strong" x1="60" y1="${ty}" x2="660" y2="${ty}"/>`);
  for (let i = 0; i <= 8; i++) {
    const x = 60 + i * 75;
    body.push(`<line class="dia-edge" x1="${x}" y1="${ty - 4}" x2="${x}" y2="${ty + 4}"/>`);
    body.push(`<circle cx="${x}" cy="${ty}" r="3.5" fill="#c9c4b8"/>`);
  }
  // 采样点之间的一次温度尖峰（被漏掉）
  body.push(`<path d="M 285 ${ty} L 300 ${ty - 22} L 315 ${ty}" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(cap(330, 88, '尖峰在两次抓取之间 → 没被记录', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(60, 128, '灰点 = 抓到的样本；适合看趋势（ECC 缓慢上涨、温度漂移）', { size: 8.3 }));
  body.push(cap(60, 148, '消费方：Grafana / 趋势告警 / KEDA', { size: 8.3, color: 'var(--ink-faint)' }));
  body.push(cap(430, 128, 'XID gauge 同理：只留末值，', { size: 8.3 }));
  body.push(cap(430, 148, '中间的丢失（§2）', { size: 8.3 }));

  body.push(gradCard(UID, 'green', 36, 178, 648, 96, '#a9bfa9'));
  body.push(cap(52, 200, '事件路径（日志驱动）：每条 XID 都进 kernel log，逐条被 NPD 读到', { size: 9.5, weight: '650' }));
  const ey = 226;
  body.push(`<line class="dia-edge strong" x1="60" y1="${ey}" x2="660" y2="${ey}"/>`);
  [[110, 'XID 13'], [240, 'XID 31'], [300, 'XID 48'], [430, 'XID 63'], [560, 'XID 79']].forEach(([x, t], i) => {
    body.push(`<circle class="sig-cell" style="--i:${(0.2 + i * 0.25).toFixed(2)}" cx="${x}" cy="${ey}" r="4.5" fill="var(--seal)"/>`);
    body.push(cap(x, ey - 10, t, { mono: true, size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(60, 250, 'NPD CustomPlugin grep kernel log → Event（临时）/ NodeCondition（永久）→ API server', { size: 8.3 }));
  body.push(cap(60, 266, '消费方：Descheduler / NHC / 故障告警；NPD 只报不治，治理动作归 3.4', { size: 8.3, color: 'var(--ink-faint)' }));

  // 下：症状页人 / 原因开工单
  body.push(cap(36, 300, '告警怎么分层：用户可感的症状页人，硬件读数的原因开工单', { size: 9.5 }));
  body.push(dualCard(UID, 'bad', 36, 312, 316, 52, '#cf9d92', '症状：SLO 违约', 'NodeCondition GPUXidFatal / P99 超预算', '页人（page）', '即时响应', true));
  body.push(dualCard(UID, 'cool', 368, 312, 316, 52, '#aebcd2', '原因：硬件越限', 'ECC 趋势 rate(...[1h]) 持续上涨', '开工单', '预防性维护'));
  body.push(`<path class="dia-edge" d="M 194 364 V 380"/>`);
  body.push(`<path class="dia-edge" d="M 526 364 V 380"/>`);
  body.push(cap(194, 394, '事件路径触发（一个不漏）', { size: 8.3, anchor: 'middle' }));
  body.push(cap(526, 394, '指标路径触发（看趋势）', { size: 8.3, anchor: 'middle' }));

  body.push(sealBox(36, 408, 648, 26, '坑：NPD 的 org 是 kubernetes，不是 kubernetes-sigs —— 按 SIG 惯例拼 URL 会 404；引用与 clone 一律 kubernetes org', 9.5));
  return scene(720, 446, body, { label: '指标路径与事件路径完整性对比：指标路每 15s 采样两次抓取之间的尖峰丢失 XID gauge 只留末值适合趋势消费方 Grafana KEDA；事件路径日志驱动每条 XID 逐条被 NPD 读到报 Event NodeCondition 到 API server 消费方 Descheduler NHC 只报不治；告警分层症状 SLO 违约页人原因硬件越限开工单；NPD org 是 kubernetes 不是 kubernetes-sigs' }).svg();
}

/* ============================================================
 * 8.1 §5 — fleet MFU 峰值加权：异构 fleet 卡数加权有偏
 * ============================================================ */
function mfuFleetWeighted() {
  const UID = 'c8c';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'fleet MFU 不是各作业的平均：按峰值算力加权（式 2）—— 卡少但每卡更强的作业，权重反而更大', { size: 11.5, color: 'var(--ink-soft)' }));

  // 两个作业卡（左名右值）
  body.push(dualCard(UID, 'warm', 36, 48, 316, 56, '#cbb98d', '作业 A：1024 卡 H100', 'BF16 dense 989.5 TFLOPS/卡', 'MFU 0.45', 'gpu 1.1 峰值'));
  body.push(dualCard(UID, 'cool', 368, 48, 316, 56, '#aebcd2', '作业 B：512 卡 B200', 'BF16 dense 2250 TFLOPS/卡', 'MFU 0.40', '每卡峰值 2.27× H100'));

  // 权重条：峰值算力占比（B 卡少权重大）
  body.push(cap(36, 130, '权重 = 卡数 × 每卡峰值（谁贡献的算力多，谁的话语权大）：', { size: 9.5 }));
  body.push(growBar(150, 140, 253, 14, '#cbb98d', 0.1, 'A：1024×989.5', '1,013,248'));
  body.push(growBar(150, 162, 288, 14, '#9fb0c6', 0.3, 'B：512×2250', '1,152,000（卡少一半，权重更大）'));
  body.push(cap(36, 196, '有效 FLOPs 率：A 455,961.6 + B 460,800 = 916,761.6；总峰值 2,165,248', { mono: true, size: 8.8, color: 'var(--ink-faint)' }));

  // 两种算法对比
  body.push(gradCard(UID, 'mid', 36, 208, 316, 74, '#c6c0af'));
  body.push(cap(52, 230, '峰值加权（式 2，正确）', { size: 9.5, weight: '650' }));
  body.push(cap(52, 252, '916761.6 / 2165248', { mono: true, size: 9 }));
  body.push(cap(52, 272, '= 0.4234', { mono: true, size: 13, weight: '650' }));
  body.push(gradCard(UID, 'bad', 368, 208, 316, 74, '#cf9d92'));
  body.push(cap(384, 230, '卡数加权（有偏）', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 252, '(1024×0.45 + 512×0.40) / 1536', { mono: true, size: 9 }));
  body.push(cap(384, 272, '= 0.4333（高估约 1 pp）', { mono: true, size: 12, weight: '650', color: 'var(--seal-deep)' }));
  body.push(sealBox(36, 294, 648, 26, '偏差 +0.0099：卡数加权把 B200 的低 MFU 按卡数等权了；方向取决于「高峰值卡的 MFU 偏高还是偏低」，不固定', 9.5));

  // 三个量分清 + 一手锚
  body.push(cap(36, 344, '三个读数各管一件事，不能互相替代：', { size: 9.5 }));
  const trio = [['u_GPU', '卡忙不忙（按时间）', '通信 kernel 占 SM 也算忙'], ['MFU', '算得满不满（按算力）', '通信占 SM 不产模型 FLOPs'], ['G', '时间有没有在用', '故障/restart/straggler 分解归 8.2']];
  trio.forEach(([t, s, s2], i) => {
    const x = 36 + i * 220;
    body.push(gradCard(UID, i === 2 ? 'warm' : 'cool', x, 354, 208, 58, i === 2 ? '#cbb98d' : '#aebcd2', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 14}" y="374" font-size="11">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="390" font-size="8">${s}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="404" font-size="7.5">${s2}</text>`);
  });
  body.push(cap(36, 432, '集群真实吞吐 = MFU × G；式 (2) 聚的是同一时间窗的并行作业，窗口不同须再按时间加权（与 7.3 式 (3) 结构相同）', { size: 8.8, color: 'var(--ink-faint)' }));
  body.push(sunkBox(36, 444, 648, 26, '实测锚（都是单作业读数，fleet 聚合须加权不可直接平均）：MegaScale 55.2% MFU @12288 GPU；Llama3 405B 预训练 38-43% BF16 MFU', 9.3));
  return scene(720, 482, body, { label: 'fleet MFU 峰值加权命题 1：作业 A 1024 卡 H100 989.5 TFLOPS MFU 0.45 权重 1013248，作业 B 512 卡 B200 2250 TFLOPS MFU 0.40 权重 1152000 卡少权重大；峰值加权 916761.6 除 2165248 等于 0.4234，卡数加权 0.4333 高估约 1pp 偏差 0.0099；u_GPU 按时间 MFU 按算力 G 有效时间占比三量不可互替，真实吞吐等于 MFU 乘 G；MegaScale 55.2% Llama3 38-43% 单作业须加权' }).svg();
}

/* ============================================================
 * 8.1 §6（新增）— serving 百分位聚合 + 症状优先告警
 * ============================================================ */
function servingSlo() {
  const UID = 'c8o';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['cool2', '#e9edf2', '#d9e1ea'], ['warm', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'serving 的 SLO 写在百分位上：P99 TTFT 跨实例聚合后才喂告警 —— 写在均值上，长尾可以任意违反而读数好看', { size: 11.5, color: 'var(--ink-soft)' }));

  // 左：histogram 桶 → 聚合 → P99
  body.push(gradCard(UID, 'cool', 36, 48, 380, 150, '#aebcd2'));
  body.push(cap(52, 70, '每个实例暴露 TTFT/TPOT histogram（_seconds 桶）', { size: 9.5, weight: '650' }));
  const buckets = [18, 34, 52, 40, 26, 14, 8, 5];
  buckets.forEach((h, i) => {
    const x = 56 + i * 26;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.12).toFixed(2)}" x="${x}" y="${168 - h}" width="20" height="${h}" rx="3" fill="${i >= 6 ? 'var(--seal)' : '#9fb0c6'}"/>`);
  });
  body.push(`<line class="dia-edge strong" x1="52" y1="168" x2="272" y2="168"/>`);
  body.push(cap(52, 184, '延迟桶（越右越慢）', { size: 7.5, color: 'var(--ink-faint)' }));
  body.push(cap(180, 96, '最右两个桶 = 长尾', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(180, 112, '均值看不出，P99 抓住', { size: 8 }));
  body.push(edge([272, 120], [310, 120], { pulse: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'a' }));
  body.push(arrowHead(310, 120, 1, 0));
  body.push(gradCard(UID, 'cool2', 310, 96, 92, 48, '#9fb0c6', 8));
  body.push(`<text class="dia-title dia-mono" x="356" y="116" text-anchor="middle" font-size="9">sum by (le)</text>`);
  body.push(`<text class="dia-sub" x="356" y="132" text-anchor="middle" font-size="7.5">跨实例合并桶</text>`);
  body.push(edge([356, 144], [356, 160], { pulse: true, dur: 1.0, delay: 1.0, uid: UID, eid: 'b' }));
  body.push(arrowHead(356, 160, 0, 1));
  body.push(gradCard(UID, 'warm', 310, 160, 92, 26, '#cbb98d', 6));
  body.push(cap(356, 172, 'P99', { mono: true, size: 9, anchor: 'middle', weight: '650' }));
  body.push(cap(356, 182, 'histogram_quantile', { mono: true, size: 6.5, anchor: 'middle' }));

  // 右：症状优先分流
  body.push(gradCard(UID, 'bad', 436, 48, 248, 70, '#cf9d92'));
  body.push(cap(452, 70, '症状（用户可感）→ 页人', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(452, 88, 'attainment θ 跌破目标，', { size: 8.3 }));
  body.push(cap(452, 104, '或 P99 TTFT 持续超预算', { size: 8.3 }));
  body.push(gradCard(UID, 'cool', 436, 128, 248, 70, '#aebcd2'));
  body.push(cap(452, 150, '原因（硬件读数）→ 开工单', { size: 9.5, weight: '650' }));
  body.push(cap(452, 168, '温度/功耗越限是诊断信号，', { size: 8.3 }));
  body.push(cap(452, 184, '触发定位，不直接页人', { size: 8.3 }));
  body.push(`<path class="dia-edge" d="M 402 173 C 420 173, 420 83, 436 83"/>`);
  // 原因告警源自温度/功耗硬件读数，与 P99 无关——不画 P99→原因边，避免读成「P99 也开工单」（症状优先）

  // 下：两种百分位分布 + recording rule + goodput 指针
  body.push(`<rect x="36" y="214" width="648" height="40" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 230, '两种百分位是两个分布，告警须写明哪一种：「全部请求全部间隔取百分位」抓单步尖刺；', { size: 9.3 }));
  body.push(cap(48, 246, '「先逐请求均值再取百分位」抓请求级体验（inference 1.1 §2）', { size: 9.3 }));
  body.push(cap(36, 278, 'recording rule 预聚合 P99 再喂告警/autoscaler —— 避免每次评估重算 histogram（§3 的基数杠杆）', { size: 9 }));
  body.push(cap(36, 298, '引擎指标（5.2 §3 接线）：num_requests_waiting / num_requests_running / gpu_cache_usage_perc（KV 利用率）/ TTFT·TPOT histogram', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(sealBox(36, 312, 648, 26, 'goodput（per-GPU 达标吞吐，inference 1.1）才是 serving 容量的权威读数；fleet 容量聚合归 8.3，本章只立边界', 9.5));
  return scene(720, 350, body, { label: 'serving SLO 百分位聚合与症状优先：每实例 TTFT TPOT histogram 桶经 sum by le 跨实例合并再 histogram_quantile 得 P99，长尾桶均值看不出 P99 抓住；症状 attainment 跌破或 P99 持续超预算页人，原因温度功耗开工单；两种百分位分布须写明全部请求全部间隔抓单步尖刺先逐请求均值抓请求级体验；recording rule 预聚合避免重算；goodput 是容量权威读数聚合归 8.3' }).svg();
}

/* ============================================================
 * 8.1 §7 — 告警误报率：小概率 × 规模 = 风暴，for 压误报有代价
 * ============================================================ */
function alertFalseAlarm() {
  const UID = 'c8d';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf'], ['mid', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '单样本越限概率很小，乘上 4096 卡 × 每天 5760 次采样就是告警风暴 —— for 持续判据能压没误报，但真告警也被拖慢', { size: 11.5, color: 'var(--ink-soft)' }));

  // 左：正态噪声 + 阈值尾部
  body.push(gradCard(UID, 'cool', 36, 48, 316, 138, '#aebcd2'));
  body.push(cap(52, 70, '正常噪声（教学模型）：均值 70°C、标准差 3°C', { size: 9, weight: '650' }));
  const bell = 'M 60 152 C 100 150, 120 132, 145 107 C 165 87, 185 87, 205 107 C 230 132, 250 150, 290 152';
  body.push(`<path d="${bell} L 290 152 L 60 152 Z" fill="#d9e1ea" stroke="none"/>`);
  body.push(`<path class="dia-edge strong" d="${bell}"/>`);
  // 阈值 80°C 在右侧尾部（z=3.33）
  body.push(`<line x1="252" y1="88" x2="252" y2="152" style="stroke:var(--seal)" stroke-width="1.6"/>`);
  body.push(`<path d="M 252 145 C 262 149, 275 151, 290 152 L 252 152 Z" fill="var(--seal)" opacity="0.75"/>`);
  body.push(cap(252, 84, '阈值 80°C', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(175, 164, '70°C', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(52, 178, 'z=3.33 → p_fa=4.29e-4（阈值右侧尾部面积 = 单样本误报）', { mono: true, size: 7.8 }));

  // 右：放大链
  body.push(gradCard(UID, 'bad', 368, 48, 316, 138, '#cf9d92'));
  body.push(cap(384, 70, '放大成灾（式 4，期望线性性）', { size: 9, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 92, '4096 条温度序列 × 5760 次/天 × 4.29e-4', { mono: true, size: 8.5 }));
  body.push(cap(384, 122, '≈ 10123 次误报/天', { mono: true, size: 15, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 142, '值班的人一天被叫一万次 —— 这就是告警风暴', { size: 8.5 }));
  body.push(cap(384, 162, '阈值抬到 85°C（z=5）降到 6.76 次/天，仍非零', { size: 8.3, color: 'var(--ink-faint)' }));

  // 中：三种配置对比（对数刻度条）
  body.push(cap(36, 202, '三种配置的日误报数（条长按对数刻度，不然 6.76 和 0 画不出来）：', { size: 9.5 }));
  // 对数刻度：w = 40 × (log10(日误报数) + 7)，三个值 10123 / 6.76 / 8e-7
  const rows = [[212, '80°C 无 for', 440, 'var(--seal)', '≈10123 次/天（风暴）', true], [236, '85°C 无 for', 313, '#cbb98d', '6.76 次/天（仍非零）', false], [260, '80°C for:1m', 36, '#a9bfa9', '≈8e-7 次/天 ≈ 0（压没）', false]];
  rows.forEach(([y, lab, w, fill, note, hot], i) => {
    body.push(growBar(150, y, w, 14, fill, 0.2 + i * 0.2, lab, note, hot));
  });

  // 底：for 机制 + 代价
  body.push(gradCard(UID, 'warm', 36, 292, 316, 108, '#cbb98d'));
  body.push(cap(52, 314, 'for:1m 怎么压：连续 4 个样本全越限才 firing', { size: 9, weight: '650' }));
  [0, 1, 2, 3].forEach((k) => {
    const x = 62 + k * 40;
    body.push(`<circle class="sig-cell" style="--i:${(0.3 + k * 0.3).toFixed(2)}" cx="${x}" cy="336" r="7" fill="var(--seal)"/>`);
    body.push(cap(x, 340, '✓', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
    body.push(cap(x, 356, `${k * 15}s`, { mono: true, size: 7, anchor: 'middle' }));
  });
  body.push(cap(230, 340, '→ firing', { size: 9, weight: '650' }));
  body.push(cap(52, 376, '独立样本下概率变 p_fa^4 = 3.39e-14', { mono: true, size: 8 }));
  body.push(cap(52, 392, '未满足前是 pending 态（官方语义）', { size: 8, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 292, 316, 108, '#cf9d92'));
  body.push(cap(384, 314, '代价与边界（不是免费午餐）', { size: 9, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 334, '真告警也被拖慢 k·t_scrape（至少 1 min）', { size: 8.3 }));
  body.push(cap(384, 350, '检测时延进恢复总时间 R_detect（3.4 §7）', { size: 8.3 }));
  body.push(cap(384, 370, '同节点温度自相关（热惯性）→ 样本不独立，', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(384, 386, 'p_fa^k 只是上界估计，实际残余误报更高', { size: 8.3, color: 'var(--seal-deep)' }));

  body.push(sealBox(36, 412, 648, 26, '阈值不是全局常数：逐作业/逐设备类按自身历史定基线（training 7.3），再用式 (3)(4) 估误报；固定阈值套全 fleet 会系统性偏', 9.3));
  body.push(cap(36, 456, '三者配合：阈值定在「正常基线 + 足够标准分」、for 压瞬时抖动、持续越限走真告警（持续越限本就该报，for 压不了）', { size: 8.8, color: 'var(--ink-faint)' }));
  return scene(720, 468, body, { label: '告警误报率：正态噪声均值 70 标准差 3 阈值 80 得 z 3.33 单样本误报 4.29e-4，乘 4096 序列乘 5760 次每天约 10123 次告警风暴；阈值 85 降 6.76 仍非零；for 1m 连续 4 样本全越限才 firing 独立下 p_fa 4 次方 3.39e-14 日期望约 8e-7 压没，对数刻度条对比三配置；代价真告警拖慢 k 乘 t_scrape 进 R_detect，温度自相关使独立性失效 p_fa k 是上界估计；阈值逐作业基线非全局常数' }).svg();
}

/* ============================================================
 * 8.2 §2（新增）— 中断统计 → 单卡等效间隔：5.2 年是怎么反推出来的
 * ============================================================ */
function interruptionStats() {
  const UID = 'c8p';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '54 天断了 466 次，反推出「单卡平均 5.2 年才坏一次」—— 但这是含软件与计划内维护的中断等效间隔，不是硬件寿命', { size: 11.5, color: 'var(--ink-soft)' }));

  // 左：一手事实
  body.push(gradCard(UID, 'cool', 36, 48, 316, 168, '#aebcd2'));
  body.push(cap(52, 70, 'Llama3 405B 实测（54 天 / 16384 卡窗口）', { size: 9.5, weight: '650' }));
  const facts = [['中断总数', '466 次 / 54 天'], ['构成', '47 计划内 + 419 意外'], ['硬件归因', '约 78% 的意外中断'], ['人工干预', '仅 3 次（99.4% 自动）'], ['有效训练时间', '>90%（本章 G 的锚）'], ['GPU 类占比', '正文 58.7% / 表 64.0%']];
  facts.forEach(([k, v], i) => {
    const y = 94 + i * 20;
    body.push(cap(52, y, k, { size: 8.5 }));
    body.push(cap(336, y, v, { mono: true, size: 8.5, anchor: 'end' }));
  });
  body.push(cap(52, 208, '两个 GPU 占比统计方式不同，training 7.3 已核对，照录不调和', { size: 7.8, color: 'var(--ink-faint)' }));

  // 右：反推链
  body.push(gradCard(UID, 'warm', 368, 48, 316, 168, '#cbb98d'));
  body.push(cap(384, 70, '反推单卡等效间隔（式 1）', { size: 9.5, weight: '650' }));
  body.push(cap(384, 94, '作业级 MTBF = 54 × 86400 ÷ 466', { mono: true, size: 8.8 }));
  body.push(cap(384, 114, '≈ 10012 s ≈ 2.78 h', { mono: true, size: 11, weight: '650' }));
  body.push(`<path class="dia-edge strong" d="M 526 122 V 136"/>`);
  body.push(easePulse('M 526 122 V 136', 0.3, 1.0));
  body.push(arrowHead(526, 136, 0, 1));
  body.push(cap(384, 152, '乘回卡数：M1 = MTBF × 16384', { mono: true, size: 8.8 }));
  body.push(cap(384, 172, '≈ 1.640e8 GPU·s', { mono: true, size: 11, weight: '650' }));
  body.push(cap(384, 196, '≈ 5.20 GPU·年（每卡每年约 0.19 次中断等效）', { size: 9, color: 'var(--seal-deep)', weight: '650' }));

  // 底：平台层为什么盯这个数
  body.push(cap(36, 240, '平台层为什么盯这个数：卡数翻 8 倍，三个编排设计参数跟着变（training 7.4 练习 3 校验过）', { size: 9.5 }));
  const chips = [['存档间隔 T*', '缩到 1/2.83（77.5 → 27.4 s）'], ['恢复占比 R/MTBF', '涨 8 倍'], ['备机 drainage 率', '涨 8 倍']];
  chips.forEach(([t, s], i) => {
    const x = 36 + i * 220;
    body.push(gradCard(UID, 'mid', x, 252, 208, 52, '#c6c0af', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 14}" y="272" font-size="10.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="290" font-size="8">${s}</text>`);
  });

  body.push(`<rect x="36" y="320" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 336, 'M1 含软件 bug、依赖故障、计划内维护，不是 GPU 硬件寿命；只取独立卡硬件通道（60% 份额）会得 M1′ ≈ 8.66 GPU·年', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(48, 352, '两者不可互换：用纯硬件寿命去预测含软件中断的作业 MTBF，会系统性乐观', { size: 9, color: 'var(--seal-deep)' }));
  return scene(720, 372, body, { label: '中断统计反推单卡等效间隔：Llama3 405B 54 天 16384 卡 466 次中断等于 47 计划内加 419 意外，约 78% 硬件归因，仅 3 次人工 99.4% 自动，有效训练时间大于 90%，GPU 占比正文 58.7% 表 64.0% 照录不调和；作业 MTBF 等于 54 乘 86400 除 466 约 10012s 即 2.78h，乘回 16384 卡得 M1 约 1.640e8 GPU s 即 5.20 GPU 年每卡每年 0.19 次；卡数翻 8 倍存档间隔缩到 1/2.83 恢复占比与 drainage 率涨 8 倍；M1 含软件与计划内非硬件寿命，纯硬件通道 60% 得 8.66 GPU 年不可互换' }).svg();
}

/* ============================================================
 * 8.2 §3 — min-of-independent-exponentials：率相加，恰好 1/8
 * ============================================================ */
function minExponential() {
  const UID = 'c8e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['cool2', '#e9edf2', '#d9e1ea'], ['green', '#ecf2ec', '#dfe9df'], ['mid', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '「除以卡数」不是经验拟合，是结构结论：独立指数故障取最小值仍是指数，率相加 —— 8 张卡把间隔恰好缩到 1/8', { size: 11.5, color: 'var(--ink-soft)' }));

  // 证明四步链
  const steps = [
    ['s1', 36, '最小值 > t', '⟺ 每张卡都 > t', 'warm'],
    ['s2', 210, '独立性分解', '联合概率 = 乘积（关键步）', 'cool'],
    ['s3', 384, '指数相乘', '= 指数相加（率合并）', 'cool2'],
    ['s4', 558, '积分求期望', 'E[Y] = 1/Σλ', 'green'],
  ].map(([id, x, title, sub, g]) => {
    const n = { id, x, y: 48, w: 150, h: 52, right: [x + 150, 74], left: [x, 74] };
    body.push(gradCard(UID, g, x, 48, 150, 52, g === 'warm' ? '#cbb98d' : g === 'green' ? '#a9bfa9' : '#aebcd2', 8));
    body.push(`<text class="dia-title" x="${x + 75}" y="70" text-anchor="middle" font-size="11">${title}</text>`);
    body.push(`<text class="dia-sub" x="${x + 75}" y="88" text-anchor="middle" font-size="7.5">${sub}</text>`);
    nodes.push(n);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, portFrom: steps[i].right, portTo: steps[i + 1].left, pulse: true, dur: 1.1, delay: i * 0.35, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(steps[i + 1].left[0], steps[i + 1].left[1], 1, 0));
  }

  // 左：8 个时钟赛跑，取最小
  body.push(gradCard(UID, 'mid', 36, 120, 316, 118, '#c6c0af'));
  body.push(cap(52, 142, '8 张卡各自平均 10 s 坏一次（λ = 0.1/s）', { size: 9, weight: '650' }));
  const clocks = [62, 40, 88, 30, 70, 52, 96, 44];
  clocks.forEach((len, k) => {
    const x = 56 + k * 36;
    const min = len === 30;
    body.push(`<rect x="${x}" y="152" width="26" height="${len * 0.62}" rx="4" fill="${min ? 'var(--seal)' : '#c9c4b8'}"/>`);
    body.push(cap(x + 13, 222, `卡${k}`, { size: 7, anchor: 'middle' }));
  });
  body.push(cap(52, 232, '最先坏的那张（朱砂）决定整组重启 —— 取最小，不是取平均', { size: 8, color: 'var(--seal-deep)' }));
  body.push(edge([352, 178], [368, 178], { pulse: true, dur: 1.0, delay: 1.2, uid: UID, eid: 'm' }));
  body.push(arrowHead(368, 178, 1, 0));

  // 右：合成率 + 两个缩放指数
  body.push(gradCard(UID, 'cool', 368, 120, 316, 118, '#aebcd2'));
  body.push(cap(384, 142, '合成率 = 8 × 0.1 = 0.8/s → E[Y] = 1.25 s', { size: 9.5, weight: '650' }));
  body.push(cap(384, 160, '单卡 10 s → 8 卡 1.25 s：恰好 1/8，不是近似', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 184, '8× 卡数（16384 → 131072），条长 = 缩剩的比例：', { size: 8.5 }));
  body.push(growBar(480, 192, 35, 11, '#9fb0c6', 0.2, 'MTBF ×1/8', '10012→1251.5 s'));
  body.push(growBar(480, 212, 99, 11, '#cbb98d', 0.4, 'T* ×1/2.83', '77.5→27.4 s'));
  body.push(cap(384, 232, '两个指数不同，不能混（∝1/n vs ∝1/√n）', { size: 8, color: 'var(--ink-faint)' }));

  // 底：无记忆性 + Monte Carlo
  body.push(gradCard(UID, 'green', 36, 254, 316, 92, '#a9bfa9'));
  body.push(cap(52, 276, '无记忆性（命题 2）：老卡不比新卡更容易坏', { size: 9, weight: '650' }));
  body.push(cap(52, 294, '跑了 400 天的卡，剩余寿命分布与新卡相同', { size: 8.3 }));
  body.push(cap(52, 314, '边界：磨损型寿命（Weibull 形状 > 1，风扇/电容）', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(52, 330, '越老越容易坏 —— 按役龄分桶统计故障率即可检验', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'cool2', 368, 254, 316, 92, '#9fb0c6'));
  body.push(cap(384, 276, 'Monte Carlo 验证（20 万样本，seed 20261130）', { size: 9, weight: '650' }));
  body.push(cap(384, 296, '独立 E[min]：经验 1.25037 vs 理论 1.25000', { mono: true, size: 8.3 }));
  body.push(cap(384, 314, '差 0.030%；大 n=16384：10004.6 vs 10012.0', { mono: true, size: 8.3 }));
  body.push(cap(384, 332, '差 0.074% —— 率相加与期望倒数均通过', { size: 8.3, color: 'var(--ink-faint)' }));

  body.push(sealBox(36, 362, 648, 26, '可迁移结论是「率相加」不是「时间相加」：多一条链路、多一个依赖服务、多一个共享组件，都往总率上加一项（§4 域事件正是这样加进来）', 9.3));
  body.push(cap(36, 406, '规模律（式 4）：λ_fleet = n_GPU·λ_fail，MTBF_fleet = M1/n_GPU；M1 = 1.640e8 GPU·s ≈ 5.20 GPU·年（§2 反推，含软件/计划内）', { size: 8.8, color: 'var(--ink-faint)' }));
  return scene(720, 418, body, { label: 'min-of-independent-exponentials 命题 1 证明四步：最小值大于 t 等价每张卡都大于 t，独立性分解为乘积，指数相乘等于率相加，积分得 E[Y] 等于 1 除 Σλ；8 张卡各 λ0.1 平均 10s 取最小合成率 0.8 得 1.25s 恰好 1/8；两个缩放指数 MTBF 正比 1/n 从 10012 到 1251.5 而 T* 正比 1/根号 n 从 77.5 到 27.4；无记忆性老卡不比新卡易坏磨损型 Weibull 是边界可按役龄分桶检验；Monte Carlo 20 万样本 1.25037 vs 1.25000 差 0.030% 大 n 10004.6 vs 10012.0 差 0.074%；率相加非时间相加' }).svg();
}

/* ============================================================
 * 8.2 §4 — fault domain：域事件率相加 + 放置代价
 * ============================================================ */
function faultDomainExposure() {
  const UID = 'c8f';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['cool2', '#e9edf2', '#d9e1ea'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '卡不是独立坏的：一个机架配电故障一次杀掉 128 卡 —— 总故障率 = 独立卡 + 域事件 + 软件 + 维护，四类率相加（式 5）', { size: 11.5, color: 'var(--ink-soft)' }));

  // 左：域层级梯（包含关系，静态箭头）
  const levels = [['facility 域', 'k ~ 数万 GPU', 'cool'], ['机架配电 / ToR 域', 'k_dom = 128（16 节点×8）', 'warm'], ['节点域', 'k = 8', 'mid'], ['单卡', 'k = 1', 'cool2']];
  levels.forEach(([t, s, g], i) => {
    const y = 48 + i * 44;
    body.push(gradCard(UID, g, 36, y, 180, 36, g === 'warm' ? '#cbb98d' : '#aebcd2', 8));
    body.push(`<text class="dia-title" x="48" y="${y + 16}" font-size="9.5">${t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="48" y="${y + 29}" font-size="7.5">${s}</text>`);
    if (i < 3) {
      body.push(`<path class="dia-edge" d="M 126 ${y + 36} V ${y + 44}"/>`);
      body.push(arrowHead(126, y + 44, 0, 1));
    }
  });
  body.push(cap(126, 232, '大域包含小域', { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  const ann = [
    [66, 'facility：电厂/冷却回路，一次杀整个 fleet —— 备机也在同一 facility，救不回'],
    [84, '随 facility 数扩，不随卡数线性；罕见但必须单列'],
    [110, '机架配电域：作业跨 n_dom = 16384/128 = 128 个域（每域放满 = 鸽笼下界）'],
    [128, '域事件率 1.951e-7/域/s（每域约 59.3 天一次）；一次杀全域 128 卡'],
    [154, '节点域：作业跨 2048 个节点（主板/PSU/内核）'],
    [198, '单卡：独立卡率 3.658e-9/GPU/s，严格随卡数线性'],
  ];
  ann.forEach(([y, t]) => body.push(cap(232, y, t, { size: 8.3 })));

  // 中：四项率相加 stacked bar
  body.push(cap(36, 258, '教学拆分 60 / 25 / 10 / 5（比例是教学假设，非论文披露）：', { size: 9.5 }));
  const segs = [[388.8, 'var(--ink)', '独立卡 60%', '5.993e-5'], [162, '#cbb98d', '域事件 25%', '2.497e-5'], [64.8, '#9fb0c6', '软件 10%', '9.988e-6'], [32.4, '#c9c4b8', '维护 5%', '4.994e-6']];
  let sx = 36;
  segs.forEach(([w, fill, lab, val], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${sx}" y="270" width="${w}" height="20" rx="3" fill="${fill}"/>`);
    if (i < 2) {
      body.push(cap(sx + w / 2, 304, lab, { size: 8, anchor: 'middle' }));
      body.push(cap(sx + w / 2, 318, val, { mono: true, size: 7.5, anchor: 'middle' }));
    } else {
      body.push(cap(sx + w / 2, 304, lab, { size: 7.3, anchor: 'middle' }));
      body.push(cap(sx + w / 2, 318, val, { mono: true, size: 6.8, anchor: 'middle' }));
    }
    sx += w;
  });
  body.push(sunkBox(36, 330, 648, 26, '合计 9.988e-5 /s ↔ 观测 MTBF 10012 s 闭合；软件与维护是常数项，不随卡数变', 9.3, true));

  // 底左：8× 缩放对比
  body.push(gradCard(UID, 'cool', 36, 372, 316, 104, '#aebcd2'));
  body.push(cap(52, 394, '8× 缩放（131072 卡）：实际比纯 1/d 预测慢', { size: 9, weight: '650' }));
  body.push(growBar(150, 404, 120, 12, '#c9c4b8', 0.2, '纯 1/d 预测', '1251.5 s'));
  body.push(growBar(150, 426, 138, 12, 'var(--seal)', 0.4, '实际（式 6）', '1440.6 s', true));
  body.push(cap(52, 458, '实际高 15.1%：常数项份额 15.0% → 2.16%', { size: 8.3, color: 'var(--ink-faint)' }));
  body.push(cap(52, 470, '纯 1/d 是保守预测；超线性通道则退化更快', { size: 8.3, color: 'var(--ink-faint)' }));

  // 底右：放置代价
  body.push(gradCard(UID, 'bad', 368, 372, 316, 104, '#cf9d92'));
  body.push(cap(384, 394, '放置代价：每域少放 → 跨更多域 → 域暴露涨', { size: 9, weight: '650', color: 'var(--seal-deep)' }));
  body.push(growBar(480, 404, 120, 12, '#a9bfa9', 0.2, '每域 128 放满', '10012 s'));
  body.push(growBar(480, 424, 96, 12, '#cbb98d', 0.4, '每域 64', '8010 s'));
  body.push(growBar(480, 444, 68, 12, 'var(--seal)', 0.6, '每域 32', '5721 s', true));
  body.push(cap(384, 470, '跨域 128→256→512，掉 20.0%/42.9%；与 rail 对齐（2.3）须权衡', { size: 8.3, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="492" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 508, '相关域有两个出口：致死（域事件率，cordon/drain/replace）与致慢（Llama3 午间高温 DVFS 整域变慢，进 L_strag 不进故障率）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(48, 524, '不要把昼夜吞吐波动当硬件故障去隔离节点；用独立模型配备机会低估 drainage —— 域事件是「一次杀 128 卡」的批量到达', { size: 9, color: 'var(--seal-deep)' }));
  return scene(720, 544, body, { label: 'fault domain 层级与暴露：facility 域数万 GPU 一次杀整个 fleet 备机救不回，机架配电域 k128 作业跨 128 域鸽笼下界域事件率 1.951e-7 每域 59.3 天一次，节点域 k8 跨 2048 节点，单卡 k1 独立率 3.658e-9 严格线性；教学拆分 60/25/10/5 四项率相加 5.993e-5 加 2.497e-5 加 9.988e-6 加 4.994e-6 合计 9.988e-5 与 MTBF10012 闭合；8 倍缩放实际 1440.6s 比纯 1/d 预测 1251.5s 高 15.1% 因常数项份额 15.0% 降到 2.16%；放置每域 128/64/32 跨 128/256/512 域 MTBF10012/8010/5721；相关域致死与致慢两出口 DVFS 午间高温进 L_strag，独立模型配备机低估批量 drainage' }).svg();
}

/* ============================================================
 * 8.2 §5 — goodput 四项分解：时间轴互不重叠，重启项占 69.9%
 * ============================================================ */
function goodputDecomposition() {
  const UID = 'c8g';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '有效训练时间 G = 95.7819%：剩下的 4.2181% 切成四项互不重叠的损失 —— 重启项独占 69.9%，主攻压 R 不是压存档间隔', { size: 11.5, color: 'var(--ink-soft)' }));

  // 墙上时间总条
  body.push(cap(36, 52, '墙上时间 = 100%：', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="36" y="60" width="620.7" height="22" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="656.7" y="60" width="27.3" height="22" rx="3"/>`);
  body.push(cap(346, 75, '有效推进 G = 95.7819%', { size: 9, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(684, 56, '损失 4.2181%', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));

  // 损失放大条（按占损失份额）
  body.push(cap(36, 106, '把损失段放大看（条长 = 占四项损失的份额，不是占墙上时间）：', { size: 9 }));
  const loss = [[59.5, '#c9c4b8', '存档 ckpt', '0.3871%', '9.2%'], [59.5, '#c9c4b8', '丢失 lost', '0.3871%', '9.2%'], [452.6, 'var(--seal)', '重启 restart', '2.9465%', '69.9%'], [76.4, '#cbb98d', '慢卡 strag', '0.4975%', '11.8%']];
  let lx = 36;
  loss.forEach(([w, fill, name, val, share], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.2).toFixed(2)}" x="${lx}" y="114" width="${w}" height="22" rx="3" fill="${fill}"/>`);
    const cx = lx + w / 2;
    if (i === 2) {
      body.push(cap(cx, 129, `${name} ${val}`, { size: 9, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
    } else if (i === 3) {
      body.push(cap(cx, 150, name, { size: 7.5, anchor: 'middle' }));
      body.push(cap(cx, 162, val, { mono: true, size: 7.5, anchor: 'middle' }));
    } else {
      body.push(cap(cx, 150, name, { size: 7.3, anchor: 'middle' }));
      body.push(cap(cx, 162, val, { mono: true, size: 7.3, anchor: 'middle' }));
    }
    body.push(cap(cx, i === 2 ? 150 : 174, share, { mono: true, size: 7.5, anchor: 'middle', color: i === 2 ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
    lx += w;
  });

  // disjoint 时间轴机制：故障后恢复窗与重算窗先后相接
  body.push(gradCard(UID, 'mid', 36, 190, 648, 92, '#c6c0af'));
  body.push(cap(52, 212, '为什么四项不重叠（命题 4）：故障后的时间轴长这样 ——', { size: 9, weight: '650' }));
  const ty = 238;
  body.push(`<line class="dia-edge strong" x1="60" y1="${ty}" x2="660" y2="${ty}"/>`);
  const spans = [[60, 180, 'var(--ink)', '正常推进'], [180, 280, 'var(--seal)', '恢复六环（不推进）'], [280, 380, '#cbb98d', '追平重算'], [380, 560, 'var(--ink)', '正常推进'], [560, 600, '#c9c4b8', '存档窗'], [600, 660, 'var(--ink)', '推进']];
  spans.forEach(([x1, x2, fill, lab]) => {
    body.push(`<rect x="${x1}" y="${ty - 7}" width="${x2 - x1}" height="14" rx="4" fill="${fill}"/>`);
  });
  body.push(cap(120, 256, '正常推进', { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(230, 256, '恢复六环', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(330, 256, '追平重算', { size: 7.5, anchor: 'middle' }));
  body.push(cap(470, 256, '正常推进（慢卡拉长只算这段）', { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(580, 256, '存档窗', { size: 7.5, anchor: 'middle' }));
  body.push(cap(52, 274, '恢复窗与重算窗先后相接不重叠；存档窗内不执行 step，与慢卡拉长窗不交；重算窗内的慢卡不再二次扣（定义级划分）', { size: 8.3 }));

  // 核对 + 双计坑
  body.push(sunkBox(36, 298, 648, 26, '核对（式 9）：ckpt + lost = 0.7742% ≈ C(T*) = √(2δ0/MTBF) = 0.7741%，加 restart 2.9465% = 前三项 3.7206% ✓', 9.3, true));
  body.push(sealBox(36, 332, 648, 26, '坑：C(T*) 已含 R，再把 R/MTBF 单列扣一次就是双计 —— G 会从 96.28% 误算成 93.33%（多扣 2.95 pp）', 9.5));

  // 底：配对规则 + 两轴分界
  body.push(gradCard(UID, 'cool', 36, 374, 316, 84, '#aebcd2'));
  body.push(cap(52, 396, 'G 与 MFU 配对，二选一不能双扣', { size: 9, weight: '650' }));
  body.push(cap(52, 414, '方式一：G 扣 straggler，配理想 MFU', { size: 8.3 }));
  body.push(cap(52, 430, '方式二：G′ = 1 − C(T*) = 96.2794%，配实测 MFU', { size: 8.3 }));
  body.push(cap(52, 448, '交叉项 0.0185 pp 可忽略，但必须声明用哪种', { size: 8, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'warm', 368, 374, 316, 84, '#cbb98d'));
  body.push(cap(384, 396, 'u_GPU 管「忙不忙」，G 管「有用没用」', { size: 9, weight: '650' }));
  body.push(cap(384, 414, '混部离线填空：u_GPU 升，G 不变', { size: 8.3 }));
  body.push(cap(384, 430, '（离线时间不算训练有效时间）', { size: 8.3 }));
  body.push(cap(384, 448, '故障重启：两者都降 —— 汇报时不能混', { size: 8, color: 'var(--seal-deep)' }));
  return scene(720, 470, body, { label: 'goodput 四项分解命题 4：墙上时间有效推进 G95.7819% 加损失 4.2181%；损失放大按份额存档 0.3871% 占 9.2% 丢失 0.3871% 占 9.2% 重启 2.9465% 占 69.9% 慢卡 0.4975% 占 11.8%；故障后时间轴恢复六环与追平重算先后相接不重叠存档窗不执行 step 重算窗内慢卡不二次扣；核对 ckpt 加 lost0.7742% 约等于 C(T*)0.7741% 加 restart2.9465% 前三项 3.7206%；C(T*) 已含 R 双计会把 G 从 96.28% 误算 93.33%；G 与 MFU 配对二选一交叉项 0.0185pp；u_GPU 忙不忙 G 有用没用混部提前者不提后者' }).svg();
}

/* ============================================================
 * 8.2 §6（新增）— fleet 聚合：GPU·时间加权，大作业主导
 * ============================================================ */
function fleetAggregation() {
  const UID = 'c8q';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'fleet goodput 由最大作业主导：按 GPU·时间加权（式 11），不是按作业数平均 —— 小作业再健康也拉不动大盘', { size: 11.5, color: 'var(--ink-soft)' }));

  // 两个作业的权重条（权重 = 卡数 × 墙上时间）
  body.push(dualCard(UID, 'warm', 36, 48, 316, 56, '#cbb98d', '小作业：8 卡', 'G = 0.99（很健康）', '权重 8', 'GPU·时间'));
  body.push(dualCard(UID, 'cool', 368, 48, 316, 56, '#aebcd2', '大作业：16384 卡', 'G = 0.90', '权重 16384', 'GPU·时间'));
  body.push(cap(36, 128, '权重条（同墙上时间，条长 ∝ 卡数）：', { size: 9 }));
  body.push(growBar(150, 136, 3, 14, '#cbb98d', 0.1, '小作业 8 卡', '几乎看不见'));
  body.push(growBar(150, 158, 480, 14, '#9fb0c6', 0.3, '大作业 16384 卡', '占满大盘'));
  body.push(cap(36, 192, '分子 = 有效 GPU·时间，分母 = 总 GPU·时间：(8×0.99 + 16384×0.90) / 16392', { mono: true, size: 8.8, color: 'var(--ink-faint)' }));

  // 两种算法对比（放大轴 0.88..0.96）
  body.push(gradCard(UID, 'mid', 36, 204, 316, 92, '#c6c0af'));
  body.push(cap(52, 226, 'GPU·时间加权（正确）', { size: 9.5, weight: '650' }));
  body.push(cap(52, 252, 'G_fleet = 0.900044', { mono: true, size: 13, weight: '650' }));
  body.push(cap(52, 274, '几乎就是大作业自己的 0.90', { size: 8.5 }));
  body.push(cap(52, 288, '小作业只贡献 0.0044 pp', { size: 8.3, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 204, 316, 92, '#cf9d92'));
  body.push(cap(384, 226, '作业数平均（有偏）', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 252, '(0.99 + 0.90)/2 = 0.945', { mono: true, size: 12, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 274, '高估 4.50 个百分点', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 288, '三作业例同样高估 3.82 pp', { size: 8.3, color: 'var(--ink-faint)' }));

  // 三个 fleet 量、三种权重
  body.push(cap(36, 322, '三个 fleet 量结构相同（分子和/分母和），但分子与权重各不同，不能混：', { size: 9.5 }));
  const trio = [['G_fleet（本章）', 'GPU·时间加权', '分子 = 有效训练时间'], ['u_fleet（7.3）', 'GPU·时间加权', '分子 = busy 时间（SM activity）'], ['MFU_fleet（8.1）', '峰值算力加权', '分子 = 有效 FLOPs 率']];
  trio.forEach(([t, s, s2], i) => {
    const x = 36 + i * 220;
    body.push(gradCard(UID, i === 0 ? 'warm' : 'cool', x, 334, 208, 62, i === 0 ? '#cbb98d' : '#aebcd2', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 14}" y="354" font-size="10">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="370" font-size="8">${s}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="386" font-size="7.5">${s2}</text>`);
  });
  body.push(cap(36, 416, 'busy ⊇ 有效：恢复窗内卡可能在忙但不产出；峰值权重与卡数权重在异构 fleet 上分歧（8.1 反例高估约 1 pp）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="428" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 444, 'fleet 事件率不能直接乘 R 算损失：小作业故障只重启自己，大作业故障才重启整组', { size: 9.3, color: 'var(--seal-deep)' }));
  body.push(cap(48, 460, '把 1e-4/s × 295 s 套到所有作业，对 8 卡小作业高估 2048 倍 —— 须逐作业算 G_j 再加权', { size: 9.3, color: 'var(--seal-deep)' }));
  body.push(cap(36, 486, '正确做法：逐作业算 G_j，再按式 (11) 加权；混部提的是 u_GPU 不是 G（7.1 reclaim），8.3 的成本计算会用到这个分界', { size: 8.8, color: 'var(--ink-faint)' }));
  return scene(720, 498, body, { label: 'fleet goodput 聚合命题 5：小作业 8 卡 G0.99 权重 8 大作业 16384 卡 G0.90 权重 16384，GPU 时间加权 8 乘 0.99 加 16384 乘 0.90 除 16392 等于 0.900044 几乎是大作业自己的 0.90，作业数平均 0.945 高估 4.50pp 三作业例高估 3.82pp；三个 fleet 量 G 按 GPU 时间有效 u 按 GPU 时间 busy MFU 按峰值算力有效 FLOPs 结构相同分子权重不同 busy 包含有效；fleet 事件率不能直接乘 R 对 8 卡小作业高估 2048 倍须逐作业算再加权；混部提 u_GPU 不提 G' }).svg();
}

/* ============================================================
 * 8.2 §7 — 备机池扫描：SLO 要尾不要均值，最小 8 节点
 * ============================================================ */
function sparePoolSlo() {
  const UID = 'c8h';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['green', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['mid', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '期望占用 4 台，但备 4 台远远不够：缺口概率 37%，G 掉到 82.4% —— SLO G≥95% 反解出的最小备机是 8 节点（64 GPU）', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, 'R_eff = R + 备机等待；等待 = 缺口概率 × T_repair/n_spare（式 12）。Λ=1 节点/h、T_repair=4h → 期望占用 4 台', { size: 8.8, color: 'var(--ink-faint)' }));

  // 备机扫描：G 条 + 95% SLO 线（轴 80..96%）
  body.push(gradCard(UID, 'mid', 36, 64, 648, 176, '#c6c0af'));
  body.push(cap(52, 86, '备机数扫描：G 随 n_spare 的变化（横轴 80%..96%，朱砂虚线 = SLO 95%）', { size: 9, weight: '650' }));
  body.push(cap(676, 86, '缺口概率', { size: 7.5, anchor: 'end', color: 'var(--ink-faint)' }));
  const X = (g) => 150 + (g - 80) / 16 * 400;
  body.push(`<line class="dia-edge dash" x1="${X(95)}" y1="96" x2="${X(95)}" y2="216" style="stroke:var(--seal)"/>`);
  body.push(cap(X(95), 230, 'SLO 95%', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  const scan = [[4, 82.436, '37.116%', 'FAIL'], [6, 93.129, '11.067%', 'FAIL'], [8, 95.398, '2.136%', 'PASS'], [10, 95.741, '0.284%', 'PASS'], [12, 95.779, '0.027%', 'PASS']];
  scan.forEach(([n, g, p, slo], i) => {
    const y = 100 + i * 22;
    const pass = slo === 'PASS';
    body.push(cap(140, y + 11, `备 ${n} 台`, { mono: true, size: 8.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.2).toFixed(2)}" x="150" y="${y}" width="${X(g) - 150}" height="14" rx="3" fill="${pass ? (n === 8 ? 'var(--seal)' : '#a9bfa9') : '#c9c4b8'}"/>`);
    body.push(cap(X(g) + 8, y + 11, `${g}%`, { mono: true, size: 8, color: n === 8 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(676, y + 11, `${p} ${pass ? '✓' : '✗'}`, { mono: true, size: 7.5, anchor: 'end', color: pass ? 'var(--ink-soft)' : 'var(--seal-deep)' }));
  });
  body.push(cap(52, 230, '备 8 台是第一个跨过 SLO 线的配置（朱砂条）', { size: 8, color: 'var(--seal-deep)' }));

  // 左下：SLO 反解链
  body.push(gradCard(UID, 'cool', 36, 256, 316, 116, '#aebcd2'));
  body.push(cap(52, 278, 'SLO 反解（式 13）：预算怎么分', { size: 9, weight: '650' }));
  body.push(cap(52, 298, '总预算 1 − 0.95 = 5.0%', { mono: true, size: 8.5 }));
  body.push(cap(52, 316, '固定三项（ckpt+lost+strag）= 1.2716%', { mono: true, size: 8.5 }));
  body.push(cap(52, 334, '留给重启 3.7284% → R_eff ≤ 373.3 s', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 356, '备 8 台给 333.5 s ✓；备 6 台给 560.6 s ✗', { size: 8.5 }));

  // 右下：读数三条
  body.push(gradCard(UID, 'bad', 368, 256, 316, 116, '#cf9d92'));
  body.push(cap(384, 278, '三条读数', { size: 9, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 298, '期望是均值，SLO 要的是尾（备 4 缺口 37%）', { size: 8.3 }));
  body.push(cap(384, 316, '边际递减：6→8 涨 2.27 pp，8→10 只涨 0.34', { size: 8.3 }));
  body.push(cap(384, 334, '备 4 台时等待 1336 s = 4.5 × R（295 s）', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(384, 356, '等待淹没六环优化 —— 先配备机再谈压 R', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(`<rect x="36" y="388" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 404, 'headroom 三层不可互挪：备机池（进 G）/ 弹性余量（serving 侧）/ 拓扑碎片余量（间接）', { size: 9.3, color: 'var(--seal-deep)' }));
  body.push(cap(48, 420, '备机只借给可即时抢占的离线作业；借给有 checkpoint 代价的训练作业等于制造一次新故障', { size: 9.3, color: 'var(--seal-deep)' }));
  body.push(cap(36, 446, 'Λ 跨章不可互代：本章 2048 节点取 1 节点/h，8.3 的 24 节点取 0.1；T_repair=4h 是工艺时间与规模无关；跨章只比结构不比台数', { size: 8.5, color: 'var(--ink-faint)' }));
  return scene(720, 458, body, { label: '备机池 SLO 联动：R_eff 等于 R 加缺口概率乘 T_repair 除 n_spare，Λ1 节点每小时 T_repair4h 期望占用 4；扫描备 4/6/8/10/12 台 G82.436/93.129/95.398/95.741/95.779% 缺口 37.116/11.067/2.136/0.284/0.027%，95% SLO 虚线备 8 台第一个跨过；SLO 反解预算 5% 减固定三项 1.2716% 留重启 3.7284% 得 R_eff 小于等于 373.3s 备 8 给 333.5 通过备 6 给 560.6 不通过；期望是均值 SLO 要尾边际递减备 4 等待 1336s 等于 4.5 倍 R 先配备机再压 R；headroom 三层不可互挪 Λ 跨章不可互代' }).svg();
}

/* ============================================================
 * 8.2 §8 — Unicron 三数三场景 + 杠杆排序（正负双向条）
 * ============================================================ */
function unicronLevers() {
  const UID = 'c8i';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['green', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['mid', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '先看损失结构，再选杠杆：备机 +2.612 pp > 压 R +1.473 > 治慢卡 +0.398 > 压 δ0 +0.227；放置分散是最大负杠杆（−4.450）', { size: 11.5, color: 'var(--ink-soft)' }));

  // Unicron 三数三场景（三张独立卡，各带场景标签）
  body.push(cap(36, 50, 'Unicron 的三个数来自三个不同场景，逐行带条件，不能横比：', { size: 9.5 }));
  const scenes = [['68 min', '人工恢复 downtime', '256 H800 GPT-3 Megatron 恢复例', '30 hang + 9 resubmit + 14 env + 15 recompute', 'recompute 15 min 属丢失工作，非纯 R'], ['1.9×', '效率提升', '128-GPU 部署试验床', '不是 256 H800 那个恢复场景', '试验床部署效率，非恢复路径'], ['1-7 天', '集群 MTBF', '按 128-GPU 集群统计', '「a day to a week」', 'H800 GPT-3 负载，非 H100 405B']];
  scenes.forEach(([big, t, scene_, sub, sub2], i) => {
    const x = 36 + i * 220;
    body.push(gradCard(UID, 'cool', x, 62, 208, 96, '#aebcd2', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 14}" y="86" font-size="15" style="fill:var(--seal-deep)" font-weight="650">${big}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="102" font-size="8.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="120" font-size="7.5">${scene_}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="136" font-size="7">${sub}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="150" font-size="7" style="fill:var(--ink-faint)">${sub2}</text>`);
  });
  body.push(cap(36, 176, '另有：43.4% 异常终止是 top 5% 任务级终止率（不是时间占比）；「2% downtime → 3× 吞吐损失」含二阶放大，本章线性计算复现不了', { size: 8.5, color: 'var(--ink-faint)' }));

  // 杠杆双向条（零点 x=380，60px/pp）
  body.push(cap(36, 202, '杠杆排序（基线：备 6 台、G=93.129%；每行单独施加一个杠杆，条长 ∝ 增益 pp）：', { size: 9.5 }));
  const ZERO = 400, K = 56;
  body.push(`<line class="dia-edge strong" x1="${ZERO}" y1="212" x2="${ZERO}" y2="356"/>`);
  body.push(cap(ZERO, 370, '0', { mono: true, size: 7.5, anchor: 'middle' }));
  const lev = [['备机 6→10 台', 2.612, '#a9bfa9'], ['压 R 295→147.5 s', 1.473, '#a9bfa9'], ['治慢卡 φ 0.05→0.01', 0.398, '#a9bfa9'], ['压 δ0 0.3→0.15 s', 0.227, '#a9bfa9'], ['放置 128→256 域', -1.491, 'var(--seal)'], ['放置 128→512 域', -4.450, 'var(--seal)']];
  lev.forEach(([t, v, fill], i) => {
    const y = 216 + i * 24;
    const w = Math.abs(v) * K;
    const x = v > 0 ? ZERO : ZERO - w;
    body.push(cap(36, y + 11, t, { size: 8.3 }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.15).toFixed(2)}" x="${x}" y="${y}" width="${w}" height="14" rx="3" fill="${fill}"/>`);
    if (v > 0) body.push(cap(ZERO + w + 8, y + 11, `+${v} pp`, { mono: true, size: 8, color: 'var(--ink-soft)' }));
    else body.push(cap(ZERO - 6, y + 11, `${v} pp`, { mono: true, size: 8, anchor: 'end', color: 'var(--paper-raised)' }));
  });
  body.push(cap(430, 370, '代价：备机 +64 USD/h；压 R 须 InPlaceRestart；治慢卡须多信号', { size: 7.8, color: 'var(--ink-faint)' }));

  // 底：可加性 + 两根轴
  body.push(sunkBox(36, 384, 648, 26, '备机与压 R 可加：R_eff = 六环 + 等待，各压一段 → +2.612 + 1.473 = +4.085；若压 R 的手段就是加备机，不可重复申报', 9.3));
  body.push(cap(36, 430, '两根轴不可互代：损失轴（restart 69.9% / strag 11.8% / ckpt·lost 各 9.2%）决定先优化哪个编排环节；', { size: 8.8 }));
  body.push(cap(36, 446, '成因轴（独立卡 60% / 域 25% / 常数 15%）决定故障率怎么随规模与放置变。τ_ckpt 已最优，偏离只亏（300 s 掉 0.824 pp）', { size: 8.8 }));
  body.push(sealBox(36, 458, 648, 26, '教学 G=95.78% 高于观测 >90% 是模型缺口使然（不含计划维护/评测/数据等待/排队），不是模型更准 —— 不要当实测值引用', 9.3));
  body.push(cap(36, 502, '实测锚：MegaScale >90% 有效时间 / 55.2% MFU@12288（算力不是 G）/ 检测 <10 min / 追平 <15 min（含重算）；Llama3 >90% / 99.4% 自动', { size: 8.5, color: 'var(--ink-faint)' }));
  return scene(720, 514, body, { label: 'Unicron 三数三场景不能横比：68min 人工恢复是 256 H800 GPT-3 Megatron 恢复例 30hang 加 9resubmit 加 14env 加 15recompute，1.9 倍效率是 128-GPU 部署试验床，MTBF1 到 7 天按 128-GPU 集群统计；43.4% 是任务级终止率非时间占比，2%downtime 到 3 倍损失含二阶放大；杠杆双向条备机 6 到 10 加 2.612pp 压 R 加 1.473 治慢卡加 0.398 压 δ0 加 0.227 放置 256 域负 1.491 放置 512 域负 4.450 最大负杠杆；备机与压 R 可加 4.085 但同一手段不可重复申报；损失轴与成因轴不可互代；教学 G95.78% 高于观测大于 90% 是模型缺口非更准' }).svg();
}

/* ============================================================
 * 8.3 §2 — 统计复用：180 → 160，相关性吃红利，量子化再吃一口
 * ============================================================ */
function statisticalMultiplexing() {
  const UID = 'c8j';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '两个租户的峰值不同时到，160 张卡就够 180 张的活：标准差按平方和开根号合并，省 11.11% —— 但相关性会吃掉红利', { size: 11.5, color: 'var(--ink-soft)' }));

  // 峰值叠加 vs 统计复用（3px/GPU）
  body.push(cap(140, 62, '峰值叠加', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="150" y="50" width="540" height="18" rx="3"/>`);
  body.push(cap(420, 63, '180 GPU = 100 + 80（逐租户峰值直接相加）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(140, 96, '统计复用', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="150" y="84" width="480" height="18" rx="3" fill="var(--ink)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.5" x="630" y="84" width="60" height="18" rx="3" fill="var(--seal)"/>`);
  body.push(cap(390, 97, '160 GPU = 110 + 2×25', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(660, 97, '省 20', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(150, 122, 'σ_tot = √(20² + 15²) = √625 = 25，不是 20+15=35 —— 这 10 的差乘 z=2 就是 20 GPU 红利（式 1/2）', { size: 8.8, color: 'var(--ink-faint)' }));

  // 左：相关性扫掠（红利条随 r 缩短）
  body.push(gradCard(UID, 'bad', 36, 138, 316, 150, '#cf9d92'));
  body.push(cap(52, 160, '相关性吃掉红利（条长 = 红利 GPU 数）', { size: 9, weight: '650', color: 'var(--seal-deep)' }));
  const sweep = [['r = 0（独立）', 20, '11.11%'], ['r = 0.3', 13.25, '7.36%'], ['r = 0.5', 9.17, '5.10%'], ['r = 0.8', 3.52, '1.95%'], ['r = 1.0（同峰）', 0, '0%']];
  sweep.forEach(([lab, v, pct], i) => {
    const y = 170 + i * 20;
    body.push(cap(140, y + 10, lab, { size: 7.8, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.15).toFixed(2)}" x="150" y="${y}" width="${Math.max(2, v * 5)}" height="12" rx="3" fill="${i === 4 ? 'var(--seal)' : '#cbb98d'}"/>`);
    body.push(cap(150 + Math.max(2, v * 5) + 8, y + 10, `${v} GPU · ${pct}`, { mono: true, size: 7.5, color: i === 4 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(52, 272, '昼夜同峰/共同营销/同一网关都会让 r 升高', { size: 7.8, color: 'var(--ink-faint)' }));

  // 右：节点量子化（8 卡/节点块）
  body.push(gradCard(UID, 'cool', 368, 138, 316, 150, '#aebcd2'));
  body.push(cap(384, 160, '落地还要过取整：GPU 按 8 卡/节点交付', { size: 9, weight: '650' }));
  body.push(cap(384, 180, '复用 160 → 恰好 20 节点', { size: 8.3 }));
  for (let k = 0; k < 20; k++) {
    const x = 384 + (k % 12) * 24, y = 188 + Math.floor(k / 12) * 16;
    body.push(`<rect x="${x}" y="${y}" width="20" height="12" rx="3" fill="#9fb0c6"/>`);
  }
  body.push(cap(384, 230, '叠加 180 → 抬到 23 节点（184），末节点只用 4 卡', { size: 8.3 }));
  for (let k = 0; k < 23; k++) {
    const x = 384 + (k % 12) * 24, y = 238 + Math.floor(k / 12) * 16;
    const part = k === 22;
    body.push(`<rect x="${x}" y="${y}" width="20" height="12" rx="3" fill="${part ? '#c9c4b8' : '#cbb98d'}"/>`);
    if (part) body.push(`<rect x="${x}" y="${y}" width="10" height="12" rx="3" fill="var(--seal)"/>`);
  }
  body.push(cap(384, 280, '本例量子化反而放大红利（省 24 GPU）；峰值 161 时只省 16', { size: 7.8, color: 'var(--ink-faint)' }));

  // headroom 三层 stacked（3px/GPU，与上方峰值条同尺度：160→480、16→48、192→576）
  body.push(cap(36, 302, 'fleet 总容量 192 = 三层相加（备机数依据 8.2 式 (12)：Λ=0.1/h、T_repair=4h，缺口概率 0.79%）：', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="36" y="312" width="480" height="20" rx="3" fill="var(--ink)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.4" x="516" y="312" width="48" height="20" rx="3" fill="#cbb98d"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.6" x="564" y="312" width="48" height="20" rx="3" fill="var(--seal)"/>`);
  body.push(cap(276, 326, '在线峰值 160（20 节点）', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(540, 346, 'headroom 16', { size: 7.5, anchor: 'middle' }));
  body.push(cap(588, 346, '备机 16', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 364, '负相关红利更大：白天在线推理 + 夜间离线训练（r<0）—— 正是 7.3 潮汐调度的容量来源', { size: 8.8 }));

  body.push(sealBox(36, 376, 648, 40, '红利不是无条件的：先用实测需求序列估 r_corr 再代式 (1)；昼夜同峰的两个在线租户按独立规划会撞穿容量', 9.3));
  body.push(cap(36, 434, '正态近似对重尾需求（agent 长上下文突发）偏乐观：z=2 的实际覆盖率低于 97.7%，须用实测分位数替代', { size: 8.8, color: 'var(--ink-faint)' }));
  return scene(720, 446, body, { label: '统计复用命题 1：峰值叠加 180GPU 等于 100 加 80，统计复用 160 等于 110 加 2 乘 25 省 20 即 11.11%，σ 按平方和开根号 √625 等于 25 不是 35；相关性 r0/0.3/0.5/0.8/1 红利 20/13.25/9.17/3.52/0GPU 占比 11.11/7.36/5.10/1.95/0%；节点量子化 8 卡每节点复用 160 恰好 20 节点叠加 180 抬到 23 节点 184 末节点只用 4 卡本例省 24GPU 峰值 161 只省 16；headroom 三层在线 160 加 headroom16 加备机 16 等于 192 缺口概率 0.79%；负相关红利更大是潮汐来源；先估 r_corr 正态近似对重尾偏乐观' }).svg();
}

/* ============================================================
 * 8.3 §3 — TCO 五项 → 有效时价 → USD/M
 * ============================================================ */
function tcoFiveItems() {
  const UID = 'c8k';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '自建每 GPU 每年 13564.5 USD：折旧独占 57.6%，电力只占 10.7% —— 降成本主杠杆是延折旧年限或提利用率，不是省电费', { size: 11.5, color: 'var(--ink-soft)' }));

  // 五项 stacked bar（0.0475 px/USD）
  body.push(cap(36, 52, 'TCO 五项（式 3，USD/年/GPU，教学假设）：', { size: 9 }));
  const items = [[371, 'var(--ink)', '硬件折旧', '7812.5', '57.60%'], [69, 'var(--seal)', '电力', '1452', '10.70%'], [95, '#cbb98d', '网络+存储', '2000', '14.74%'], [71, '#9fb0c6', '运维', '1500', '11.06%'], [38, '#c9c4b8', '机房', '800', '5.90%']];
  let ix = 36;
  items.forEach(([w, fill, name, val, pct], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.18).toFixed(2)}" x="${ix}" y="62" width="${w}" height="22" rx="3" fill="${fill}"/>`);
    const cx = ix + w / 2;
    body.push(cap(cx, 98, name, { size: 7.5, anchor: 'middle' }));
    body.push(cap(cx, 110, val, { mono: true, size: 7.5, anchor: 'middle' }));
    body.push(cap(cx, 122, pct, { mono: true, size: 7, anchor: 'middle', color: i === 0 ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
    ix += w;
  });
  body.push(cap(36, 140, '折旧 = 250000 ÷ 4 年 ÷ 8 卡；电力 = 11616 ÷ 8（gpu 11.1：10.2 kW × PUE 1.3 × 8760h × 0.1 USD/kWh）', { size: 8.3, color: 'var(--ink-faint)' }));

  // 折算链
  const chain = [[36, 150, '13564.5', 'USD/年/GPU（五项和）'], [202, 130, '÷ 8760 h', '年小时数'], [348, 150, '1.5485', 'USD/GPU-h 有效时价（式 4）'], [514, 170, '× 192 GPU', '→ 297.30 USD/h · 年 2.60M']];
  chain.forEach(([x, w, big, sub], i) => {
    body.push(gradCard(UID, i === 2 ? 'warm' : 'mid', x, 154, w, 52, i === 2 ? '#cbb98d' : '#c6c0af', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="176" text-anchor="middle" font-size="12">${big}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="194" text-anchor="middle" font-size="7.5">${sub}</text>`);
    if (i < 3) { body.push(edge([x + w, 180], [chain[i + 1][0], 180], { pulse: true, dur: 1.0, delay: 0.3 + i * 0.3, uid: UID, eid: `t${i}` })); body.push(arrowHead(chain[i + 1][0], 180, 1, 0)); }
  });
  body.push(cap(36, 226, '装机即付费（固定）vs 租金 2 USD/GPU-hour 用多少付多少 —— 这个差是 §6 break-even 的全部来源', { size: 8.8 }));

  // USD/M 对比
  body.push(cap(36, 252, '接回 USD/M（式 5）：满载产率 6090.8 M tokens/h = 176 × 2.0408 req/s × 4710.4 token × 3600', { size: 9 }));
  body.push(growBar(170, 262, 293, 14, '#a9bfa9', 0.2, '自建满载（fleet）', '0.04881 USD/M（便宜 15.5%）'));
  body.push(growBar(170, 284, 347, 14, '#c9c4b8', 0.4, '租金（9.1）', '0.0578 USD/M'));
  body.push(growBar(170, 306, 268, 14, '#9fb0c6', 0.6, '只算在线池自身', '0.04474 USD/M（更低）'));
  body.push(cap(36, 340, 'fleet 与在线池差一个 overhead 因子 192/176 = 1.0909（备机与 headroom 摊进在线 token）；满载是上界，利用率低于 1 时分母缩小、单位成本上升', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealBox(36, 352, 648, 40, '三条不能混：38 USD/GPU-h 是收入不是成本；全 token 与仅输出差 7.67 倍，比价先对齐；fleet 分摊与单服务核算差 overhead 1.0909', 9.3));
  body.push(cap(36, 410, '舍入注：计算用精确值 1.548459，显示 1.5485；按显示值直乘差 0.008/0.007 属显示舍入非计算错', { size: 8.3, color: 'var(--ink-faint)' }));
  return scene(720, 422, body, { label: 'TCO 五项分解：硬件折旧 7812.5 占 57.60% 等于 250000 除 4 除 8，电力 1452 占 10.70% 等于 11616 除 8，网络存储 2000 占 14.74%，运维 1500 占 11.06%，机房 800 占 5.90%，合计 13564.5USD 每年每 GPU；除 8760 得有效时价 1.5485USD 每 GPU-h，乘 192 得 297.30USD/h 年 2.60M；满载产率 6090.8M tokens/h，自建满载 0.04881 比租金 0.0578 便宜 15.5%，在线池自身 0.04474 差 overhead1.0909；38 是收入非成本全 token 与仅输出差 7.67 倍；降 TCO 主杠杆延折旧提利用率非省电费' }).svg();
}

/* ============================================================
 * 8.3 §4 — quota 双约束：超卖的是风险，撞穿概率由相关性定
 * ============================================================ */
function quotaDoubleConstraint() {
  const UID = 'c8l';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '配额可以超卖，超的是风险不是容量：Σq 180 > 物理 176，绑定的是物理约束 —— 撞穿概率由相关性决定（0.41% vs 2.97%）', { size: 11.5, color: 'var(--ink-soft)' }));

  // 双约束条（3px/GPU）
  body.push(cap(140, 62, '配额和 Σq', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="150" y="50" width="540" height="18" rx="3"/>`);
  body.push(cap(420, 63, '180 = A 100 + B 80（nominalQuota）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(140, 96, '物理容量', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="150" y="84" width="528" height="18" rx="3" fill="var(--ink)"/>`);
  body.push(cap(414, 97, '176 = C_online（22 节点）', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(`<rect class="sig-bar" style="--i:0.5" x="678" y="84" width="12" height="18" rx="3" fill="var(--seal)"/>`);
  body.push(`<line class="dia-edge dash" x1="678" y1="44" x2="678" y2="108" style="stroke:var(--seal)"/>`);
  body.push(cap(690, 122, '超卖 4 GPU（2.27%）', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(36, 140, '式 (6)：Σa ≤ min(Σq, C_online) —— 配额守恒（2.2）管账面，物理约束管「调度器绑不到不存在的节点」', { size: 8.8, color: 'var(--ink-faint)' }));

  // 左：撞穿概率
  body.push(gradCard(UID, 'bad', 36, 156, 316, 104, '#cf9d92'));
  body.push(cap(52, 178, '需求撞穿 176 的概率（正态近似）', { size: 9, weight: '650', color: 'var(--seal-deep)' }));
  body.push(growBar(150, 188, 16, 12, '#cbb98d', 0.2, '独立 σ=25', '0.41%'));
  body.push(growBar(150, 210, 119, 12, 'var(--seal)', 0.4, '完全相关 σ=35', '2.97%', true));
  body.push(cap(52, 244, '相关时撞穿概率是独立的 7.2 倍 —— 安全性由相关性定', { size: 8.3, color: 'var(--seal-deep)' }));

  // 右：撞穿后谁排队
  body.push(gradCard(UID, 'cool', 368, 156, 316, 104, '#aebcd2'));
  body.push(cap(384, 178, '撞穿后：gang 全等或全拒（2.1）', { size: 9, weight: '650' }));
  body.push(cap(384, 198, '凑不齐整组就不启动，没有「部分服务」', { size: 8.3 }));
  body.push(cap(384, 216, '持续过载 → 积压线性发散（6.3 命题 3）', { size: 8.3 }));
  body.push(cap(384, 238, '必须靠抢占或拒绝消解，排队消化不了', { size: 8.3, color: 'var(--seal-deep)' }));

  // 离线两条路
  body.push(cap(36, 286, '离线租户（gang 64 GPU、每作业 4h）的两条路：', { size: 9.5 }));
  body.push(dualCard(UID, 'warm', 36, 296, 316, 56, '#cbb98d', '给 nominal quota 64', '需求 0.5/h×64×4h = 128 等效 > 64', '拒绝 50%', '积压 64 GPU/h 线性涨', true));
  body.push(dualCard(UID, 'cool', 368, 296, 316, 56, '#aebcd2', '跑 reclaim（无 nominal）', '可用谷 = 176 − 在线用量，均值 66', '46.8% 放不下', '在线一涨即被抢占'));

  // 排队对比
  body.push(sunkBox(36, 368, 648, 26, '同一套 M/M/1：批训练 ρ=0.8 → W_q=16h 能接受；在线排队预算只有 0.2s（TTFT 0.5s 扣计算/传输 0.3s）—— 差 5 个数量级', 9.3));
  body.push(sealBox(36, 402, 648, 26, 'quota 三角：容量 — 配额 — 可接受等待；λ 升到 0.4/h → ρ=1.6 无稳态，须扩 quota 或拒载；按负载类型分池是数学理由', 9.3));
  return scene(720, 440, body, { label: 'quota 双约束命题 2：配额和 180 等于 A100 加 B80 大于物理容量 176，超卖 4GPU 即 2.27%，式 6 取 min 物理约束绑定；撞穿概率独立 σ25 z2.64 给 0.41% 完全相关 σ35 给 2.97% 即 7.2 倍安全性由相关性定；撞穿后 gang 全等或全拒持续过载积压线性发散须抢占或拒绝；离线两条路 nominal64 需求 128 等效持续过载拒 50% 积压 64GPU/h，reclaim 谷均值 66 但 46.8% 放不下 64-gang；M/M/1 批 ρ0.8 排队 16h 可接受在线预算 0.2s 差 5 数量级；ρ1.6 无稳态须分池' }).svg();
}

/* ============================================================
 * 8.3 §5（新增）— 成本分摊：配额保底罚囤积，用量计费不罚
 * ============================================================ */
function costAllocation() {
  const UID = 'c8r';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '同一笔固定成本 272.53 USD/h，两种分法给出不同单价：配额保底罚囤积（A 2.5234），用量计费不罚（两家同 2.4775）', { size: 11.5, color: 'var(--ink-soft)' }));

  // 租户配额 vs 用量（条长 ∝ GPU，闲置段朱砂）
  body.push(cap(36, 52, '两个租户的配额与用量（闲置 = 配额 − 用量，朱砂段）：', { size: 9 }));
  body.push(cap(140, 74, 'A：配额 100', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.1" x="150" y="62" width="240" height="16" rx="3" fill="#9fb0c6"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="390" y="62" width="160" height="16" rx="3" fill="var(--seal)"/>`);
  body.push(cap(270, 74, '用量 60', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(470, 74, '闲置 40', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(140, 100, 'B：配额 80', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="150" y="88" width="200" height="16" rx="3" fill="#9fb0c6"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.4" x="350" y="88" width="120" height="16" rx="3" fill="var(--seal)"/>`);
  body.push(cap(250, 100, '用量 50', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(410, 100, '闲置 30', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(560, 74, '闲置率 A 40% / B 37.5%', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(560, 96, 'A 囤得更多', { size: 8.3, color: 'var(--seal-deep)' }));

  // 两种规则对比卡
  body.push(gradCard(UID, 'bad', 36, 122, 316, 128, '#cf9d92'));
  body.push(cap(52, 144, '配额保底：按 100:80 分（为保留权付费）', { size: 9, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 166, 'A 账单 151.40 · B 账单 121.12 USD/h', { mono: true, size: 8.3 }));
  body.push(cap(52, 188, '每实际 GPU-h 单价：A 2.5234 > B 2.4225', { mono: true, size: 8.8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 210, '闲置越多单价越高 —— 囤积者受罚', { size: 8.5 }));
  body.push(cap(52, 230, 'A 的 40 GPU 闲置折 61.94 USD/h 由 A 全付', { size: 8.3, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'cool', 368, 122, 316, 128, '#aebcd2'));
  body.push(cap(384, 144, '用量计费：按 60:50 分（为消耗付费）', { size: 9, weight: '650' }));
  body.push(cap(384, 166, 'A 账单 148.65 · B 账单 123.88 USD/h', { mono: true, size: 8.3 }));
  body.push(cap(384, 188, '每实际 GPU-h 单价：两家同 2.4775', { mono: true, size: 8.8 }));
  body.push(cap(384, 210, '单价与闲置率无关 —— 囤积者不受罚', { size: 8.5 }));
  body.push(cap(384, 230, '闲置成本共担：A 付 33.78、B 付 28.16', { size: 8.3, color: 'var(--ink-faint)' }));

  // 激励方向 + 混合 + 反例
  body.push(sunkBox(36, 266, 648, 26, '命题 3：保底单价 = c_fix·q_i/(Σq·a_i)，对用量 a_i 递减；用量单价 = c_fix/Σa，与 i 无关 —— 激励方向由分母决定', 9.3, true));
  body.push(cap(36, 316, '混合（60% 配额 + 40% 用量）：A 150.30 / B 122.23，单价 2.5050 / 2.4445 —— 三种分法账单和都守恒 272.53 ✓', { size: 8.8 }));
  body.push(sealBox(36, 328, 648, 40, '反例：A 退回闲置配额（q_A=60）后保底单价 A 降到 1.9466、B 升到 3.1146 —— 方向是「谁囤积谁付高价」，不是退回者与他方趋同', 9.3));
  body.push(cap(36, 386, '双方都退回（闲置率归零）才同归 2.4775，与用量计费重合；分摊规则必须与「谁导致了这笔成本」对齐（6.3 归属）', { size: 8.8, color: 'var(--ink-faint)' }));
  return scene(720, 398, body, { label: '成本分摊命题 3：在线池固定成本 272.53USD/h，A 配额 100 用量 60 闲置 40 闲置率 40%，B 配额 80 用量 50 闲置 30 闲置率 37.5%；配额保底按 100 比 80 分 A 账单 151.40B121.12 单价 A2.5234 大于 B2.4225 闲置越多单价越高 A 闲置折 61.94USD/h 全付；用量计费按 60 比 50 分 A148.65B123.88 单价同 2.4775 与闲置无关共担 A33.78B28.16；混合 60% 配额 40% 用量单价 2.5050/2.4445 账单和守恒；反例 A 退回配额单价 A1.9466B3.1146 谁囤积谁付高价双方都退回才同归 2.4775；分摊与成本动因对齐' }).svg();
}

/* ============================================================
 * 8.3 §6 — 反比律曲线 + break-even + 采购窗口
 * ============================================================ */
function inverseLawBreakEven() {
  const UID = 'c8m';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '固定成本下单位成本反比于利用率：0.8 掉到 0.4 涨 2.0 倍（0.4 相对满载是 2.5 倍）；自建须推到 84.5% 才比租划算', { size: 11.5, color: 'var(--ink-soft)' }));

  // 反比曲线 u 0.3..1 → x80..640；USD/M y=240−1000·c
  const X = (u) => 80 + 560 * u, Y = (c) => 240 - 1000 * c;
  body.push(`<line class="dia-edge strong" x1="80" y1="240" x2="640" y2="240"/>`);
  body.push(`<line class="dia-edge" x1="80" y1="240" x2="80" y2="60"/>`);
  [[0.4, '0.4'], [0.6, '0.6'], [0.8, '0.8'], [1.0, '1.0']].forEach(([u, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(u)}" y1="235" x2="${X(u)}" y2="245"/>`);
    body.push(cap(X(u), 258, lab, { mono: true, size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(360, 272, '利用率 u_GPU', { size: 8, anchor: 'middle' }));
  [['0.15', 90], ['0.10', 140], ['0.05', 190]].forEach(([lab, y]) => body.push(cap(74, y + 3, lab, { mono: true, size: 7.5, anchor: 'end' })));
  body.push(cap(40, 52, 'USD/M', { mono: true, size: 8 }));
  const pts = [[0.3, 0.1627], [0.4, 0.12203], [0.6, 0.08135], [0.8, 0.06101], [1.0, 0.04881]].map(([u, c]) => [X(u), Y(c)]);
  let d = `M${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || p2;
    d += ` C${(p1[0] + (p2[0] - p0[0]) / 6).toFixed(1)} ${(p1[1] + (p2[1] - p0[1]) / 6).toFixed(1)}, ${(p2[0] - (p3[0] - p1[0]) / 6).toFixed(1)} ${(p2[1] - (p3[1] - p1[1]) / 6).toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
  }
  body.push(`<path class="dia-edge strong" d="${d}" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(easePulse(d, 0.3, 2.4));
  // 在线池自身（纯 GPU 算法）曲线 c = 0.04474/u：纯 GPU break-even 点落在这条虚线上，不再视觉悬空
  const ptsOnline = [[0.3, 0.04474 / 0.3], [0.4, 0.04474 / 0.4], [0.6, 0.04474 / 0.6], [0.8, 0.04474 / 0.8], [1.0, 0.04474]].map(([u, c]) => [X(u), Y(c)]);
  let dOnline = `M${ptsOnline[0][0].toFixed(1)} ${ptsOnline[0][1].toFixed(1)}`;
  for (let i = 0; i < ptsOnline.length - 1; i++) {
    const p0 = ptsOnline[i - 1] || ptsOnline[i], p1 = ptsOnline[i], p2 = ptsOnline[i + 1], p3 = ptsOnline[i + 2] || p2;
    dOnline += ` C${(p1[0] + (p2[0] - p0[0]) / 6).toFixed(1)} ${(p1[1] + (p2[1] - p0[1]) / 6).toFixed(1)}, ${(p2[0] - (p3[0] - p1[0]) / 6).toFixed(1)} ${(p2[1] - (p3[1] - p1[1]) / 6).toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
  }
  body.push(`<path class="dia-edge" d="${dOnline}" style="stroke:#9fb0c6;stroke-width:1.5;stroke-dasharray:5 3"/>`);
  // 图例：实线 = fleet 全成本，虚线 = 在线池自身（纯 GPU）
  body.push(`<line x1="90" y1="68" x2="112" y2="68" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(cap(118, 71, 'fleet 全成本（式 8）', { size: 7.5 }));
  body.push(`<line x1="90" y1="82" x2="112" y2="82" style="stroke:#9fb0c6;stroke-width:1.5;stroke-dasharray:5 3"/>`);
  body.push(cap(118, 85, '在线池自身（纯 GPU）', { size: 7.5 }));
  // 租金水平线 + 两个 break-even 点
  body.push(`<line class="dia-edge dash" x1="80" y1="${Y(0.0578)}" x2="640" y2="${Y(0.0578)}" style="stroke:var(--seal)"/>`);
  body.push(cap(640, Y(0.0578) - 6, '租金 0.0578', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="${X(0.7742)}" cy="${Y(0.0578)}" r="4" fill="#9fb0c6" stroke="#a83228" stroke-width="1"/>`);
  body.push(cap(X(0.7742) - 8, Y(0.0578) - 24, '纯 GPU 0.7742', { size: 7.8, anchor: 'end' }));
  body.push(`<circle cx="${X(0.8446)}" cy="${Y(0.0578)}" r="4.5" fill="var(--seal)"/>`);
  body.push(cap(X(0.8446), Y(0.0578) + 18, 'fleet break-even 0.8446', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(X(0.4) - 10, Y(0.12203) + 34, '0.4 → 0.12203（满载的 2.5×）', { size: 7.5, anchor: 'end' }));
  body.push(cap(X(0.8), Y(0.06101) - 12, '0.8 → 0.06101', { size: 7.5, anchor: 'middle' }));

  body.push(sunkBox(36, 288, 648, 26, '式 (9)(10)：u_be = 1.5485/2 = 0.7742（纯 GPU）；× 192/176 = 1.0909 → 0.8446（fleet）；USD/M 侧反解同给 0.8446 闭合', 9.3, true));
  body.push(cap(36, 334, '备机与 headroom 把门槛抬高 7 个百分点 —— 可靠性冗余不是免费的，直接进 break-even；高负载端须用 goodput 替代裸吞吐（attainment 上界 0.722）', { size: 8.5, color: 'var(--ink-faint)' }));

  // 采购窗口 timeline
  body.push(gradCard(UID, 'warm', 36, 348, 648, 96, '#cbb98d'));
  body.push(cap(52, 370, '采购窗口（式 11）：需求月增 3%，撞墙月数 k_hit = ln(176/160)/ln(1.03) = 3.224 月', { size: 9, weight: '650' }));
  const tx = (m) => 80 + m * 150;
  body.push(`<line class="dia-edge strong" x1="80" y1="404" x2="620" y2="404"/>`);
  [0, 1, 2, 3, 3.224].forEach((m) => {
    body.push(`<line class="dia-edge" x1="${tx(m)}" y1="399" x2="${tx(m)}" y2="409"/>`);
  });
  body.push(cap(tx(0), 422, '现在', { size: 7.5, anchor: 'middle' }));
  body.push(cap(tx(3), 422, 'lead 3 月', { size: 7.5, anchor: 'middle' }));
  body.push(cap(tx(3.224) + 8, 422, '撞墙 3.224 月', { size: 7.5, color: 'var(--seal-deep)' }));
  body.push(`<rect x="${tx(3)}" y="396" width="${tx(3.224) - tx(3)}" height="16" rx="4" fill="var(--seal)"/>`);
  body.push(easePulse(`M ${tx(3)} 404 H ${tx(3.224)}`, 0.5, 1.2));
  body.push(cap(tx(3.224) + 14, 400, '窗口 0.224 月 ≈ 6.7 天', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 436, 'g=2% 尚有 1.8 月；g=5% 已迟 1 月须云补口；lead 延到 4 月的补口约 2279 USD = 年 TCO 的 0.09% —— 宁早下单付闲置', { size: 8.3, color: 'var(--ink-faint)' }));

  body.push(sealBox(36, 460, 648, 26, '两轴不可互替：混部/潮汐/共享/弹性/复用提 u_GPU，备机降 u_GPU 但提 G —— 单看任一个都会做错决策（8.2 §6）', 9.3));
  return scene(720, 498, body, { label: '利用率成本反比律命题 4：USD/M 等于 c_fix 除 u_GPU 乘满载产率正比 1/u_GPU，曲线 0.4 给 0.12203 是满载 0.04881 的 2.5 倍 0.8 给 0.06101，0.8 掉 0.4 涨 2.0 倍；实线 fleet 全成本虚线在线池自身，租金线 0.0578 交点纯 GPU0.7742 落在虚线上 fleet 含 overhead1.0909 得 0.8446 两路线闭合备机 headroom 抬门槛 7pp；采购窗口 k_hit ln176/160 除 ln1.03 等于 3.224 月减 lead3 月剩 0.224 月约 6.7 天，g2% 尚余 1.8 月 g5% 已迟云补口 2279USD 占年 TCO0.09%；u_GPU 与 G 两轴不可互替' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 2\. /,
    title: '认指标按 field-ID 不认名字：两种漂移（别名 vs 弃用换单位）· 26 启用逐族 · XID gauge 只留末值',
    svg: fieldIdRegistry,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 3\. /,
    title: '观测三条路：指标看趋势 / 事件抓故障 / 健康直连给动作 · 30 天磁盘 ≈27.6 GB 四因子相乘',
    svg: observabilityPipeline,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 4\. /,
    title: '同一场故障两条路：指标采样漏尖峰，事件逐条不漏 · 症状页人 / 原因开工单',
    svg: dualPathSplit,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 5\. /,
    title: 'fleet MFU 按峰值加权：B200 卡少一半权重反而更大 · 0.4234 vs 卡数加权 0.4333（高估约 1pp）',
    svg: mfuFleetWeighted,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 6\. /,
    title: 'serving SLO 写在百分位上：histogram 跨实例聚合出 P99 · 症状页人 / 原因开工单',
    svg: servingSlo,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 7\. /,
    title: '小概率 × 4096 卡 × 5760 次/天 = 10123 次误报 · for:1m 压至 ≈0，但真告警拖慢 1 min',
    svg: alertFalseAlarm,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 2\. /,
    title: '466 次中断反推单卡等效 5.2 年：含软件与计划内维护，不是硬件寿命（纯硬件通道 8.66 年）',
    svg: interruptionStats,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 3\. /,
    title: '独立指数取最小仍是指数：8 张卡恰好缩到 1/8 · MTBF∝1/n 而 T*∝1/√n，两个指数不同',
    svg: minExponential,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 4\. /,
    title: '一个机架配电故障一次杀 128 卡：四类率相加 · 8× 缩放实际 1440.6s 比纯 1/d 高 15.1% · 放置代价',
    svg: faultDomainExposure,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 5\. /,
    title: 'G=95.7819%：四项损失时间轴互不重叠，重启独占 69.9% · C(T*) 已含 R，双计会误算成 93.33%',
    svg: goodputDecomposition,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 6\. /,
    title: 'fleet goodput 由最大作业主导：GPU·时间加权 0.900044 vs 作业数平均 0.945（高估 4.50pp）',
    svg: fleetAggregation,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 7\. /,
    title: '期望占用 4 台但备 4 台缺口 37%：SLO G≥95% 反解 R_eff≤373.3s → 最小备机 8 节点',
    svg: sparePoolSlo,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 8\. /,
    title: 'Unicron 三数三场景不能横比 · 杠杆排序：备机 +2.612 > 压 R +1.473 > 治慢卡 > 压 δ0；放置分散 −4.450',
    svg: unicronLevers,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 2\. /,
    title: '峰值不同时到，160 张卡够 180 张的活（省 11.11%）· 相关性吃红利 · 节点量子化再吃一口',
    svg: statisticalMultiplexing,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 3\. /,
    title: 'TCO 五项：折旧独占 57.6%，电力只 10.7% · 13564.5 → 1.5485 USD/GPU-h · 满载 0.04881 比租金便宜 15.5%',
    svg: tcoFiveItems,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 4\. /,
    title: '配额超卖的是风险不是容量：180 > 176 物理绑定 · 撞穿 0.41% vs 2.97% 由相关性定 · 批 16h vs 在线 0.2s',
    svg: quotaDoubleConstraint,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 5\. /,
    title: '同一笔 272.53 USD/h 两种分法：配额保底罚囤积（A 2.5234）vs 用量计费不罚（同 2.4775）',
    svg: costAllocation,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 6\. /,
    title: '单位成本反比于利用率：0.8→0.4 涨 2.0 倍 · break-even 纯 GPU 0.7742 / fleet 0.8446 · 下单窗口只剩 6.7 天',
    svg: inverseLawBreakEven,
  },
];
