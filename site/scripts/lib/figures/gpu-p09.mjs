// gpu P9（09-rdma-gpudirect）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md / QUALITY.md；组件库见 figure-kit.mjs；视觉基准 gpu-p02.mjs（渐变卡 + 软阴影 + 双栏扫读 + sig-bar + 缓动脉冲）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；只用 dia-pulse（reduced-motion CSS 隐藏 → 静态终态）。
// 方向/数值硬规则：GDR BW = min(NIC, PCIe)（9.2 式 1，400G = NIC 线速限非 PCIe 限）；
//   bounce 串行 = 半谐波均值（并联电阻式）；DCQCN 论文 α 译 w（α 专指消息延迟）；瓶颈判定须注主机 PCIe 代际。
// census：9.1 block0 TCP/RDMA 路径 / block1 QP 状态机（§3 ```c 教学骨架为伪代码不画）；
//         9.2 block0 bounce vs GDR 路径；
//         9.3 block0 拥塞影响链 / block1 PFC pause 传播 / block2 DCQCN RP-CP-NP / block3 IB FECN-BECN-CCT。
//         签名补图：9.1 §3 四对象 / §4 单边双边 / §6 IB-RoCE / §7 NIC 硬件；
//                   9.2 §4 min 判定 / §5 多 NIC rail / §6 收益两区间 / §7 三道门+BAR1 / §8 proxy 两面；
//                   9.3 §6 可靠性三层 / §8 三旋钮。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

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

// 常用渐变 palette：暖（代价/慢）→ 冷（快/硬件）→ 绿（成立/收益）→ 朱砂（陷阱）
const PAL = [
  ['warm', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'],
  ['cool', '#eef1f4', '#e2e7ec'], ['deep', '#e9edf2', '#d9e1ea'], ['panel', '#fbf7ef', '#f4ecdd'],
  ['seal', '#c4503f', '#a83228'], ['gold', '#cbb98d', '#b3a077'], ['stone', '#c9c4b8', '#b3ada0'],
];
const STROKE = { warm: '#cbb98d', bad: '#cf9d92', ok: '#a9bfa9', cool: '#aebcd2', deep: '#9fb0c6', panel: '#cbb98d', seal: '#a83228', gold: '#b3a077', stone: '#b3ada0' };

// 居中单行/双行卡（流程节点）
const midCard = (UID, g, x, y, w, h, title, sub, { ts = 11.5, mono = false, ss = 8.5, tcolor, scolor } = {}) => {
  const out = [gradCard(UID, g, x, y, w, h, STROKE[g], 8)];
  const cx = x + w / 2;
  out.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${cx}" y="${sub ? y + h / 2 - 3 : y + h / 2 + 5}" text-anchor="middle" font-size="${ts}"${tcolor ? ` style="fill:${tcolor}"` : ''}>${title}</text>`);
  if (sub) out.push(`<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${cx}" y="${y + h / 2 + 15}" text-anchor="middle" font-size="${ss}"${scolor ? ` style="fill:${scolor}"` : ''}>${sub}</text>`);
  return out.join('');
};

// 左名/右指标双栏卡（扫读主视觉）
const dualCard = (UID, g, x, y, w, h, name, sub, metric, metricSub, { hot = false, ns = 13, ms = 11.5, mono = false } = {}) => {
  const out = [gradCard(UID, g, x, y, w, h, STROKE[g])];
  const yn = h < 50 ? y + 17 : y + 22, ys = h < 50 ? y + 33 : y + 40;
  out.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + 16}" y="${yn}" font-size="${ns}">${name}</text>`);
  if (sub) out.push(`<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + 16}" y="${ys}" font-size="9">${sub}</text>`);
  if (metric) out.push(`<text class="dia-mono" x="${x + w - 16}" y="${yn}" text-anchor="end" font-size="${ms}" style="fill:${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${metric}</text>`);
  if (metricSub) out.push(`<text class="dia-sub" x="${x + w - 16}" y="${ys}" text-anchor="end" font-size="9">${metricSub}</text>`);
  return out.join('');
};

// 设计化 callout（取代密集 monospace dump）
const callout = (x, y, w, text, { tone = 'seal', size = 10, h = 26 } = {}) => {
  const fill = tone === 'seal' ? 'var(--seal-wash)' : 'var(--paper-sunk)';
  const stroke = tone === 'seal' ? 'var(--seal)' : 'var(--rule)';
  const color = tone === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)';
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-opacity="0.35"/>` +
    cap(x + 12, y + h / 2 + 4, text, { size, color, weight: tone === 'ink' ? '650' : undefined });
};

// 生长条行：左标签 / 条 / 右值
const barRow = (x, y, labelW, label, val, scale, grad, valueText, i, { hot = false, labSize = 9.5, h = 14 } = {}) => {
  const out = [];
  out.push(cap(x + labelW, y + h / 2 + 4, label, { size: labSize, anchor: 'end', mono: true, color: hot ? 'var(--seal-deep)' : undefined }));
  out.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${x + labelW + 10}" y="${y}" width="${Math.max(2, val * scale)}" height="${h}" rx="3" fill="${grad}"/>`);
  if (valueText) out.push(cap(x + labelW + 10 + Math.max(2, val * scale) + 8, y + h / 2 + 4, valueText, { size: 9.5, mono: true, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  return out.join('');
};

/* ============================================================
 * 9.1 §2（block 0）— TCP vs RDMA 数据路径 + 每消息软件开销
 * ============================================================ */
function tcpVsRdma() {
  const UID = 'g9a';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'RDMA 三语义各绕过一步：免内核拷贝、免陷入内核、免本端协议栈与远端 CPU', { size: 12, color: 'var(--ink-soft)' }));

  // TCP 路径（代价侧：暖朱砂渐变）
  body.push(gradCard(UID, 'bad', 36, 48, 648, 128, STROKE.bad));
  body.push(cap(52, 70, 'TCP/IP 每消息：数据要经内核协议栈，接收侧对称再来一遍', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(midCard(UID, 'warm', 52, 88, 120, 48, 'app buffer', '应用缓冲', { ts: 11, mono: true }));
  body.push(midCard(UID, 'warm', 248, 88, 160, 48, 'kernel socket buffer', '内核缓冲', { ts: 10, mono: true }));
  body.push(midCard(UID, 'cool', 484, 88, 90, 48, 'NIC DMA', null, { ts: 10.5, mono: true }));
  body.push(midCard(UID, 'deep', 614, 88, 54, 48, 'wire', null, { ts: 10.5, mono: true }));
  [[172, 248, 0, '拷贝 1 · CPU memcpy', 210], [408, 484, 0.4, '协议栈（CPU 处理）', 446], [574, 614, 0.8, 'DMA', 594]].forEach(([a, b, dl, lab, lx], i) => {
    body.push(edge([a, 112], [b, 112], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(b, 112, 1, 0));
    body.push(cap(lx, 80, lab, { size: 8, anchor: 'middle' }));
  });
  body.push(cap(52, 158, '陷入内核 = 上下文切换 ×2（发送 + 接收）；接收：wire → NIC → 内核缓冲 → 拷贝 2 → app buffer', { size: 9 }));

  // RDMA 路径（收益侧：绿渐变）
  body.push(gradCard(UID, 'ok', 36, 196, 648, 118, STROKE.ok));
  body.push(cap(52, 218, 'RDMA 每消息：NIC 凭预注册的 MR 直接搬数据，只剩提交与轮询两个动作', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(midCard(UID, 'warm', 52, 236, 170, 48, 'app buffer', 'MR 已注册，NIC 可直读', { ts: 11, mono: true, ss: 8 }));
  body.push(midCard(UID, 'cool', 484, 236, 90, 48, 'NIC DMA', '直读', { ts: 10.5, mono: true, ss: 8 }));
  body.push(midCard(UID, 'deep', 614, 236, 54, 48, 'wire', null, { ts: 10.5, mono: true }));
  body.push(`<path class="dia-edge strong" d="M 222 260 H 484"/>`);
  body.push(easePulse('M 222 260 H 484', 1.0, 1.5));
  body.push(arrowHead(484, 260, 1, 0));
  body.push(cap(353, 252, 'NIC 直接读应用缓冲 · 无内核拷贝', { size: 9, anchor: 'middle', color: 'var(--ink)', weight: '650' }));
  body.push(edge([574, 260], [614, 260], { pulse: true, dur: 1.0, delay: 1.4, uid: UID, eid: 'r1' }));
  body.push(arrowHead(614, 260, 1, 0));
  body.push(cap(52, 302, 'post_send = 用户态写一次 doorbell（不进内核）；接收：NIC 直写 app buffer，远端 CPU/OS 不参与', { size: 9 }));

  // 每消息软件开销（生长条）
  body.push(cap(36, 340, '每消息软件开销（教学假设分量：拷贝 10 GB/s、切换 1 μs、协议栈 1 μs、doorbell 0.2 μs），M = 4 KB：', { size: 10 }));
  body.push(barRow(36, 352, 114, 'TCP 3.82 μs', 3.82, 60, `url(#${UID}-seal)`, '2×0.41 拷贝 + 2×1 切换 + 1 协议栈', 0, { hot: true }));
  body.push(barRow(36, 376, 114, 'RDMA 0.2 μs', 0.2, 60, `url(#${UID}-ok)`, '1 次 doorbell —— 相差 19.1×，省 3.62 μs', 1));
  body.push(cap(36, 414, '换消息大小：1 GB 时拷贝项 2×100 ms = 200 ms 主导（大消息省带宽）；小消息固定项（切换 + 协议栈）主导（省延迟）', { size: 9.5 }));
  body.push(callout(36, 426, 648, '坑：CPU offload 不等于 CPU 完全不参与 —— 建连、内存注册、轮询完成仍由 CPU 跑，只是在用户态不陷入内核'));

  return scene(720, 466, body, { label: 'TCP 路径应用缓冲经拷贝到内核缓冲经协议栈交 NIC，两次拷贝两次切换；RDMA 路径 NIC 凭已注册 MR 直读应用缓冲，post_send 只是用户态 doorbell；4 KB 每消息软件开销 3.82 对 0.2 微秒，相差 19.1 倍' }).svg();
}

/* ============================================================
 * 9.1 §3（afterHeading）— verbs 四对象：控制面预注册 / 数据面零系统调用
 * ============================================================ */
function verbsFourObjects() {
  const UID = 'g9b';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'verbs 四对象：初始化期预注册「哪块内存能 DMA、发到哪、怎么判完成」，数据期零系统调用', { size: 12, color: 'var(--ink-soft)' }));

  // 初始化期（慢路径）
  body.push(gradCard(UID, 'panel', 36, 48, 280, 232, STROKE.panel));
  body.push(cap(52, 70, '初始化期 · 控制面慢路径（可花 ms）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(dualCard(UID, 'warm', 52, 82, 248, 56, 'MR · ibv_reg_mr', 'pin 页 + 地址翻译 + lkey/rkey', 'L2692', null, { ns: 11, mono: true, ms: 9.5 }));
  body.push(dualCard(UID, 'cool', 52, 146, 248, 56, 'QP · ibv_create_qp', 'SQ + RQ · QPN 标识', 'L3246', null, { ns: 11, mono: true, ms: 9.5 }));
  body.push(dualCard(UID, 'ok', 52, 210, 248, 56, 'CQ · ibv_create_cq', '完成事件队列（CQE）', 'L2962', null, { ns: 11, mono: true, ms: 9.5 }));

  // 数据期（快路径）
  body.push(gradCard(UID, 'ok', 360, 48, 324, 232, STROKE.ok));
  body.push(cap(376, 70, '数据期 · 快路径（只有用户态内存写）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(dualCard(UID, 'warm', 376, 82, 292, 56, 'WR · ibv_post_send', '写 WQE + 写 UAR doorbell · 无系统调用', 'L3662', null, { ns: 11, mono: true, ms: 9.5 }));
  body.push(midCard(UID, 'cool', 376, 176, 140, 56, 'NIC DMA 引擎', '取 WQE · 直读写 MR', { ts: 11, ss: 8 }));
  body.push(midCard(UID, 'ok', 540, 176, 128, 56, 'CQE 写回 CQ', 'ibv_poll_cq 轮询', { ts: 10.5, mono: true, ss: 7.5 }));
  body.push(`<path class="dia-edge strong" d="M 446 138 V 176"/>`);
  body.push(easePulse('M 446 138 V 176', 0.2, 1.1));
  body.push(arrowHead(446, 176, 0, 1));
  body.push(cap(456, 160, 'doorbell = 写 UAR 寄存器', { size: 8 }));
  body.push(edge([516, 204], [540, 204], { pulse: true, dur: 1.1, delay: 0.6, uid: UID, eid: 'done' }));
  body.push(arrowHead(540, 204, 1, 0));

  // 预注册信息虚线（互不交叉）
  body.push(`<path class="dia-edge dash" d="M 300 110 H 376"/>`);
  body.push(arrowHead(376, 110, 1, 0));
  body.push(cap(338, 102, 'lkey 凭证', { size: 8, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 300 174 C 336 174, 340 196, 376 196"/>`);
  body.push(arrowHead(376, 196, 1, 0));
  body.push(cap(338, 166, '取 SQ 里的 WQE', { size: 8, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 300 238 C 330 238, 336 300, 420 300 H 604 V 232"/>`);
  body.push(arrowHead(604, 232, 0, -1));
  body.push(cap(430, 294, '完成事件写进预建的 CQ，轮询取 CQE', { size: 8 }));

  body.push(cap(36, 336, 'WR = opcode + 本地 addr/len + 远端 addr/rkey；rkey 经带外通道（TCP/CM）交换给对端 —— 单边操作的远端授权（§4）', { size: 9.5 }));
  body.push(cap(36, 354, '未注册的内存 NIC 不能 DMA：页可能换出、地址翻译未建立，强行访问触发保护错误 —— pin 不可省', { size: 9.5 }));
  body.push(callout(36, 364, 648, '与 8.4 NCCL proxy「建连慢、推进快」是同一套分层：MR/QP/CQ 初始化建好，WR 提交与 CQ 轮询在数据期跑'));

  return scene(720, 400, body, { label: 'verbs 四对象：初始化期预注册 MR pin 页发 lkey rkey、QP 收发队列、CQ 完成队列；数据期 WR 写 WQE 加 UAR doorbell，NIC 取 WQE 直读写 MR，CQE 写回 CQ 由用户态轮询，全程零系统调用' }).svg();
}

/* ============================================================
 * 9.1 §5（block 1）— QP 四态迁移 + RC 全互连建连开销
 * ============================================================ */
function qpStateMachine() {
  const UID = 'g9c';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'QP 状态机：创建后逐态迁移才能收发 —— RC 须先带外交换对端元数据', { size: 12, color: 'var(--ink-soft)' }));

  const states = [
    [36, 120, 'warm', 'RESET', '创建态'],
    [216, 120, 'panel', 'INIT', '本地属性'],
    [396, 120, 'cool', 'RTR', 'Receive Ready'],
    [576, 108, 'ok', 'RTS', 'Send Ready'],
  ];
  states.forEach(([x, w, g, t, s]) => body.push(midCard(UID, g, x, 56, w, 48, t, s, { ts: 12, mono: true, ss: 8.5 })));
  [[156, 216, 0], [336, 396, 0.4], [516, 576, 0.8]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 80], [b, 80], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(b, 80, 1, 0));
  });
  body.push(cap(186, 48, 'ibv_modify_qp', { mono: true, size: 8, anchor: 'middle' }));
  // 每态属性列（进入该态所设，RC 设定）
  [[96, ['不设属性', '（创建态）']], [276, ['设 port/pkey/', 'access flags（本地）']], [456, ['设远端 QPN/PSN/', 'GID/LID/PATH_MTU']], [630, ['设本地 PSN/TIMEOUT/', 'RETRY_CNT/RNR_RETRY', 'MAX_QP_RD_ATOMIC']]].forEach(([cx, ls]) => {
    ls.forEach((l, k) => body.push(cap(cx, 122 + k * 14, l, { size: 8.5, anchor: 'middle' })));
  });
  body.push(cap(36, 176, 'RC：RTR/RTS 需带外交换对端 QPN/PSN/GID/LID/MTU；UD 无连接，不需对端元数据', { size: 9 }));
  body.push(cap(36, 192, 'UD 迁移表（man）：INIT 设 pkey_index/port/qkey、RTR 仅 STATE、RTS 设 SQ_PSN', { size: 9 }));

  // 建连开销
  body.push(cap(36, 220, '建连开销（RC 全互连，每对端一个 QP）：控制面随 rank 数平方涨', { size: 10.5, weight: '650' }));
  body.push(dualCard(UID, 'warm', 36, 232, 180, 56, '每 rank n−1 个对端', '全网 n(n−1) 个 QP', null, null, { ns: 11 }));
  body.push(dualCard(UID, 'cool', 268, 232, 190, 56, 'n=1024 → ≈1.05×10⁶', '每 QP 4 态迁移 + 带外交换', null, null, { ns: 10.5, mono: true }));
  body.push(dualCard(UID, 'bad', 510, 232, 174, 56, '串行建立 ≈105 s', '每 QP 一次 RTT 100 μs（教学假设）', null, null, { ns: 11, hot: true }));
  [[216, 268, 1.2], [458, 510, 1.6]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 260], [b, 260], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(b, 260, 1, 0));
  });

  // per-peer QP 池订正
  body.push(cap(36, 312, '订正：DeepEP num_qps_per_rank = 24 是每对端的 QP 池，不是全网总数', { size: 10, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 330, '24 = 本地 expert 数，按 dst_expert_local_idx 选 QP —— 把不同 expert 的流量分散到同一对端的多条 NIC 队列', { size: 9.5 }));
  body.push(barRow(36, 342, 134, '全互连 1/对端', 1.05, 17.5, '#c9c4b8', '1.05×10⁶ · O(n²)', 2));
  body.push(cap(684, 362, '24·n(n−1) ≈ 2.51×10⁷ · 仍 O(n²)', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(barRow(36, 366, 134, 'per-peer 池 24/对端', 25.1, 17.5, `url(#${UID}-seal)`, null, 3, { hot: true }));

  body.push(cap(36, 404, '连接是控制面慢路径、传输是数据面快路径 —— 预建长连接复用，摊销建连成本（§3 提点）', { size: 10 }));
  body.push(callout(36, 414, 648, '坑：把 24 读成全网总数或 O(n) —— per-peer 池总数 24·n(n−1)，阶数不变；多 QP 买的是流量分散，不是省连接'));

  return scene(720, 452, body, { label: 'QP 状态机 RESET 创建态、INIT 设本地属性、RTR 设远端元数据、RTS 设本地 PSN 与重试后可发送；UD 不需对端元数据；RC 全互连 n=1024 约 1.05M QP 串行建连 105 秒，DeepEP 24 是每对端池全网 24·n(n−1) 约 2.51e7 仍为平方阶' }).svg();
}

/* ============================================================
 * 9.1 §4（afterHeading）— 单边 READ/WRITE vs 双边 SEND/RECV
 * ============================================================ */
function oneSidedTwoSided() {
  const UID = 'g9j';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, '单边与双边是两种「直接」程度：单边自带远端地址与授权，双边要对方先备好接收缓冲', { size: 12, color: 'var(--ink-soft)' }));

  // 单边面板
  body.push(gradCard(UID, 'ok', 36, 48, 316, 150, STROKE.ok));
  body.push(cap(52, 70, '单边 READ/WRITE —— 自己拿钥匙开门', { size: 11, weight: '650' }));
  body.push(midCard(UID, 'warm', 52, 82, 130, 44, 'initiator', 'WR 带 remote_addr + rkey', { ts: 10.5, mono: true, ss: 7.5 }));
  body.push(midCard(UID, 'cool', 206, 82, 130, 44, '远端 NIC', '校验 rkey 后直接 DMA', { ts: 10.5, ss: 7.5 }));
  body.push(edge([182, 104], [206, 104], { pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'o' }));
  body.push(arrowHead(206, 104, 1, 0));
  body.push(cap(52, 146, '远端 CPU/OS 全程不知情，也无需 post 任何 WR', { size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(52, 164, 'rkey 错误或地址越界 → NIC 保护错误，经 CQ 报给发起方', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 182, '像自己拿钥匙和货位号开仓库门，管理员不知情', { size: 8.5, color: 'var(--ink-faint)' }));

  // 双边面板
  body.push(gradCard(UID, 'warm', 368, 48, 316, 150, STROKE.warm));
  body.push(cap(384, 70, '双边 SEND/RECV —— 对方先腾好货架', { size: 11, weight: '650' }));
  body.push(midCard(UID, 'warm', 384, 82, 130, 44, '发送方 SEND', '按序匹配接收缓冲', { ts: 10.5, ss: 7.5 }));
  body.push(midCard(UID, 'cool', 538, 82, 130, 44, '接收方 RECV', '必须预先 post', { ts: 10.5, ss: 7.5 }));
  body.push(edge([514, 104], [538, 104], { pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 't' }));
  body.push(arrowHead(538, 104, 1, 0));
  body.push(cap(384, 146, '接收方没备好 RECV：RC 触发 RNR NAK，按 RNR_RETRY 重试', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 164, 'UD 下直接丢包（不可靠）；接收侧须持续补 post RECV', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 182, '像对方必须先腾出一个空货架等着，送到才能卸下', { size: 8.5, color: 'var(--ink-faint)' }));

  // 操作 × 传输支持矩阵
  body.push(cap(36, 226, '操作 × 传输模式支持表（手册 §3.2 逐字）：读回与原子操作要求可靠有序，所以只走 RC', { size: 10.5 }));
  const cols = [300, 380, 460, 560];
  body.push(cap(52, 250, '操作', { size: 9.5, weight: '650' }));
  ['RC', 'UC', 'UD', '最大消息'].forEach((h, i) => body.push(cap(cols[i], 250, h, { size: 9.5, anchor: 'middle', weight: '650', mono: i < 3 })));
  const rows = [
    ['SEND / RECV', '支持', '支持', '支持', 'UD = MTU；UC/RC = 1 GB', '双边'],
    ['RDMA WRITE（含 imm）', '支持', '支持', '无', 'UC/RC = 1 GB', '单边'],
    ['RDMA READ', '支持', '无', '无', 'RC = 1 GB', '单边'],
    ['Atomic（CAS / Fetch&Add）', '支持', '无', '无', 'RC = 1 GB', '单边'],
  ];
  rows.forEach((r, i) => {
    const y = 262 + i * 26;
    if (i % 2 === 0) body.push(`<rect x="36" y="${y - 4}" width="648" height="24" rx="4" fill="var(--paper-sunk)" opacity="0.6"/>`);
    body.push(cap(52, y + 12, r[0], { size: 9.5 }));
    r.slice(1, 4).forEach((c, k) => body.push(cap(cols[k], y + 12, c, { size: 9.5, anchor: 'middle', color: c === '无' ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: c === '无' ? '650' : undefined })));
    body.push(cap(cols[3], y + 12, r[4], { size: 9, anchor: 'middle', mono: true }));
    body.push(cap(668, y + 12, r[5], { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 384, '三条判断句：READ 与 Atomic 仅 RC（丢包无序会破坏语义）；UD 无 WRITE/READ（单包无连接，没有远端 QP 上下文）；UD 最大消息 = MTU', { size: 9.5 }));
  body.push(callout(36, 396, 648, '落地：NCCL NET 用双边 SEND/RECV（proxy 替 GPU post，8.4）；DeepEP low-latency 用单边 WRITE（9.2/10.3）'));

  return scene(720, 434, body, { label: '单边 READ/WRITE 由发起方在 WR 里带远端地址与 rkey，远端 NIC 校验后直接 DMA，远端 CPU 不参与；双边 SEND/RECV 须接收方预 post RECV，否则 RC 触发 RNR 重试、UD 丢包；操作乘传输支持表显示 READ 与 Atomic 仅 RC、UD 无 WRITE/READ 且最大消息为 MTU' }).svg();
}

/* ============================================================
 * 9.1 §6（afterHeading）— IB vs RoCE：共 verbs API，差链路层
 * ============================================================ */
function ibVsRoce() {
  const UID = 'g9k';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, '同一套 verbs API，差异全在链路层：IB 原生无损 + SM 集中管理，RoCE 复用以太网 + PFC 造无损', { size: 12, color: 'var(--ink-soft)' }));

  // 顶部：共用 API 带
  body.push(gradCard(UID, 'panel', 36, 48, 648, 40, STROKE.panel));
  body.push(cap(360, 73, 'verbs 语义（QP / WR / 单边双边）三者通用 —— InfiniBand · RoCE · iWARP 共享同一套用户 API', { size: 10.5, anchor: 'middle', color: 'var(--ink-soft)', weight: '650' }));

  // 双栏对照卡
  const dims = [
    ['链路层流控', 'credit-based（per-VL 信用）', '原生无损，不需额外配置', 'Ethernet best-effort', '须 PFC（802.1Qbb）造无损'],
    ['寻址', 'LID + GID', 'LID 本地标识', 'GID/IP，LID = 0', '「displayed as zero」'],
    ['子网管理', '须 SM', '发现 / 路由 / QoS 集中管', '无 SM', '「not required」'],
    ['路由', 'IB LID forwarding', '子网内转发', 'RoCEv2 UDP/IP 封装', '可路由'],
    ['APM 自动路径迁移', '支持', 'RC QP 有 alternate path', '不支持', 'RC QP 无 alternate path'],
    ['拥塞控制', 'IBTA CC Annex', 'FECN/BECN/CCT（9.3）', 'DCQCN', 'ECN + CNP（9.3）'],
  ];
  body.push(cap(196, 112, 'InfiniBand', { size: 12, anchor: 'middle', weight: '650', color: 'var(--ink)' }));
  body.push(cap(524, 112, 'RoCE（v2）', { size: 12, anchor: 'middle', weight: '650', color: 'var(--ink)' }));
  dims.forEach(([d, ib, ibs, ro, ros], i) => {
    const y = 124 + i * 46;
    body.push(cap(36, y + 18, d, { size: 9.5, color: 'var(--ink-faint)' }));
    body.push(dualCard(UID, 'cool', 116, y, 240, 40, ib, ibs, null, null, { ns: 10.5 }));
    body.push(dualCard(UID, 'warm', 404, y, 240, 40, ro, ros, null, null, { ns: 10.5 }));
  });

  // 类比条
  body.push(cap(36, 418, '打个比方：IB 像先拿到通行券才发车（信用流控，天然不撞）；RoCE 像路堵了才喊停（PFC pause），喊停的代价是整类车一起停', { size: 9.5 }));
  body.push(callout(36, 430, 648, '选型差在无损机制与运维模型：RoCE 的 PFC 有 storm / victim flow / 队头阻塞风险（9.3）；iWARP 本书不展开'));

  return scene(720, 468, body, { label: 'IB 与 RoCE 共享 verbs 用户 API，差异在链路层六个维度：流控 credit 原生无损对 PFC 造无损、寻址 LID+GID 对 GID/IP 且 LID 为零、子网管理须 SM 对无 SM、路由 LID forwarding 对 UDP/IP 可路由、APM 支持对不支持、拥塞控制 IBTA CC 对 DCQCN' }).svg();
}

/* ============================================================
 * 9.1 §7（afterHeading）— ConnectX NIC 硬件模块与双口订正
 * ============================================================ */
function nicHardware() {
  const UID = 'g9l';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'ConnectX-7 里的硬件模块与 verbs 语义一一对应：谁执行 zero-copy、谁执行 offload、谁是 doorbell 落点', { size: 12, color: 'var(--ink-soft)' }));

  // 规格卡（左名右值）
  const specs = [
    ['最大总带宽', '400 Gb/s', 'datasheet「max total」'],
    ['单口 NDR', '4 lanes × 100 Gb/s', 'SKU MCX75310AAS-NEAT'],
    ['主机接口', 'PCIe Gen5，up to x32', 'x16 + Socket-Direct 辅助卡'],
    ['传输卸载', '硬件可靠传输 + 拥塞控制', 'Hardware-based transport'],
    ['VL / MTU', '8 VL + VL15 / 256–4 KB', 'VL15 为管理 VL'],
  ];
  specs.forEach(([n, v, s], i) => {
    body.push(dualCard(UID, i % 2 ? 'cool' : 'panel', 36, 48 + i * 46, 320, 40, n, s, v, null, { ns: 11, ms: 10 }));
  });

  // 模块 → 语义映射
  body.push(cap(392, 66, 'NIC 内部模块', { size: 11, weight: '650' }));
  const mods = [
    ['PCIe 接口', 'DMA 到 host/GPU 内存', '数据通路'],
    ['DMA 引擎', '凭 lkey/rkey 直读写缓冲', 'zero-copy'],
    ['传输引擎', 'ACK/重传/PSN 序号', 'CPU offload'],
    ['包处理', '封装/解封装/CRC', '线速封装'],
    ['UAR / doorbell', '用户态提交入口', 'kernel bypass'],
  ];
  mods.forEach(([n, s, r], i) => {
    const y = 78 + i * 38;
    body.push(gradCard(UID, 'ok', 392, y, 292, 32, STROKE.ok, 8));
    body.push(`<text class="dia-title" x="404" y="${y + 21}" font-size="10.5">${n}</text>`);
    body.push(`<text class="dia-sub" x="500" y="${y + 21}" font-size="8">${s}</text>`);
    body.push(`<text class="dia-mono" x="672" y="${y + 21}" text-anchor="end" font-size="8.5" style="fill:var(--seal-deep)">${r}</text>`);
  });

  // 线速 vs 主机接口
  body.push(cap(36, 296, '线速与主机接口谁限谁：400G = 50 GB/s 低于 PCIe Gen5 x16 = 64 GB/s，所以是 NIC 线速限（9.2 命题 1）', { size: 10 }));
  body.push(barRow(36, 308, 134, 'NIC 线速 400G', 50, 4.4, `url(#${UID}-seal)`, '50 GB/s —— 瓶颈在这段', 0, { hot: true }));
  body.push(barRow(36, 332, 134, 'PCIe Gen5 x16', 64, 4.4, '#c9c4b8', '64 GB/s —— 还有 14 GB/s 余量', 1));

  body.push(callout(36, 366, 648, '双口订正：QSFP112 双口 = 每口 NDR200，2×200G = 400G 总，不是 2×400G；ASIC max total 400G，双口不翻倍'));
  body.push(cap(36, 410, '800G 是 ConnectX-8 SuperNIC（XDR，主机口 PCIe Gen6 @64 GT/s x16），它的带宽计算见 9.2；网内计算 SHARP 见 10.2', { size: 9.5 }));
  body.push(cap(36, 428, 'WR 提交后落成 WQE 由 DMA 引擎取走执行，完成写 CQE 进 CQ；NIC 往上接交换机组 fabric，拓扑/rail/收敛比见 10.1', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 444, body, { label: 'ConnectX-7 规格左名右值：最大总带宽 400 Gb/s、单口 NDR 四 lane 各 100G、主机 PCIe Gen5 up to x32、硬件可靠传输与拥塞控制、8 VL 加 VL15；右侧五个内部模块分别对应数据通路、zero-copy、CPU offload、线速封装与 kernel bypass；线速 50 GB/s 低于 PCIe 64 GB/s 故为 NIC 线速限；双口为每口 NDR200 合计 400G 不翻倍' }).svg();
}

/* ============================================================
 * 9.2 §3（block 0）— GDR vs bounce：摘掉 host 中转仓
 * ============================================================ */
function gdrVsBounce() {
  const UID = 'g9d';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'GDR 把 host 中转仓整个摘掉：bounce 两侧 host 流量 4M，GDR 为 0', { size: 12, color: 'var(--ink-soft)' }));

  // bounce 路径
  body.push(gradCard(UID, 'bad', 36, 48, 648, 110, STROKE.bad));
  body.push(cap(52, 68, 'bounce 路径（非 GDR）：数据先搬到 host 中转仓，再装车发走', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(midCard(UID, 'warm', 52, 88, 120, 44, 'GPU A HBM', '读 M', { ts: 10.5, ss: 8 }));
  body.push(midCard(UID, 'bad', 240, 88, 150, 44, 'host DRAM buffer', '写 M + 读 M = 2M', { ts: 10, ss: 8 }));
  body.push(midCard(UID, 'cool', 474, 88, 80, 44, 'NIC', null, { ts: 11 }));
  body.push(midCard(UID, 'deep', 614, 88, 70, 44, 'fabric', null, { ts: 10 }));
  [[172, 240, 0, 'D2H · PCIe 跳 1', 198], [390, 474, 0.4, 'DMA 读 · 跳 2', 432], [554, 614, 0.8, '线速', 584]].forEach(([a, b, dl, lab, lx], i) => {
    body.push(edge([a, 110], [b, 110], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(b, 110, 1, 0));
    body.push(cap(lx, 80, lab, { size: 8, anchor: 'middle' }));
  });
  body.push(cap(52, 148, 'CPU/copy engine 参与 D2H 中转；接收对称再来一遍，两侧 host 流量合计 4M', { size: 9 }));

  // GDR 路径
  body.push(gradCard(UID, 'ok', 36, 176, 648, 104, STROKE.ok));
  body.push(cap(52, 196, 'GDR 路径：NIC 经 PCIe 直读 HBM，单跳，host 不参与', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(midCard(UID, 'warm', 52, 208, 120, 44, 'GPU A HBM', '读 M', { ts: 10.5, ss: 8 }));
  body.push(midCard(UID, 'cool', 474, 208, 80, 44, 'NIC', null, { ts: 11 }));
  body.push(midCard(UID, 'deep', 614, 208, 70, 44, 'fabric', null, { ts: 10 }));
  body.push(`<path class="dia-edge strong" d="M 172 230 H 474"/>`);
  body.push(easePulse('M 172 230 H 474', 1.0, 1.5));
  body.push(arrowHead(474, 230, 1, 0));
  body.push(cap(323, 222, 'NIC DMA 直读（经 BAR1）· PCIe 单跳 M', { size: 9, anchor: 'middle', color: 'var(--ink)', weight: '650' }));
  body.push(edge([554, 230], [614, 230], { pulse: true, dur: 1.0, delay: 1.4, uid: UID, eid: 'g1' }));
  body.push(arrowHead(614, 230, 1, 0));
  body.push(cap(52, 268, 'host DRAM 流量 = 0 · CPU 不参与数据面', { size: 9 }));

  // 带宽三行
  body.push(cap(36, 306, 'M = 1 GB 带宽（D2H/H2D = 64、NIC = 50 GB/s）：', { size: 10.5 }));
  body.push(barRow(36, 318, 150, 'bounce 发送串行', 28.07, 4, '#c9c4b8', '28.07 GB/s · GDR 快 1.78×', 0));
  body.push(barRow(36, 342, 150, 'bounce 端到端串行', 19.51, 4, '#cbb98d', '19.51 GB/s · GDR 快 2.56×', 1));
  body.push(barRow(36, 366, 150, 'GDR / 流水稳态', 50, 4, `url(#${UID}-seal)`, '50 GB/s · 流水 bounce 也到 50，持平', 2, { hot: true }));
  body.push(cap(36, 398, '串行 = 半谐波均值 (1/64+1/50)⁻¹ 与三跳 (1/64+1/50+1/64)⁻¹；流水 = min(64,50)', { size: 9, mono: true }));
  body.push(cap(36, 416, '延迟：staging 每跳 15.625 ms、两跳 31.25 ms/GB，GDR 全免；小消息省拷贝固定开销（cudaMemcpy 6–7 μs → gdrcopy 0.10 μs）', { size: 9.5 }));
  body.push(callout(36, 428, 648, '提点：NIC 线速限下流水 bounce 也到 50 —— GDR 的增益在 host 流量 4M→0、CPU 卸载、staging 延迟三项结构性收益'));

  return scene(720, 466, body, { label: 'bounce 路径 GPU A 经 D2H 到 host DRAM 再 NIC DMA 读发 fabric，两侧 host 流量 4M；GDR 单跳 NIC 经 BAR1 直读 HBM，host 零流量；带宽串行 28.07、端到端 19.51 对 GDR 50 GB/s，流水稳态持平' }).svg();
}

/* ============================================================
 * 9.2 §4（afterHeading）— min(NIC, PCIe) 与瓶颈判定
 * ============================================================ */
function gdrMinRegime() {
  const UID = 'g9e';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'GDR 带宽 = min(NIC, PCIe)：两段串联取细的那段 —— 单口 400G 是 NIC 线速限，不是 PCIe 限', { size: 12, color: 'var(--ink-soft)' }));

  body.push(midCard(UID, 'cool', 36, 52, 190, 56, 'PCIe Gen5 x16 DMA 段', '64 GB/s 单向（Hopper wp p.49）', { ts: 10.5, mono: true, ss: 7.5 }));
  body.push(midCard(UID, 'warm', 278, 52, 190, 56, 'NIC wire 段（400G）', '50 GB/s 单向（400÷8）', { ts: 10.5, mono: true, ss: 7.5 }));
  body.push(midCard(UID, 'seal', 520, 52, 164, 56, 'min = 50 GB/s', 'NIC 线速限 · PCIe 余量 14', { ts: 12, mono: true, ss: 8, tcolor: 'var(--paper-raised)', scolor: 'var(--paper-raised)' }));
  [[226, 278, 0], [468, 520, 0.4]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 80], [b, 80], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(b, 80, 1, 0));
  });
  body.push(cap(36, 128, '同一字节流必经两段串行，稳态吞吐取慢段；NIC 内 DMA 与 wire cut-through 重叠，不另计跳', { size: 9.5 }));

  // 瓶颈判定表
  body.push(cap(36, 156, '配置', { size: 9.5, weight: '650' }));
  body.push(cap(330, 156, 'NIC', { size: 9.5, anchor: 'middle', weight: '650', mono: true }));
  body.push(cap(400, 156, 'PCIe', { size: 9.5, anchor: 'middle', weight: '650', mono: true }));
  body.push(cap(470, 156, 'min', { size: 9.5, anchor: 'middle', weight: '650', mono: true }));
  body.push(cap(528, 156, '瓶颈在哪段', { size: 9.5, weight: '650' }));
  const regs = [
    ['单口 CX7 NDR400 + Gen5 x16', '50', '64', '50', 'NIC 线速限（50 低于 64）', 'seal'],
    ['双口 CX7（2×NDR200）+ Gen5', '50', '64', '50', 'NIC 线速限（双口不翻倍）', 'stone'],
    ['CX8 800G + Gen5 x16 主机', '100', '64', '64', 'PCIe 限（100 高于 64）', 'gold'],
    ['CX8 800G + Gen6 x16 主机', '100', '128', '100', 'NIC 线速限（100 低于 128）', 'seal'],
  ];
  regs.forEach(([name, nic, pcie, mn, regime, tone], i) => {
    const y = 178 + i * 26;
    if (i % 2 === 0) body.push(`<rect x="36" y="${y - 6}" width="648" height="24" rx="4" fill="var(--paper-sunk)" opacity="0.6"/>`);
    body.push(cap(44, y + 10, name, { size: 9.5 }));
    body.push(cap(330, y + 10, nic, { mono: true, size: 9.5, anchor: 'middle' }));
    body.push(cap(400, y + 10, pcie, { mono: true, size: 9.5, anchor: 'middle' }));
    body.push(cap(470, y + 10, mn, { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
    body.push(`<rect x="516" y="${y - 1}" width="4" height="14" rx="2" fill="url(#${UID}-${tone})"/>`);
    body.push(cap(528, y + 10, regime, { size: 9 }));
  });
  body.push(cap(36, 292, '瓶颈判定须注主机代际：CX8 原生 Gen6 @64 GT/s x16 = 128 GB/s/方向，Gen6 下 100 低于 128 又回 NIC 线速限', { size: 9.5 }));

  // vs HBM
  body.push(cap(36, 318, 'vs HBM：瓶颈不在 HBM 段', { size: 10.5, weight: '650' }));
  body.push(barRow(36, 330, 130, 'GDR 路径', 50, 0.14, `url(#${UID}-seal)`, '50 GB/s', 0, { hot: true }));
  body.push(barRow(36, 354, 130, 'H100 HBM', 3350, 0.14, '#c9c4b8', null, 1));
  body.push(cap(684, 350, '3350 GB/s · 3350/50 = 67×', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(callout(36, 382, 648, '坑：见「GDR 走 PCIe」就判 PCIe 瓶颈 —— 升 PCIe 代际不动 400G 瓶颈；只有 NIC 线速超 PCIe（800G+Gen5）升 PCIe 才有收益'));

  return scene(720, 420, body, { label: 'GDR 带宽取 PCIe DMA 段与 NIC wire 段较小者：单口 CX7 50 低于 Gen5 64 为 NIC 线速限，双口不翻倍，CX8 100 高于 64 为 PCIe 限、Gen6 128 下又回 NIC 限；HBM 3350 对 50 为 67 倍，瓶颈不在 HBM' }).svg();
}

/* ============================================================
 * 9.2 §5（afterHeading）— rail-optimized 多 NIC 聚合
 * ============================================================ */
function multiNicRail() {
  const UID = 'g9m';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'rail-optimized：每 GPU 一张 NIC、各接不同 leaf —— 聚合带宽 = 各独立 PCIe 路径之和', { size: 12, color: 'var(--ink-soft)' }));

  // 8 条 rail
  for (let i = 0; i < 8; i++) {
    const x = 36 + i * 82;
    body.push(midCard(UID, 'warm', x, 52, 70, 34, `GPU ${i}`, null, { ts: 9.5, mono: true }));
    body.push(midCard(UID, 'cool', x, 96, 70, 30, `NIC ${i}`, null, { ts: 9.5, mono: true }));
    body.push(midCard(UID, 'ok', x, 140, 70, 22, `leaf ${i}`, null, { ts: 8.5, mono: true }));
    body.push(`<path class="dia-edge" d="M ${x + 35} 86 V 96"/>`);
    body.push(easePulse(`M ${x + 35} 86 V 96`, i * 0.15, 1.0));
    body.push(arrowHead(x + 35, 96, 0, 1));
    body.push(`<path class="dia-edge" d="M ${x + 35} 126 V 140"/>`);
    body.push(arrowHead(x + 35, 140, 0, 1));
  }
  body.push(cap(36, 180, 'GPU0 配 NIC0 接 leaf0，依此类推 —— 每条 rail 是这张 GPU 的专属车道；DMA 路径彼此独立，聚合才随 NIC 数线性扩展', { size: 9 }));

  // 聚合 vs 域内
  body.push(cap(36, 206, '节点出口聚合 = 8 × 50 = 400 GB/s（命题 2，各 NIC 挂独立 PCIe x16）', { size: 10.5 }));
  body.push(barRow(36, 218, 150, '跨机出口聚合', 400, 0.14, `url(#${UID}-ok)`, '400 GB/s', 0));
  body.push(barRow(36, 242, 150, '节点内 NVLink 注入', 3600, 0.14, '#c9c4b8', null, 1));
  body.push(cap(684, 238, '3600 GB/s · 3600/400 = 9×', { mono: true, size: 9.5, anchor: 'end', color: 'var(--ink-soft)', weight: '650' }));
  body.push(cap(36, 268, '跨机出口比域内注入低一个数量级 —— 分层 ring（节点内 NVLink 环 + 机间 RDMA 环）与 rail 对齐的算术依据（10.1/10.2）', { size: 9.5 }));

  // 反例
  body.push(gradCard(UID, 'bad', 36, 284, 648, 60, STROKE.bad));
  body.push(cap(52, 304, '边界反例：4 张 NIC 共享一条 Gen5 x16 上行 → 聚合被共享链路封顶 64 GB/s，不是 4×50 = 200', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 326, '前提不成立时求和失效：先确认每 NIC 独立 PCIe 路径、各 rail 接不同 leaf（10.1 逐字）', { size: 9 }));

  body.push(cap(36, 364, '不对齐的代价：GPU0 的流量走 NIC3 须先经 NVLink 搬到 GPU3（NCCL PXN，8.4/10.2），多一跳域内搬运', { size: 9.5 }));
  body.push(cap(36, 382, '对齐的收益：同号 GPU 跨机只经各自 rail 的一跳 leaf，不跨 rail —— NCCL 环按 rail 映射（10.2）、DeepEP multi-rail 友好（10.3）', { size: 9.5 }));
  body.push(callout(36, 394, 648, '所以「每 GPU 一张独立 PCIe 路径的 NIC + 各 rail 接不同 leaf」是聚合带宽成立的物理前提，不是可选优化'));

  return scene(720, 432, body, { label: '八条 rail 各由 GPU 配 NIC 接不同 leaf，DMA 路径独立；节点出口聚合 8 乘 50 得 400 GB/s，对节点内 NVLink 注入 3600 为九分之一；四 NIC 共享一条 Gen5 上行时聚合封顶 64 而非 200；rail 不对齐须先经 NVLink 域内搬运' }).svg();
}

/* ============================================================
 * 9.2 §6（afterHeading）— GDR 收益的两个区间 + host 流量
 * ============================================================ */
function gdrGains() {
  const UID = 'g9n';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'GDR 的收益分两个区间：大消息省 staging 跳与 host 流量，小消息省拷贝固定开销', { size: 12, color: 'var(--ink-soft)' }));

  const panel3 = (g, x, y, w, h, t, l2, l3, hot) => {
    body.push(gradCard(UID, g, x, y, w, h, STROKE[g]));
    body.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="11.5"${hot ? ' style="fill:var(--seal-deep)"' : ''}>${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 16}" y="${y + 44}" font-size="9">${l2}</text>`);
    body.push(`<text class="dia-sub" x="${x + 16}" y="${y + 62}" font-size="9">${l3}</text>`);
  };
  panel3('ok', 36, 48, 316, 96, '大消息 · 串行', 'staging 两跳 31.25 ms/GB 全免', '带宽 28.07 → 50（1.78×）；端到端 19.51 → 50（2.56×）');
  panel3('warm', 368, 48, 316, 96, '大消息 · 流水稳态', 'bounce = min(64,50) = 50 = GDR，带宽持平', '增益转向 host 流量 4M→0 与 CPU 卸载');
  panel3('ok', 36, 160, 316, 96, '小消息（KB 级同步字）', '带宽项可忽略，固定开销主导', 'cudaMemcpy 6–7 μs → gdrcopy 0.10 μs（60–70×）');
  panel3('cool', 368, 160, 316, 96, 'host DRAM 流量', 'bounce 每侧写 M + 读 M = 2M，两侧 4M', 'GDR = 0；多卡并发不再抢 host 带宽');

  body.push(cap(36, 286, '搬 1 GB 的 host DRAM 流量：', { size: 10.5 }));
  body.push(barRow(36, 298, 130, 'bounce', 4, 60, `url(#${UID}-bad)`, '4 GB（写 1 + 读 1，两侧）', 0, { hot: true }));
  body.push(barRow(36, 322, 130, 'GDR', 0.03, 60, `url(#${UID}-ok)`, '0 —— host 整个摘出数据路径', 1));
  body.push(cap(36, 356, '延迟侧：staging 每跳 15.625 ms（1 GB ÷ 64 GB/s），两跳 31.25 ms；GDR 单跳无 staging', { size: 9.5 }));
  body.push(callout(36, 368, 648, '提点：稳态带宽持平不等于没收益 —— host 流量、CPU 中转、staging 延迟是 bounce 永远付、GDR 永远免的三项'));
  body.push(cap(36, 410, '这解释了延迟敏感的 decode EP（DeepEP low-latency）为什么强调 GDR + 纯 RDMA：它要的是小消息固定开销区间', { size: 9.5 }));

  return scene(720, 424, body, { label: 'GDR 收益四面板：大消息串行省 staging 两跳 31.25 ms 与带宽 1.78/2.56 倍，大消息流水带宽持平但 host 流量 4M 降 0，小消息省 cudaMemcpy 6 到 7 微秒固定开销降到 gdrcopy 0.10 微秒；搬 1 GB host DRAM 流量 bounce 4 GB 对 GDR 0' }).svg();
}

/* ============================================================
 * 9.2 §7（afterHeading）— 三道门 + BAR1 容量门
 * ============================================================ */
function bar1Gates() {
  const UID = 'g9o';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'GDR 的四道门：前三道决定可不可行（拓扑/翻译/重定向），BAR1 决定能映射多大', { size: 12, color: 'var(--ink-soft)' }));

  body.push(dualCard(UID, 'cool', 36, 48, 200, 64, '同上游 root complex', 'GPU 与 NIC 同根或经 switch 直通', '可行性', null, { ns: 10.5, ms: 9.5 }));
  body.push(dualCard(UID, 'bad', 252, 48, 200, 64, 'IOMMU 须 1:1', '非 1:1 翻译 → 静默数据损坏', '正确性', null, { ns: 10.5, ms: 9.5, hot: true }));
  body.push(dualCard(UID, 'warm', 468, 48, 200, 64, 'ACS 重定向', 'P2P 强制上行折返，降 bisection', '性能', null, { ns: 10.5, ms: 9.5 }));

  body.push(cap(36, 140, 'BAR1 = GPU 对外开的窗：窗口多大，决定能同时映射多少 HBM 给 NIC', { size: 10.5 }));
  body.push(barRow(36, 156, 150, '默认 BAR1 可用', 224, 0.11, `url(#${UID}-cool)`, '224 MB（256 − 32 reserved）', 0));
  body.push(barRow(36, 180, 150, '32768-token KV', 4295, 0.11, `url(#${UID}-seal)`, null, 1, { hot: true }));
  body.push(cap(684, 176, '4295 MB ≈ 19.2× 窗口 · 须 large BAR（16 GB+）', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 214, '装不下就分块：≥20 块注册/注销，每块 pin 付 10 μs–1 ms —— 大 KV 的 GDR 依赖 large BAR 配置', { size: 9.5 }));

  body.push(gradCard(UID, 'panel', 36, 232, 648, 76, STROKE.panel));
  body.push(cap(52, 252, 'large BAR 还有一道固件门', { size: 10.5, weight: '650' }));
  body.push(cap(52, 272, 'GDR docs：「Large BARs can pose a problem for the BIOS」—— 部分平台 BIOS 分配不了这么大 PCIe 地址空间', { size: 9 }));
  body.push(cap(52, 290, '部署须查 nvidia-smi -q 的 BAR1 行：既不能假设默认 256 MB 够用，也不能假设 large BAR 必然开着', { size: 9 }));

  body.push(callout(36, 322, 648, '坑：默认 BAR1 下注册数 GB KV 缓冲 → 注册失败或被迫分块，pin 开销累积、传输退回 bounce；改配置后带宽 + 数据校验双重核对'));
  body.push(cap(36, 364, '三道门判定表与 VM/Windows 例外见 7.3 §5；nvidia-peermem 须手动 modprobe，否则 GDR 静默退回 bounce（§3）', { size: 9.5 }));

  return scene(720, 380, body, { label: 'GDR 三道门：同上游 root complex 决定可行性、IOMMU 须 1:1 否则静默数据损坏、ACS 重定向降 bisection 为性能门；BAR1 容量门默认 256 减 32 得 224 MB，对 32768-token KV 4295 MB 约 19.2 倍须 large BAR 16GB+，且 large BAR 需 BIOS 支持' }).svg();
}

/* ============================================================
 * 9.2 §8（afterHeading）— NCCL proxy 两面 + DeepEP 两代
 * ============================================================ */
function proxyPlanes() {
  const UID = 'g9p';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'GDR 把 NCCL proxy 从数据面降为控制面：只提交描述符 + 轮询完成，不再搬数据', { size: 12, color: 'var(--ink-soft)' }));

  // 非 GDR
  body.push(gradCard(UID, 'bad', 36, 48, 648, 92, STROKE.bad));
  body.push(cap(52, 66, '非 GDR：proxy 既搬数据又提交（数据面 + 控制面）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(midCard(UID, 'warm', 52, 84, 110, 40, 'GPU HBM', null, { ts: 10 }));
  body.push(midCard(UID, 'bad', 220, 84, 130, 40, 'host 缓冲', 'proxy 做 D2H 搬运', { ts: 10, ss: 7.5 }));
  body.push(midCard(UID, 'cool', 410, 84, 90, 40, 'NIC', null, { ts: 10 }));
  body.push(midCard(UID, 'deep', 560, 84, 100, 40, 'fabric', null, { ts: 10 }));
  [[162, 220, 0, 'D2H 拷贝', 191], [350, 410, 0.4, 'post isend', 380], [500, 560, 0.8, '线速', 530]].forEach(([a, b, dl, lab, lx], i) => {
    body.push(edge([a, 104], [b, 104], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `n${i}` }));
    body.push(arrowHead(b, 104, 1, 0));
    body.push(cap(lx, 78, lab, { size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(52, 132, 'proxy 线程替 GPU 搬数据 + 提交 + 轮询：CPU 开销落在数据面搬运上', { size: 8.5 }));

  // GDR
  body.push(gradCard(UID, 'ok', 36, 156, 648, 116, STROKE.ok));
  body.push(cap(52, 174, 'GDR：proxy 只提交 + 轮询（控制面），NIC 直读 HBM（数据面）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(midCard(UID, 'warm', 52, 186, 110, 40, 'GPU HBM', null, { ts: 10 }));
  body.push(midCard(UID, 'ok', 220, 186, 130, 40, 'CPU proxy', '只提交描述符 + 轮询', { ts: 10, ss: 7.5 }));
  body.push(midCard(UID, 'cool', 410, 186, 90, 40, 'NIC', null, { ts: 10 }));
  body.push(midCard(UID, 'deep', 560, 186, 100, 40, 'fabric', null, { ts: 10 }));
  // 数据面绕开 proxy 卡：GPU 底 → 下轨 → NIC 底
  const gdrPath = 'M 107 226 V 252 H 455 V 226';
  body.push(`<path class="dia-edge strong" d="${gdrPath}"/>`);
  body.push(easePulse(gdrPath, 1.0, 1.5));
  body.push(arrowHead(455, 226, 0, -1));
  body.push(cap(280, 246, 'NIC DMA 直读 HBM（零拷贝）', { size: 8.5, anchor: 'middle', color: 'var(--ink)', weight: '650' }));
  body.push(`<path class="dia-edge dash" d="M 350 206 H 410"/>`);
  body.push(arrowHead(410, 206, 1, 0));
  body.push(cap(380, 198, '提交+轮询', { size: 7.5, anchor: 'middle' }));
  body.push(edge([500, 206], [560, 206], { pulse: true, dur: 1.0, delay: 1.4, uid: UID, eid: 'g' }));
  body.push(arrowHead(560, 206, 1, 0));
  body.push(cap(52, 266, '「只控制面」的 CPU 开销远低于「数据面搬运」—— 这就是 GDR 在 NCCL 侧不占 SM、降 CPU 负载的机制', { size: 8.5 }));

  // DeepEP 两代
  body.push(cap(36, 296, 'DeepEP 两代语义（版本漂移硬注）：', { size: 10.5, weight: '650' }));
  body.push(dualCard(UID, 'ok', 36, 308, 316, 56, 'V1（v1.2.1）IBGDA', 'GPU 直构 WQE + 写 doorbell，免 CPU proxy', '不占 SM', null, { ns: 11, ms: 10 }));
  body.push(dualCard(UID, 'bad', 368, 308, 316, 56, 'V2.5（main）Gin GDAKI', 'EP dispatch/combine 占 SM，NVSHMEM 移除', '占 SM', null, { ns: 11, ms: 10, hot: true }));
  body.push(callout(36, 380, 648, '把 V1 的零 SM 语义当当前 main 接口写 = 事实错误；接口讲解与 V2.5 增量见 10.3（双锚设定继承 inference 3.3）'));
  body.push(cap(36, 422, '可行性探测：gdr.cc 查 sysfs nv_mem/version 判模块加载；ncclTopoCheckGdr 判拓扑；NCCL_NET_GDR_LEVEL 控阈值', { size: 9.5 }));

  return scene(720, 436, body, { label: '非 GDR 时 NCCL proxy 先做 D2H 搬运再 post isend，CPU 开销在数据面；GDR 时 NIC 直读 HBM，proxy 只提交描述符与轮询完成；DeepEP V1 IBGDA 由 GPU 直构 WQE 不占 SM，V2.5 改 NCCL Gin GDAKI 且 EP 占 SM' }).svg();
}

/* ============================================================
 * 9.3 §2（block 0）— 拥塞影响链：三路恶化 → 集合同步取 max
 * ============================================================ */
function congestionChain() {
  const UID = 'g9f';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, '无损 ≠ 无拥塞：到达率持续超服务率 —— 排队延迟、pause 反压、降速三路恶化通信', { size: 12, color: 'var(--ink-soft)' }));

  body.push(midCard(UID, 'bad', 250, 48, 220, 44, '拥塞（A > C 持续）', '无损指链路层不丢包，两者正交', { ts: 11.5, ss: 8 }));
  const cols = [
    [36, 'warm', '队列堆积', '排队延迟涨', '排队计入每消息延迟（α 涨）'],
    [260, 'bad', 'PFC pause 反压', '上游停发 · 有效带宽降', '整类停：HoL / victim flow'],
    [484, 'cool', 'ECN/FECN 标记', 'DCQCN/IBTA CC 降速', '每字节时间涨（β = 1/BW 涨）'],
  ];
  cols.forEach(([x, g, t1, t2, out], i) => {
    body.push(midCard(UID, g, x, 132, 200, 36, t1, null, { ts: 11 }));
    body.push(midCard(UID, g, x, 188, 200, 36, t2, null, { ts: 10.5 }));
    const cx = x + 100;
    const d = i === 1 ? 'M 360 92 V 132' : `M 360 92 C 360 112, ${cx} 112, ${cx} 132`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, i * 0.3, 1.3));
    body.push(arrowHead(cx, 132, 0, 1));
    body.push(`<path class="dia-edge" d="M ${cx} 168 V 188"/>`);
    body.push(easePulse(`M ${cx} 168 V 188`, 0.4 + i * 0.3, 1.0));
    body.push(arrowHead(cx, 188, 0, 1));
    body.push(cap(cx, 236, out, { size: 9, anchor: 'middle' }));
  });

  body.push(midCard(UID, 'warm', 140, 256, 440, 40, 'ring 带宽项 2(n-1)/n·M·β 随 β_eff 涨（8.2 式 (2)）', null, { ts: 11 }));
  body.push(midCard(UID, 'seal', 140, 312, 440, 40, '同步语义取 max：一条慢 rail 拖慢整个集合', null, { ts: 11, tcolor: 'var(--paper-raised)' }));
  [['M 136 248 C 136 252, 200 250, 240 256', 1.2], ['M 360 248 V 256', 1.4], ['M 584 248 C 584 252, 520 250, 480 256', 1.6]].forEach(([d, dl]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, dl, 1.0));
  });
  body.push(arrowHead(240, 256, 40, 6)); body.push(arrowHead(360, 256, 0, 1)); body.push(arrowHead(480, 256, -40, 6));
  body.push(`<path class="dia-edge strong" d="M 360 296 V 312"/>`);
  body.push(easePulse('M 360 296 V 312', 1.8, 0.9));
  body.push(arrowHead(360, 312, 0, 1));

  body.push(cap(36, 372, 'straggler（n=16 单 rail 跨机环、M=1 GB，每 rank 发 1.875 GB）：', { size: 10 }));
  body.push(barRow(36, 384, 150, '健康 rail 50 GB/s', 37.5, 3, '#c9c4b8', '37.5 ms', 0));
  body.push(barRow(36, 408, 150, '一条 rail 降速 25', 75, 3, `url(#${UID}-seal)`, '75 ms —— 集合完成 = max，翻倍', 1, { hot: true }));
  body.push(cap(36, 448, '通信暴露涨 → training step / inference 传输预算恶化 · 其余 15 条 rail 再快也无济于事', { size: 10 }));
  body.push(callout(36, 460, 648, '两层兜底：PFC/credit 兜瞬时缓冲溢出（μs 级逐跳），DCQCN/IBTA CC 兜持续过载（ms 级端到端）—— 都要，参数互相让路'));

  return scene(720, 498, body, { label: '拥塞三分支：队列堆积抬每消息延迟，PFC pause 整类停降有效带宽，ECN 标记降速抬每字节时间；ring 带宽项恶化后集合同步取 max，一条 rail 减半使 16 rank all-reduce 从 37.5 翻倍到 75 毫秒' }).svg();
}

/* ============================================================
 * 9.3 §3（block 1）— PFC pause 逐跳传播 + headroom
 * ============================================================ */
function pfcPause() {
  const UID = 'g9g';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'PFC pause 逐跳向上游反压：出口排不空 → 入口队列涨 → pause 上游 —— 逐类停的三个代价', { size: 12, color: 'var(--ink-soft)' }));

  body.push(midCard(UID, 'warm', 36, 72, 130, 48, 'src NIC', null, { ts: 11 }));
  body.push(midCard(UID, 'cool', 250, 72, 150, 48, 'leaf 入口端口', null, { ts: 11 }));
  body.push(midCard(UID, 'bad', 484, 72, 200, 48, 'leaf 出口（拥塞点）', 'A > C 持续 · 队列涨', { ts: 11, ss: 8 }));
  [[166, 250, 0], [400, 484, 0.4]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 96], [b, 96], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(b, 96, 1, 0));
  });
  body.push(cap(484, 64, '2:1 incast：A=100、C=50 GB/s → 队列以 50 GB/s 涨', { size: 8.5 }));

  const pausePath = 'M 584 120 V 156 H 101 V 120';
  body.push(`<path class="dia-edge strong" d="${pausePath}"/>`);
  body.push(easePulse(pausePath, 0.8, 1.8));
  body.push(arrowHead(101, 120, 0, -1));
  body.push(`<path class="dia-edge" d="M 325 156 V 120"/>`);
  body.push(arrowHead(325, 120, 0, -1));
  body.push(cap(360, 172, 'pause 帧逐跳上游：出口排不空 → 入口 Q 涨至阈值 → pause src NIC（命题 2 递归）', { size: 9, anchor: 'middle' }));

  body.push(midCard(UID, 'panel', 36, 200, 200, 40, 'victim flow（不经拥塞点）', null, { ts: 10 }));
  body.push(`<path class="dia-edge dash" d="M 136 200 V 156"/>`);
  body.push(arrowHead(136, 156, 0, -1));
  body.push(cap(146, 188, '共享上游端口/优先级 → 一并被停（HoL）', { size: 8.5 }));

  body.push(gradCard(UID, 'panel', 420, 196, 264, 130, STROKE.panel));
  body.push(cap(436, 216, '触发与 headroom（教学假设）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(436, 236, 'Q_th = 512 KB：空队列 → pause 仅 10.24 μs', { size: 9 }));
  body.push(cap(436, 254, '比 CNP 间隔 50 μs 还短 —— PFC 必须存在', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(436, 278, 'headroom ≥ C·t_react + MTU（式 2）', { mono: true, size: 9 }));
  body.push(cap(436, 296, '= 100 KB + 4 KB = 104 KB（t_react = 2 μs）', { mono: true, size: 9 }));
  body.push(cap(436, 316, 'pause 传播 + 反应期间仍按线速注入', { size: 8.5 }));

  body.push(cap(36, 262, 'PFC storm 持续条件（命题 2）：', { size: 10.5, weight: '650' }));
  body.push(cap(36, 282, '传播链上没有端点降速让路，或依赖成环（A 等 B、B 等 A → 死锁）', { size: 9.5 }));
  body.push(cap(36, 302, '三代价：HoL blocking（整类停）/ victim flow / congestion spreading', { size: 9.5 }));
  body.push(cap(36, 322, '结构性缺陷：把「逐流问题」当「逐类问题」—— 不知道哪条流该降速', { size: 9.5 }));
  body.push(callout(36, 356, 648, 'DCQCN 动机：端点降速替代逐跳 pause，把 PFC 压回「罕触发」兜底位 —— 无损优先级 + ECN + DCQCN 三件一起配（§8）'));

  return scene(720, 394, body, { label: 'PFC pause 传播：leaf 出口拥塞队列涨，pause 帧逐跳回传入口与源 NIC，victim flow 共享优先级被牵连；512KB 阈值 10.24 微秒触发比 CNP 间隔还短，headroom 至少 104KB；storm 条件为无端点让路或依赖成环' }).svg();
}

/* ============================================================
 * 9.3 §4（block 2）— DCQCN RP/CP/NP 反馈环 + 速率代入
 * ============================================================ */
function dcqcnLoop() {
  const UID = 'g9h';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'DCQCN：交换机盖「路上堵」的章 → 接收 NIC 回 CNP → 发送 NIC 乘性降速再恢复，全在 NIC 硬件', { size: 12, color: 'var(--ink-soft)' }));

  body.push(midCard(UID, 'warm', 36, 64, 180, 56, 'RP · 发送 NIC', '按 RC 速率注入', { ts: 11.5, ss: 8.5 }));
  body.push(midCard(UID, 'cool', 270, 64, 180, 56, 'CP · 交换机', 'egress RED 式标记', { ts: 11.5, ss: 8.5 }));
  body.push(midCard(UID, 'ok', 504, 64, 180, 56, 'NP · 接收 NIC', '收 ECN 标记包', { ts: 11.5, ss: 8.5 }));
  [[216, 270, 0], [450, 504, 0.4]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 92], [b, 92], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `d${i}` }));
    body.push(arrowHead(b, 92, 1, 0));
  });
  body.push(cap(243, 56, '注入', { size: 8, anchor: 'middle' }));
  body.push(cap(477, 56, 'ECN 标记', { size: 8, anchor: 'middle' }));
  body.push(cap(150, 140, 'CP 标记：低于 Kmin 不标、Kmin~Kmax 概率线性升至 Pmax、', { size: 9 }));
  body.push(cap(150, 156, '超 Kmax 全标 —— 连续「拥塞程度」信号而非 0/1', { size: 9 }));

  const cnpPath = 'M 594 120 V 176 H 126 V 120';
  body.push(`<path class="dia-edge strong" d="${cnpPath}"/>`);
  body.push(easePulse(cnpPath, 0.8, 1.8));
  body.push(arrowHead(126, 120, 0, -1));
  body.push(cap(360, 192, 'CNP 高优先级回传：每流每 T_CNP = 50 μs 至多一个（反馈不被拥塞本身吞掉）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'warm', 36, 210, 324, 124, STROKE.warm));
  body.push(cap(52, 230, 'RP 四动作（论文式 (1)-(4)，α 译 w）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 250, '收 CNP：RT=RC，RC=RC(1−w/2)，w→1（式 3）', { mono: true, size: 8.5 }));
  body.push(cap(52, 268, 'T_w=55 μs 无 CNP：w=(1−g)w 衰减（式 4）', { mono: true, size: 8.5 }));
  body.push(cap(52, 286, 'fast recovery F=5：RC=(RT+RC)/2（式 5）', { mono: true, size: 8.5 }));
  body.push(cap(52, 304, 'additive increase：RT+=RAI，RC 取中点（式 6）', { mono: true, size: 8.5 }));
  body.push(cap(52, 324, '无 slow start：流启动即线速（突发立即打满队列）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'cool', 396, 210, 288, 124, STROKE.cool));
  body.push(cap(412, 230, '全数字代入（RC 初值 50，w 初值 1）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(412, 250, 'CNP₁：RT=50，RC=25 —— 首砍恰好减半', { mono: true, size: 8.5 }));
  body.push(cap(412, 268, 'CNP₂（w 未衰减）：RT=25，RC=12.5', { mono: true, size: 8.5 }));
  body.push(cap(412, 286, 'fast recovery 向 RT=25 折半逼近：', { size: 8.5 }));
  body.push(cap(412, 304, '18.75→21.875→23.4375→24.21875→24.609', { mono: true, size: 8.5 }));
  body.push(cap(412, 324, '命题 3 闭式：RC_k = RT − (RT−RC₀)/2^k', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 356, '命题 3 代入（RC₀=25、RT=50）：k=5 → 49.21875 GB/s，差距 1.56%；压到 1% 内需 k≥6 —— F=5 已收回九成以上差距', { size: 9.5 }));
  body.push(cap(36, 374, '与 PFC 分工：CNP 回路 50 μs vs PFC 触发 10 μs —— incast 瞬间 PFC 先兜住，DCQCN 随后压端点、队列排空、pause 解除', { size: 10 }));
  body.push(callout(36, 386, 648, '调参目标：ECN 阈值设得比 PFC 阈值低，标记先于 pause，PFC 罕触发（论文设计目标）'));

  return scene(720, 424, body, { label: 'DCQCN 三角色环：发送 NIC RP 注入，交换机 CP RED 式 ECN 标记，接收 NIC NP 每流每 50 微秒回 CNP；RP 乘性降速首砍减半 50 到 25 再到 12.5，fast recovery 折半逼近，闭式几何收敛 k=5 得 49.21875' }).svg();
}

/* ============================================================
 * 9.3 §5（block 3）— IB IBTA CC：FECN → BECN → CCT 包间延迟
 * ============================================================ */
function ibtaCC() {
  const UID = 'g9i';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, 'IB IBTA CC：FECN 向前盖章 → BECN 回传 → CCT 表插包间延迟 —— 时域旋钮（RoCE 调速率是频域）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(midCard(UID, 'warm', 36, 64, 170, 56, '源 HCA', '③ 收 BECN → 查 CCT throttle', { ts: 11.5, ss: 7.5 }));
  body.push(midCard(UID, 'cool', 270, 64, 180, 56, '① 交换机', '检测拥塞 → 置 FECN bit', { ts: 11.5, ss: 8 }));
  body.push(midCard(UID, 'ok', 514, 64, 170, 56, '② 目的 HCA', '收 FECN → 回 BECN', { ts: 11.5, ss: 8 }));
  [[206, 270, 0], [450, 514, 0.4]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 92], [b, 92], { pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(b, 92, 1, 0));
  });
  body.push(cap(477, 56, 'FECN 随包向前', { size: 8, anchor: 'middle' }));

  const becnPath = 'M 599 120 V 168 H 121 V 120';
  body.push(`<path class="dia-edge strong" d="${becnPath}"/>`);
  body.push(easePulse(becnPath, 0.8, 1.8));
  body.push(arrowHead(121, 120, 0, -1));
  body.push(cap(360, 184, 'BECN 回传：connected QP piggyback 在 ACK 上 / unconnected 专用 CN 包', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'warm', 36, 204, 324, 118, STROKE.warm));
  body.push(cap(52, 224, 'CCT / CCTI / CCM', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 244, '每 HCA 维护 CCT 表：每项 = 一个 IPD（包间延迟）', { size: 9 }));
  body.push(cap(52, 262, '每收一个 BECN：CCTI += CCTI_Increase', { mono: true, size: 9 }));
  body.push(cap(52, 280, '索引越深 → 延迟越大 → 注入越慢（逐包硬件执行）', { size: 9 }));
  body.push(cap(52, 298, '恢复：timer 到期无新 BECN → CCTI 递减、注入回升', { size: 9 }));
  body.push(cap(52, 316, 'CCM 设全部参数 · per-port per-VL 阈值 0-15', { size: 8.5 }));

  body.push(gradCard(UID, 'cool', 396, 204, 288, 118, STROKE.cool));
  body.push(cap(412, 224, '注入率（式 8 · 4 KB 包 50 GB/s）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(412, 244, 't_tx = 4096/(50×10⁹) = 81.92 ns', { mono: true, size: 9 }));
  body.push(cap(412, 262, 'BW_inject = L_pkt/(t_tx + IPD)', { mono: true, size: 9 }));
  [[412, 'warm'], [475, 'stone'], [538, 'warm'], [601, 'stone']].forEach(([x, g]) => {
    body.push(`<rect class="sig-bar" style="--i:0.2" x="${x}" y="274" width="60" height="14" rx="3" fill="url(#${UID}-${g})"/>`);
  });
  [[442, 'pkt'], [505, 'IPD'], [568, 'pkt'], [631, 'IPD']].forEach(([x, l]) => body.push(cap(x, 302, l, { mono: true, size: 7.5, anchor: 'middle' })));
  body.push(cap(412, 318, 'IPD = t_tx → 注入恰好减半 25 GB/s；IPD=0 → 50', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 344, '机制同构：标记 → 反馈 → 降速 → 恢复；IB 用包间延迟（时域），RoCE 用 RC 速率（频域）—— 对 GPU 通信含义相同', { size: 10 }));
  body.push(callout(36, 356, 648, '无损底座：IB credit-based 原生（per-VL）vs RoCE 须 PFC 配置 —— 拥塞时 β_eff 涨，走 §7 同一条链'));

  return scene(720, 394, body, { label: 'IBTA CC 三阶段：交换机置 FECN 随包向前，目的 HCA 回 BECN piggyback ACK，源 HCA 查 CCT 表插入包间延迟；4KB 包发送时间 81.92 纳秒，IPD 等于发送时间时注入率减半到 25 GB/s' }).svg();
}

/* ============================================================
 * 9.3 §6（afterHeading）— 可靠性三层 + RC 超时尾延迟 + 链路降级
 * ============================================================ */
function reliabilityLayers() {
  const UID = 'g9q';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, '可靠性三层：链路层 CRC retry 消化误码、传输层 RC 超时重传兜底、物理层降宽降速运行', { size: 12, color: 'var(--ink-soft)' }));

  body.push(dualCard(UID, 'cool', 36, 48, 200, 64, '链路层 CRC + retry', 'IB 逐跳重传，传输层不感知', '误码消化', null, { ns: 10.5, ms: 9.5 }));
  body.push(dualCard(UID, 'warm', 252, 48, 200, 64, '传输层 RC 重传', 'PSN + ACK/NAK + 超时重传', '丢包兜底', null, { ns: 10.5, ms: 9.5 }));
  body.push(dualCard(UID, 'deep', 468, 48, 200, 64, '物理层降级', '4 lane → 1 lane、NDR → HDR', '带病运行', null, { ns: 10.5, ms: 9.5 }));

  body.push(cap(36, 140, 'RoCE 对误码更敏感：以太网 FCS 只检错丢帧，PFC 兜的是缓冲溢出不是误码 —— 误码丢帧落到 RC 秒级超时', { size: 9.5 }));
  body.push(cap(36, 166, '一次超时等待 vs 正常传输（NCCL_IB_TIMEOUT=20 → 4.096 μs × 2²⁰ = 4.295 s）：', { size: 10.5 }));
  body.push(barRow(36, 178, 150, '1 GB 正常传输', 20, 0.11, '#c9c4b8', '20 ms', 0));
  body.push(barRow(36, 202, 150, '一次超时等待', 4295, 0.11, `url(#${UID}-seal)`, null, 1, { hot: true }));
  body.push(cap(684, 198, '4.295 s = 215× 正常传输', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 236, '丢包触发的不是「慢一点」而是秒级尾延迟；RETRY_CNT=7 次仍失败则 QP 进错误态、通信报错', { size: 9.5 }));
  body.push(cap(36, 254, '重传还注入重复流量加剧拥塞 —— 丢包 → 重传 → 更拥塞的正反馈，可靠性与拥塞控制必须协同', { size: 9.5 }));

  body.push(gradCard(UID, 'panel', 36, 272, 648, 72, STROKE.panel));
  body.push(cap(52, 292, '链路降级：一条降级 rail 就是 straggler', { size: 10.5, weight: '650' }));
  body.push(cap(52, 312, 'NDR 400G = 4 lane × 100 Gb/s/lane；降到 1 lane = 100G = 12.5 GB/s，β 涨 4 倍', { size: 9 }));
  body.push(cap(52, 330, '检测靠错误计数器（CRC error / link down），诊断流程见 11.3', { size: 9 }));

  body.push(callout(36, 358, 648, '坑：把 RC 重传当无感兜底 —— 无损配置缺失或误码率高时偶发秒级尾延迟，max 语义下全局被拖慢；先查无损配置与链路计数器'));

  return scene(720, 396, body, { label: '可靠性三层：链路层 CRC 逐跳重传消化误码、传输层 RC 超时重传兜底、物理层降宽降速；NCCL 默认超时 20 对应 4.295 秒是 1 GB 正常传输 20 毫秒的 215 倍；NDR 四 lane 降一 lane 带宽 12.5 GB/s 使 β 涨四倍成为 straggler' }).svg();
}

/* ============================================================
 * 9.3 §8（afterHeading）— 三旋钮 + NIC 卸载 + 时间尺度错配
 * ============================================================ */
function tuningKnobs() {
  const UID = 'g9r';
  const body = [];
  body.push(gradDefs(UID, PAL));

  body.push(cap(36, 28, '调参三个旋钮各管一层：ECN 阈值管标记、PFC 优先级+headroom 管兜底、rate limiter 管注入上限', { size: 12, color: 'var(--ink-soft)' }));

  const knob = (g, x, t, l2, l3) => {
    body.push(gradCard(UID, g, x, 48, 200, 84, STROKE[g]));
    body.push(`<text class="dia-title" x="${x + 16}" y="70" font-size="11">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 16}" y="92" font-size="8.5">${l2}</text>`);
    body.push(`<text class="dia-sub" x="${x + 16}" y="110" font-size="8.5">${l3}</text>`);
  };
  knob('cool', 36, 'ECN 阈值', 'Kmin / Kmax / Pmax', '设低 → 标记早、PFC 罕触发');
  knob('warm', 252, 'PFC 优先级 + headroom', '哪个优先级无损', '阈值与 headroom 分缓冲（式 2）');
  knob('ok', 468, 'rate limiter', 'per-QP packet pacing', '静态限速兜底突发');

  body.push(cap(36, 156, 'RoCE 侧 RP/NP 算法经 sysfs 配置（/sys/class/net/<if>/ecn/roce_rp|roce_np/...）；PFC 经 mlnx_qos --pfc 设 8 优先级，DCBX/LLDP 协商', { size: 9 }));

  body.push(gradCard(UID, 'ok', 36, 176, 648, 84, STROKE.ok));
  body.push(cap(52, 196, '拥塞回路与可靠传输都在 NIC 硬件里自治闭合', { size: 10.5, weight: '650' }));
  body.push(cap(52, 216, 'ConnectX-7：「Hardware-based congestion control」+「Hardware-based reliable transport」；CX8 加 telemetry-based CC', { size: 9 }));
  body.push(cap(52, 234, '加上 checksum/TSO：协议处理、降速执行、重传定时器全不占 CPU 与 GPU SM —— GPU 只提交请求与轮询完成', { size: 9 }));

  body.push(cap(36, 286, '时间尺度错配决定谁吃哪种恶化：', { size: 10.5 }));
  body.push(dualCard(UID, 'cool', 36, 298, 316, 56, '大消息（1 GB · 20 ms）', '生命周期内看到 CC 收敛后的稳态', '吃 β 恶化', null, { ns: 11, ms: 10 }));
  body.push(dualCard(UID, 'warm', 368, 298, 316, 56, '短消息（百 μs 级）', '回路收敛前就发完，吃原始排队延迟', '吃 α 恶化', null, { ns: 11, ms: 10, hot: true }));
  body.push(callout(36, 370, 648, '平台编排（K8S 调度/容器网络）见 cluster 2.1/2.3；大规模 fabric 调参工程见 10.1/10.2 —— 本章只讲旋钮的机制含义'));

  return scene(720, 408, body, { label: '调参三旋钮：ECN 阈值管标记激进度、PFC 优先级与 headroom 管无损兜底、rate limiter 管注入上限；拥塞控制与可靠传输由 ConnectX 硬件卸载不占 CPU 与 SM；大消息吃 β 恶化、百微秒短消息吃 α 恶化' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/01-rdma-fundamentals',
    replacesBlock: 0,
    title: 'RDMA 三语义：TCP 2 拷贝+2 切换+协议栈 vs 1 次 doorbell（19.1×）',
    svg: tcpVsRdma,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/01-rdma-fundamentals',
    afterHeading: /^## 3\. /,
    title: 'verbs 四对象：控制面预注册（MR/QP/CQ）、数据面零系统调用（WR+doorbell）',
    svg: verbsFourObjects,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/01-rdma-fundamentals',
    replacesBlock: 1,
    title: 'QP 四态迁移 + 建连开销：全互连 1.05M，per-peer 池 24·n(n−1) 仍 O(n²)',
    svg: qpStateMachine,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/01-rdma-fundamentals',
    afterHeading: /^## 4\. /,
    title: '单边 READ/WRITE vs 双边 SEND/RECV：操作 × 传输支持表',
    svg: oneSidedTwoSided,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/01-rdma-fundamentals',
    afterHeading: /^## 6\. /,
    title: 'IB vs RoCE：共用 verbs API，六维链路层差异（credit 原生无损 vs PFC 造无损）',
    svg: ibVsRoce,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/01-rdma-fundamentals',
    afterHeading: /^## 7\. /,
    title: 'ConnectX-7 硬件模块 → 三语义落点；双口 = 2×NDR200 非 2×400G',
    svg: nicHardware,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/02-gpudirect-rdma',
    replacesBlock: 0,
    title: 'GDR vs bounce：单跳 50 对串行 28.07 / 端到端 19.51 GB/s，host 4M→0',
    svg: gdrVsBounce,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/02-gpudirect-rdma',
    afterHeading: /^## 4\. /,
    title: 'GDR 带宽 = min(NIC, PCIe)：400G NIC 线速限，800G+Gen5 才 PCIe 限',
    svg: gdrMinRegime,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/02-gpudirect-rdma',
    afterHeading: /^## 5\. /,
    title: 'rail-optimized 多 NIC 聚合：8×50 = 400 GB/s，对 NVLink 注入 9×；共享上行封顶反例',
    svg: multiNicRail,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/02-gpudirect-rdma',
    afterHeading: /^## 6\. /,
    title: 'GDR 收益两区间：大消息省 staging 与 host 流量，小消息省拷贝固定开销',
    svg: gdrGains,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/02-gpudirect-rdma',
    afterHeading: /^## 7\. /,
    title: 'GDR 四道门：root complex / IOMMU 1:1 / ACS + BAR1 容量（224 MB vs 4295 MB）',
    svg: bar1Gates,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/02-gpudirect-rdma',
    afterHeading: /^## 8\. /,
    title: 'NCCL proxy 控制面 vs 数据面；DeepEP V1 不占 SM / V2.5 占 SM',
    svg: proxyPlanes,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/03-congestion-reliability',
    replacesBlock: 0,
    title: '拥塞影响链：α/β 双恶化 → 同步取 max，一条慢 rail 集合翻倍',
    svg: congestionChain,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/03-congestion-reliability',
    replacesBlock: 1,
    title: 'PFC pause 逐跳传播：HoL/victim/storm 三代价 + headroom 104 KB',
    svg: pfcPause,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/03-congestion-reliability',
    replacesBlock: 2,
    title: 'DCQCN RP/CP/NP 反馈环：首砍减半 50→25→12.5，fast recovery 折半',
    svg: dcqcnLoop,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/03-congestion-reliability',
    replacesBlock: 3,
    title: 'IB IBTA CC：FECN→BECN→CCT 包间延迟，IPD=t_tx 注入减半',
    svg: ibtaCC,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/03-congestion-reliability',
    afterHeading: /^## 6\. /,
    title: '可靠性三层 + RC 超时 4.295 s = 215× 正常传输；链路降级 4→1 lane',
    svg: reliabilityLayers,
  },
  {
    dim: 'gpu',
    slug: '09-rdma-gpudirect/03-congestion-reliability',
    afterHeading: /^## 8\. /,
    title: '调参三旋钮 + NIC 硬件卸载；大消息吃 β 恶化、短消息吃 α 恶化',
    svg: tuningKnobs,
  },
];
