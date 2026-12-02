// cluster P1（01-gpu-resource-model）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + feDropShadow +
// 左名/右指标双栏 + 暖→冷 ramp + 朱砂强调代价 + sig-bar 生长条 + 缓动脉冲 + 设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 8、sig-cell --i ≤ 1.35。
// R2 升级：既有 11 图换获奖级视觉语言 + 为无图主要节补 10 图（afterHeading 精确命中）。
// census：1.1 block0 注册-ListAndWatch-Allocate 流程 / block1 CDI 注入两路；
//         1.2 block0 三策略设备视图；1.3 block0 DRA 六步流程 / block1 IMEX 五步链；
//         1.4 block0 运行时栈两代注入 / block1 组件依赖 DAG。
// 签名插入：1.1 §3 整数语义 / §5 资源计数 / §7 健康三路 / §8 计数vs声明；
//           1.2 §3 strategy 通告 / §4 三个界 / §5 MPS 配额 / §7 隔离-利用率权衡；
//           1.3 §3 成熟度 / §4 NUMA 准入 / §5 属性配对；1.4 §3 双轨互斥 / §5 field-ID / §6 标签链。

import { scene, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu 先例）。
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

// 渐变 defs + 软阴影（沿 gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// XML 转义（duo/chip 直插文本，含 < > & 的标签必须转义，否则被浏览器当标签吞掉）
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

// 常用渐变组（暖→冷 ramp + 朱砂 + 面板）
const G = {
  warm: ['warm', '#f7edde', '#f0e1c8'], sand: ['sand', '#f4f0e3', '#ece4d0'],
  rose: ['rose', '#f8ebe6', '#f1d8cf'], cool: ['cool', '#eef1f4', '#e2e7ec'],
  deep: ['deep', '#e9edf2', '#d9e1ea'], ok: ['ok', '#ecf2ec', '#dfe9df'],
  seal: ['seal', '#c4503f', '#a83228'], panel: ['panel', '#fbf7ef', '#f4ecdd'],
};
const ST = { warm: '#cbb98d', sand: '#c6c0af', rose: '#cf9d92', cool: '#aebcd2', deep: '#9fb0c6', ok: '#a9bfa9', seal: '#a83228', panel: '#cbb98d' };
const defsAll = (UID) => gradDefs(UID, Object.values(G));

// 双栏卡：左名/副标、右指标/副注（热项朱砂）
const duo = (UID, g, x, y, w, h, name, sub, right, rsub, o = {}) => {
  const { mono = false, hot = false, nameSize = 13, subSize = 9.5, rightSize = 12 } = o;
  const t1 = y + h * 0.4, t2 = y + h * 0.74;
  const out = [gradCard(UID, g, x, y, w, h, ST[g] ?? '#c6c0af', o.rx ?? 10)];
  out.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + 16}" y="${t1}" font-size="${nameSize}">${esc(name)}</text>`);
  if (sub) out.push(`<text class="dia-sub${o.subMono ? ' dia-mono' : ''}" x="${x + 16}" y="${t2}" font-size="${subSize}">${esc(sub)}</text>`);
  if (right) out.push(`<text class="dia-mono" x="${x + w - 16}" y="${t1}" text-anchor="end" font-size="${rightSize}" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${esc(right)}</text>`);
  if (rsub) out.push(`<text class="dia-sub" x="${x + w - 16}" y="${t2}" text-anchor="end" font-size="9">${esc(rsub)}</text>`);
  return out.join('');
};

// 设计化 callout（朱砂洗底，取代 monospace dump）
const callout = (x, y, w, text, o = {}) => {
  const h = o.h ?? 26;
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
    cap(x + 12, y + h / 2 + 3.5, text, { size: o.size ?? 9.5, color: 'var(--seal-deep)' });
};
// 中性结论条
const sumbar = (x, y, w, text, o = {}) => {
  const h = o.h ?? 26;
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
    cap(x + 12, y + h / 2 + 3.5, text, { size: o.size ?? 10, mono: o.mono ?? false, weight: '650' });
};
// 小芯片（圆角 + 居中 mono 文本）
const chip = (x, y, w, h, text, fill, stroke, o = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${o.rx ?? 6}" fill="${fill}" stroke="${stroke}" stroke-width="1"/>` +
  cap(x + w / 2, y + h / 2 + 3, text, { mono: o.mono ?? true, size: o.size ?? 8.5, anchor: 'middle', color: o.color ?? 'var(--ink)', weight: o.weight });
// 生长条 + 左标签 + 右值
const barRow = (label, x, y, w, fill, val, i, o = {}) =>
  cap(x - 10, y + 11, label, { mono: true, size: 9, anchor: 'end', color: o.labelColor }) +
  `<rect class="sig-bar" style="--i:${i}" x="${x}" y="${y}" width="${Math.max(3, w)}" height="${o.h ?? 14}" rx="3" fill="${fill}"/>` +
  (val ? cap(x + Math.max(3, w) + 8, y + 11, val, { mono: true, size: 9.5, color: o.valColor ?? 'var(--ink-soft)', weight: o.weight }) : '');

/* ============================================================
 * 1.1 §4（block 0）— device plugin 三步协作：注册 / ListAndWatch / Allocate
 * ============================================================ */
function devicePluginFlow() {
  const UID = 'c1a';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'device plugin 三步协作：注册 → 长连接推送设备列表 → 分配时返回注入指令（Stable v1.26 · API v1beta1）', { size: 12, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'cool', 36, 48, 200, 52, 'kubelet', '导出 Registration gRPC 服务', '', '', { nameSize: 13.5 }));
  b.push(duo(UID, 'warm', 484, 48, 200, 52, 'NVIDIA device plugin', 'DaemonSet · v0.20.2', '', '', { nameSize: 11.5 }));
  b.push(`<path class="dia-edge dash" d="M 136 100 V 296"/>`);
  b.push(`<path class="dia-edge dash" d="M 584 100 V 296"/>`);

  // ① 注册：plugin → kubelet
  b.push(cap(360, 120, '① 注册（plugin 主动发起）：socket 名 + API v1beta1 + 资源名', { size: 9.5, anchor: 'middle' }));
  b.push(`<path class="dia-edge strong" d="M 584 128 H 136"/>`);
  b.push(easePulse('M 584 128 H 136', 0, 1.5));
  b.push(arrowHead(136, 128, -1, 0));
  b.push(cap(360, 144, '资源名 nvidia.com/gpu · socket 路径固定 /var/lib/kubelet/device-plugins', { mono: true, size: 8, anchor: 'middle' }));

  // ② ListAndWatch：server stream
  b.push(cap(360, 168, '② ListAndWatch（长连接）：设备列表 8×H100 健康', { size: 9.5, anchor: 'middle' }));
  b.push(`<path class="dia-edge strong" d="M 584 176 H 136"/>`);
  b.push(easePulse('M 584 176 H 136', 0.4, 1.5));
  b.push(arrowHead(136, 176, -1, 0));
  b.push(cap(360, 192, '状态一变就推送（坏卡 / 设备消失）—— 推送式，不是轮询', { size: 8.5, anchor: 'middle' }));

  // ③ Allocate：kubelet → plugin，返回注入指令
  b.push(cap(360, 216, '③ Allocate（容器创建时，逐容器调用）', { size: 9.5, anchor: 'middle' }));
  b.push(`<path class="dia-edge strong" d="M 136 224 H 584"/>`);
  b.push(easePulse('M 136 224 H 584', 0.9, 1.4));
  b.push(arrowHead(584, 224, 1, 0));
  b.push(`<path class="dia-edge dash" d="M 584 252 H 136"/>`);
  b.push(easePulse('M 584 252 H 136', 1.3, 1.4));
  b.push(arrowHead(136, 252, -1, 0));
  b.push(cap(360, 268, '返回注入指令：env / 设备节点 / mounts / annotations / CDI 名（§6）', { size: 9, anchor: 'middle' }));

  // node status → scheduler
  b.push(duo(UID, 'sand', 36, 300, 280, 48, 'node status 更新', 'capacity / allocatable（§5 资源计数）', '', '', { nameSize: 12 }));
  b.push(duo(UID, 'rose', 484, 300, 200, 48, 'kube-scheduler', '过滤 → 打分（读 allocatable）', '', '', { nameSize: 12 }));
  b.push(`<path class="dia-edge strong" d="M 136 296 V 300"/>`);
  b.push(easePulse('M 136 296 V 300', 1.7, 1.0));
  b.push(arrowHead(136, 300, 0, 1));
  b.push(`<path class="dia-edge strong" d="M 316 324 H 484"/>`);
  b.push(easePulse('M 316 324 H 484', 2.1, 1.4));
  b.push(arrowHead(484, 324, 1, 0));

  b.push(cap(36, 372, '可选接口：GetPreferredAllocation（优选子集，建议不保证）/ PreStartContainer（启动前钩子，注册期声明才调用）', { size: 9 }));
  b.push(callout(36, 384, 648, '坑：kubelet 重启删光 Unix socket —— plugin 须监测删除事件并重新注册，否则节点 GPU 计数归零'));

  return scene(720, 424, b, { label: 'device plugin 分配流程：plugin 向 kubelet 注册 socket 与资源名，ListAndWatch 长连接推送设备列表与健康变化，容器创建时 Allocate 返回注入指令，node status 更新后 scheduler 过滤打分' }).svg();
}

/* ============================================================
 * 1.1 §6（block 1）— Allocate 注入两路：envvar vs cdi-cri
 * ============================================================ */
function cdiInjectPaths() {
  const UID = 'c1b';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'Allocate 注入两条路：envvar 靠 OCI hook 读环境变量，cdi-cri 靠引擎读 vendor JSON —— deviceListStrategy 选路', { size: 12, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'sand', 36, 120, 170, 64, 'AllocateResponse', '逐容器注入指令（五类字段）', '', '', { nameSize: 11.5, subSize: 8.5 }));

  // envvar 路（暖）
  b.push(gradCard(UID, 'panel', 250, 48, 434, 96, ST.warm));
  b.push(cap(266, 68, 'envvar 路（默认）—— 需 NVIDIA Container Runtime', { size: 9.5, color: 'var(--ink-faint)' }));
  b.push(duo(UID, 'warm', 266, 78, 180, 48, 'NVIDIA_VISIBLE_DEVICES', '= GPU-<uuid>', '', '', { mono: true, nameSize: 9, subSize: 8.5, subMono: true }));
  b.push(duo(UID, 'cool', 486, 78, 180, 48, 'nvidia-container-runtime', 'OCI hook 读 env → 挂设备/驱动库', '', '', { nameSize: 9, subSize: 7.5 }));
  b.push(`<path class="dia-edge strong" d="M 446 102 H 486"/>`);
  b.push(easePulse('M 446 102 H 486', 0.5, 1.2));
  b.push(arrowHead(486, 102, 1, 0));

  // cdi-cri 路（冷）
  b.push(gradCard(UID, 'panel', 250, 160, 434, 106, ST.cool));
  b.push(cap(266, 180, 'cdi-cri 路 —— CDI-enabled 引擎（不需 NVIDIA runtime）', { size: 9.5, color: 'var(--ink-faint)' }));
  b.push(duo(UID, 'cool', 266, 190, 180, 48, 'CRI CDIDevices 字段', '[nvidia.com/gpu=0]', '', '', { mono: true, nameSize: 10, subSize: 8.5, subMono: true }));
  b.push(duo(UID, 'deep', 486, 190, 180, 48, 'containerd / CRI-O', '读 /etc/cdi/nvidia.json', '', '', { nameSize: 10.5, subSize: 8.5 }));
  b.push(`<path class="dia-edge strong" d="M 446 214 H 486"/>`);
  b.push(easePulse('M 446 214 H 486', 1.0, 1.2));
  b.push(arrowHead(486, 214, 1, 0));
  b.push(cap(36, 236, 'kubelet 经 CRI 转发 CDIDevices', { size: 8.5 }));
  b.push(cap(36, 250, 'runtime 按 containerEdits 编辑 OCI spec', { size: 8.5 }));

  // 两路分叉
  b.push(`<path class="dia-edge strong" d="M 206 140 C 230 130, 240 112, 266 102"/>`);
  b.push(easePulse('M 206 140 C 230 130, 240 112, 266 102', 0, 1.3));
  b.push(arrowHead(266, 102, 1, 0));
  b.push(`<path class="dia-edge strong" d="M 206 164 C 230 176, 240 200, 266 214"/>`);
  b.push(easePulse('M 206 164 C 230 176, 240 200, 266 214', 0.4, 1.3));
  b.push(arrowHead(266, 214, 1, 0));

  // 两路汇到容器
  b.push(duo(UID, 'rose', 280, 300, 160, 44, '容器', '设备节点 + 驱动库就绪', '', '', { nameSize: 12.5, subSize: 8.5 }));
  const legacyOut = 'M 666 102 H 700 V 322 H 440';
  b.push(`<path class="dia-edge" d="${legacyOut}"/>`);
  b.push(easePulse(legacyOut, 1.5, 1.6));
  b.push(arrowHead(440, 322, -1, 0));
  b.push(`<path class="dia-edge strong" d="M 576 238 C 500 262, 420 280, 360 300"/>`);
  b.push(easePulse('M 576 238 C 500 262, 420 280, 360 300', 1.9, 1.3));
  b.push(arrowHead(360, 300, 0, 1));
  b.push(cap(36, 276, 'envvar 路容器更新丢设备 → 切 CDI 路由 runtime 重放', { size: 8.5 }));

  // containerEdits 七项芯片（取代 monospace dump）
  b.push(cap(36, 362, 'containerEdits schema 七项（SPEC.md@v1.1.2）：', { size: 9.5 }));
  const edits = [['env', 46], ['deviceNodes', 92], ['mounts', 62], ['hooks', 52], ['intelRdt', 66], ['additionalGIDs', 106], ['netDevices', 88]];
  let ex = 36;
  edits.forEach(([t, w], i) => {
    b.push(`<g class="sig-step" style="--i:${(i * 0.12).toFixed(2)}">${chip(ex, 370, w, 22, t, 'var(--paper-raised)', '#c6c0af')}</g>`);
    ex += w + 8;
  });
  b.push(callout(36, 400, 648, '坑：prose 四类列举滞后 —— 按 schema 七项实现；annotations 是 spec 顶层字段，不属于 containerEdits'));
  b.push(cap(36, 438, 'CDI 三前提：containerd ≥1.7 / CRI-O ≥1.24 · nvidia runtime 不得为 default · RuntimeClass 显式选择（gate GA 1.31）；引用不存在的设备名须报错', { size: 8.5, color: 'var(--ink-faint)' }));

  return scene(720, 450, b, { label: 'CDI 注入两路：AllocateResponse 经 envvar 路 NVIDIA_VISIBLE_DEVICES 由 OCI hook 注入，或经 cdi-cri 路 CRI CDIDevices 由 containerd 读 vendor JSON 施加 containerEdits 七项编辑，两路汇入容器' }).svg();
}

/* ============================================================
 * 1.1 §5（afterHeading）— 节点 GPU 计数：allocatable = 健康通告设备数
 * ============================================================ */
function gpuResourceAccount() {
  const UID = 'c1c';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '节点 GPU 计数：allocatable = 健康通告设备数 —— capacity 静态不变，GPU 没有系统预留减项（命题 1）', { size: 12, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'cool', 36, 52, 200, 52, 'C_gpu = 8', 'capacity：通告设备数（静态）', '', '', { mono: true, nameSize: 13, subSize: 8.5 }));
  b.push(duo(UID, 'rose', 36, 120, 200, 52, 'U_bad = 2', 'unhealthy：ListAndWatch 推送', '', '', { mono: true, nameSize: 13, subSize: 8.5 }));
  b.push(duo(UID, 'ok', 336, 86, 180, 56, 'A_gpu = 8 − 2 = 6', 'allocatable（式 1）', '', '', { mono: true, nameSize: 13, subSize: 8.5 }));
  b.push(`<path class="dia-edge strong" d="M 236 78 C 280 82, 300 100, 336 108"/>`);
  b.push(easePulse('M 236 78 C 280 82, 300 100, 336 108', 0, 1.3));
  b.push(arrowHead(336, 108, 1, 0));
  b.push(`<path class="dia-edge strong" d="M 236 146 C 280 142, 300 128, 336 120"/>`);
  b.push(easePulse('M 236 146 C 280 142, 300 128, 336 120', 0.35, 1.3));
  b.push(arrowHead(336, 120, 1, 0));
  b.push(cap(280, 116, '−', { size: 14, anchor: 'middle', color: 'var(--ink-faint)' }));

  // CPU 对照面板
  b.push(gradCard(UID, 'panel', 548, 52, 136, 124, ST.sand));
  b.push(cap(560, 72, 'CPU 对照（96 core）', { size: 8.5 }));
  b.push(cap(560, 90, '94 = 96 − 1 − 1', { mono: true, size: 9.5 }));
  b.push(cap(560, 106, '减项 = 系统预留', { size: 8.5 }));
  b.push(cap(560, 122, 'GPU 无预留项', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(560, 142, 'kubectl describe node：', { size: 8 }));
  b.push(cap(560, 158, 'Capacity 8 / Allocatable 6', { mono: true, size: 7.5 }));

  // 两条构成条
  b.push(cap(126, 192, '健康 6（可调度）', { size: 9, anchor: 'middle' }));
  b.push(cap(249, 192, '坏 2', { size: 9, anchor: 'middle' }));
  b.push(`<rect class="sig-bar" style="--i:0" x="36" y="198" width="180" height="18" rx="4" fill="#c9c4b8"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.3" x="219" y="198" width="60" height="18" rx="4" fill="var(--seal)"/>`);
  b.push(cap(36, 232, 'GPU：两数不相等是正常状态，不是配置错误', { size: 8.5 }));
  b.push(cap(528, 192, '94 可调度', { size: 9, anchor: 'middle' }));
  b.push(`<rect class="sig-bar" style="--i:0.5" x="392" y="198" width="272.6" height="18" rx="4" fill="#c9c4b8"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.7" x="667.6" y="198" width="6" height="18" rx="2" fill="#cbb98d"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.8" x="676.6" y="198" width="6" height="18" rx="2" fill="#cbb98d"/>`);
  b.push(cap(392, 232, 'CPU：kube-reserved 1 + system-reserved 1（教学假设）', { size: 8.5 }));

  // 调度得下
  b.push(duo(UID, 'sand', 36, 252, 230, 48, 'Σ g_req ≤ A_gpu = 6', '调度得下（式 2，只算 GPU 一项）', '', '', { mono: true, nameSize: 12, subSize: 8.5 }));
  b.push(duo(UID, 'ok', 306, 252, 190, 48, '3-GPU Pod × 2', '⌊6/3⌋ = 2 · 余量 0', '', '', { mono: true, nameSize: 12, subSize: 8.5 }));
  b.push(duo(UID, 'rose', 536, 252, 148, 48, '第 3 个 Pending', '资源不满足（docs 逐字）', '', '', { nameSize: 11, subSize: 7.5 }));
  b.push(`<path class="dia-edge strong" d="M 266 276 H 306"/>`);
  b.push(easePulse('M 266 276 H 306', 0.8, 1.2));
  b.push(arrowHead(306, 276, 1, 0));
  b.push(`<path class="dia-edge dash" d="M 496 276 H 536"/>`);
  b.push(easePulse('M 496 276 H 536', 1.2, 1.2));
  b.push(arrowHead(536, 276, 1, 0));

  b.push(cap(36, 326, 'fleet（式 3）：4 节点 × 8 卡 = 32 → 32 − 2 = 30 —— 容量规划 / goodput 用 30 而非 32', { mono: true, size: 10 }));
  b.push(callout(36, 340, 648, '坑：unhealthy 不驱逐已分配 Pod（docs 逐字）—— 扣减只挡新 Pod；存量迁移靠 3.4 cordon/drain 故障编排'));

  return scene(720, 380, b, { label: 'GPU 资源计数：capacity 8 减 unhealthy 2 得 allocatable 6，CPU 对照 96 减 2 预留得 94；调度得下：3 卡 Pod 落 2 个余 0，第 3 个 Pending；fleet 32 减 2 得 30' }).svg();
}

/* ============================================================
 * 1.1 §3（afterHeading）— 整数计数三条规则 + API 校验 + PATCH 通道
 * ============================================================ */
function integerSemantics() {
  const UID = 'c1l';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '整数计数的三条规则：0.5 张卡在 API 校验层就被拒，到不了 scheduler', { size: 12.5, color: 'var(--ink-soft)' }));

  // 命名合法/非法对照
  b.push(gradCard(UID, 'ok', 36, 48, 316, 64, ST.ok));
  b.push(cap(52, 68, '合法：完全限定名 + 整数量', { size: 9.5, weight: '650' }));
  b.push(cap(52, 90, 'nvidia.com/gpu: 8 · example.com/foo: 4', { mono: true, size: 9.5 }));
  b.push(gradCard(UID, 'rose', 368, 48, 316, 64, ST.rose));
  b.push(cap(384, 68, '非法：保留域 / 非整数', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  b.push(cap(384, 90, 'kubernetes.io/gpu: 8 · nvidia.com/gpu: 4.5', { mono: true, size: 9.5 }));

  // 三条规则卡
  const rules = [
    ['warm', '① 只支持整数量', '通告与请求都必须是整数', '4 个 dongle 合法 · 4.5 非法'],
    ['cool', '② requests = limits', '不可 overcommit', '没有 Burstable：请求 1 卡即独占 1 卡'],
    ['sand', '③ 设备不跨容器共享', '一个设备只分给一个容器', 'time-slicing 是通告多份，每份仍独占（1.2）'],
  ];
  rules.forEach(([g, t, s, n], i) => {
    const x = 36 + i * 222;
    b.push(gradCard(UID, g, x, 130, 204, 76, ST[g]));
    b.push(cap(x + 14, 152, t, { size: 12, weight: '650' }));
    b.push(cap(x + 14, 170, s, { size: 9 }));
    b.push(cap(x + 14, 190, n, { size: 8, color: 'var(--ink-faint)' }));
  });

  // 请求量过 API 校验
  b.push(cap(36, 234, '请求量过 API 校验（must be an integer）：', { size: 10 }));
  const reqs = [['0.5 ✗', 70, 'rose'], ['1500m = 1.5 ✗', 120, 'rose'], ['3000m = 3 ✓', 110, 'ok'], ['1 ✓', 50, 'ok']];
  let rx = 36;
  reqs.forEach(([t, w, g], i) => {
    b.push(`<g class="sig-step" style="--i:${(i * 0.15).toFixed(2)}">${chip(rx, 244, w, 28, t, g === 'ok' ? '#ecf2ec' : '#f8ebe6', ST[g], { size: 9.5, color: g === 'ok' ? 'var(--ink)' : 'var(--seal-deep)' })}</g>`);
    rx += w + 14;
  });
  b.push(cap(430, 262, '毫单位只是记法：3000m 等于整数 3', { size: 9, color: 'var(--ink-faint)' }));
  b.push(cap(36, 292, '分数请求在 API 校验层被拒，到不了 scheduler —— 不存在「请求半卡、上限一卡」', { size: 9.5 }));

  // PATCH 通道
  b.push(duo(UID, 'deep', 36, 306, 648, 56, '另一条通告通道：PATCH node status', '适合无 plugin 的静态资源（dongle 计数）· ~1 是 / 的 JSON-Pointer 编码', 'PATCH /status/capacity/…', '', { nameSize: 12, subSize: 8.5, rightSize: 9 }));
  b.push(callout(36, 376, 648, '坑：PATCH 只改 capacity，allocatable 由 kubelet 异步同步 —— 立刻提交 Pod 会短暂 Pending'));

  return scene(720, 416, b, { label: 'extended resources 整数语义：命名合法非法对照，三条规则整数量、requests 等于 limits、设备不跨容器共享；0.5 与 1500m 被 API 校验拒绝，3000m 等于 3 合法；PATCH 通告通道 allocatable 异步窗口' }).svg();
}

/* ============================================================
 * 1.1 §7（afterHeading）— GPU 健康信号三条路 + 读侧接口
 * ============================================================ */
function healthPaths() {
  const UID = 'c1m';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'GPU 健康信号三条路：粒度不同，进入 K8S API 之后的动作归 3.4', { size: 12.5, color: 'var(--ink-soft)' }));

  const lanes = [
    ['warm', 'device plugin', 'ListAndWatch → unhealthy', '计数级', 'kubelet 减 allocatable（GA）', '本章 §5'],
    ['cool', 'DRA driver', 'NVMLDeviceHealthCheck', '设备级', 'device taint（alpha）', '归 1.3'],
    ['sand', 'node-problem-detector', '上游无原生 GPU 检查', '节点级', '须 vendor custom plugin', '归 3.4'],
  ];
  lanes.forEach(([g, t, s, r, n1, n2], i) => {
    const x = 36 + i * 222;
    b.push(gradCard(UID, g, x, 48, 204, 96, ST[g]));
    b.push(cap(x + 14, 70, t, { size: 11.5, weight: '650' }));
    b.push(cap(x + 14, 88, s, { mono: true, size: 8.5 }));
    b.push(cap(x + 190, 70, r, { size: 9.5, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
    b.push(cap(x + 14, 110, n1, { size: 8.5 }));
    b.push(cap(x + 14, 126, n2, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  // 读侧接口面板
  b.push(gradCard(UID, 'panel', 36, 160, 648, 76, ST.ok));
  b.push(cap(52, 180, '框架之外的两条读侧接口（kubelet 本地）—— 监控（8.1）与故障编排（3.4）从这里取数', { size: 9.5, weight: '650' }));
  b.push(cap(52, 200, 'PodResources API：List / GetAllocatableResources（Stable 1.28）· Get（Stable 1.36，gate 表为准）—— 读「哪个 Pod 绑着坏卡」', { size: 8.5 }));
  b.push(cap(52, 218, 'ResourceHealthStatus（beta 1.36 默认开）：Pod status 增 allocatedResourcesStatus，健康细化到 Pod 级（如 over-temperature）', { size: 8.5 }));

  // 信号 → API → 编排
  const flow = [['设备健康事件', 36, 120], ['上报通道', 196, 90], ['K8S API：计数 / taint / status', 326, 180], ['cordon/drain 编排（3.4）', 546, 138]];
  b.push(cap(36, 262, '信号链（本章讲到信号进入 K8S API 为止）：', { size: 9.5 }));
  flow.forEach(([t, x, w], i) => {
    b.push(chip(x, 272, w, 26, t, i === 3 ? '#f8ebe6' : 'var(--paper-raised)', i === 3 ? ST.rose : '#c6c0af', { mono: false, size: 8.5, color: i === 3 ? 'var(--seal-deep)' : 'var(--ink)' }));
    if (i < 3) {
      const nx = flow[i + 1][1];
      b.push(`<path class="dia-edge strong" d="M ${x + w} 285 H ${nx}"/>`);
      b.push(easePulse(`M ${x + w} 285 H ${nx}`, 0.3 + i * 0.4, 1.1));
      b.push(arrowHead(nx, 285, 1, 0));
    }
  });
  b.push(callout(36, 314, 648, 'XID 码的硬件语义（什么码可恢复、什么码须换卡）归 gpu 11.3 —— 本章只讲 K8S 侧健康上报通道'));

  return scene(720, 354, b, { label: 'GPU 健康三条路：device plugin ListAndWatch 计数级 GA，DRA NVMLDeviceHealthCheck 设备级 alpha，NPD 节点级须 vendor 插件；PodResources 与 ResourceHealthStatus 读侧接口；信号进入 K8S API 后动作归 3.4' }).svg();
}

/* ============================================================
 * 1.1 §8（afterHeading）— 计数 vs 声明：命题 2 见证 + DRA 桥
 * ============================================================ */
function countingVsDra() {
  const UID = 'c1n';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '计数模型的表达力上界：两个语义不同的请求，编码成同一个整数（命题 2）', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：8 卡 2 NUMA 见证
  b.push(gradCard(UID, 'panel', 36, 48, 300, 180, ST.sand));
  b.push(cap(52, 68, '见证节点：8 卡分挂两个 NUMA（每 socket 4 卡）', { size: 9, color: 'var(--ink-faint)' }));
  for (let r = 0; r < 2; r++) {
    b.push(cap(52, 96 + r * 66, `NUMA ${r}`, { mono: true, size: 8.5 }));
    for (let c = 0; c < 4; c++) {
      const x = 104 + c * 56, y = 82 + r * 66;
      const same = r === 0 && c < 2, cross = (r === 0 && c === 0) || (r === 1 && c === 0);
      b.push(`<rect x="${x}" y="${y}" width="48" height="34" rx="6" fill="${same ? '#ecf2ec' : 'var(--paper-raised)'}" stroke="${same ? ST.ok : '#c6c0af'}" stroke-width="1.1"/>`);
      b.push(cap(x + 24, y + 21, `GPU${r * 4 + c}`, { mono: true, size: 8.5, anchor: 'middle' }));
      if (cross) b.push(`<rect x="${x - 2.5}" y="${y - 2.5}" width="53" height="39" rx="8" fill="none" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="4 3"/>`);
    }
  }
  b.push(cap(52, 214, '绿底 = 同 NUMA 两卡（满足 B）；朱砂虚框 = 跨 NUMA 两卡（只满足 A）', { size: 8, color: 'var(--ink-faint)' }));

  // 右：两个请求同一编码
  b.push(duo(UID, 'cool', 368, 48, 316, 76, '请求 A：任意 2 张 GPU', '合法分配含跨 NUMA 组合', 'nvidia.com/gpu: 2', '', { nameSize: 12, subSize: 8.5, rightSize: 10.5 }));
  b.push(duo(UID, 'warm', 368, 140, 316, 76, '请求 B：2 张且同 NUMA', '合法分配集合是 A 的真子集', 'nvidia.com/gpu: 2', '', { nameSize: 12, subSize: 8.5, rightSize: 10.5 }));
  b.push(cap(526, 134, '编码相同 —— scheduler 无从区分', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  b.push(cap(36, 248, '计数不携带设备身份：属性过滤（型号/显存/NUMA/PCIe）、组合约束（GPU-NIC）、共享声明都表达不了', { size: 9.5 }));

  // DRA 面板
  b.push(gradCard(UID, 'deep', 36, 264, 648, 84, ST.cool));
  b.push(cap(52, 284, 'DRA 把约束写进请求（1.3）：结构化请求 + 带属性设备池 + CEL 过滤', { size: 10, weight: '650' }));
  const dra = [['ResourceClaim 结构化请求', 180], ['ResourceSlice 带属性设备池', 190], ['CEL 表达式过滤分配', 160]];
  let dx = 52;
  dra.forEach(([t, w], i) => {
    b.push(`<g class="sig-step" style="--i:${(0.2 + i * 0.15).toFixed(2)}">${chip(dx, 296, w, 26, t, 'var(--paper-raised)', ST.cool, { mono: false, size: 9 })}</g>`);
    dx += w + 16;
  });
  b.push(cap(52, 340, '版本事实：DRA GA 1.34 · 1.35 起常开；NVIDIA dra-driver v0.5.1 与 Operator 双轨归 1.3/1.4', { size: 8.5, color: 'var(--ink-faint)' }));

  b.push(sumbar(36, 360, 648, '向后兼容桥：DRAExtendedResource（GA 1.37）—— DeviceClass 设 extendedResourceName，存量 nvidia.com/gpu 请求由 DRA 后端满足', { size: 9.5 }));

  return scene(720, 400, b, { label: '计数表达力边界命题 2 见证：8 卡两 NUMA，请求 A 任意两张与请求 B 同 NUMA 两张编码都是 nvidia.com/gpu:2，跨 NUMA 组合满足 A 不满足 B；DRA 以 ResourceClaim、ResourceSlice、CEL 把约束写进请求，DRAExtendedResource 桥接存量' }).svg();
}

/* ============================================================
 * 1.2 §7（block 0）— 三策略设备视图：MIG / time-slicing / MPS
 * ============================================================ */
function sharingDeviceViews() {
  const UID = 'c1d';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '同一张 H100（132 SM / 80 GB）三种策略的设备视图 —— 隔离强度与统计复用收益反向', { size: 12, color: 'var(--ink-soft)' }));

  // MIG single 面板：7 GI + 第 8 memory slice 空闲
  b.push(gradCard(UID, 'warm', 36, 48, 212, 214, ST.warm));
  b.push(cap(52, 68, 'MIG single · 7×1g.10gb', { size: 9.5, weight: '650' }));
  for (let k = 0; k < 7; k++) {
    const r = k < 4 ? 0 : 1, c = k < 4 ? k : k - 4;
    const x = 52 + c * 45, y = 78 + r * 46;
    b.push(`<rect x="${x}" y="${y}" width="40" height="40" rx="6" fill="var(--paper-raised)" stroke="${ST.warm}" stroke-width="1.1"/>`);
    b.push(cap(x + 20, y + 16, `GI${k}`, { mono: true, size: 8.5, anchor: 'middle' }));
    b.push(cap(x + 20, y + 31, '10 GB', { mono: true, size: 7.5, anchor: 'middle' }));
  }
  b.push(`<rect x="187" y="124" width="40" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1" stroke-dasharray="4 3"/>`);
  b.push(cap(207, 140, '空闲', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(cap(207, 155, '10 GB', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(cap(52, 192, '每 GI 1/7 SM · 硬件物理分区', { size: 8.5 }));
  b.push(cap(52, 208, 'SM/显存/带宽/错误四重隔离', { size: 8.5 }));
  b.push(cap(52, 228, '搁浅 24 GB/卡 = 30%', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(52, 242, '（7×2 GB 圆整 + 第 8 slice 空闲）', { size: 7.5 }));

  // time-slicing 面板：10 replica 时间交错（sig-cell 依次亮起）
  b.push(gradCard(UID, 'cool', 262, 48, 212, 214, ST.cool));
  b.push(cap(278, 68, 'time-slicing · replicas=10', { size: 9.5, weight: '650' }));
  b.push(`<rect x="278" y="78" width="180" height="84" rx="8" fill="var(--paper-raised)" stroke="${ST.cool}" stroke-width="1"/>`);
  for (let k = 0; k < 10; k++) {
    const r = k < 5 ? 0 : 1, c = k < 5 ? k : k - 5;
    const x = 286 + c * 34, y = 88 + r * 24;
    b.push(`<g class="sig-cell" style="--i:${(k * 0.15).toFixed(2)}"><rect x="${x}" y="${y}" width="30" height="18" rx="4" fill="#e9edf2" stroke="${ST.deep}" stroke-width="1"/>` +
      `<text class="dia-sub dia-mono" x="${x + 15}" y="${y + 13}" text-anchor="middle" font-size="7.5">r${k}</text></g>`);
  }
  b.push(cap(368, 154, '同一算力时间轴交错执行', { size: 8.5, anchor: 'middle' }));
  b.push(cap(278, 192, '零隔离：全显存可见（80 GB）', { size: 8.5 }));
  b.push(cap(278, 208, '同一 fault domain（GPU 级错误共担）', { size: 8 }));
  b.push(cap(278, 228, '统计复用：u_GPU 0.08 → 0.80', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(278, 242, '公平分按进程非按 replica', { size: 7.5 }));

  // MPS 面板：4 client 空间并发 + 配额
  b.push(gradCard(UID, 'sand', 488, 48, 212, 214, ST.sand));
  b.push(cap(504, 68, 'MPS · replicas=4（实验性）', { size: 9.5, weight: '650' }));
  b.push(`<rect x="504" y="78" width="180" height="84" rx="8" fill="var(--paper-raised)" stroke="${ST.sand}" stroke-width="1"/>`);
  for (let k = 0; k < 4; k++) {
    const r = k < 2 ? 0 : 1, c = k % 2;
    const x = 510 + c * 88, y = 84 + r * 40;
    b.push(`<rect x="${x}" y="${y}" width="80" height="34" rx="6" fill="#ecf2ec" stroke="${ST.ok}" stroke-width="1"/>`);
    b.push(cap(x + 40, y + 14, `client${k}`, { mono: true, size: 8.5, anchor: 'middle' }));
    b.push(cap(x + 40, y + 28, '20 GB · 25%', { mono: true, size: 7.5, anchor: 'middle' }));
  }
  b.push(cap(594, 176, '空间并发 · 配额强制', { size: 8.5, anchor: 'middle' }));
  b.push(cap(504, 192, '内存保护有 · 带宽 QoS 无', { size: 8.5 }));
  b.push(cap(504, 208, '错误隔离无（致命错误可波及）', { size: 8 }));
  b.push(cap(504, 228, '与 TS 互斥 · MIG 卡不支持', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(504, 242, 'v0.15.0 起实验性 · 仅全 GPU', { size: 7.5 }));

  b.push(cap(36, 286, '设备视图 = 通告层：MIG single 通告 56（8×7）· TS 通告 80（8×10）· MPS 通告 32（8×4）—— 物理算力不变', { mono: true, size: 9.5 }));
  b.push(cap(36, 304, 'MPS 配额：80/4 = 20 GB/client · 算力 25%；TS 显存项是需求预算非隔离保证（式 5：min(12,10) = 10）', { size: 9.5 }));
  b.push(callout(36, 318, 648, '选型：不可信多租户/延迟 SLO → MIG；可信轻载 → TS；需显存硬上限且无 MIG → MPS/HAMi（§7 三规则）'));

  return scene(720, 358, b, { label: '三种共享策略设备视图：MIG single 七个 GI 各 10 GB 四重隔离但搁浅 24 GB，time-slicing 十个 replica 时间交错零隔离统计复用到 0.80，MPS 四 client 空间并发配额 20 GB 与 25% 无错误隔离' }).svg();
}

/* ============================================================
 * 1.2 §7（afterHeading）— 隔离-利用率权衡：四配置逐格算
 * ============================================================ */
function isolationUtilization() {
  const UID = 'c1e';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '隔离-利用率权衡：示例负载 8 GB 常驻 · 占空比 0.08 —— 四配置逐格算（教学假设）', { size: 12, color: 'var(--ink-soft)' }));
  b.push(cap(196, 64, '密度（replica/节点）', { size: 9.5 }));
  b.push(cap(420, 64, '物理利用率 u_GPU', { size: 9.5 }));
  b.push(cap(684, 64, '隔离 SM/显存/带宽/错误', { size: 8, anchor: 'end' }));

  const rows = [
    ['独占全卡（none）', 8, '8（1×）', 0.08, '0.08', '全/全/全/全', '8×8 = 64/640 GB = 10%', '#c9c4b8', false],
    ['MIG single 7×1g', 56, '56（7×）', 0.08, '0.08', '有/有/有/有', 'SM 侧仍 0.08（占空比保持）· 搁浅 24 GB/卡', '#cbb98d', false],
    ['time-slicing r=10', 80, '80（10×）', 0.80, '0.80', '无/无/无/无', 'Σu_GPU = 0.8 ≤ 1 无争用（命题 2）· 显存无强制', 'var(--seal)', true],
    ['MPS r=4', 32, '32（4×）', 0.32, '0.32', '逻辑/有/无/无', '上限 20 GB · 25% 强制 · 无错误隔离', '#c9c4b8', false],
  ];
  rows.forEach(([name, dens, dlab, u, ulab, iso, note, fill, hot], i) => {
    const y = 84 + i * 54;
    b.push(gradCard(UID, 'panel', 36, y - 8, 648, 48, '#e4dcc8', 8));
    b.push(cap(48, y + 14, name, { size: 10.5, weight: '650' }));
    b.push(`<rect x="196" y="${y + 2}" width="${dens * 2.0}" height="14" rx="3" fill="#c9c4b8"/>`);
    b.push(cap(196 + dens * 2.0 + 8, y + 14, dlab, { mono: true, size: 9 }));
    b.push(`<rect class="sig-bar" style="--i:${(i * 0.4).toFixed(1)}" x="420" y="${y + 2}" width="${Math.max(3, u * 160)}" height="14" rx="3" fill="${fill}"/>`);
    b.push(cap(420 + Math.max(3, u * 160) + 8, y + 14, ulab, { mono: true, size: 9, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: hot ? '650' : undefined }));
    b.push(cap(608, y + 14, iso, { mono: true, size: 8.5 }));
    b.push(cap(196, y + 32, note, { size: 8.5 }));
  });

  // MIG 显存搁浅构成条
  b.push(cap(36, 316, 'MIG 显存/卡：', { size: 9.5 }));
  b.push(cap(296, 298, '7×8 = 56 GB 用（70%）', { size: 8.5, anchor: 'middle' }));
  b.push(cap(447, 298, '搁浅 24（30%）', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(`<rect class="sig-bar" style="--i:1.6" x="196" y="304" width="201.6" height="18" rx="4" fill="#c9c4b8"/>`);
  b.push(`<rect class="sig-bar" style="--i:1.9" x="400.6" y="304" width="86.4" height="18" rx="4" fill="var(--seal)"/>`);
  b.push(cap(196, 338, '7×2 GB profile 圆整 + 10 GB 第 8 slice 空闲；节点级 448/640 = 70%，192 GB 不可用', { size: 8.5 }));

  b.push(cap(36, 362, '① 不可信多租户 / 延迟 SLO 敏感 → MIG：带宽 QoS 与错误隔离是硬需求，30% 显存搁浅是隔离的价格', { size: 9.5 }));
  b.push(cap(36, 380, '② 可信批处理 / 开发机 / 突发轻载 → TS：replicas = min(⌊1/u_GPU⌋, ⌊Mem_gpu/Mem_req⌋) = min(12,10) = 10', { size: 9.5 }));
  b.push(cap(36, 398, '③ 可信进程 · 需显存硬上限 · 卡无 MIG → MPS（实验性自担风险）/ HAMi（软件配额）；要错误隔离回 MIG 或整卡', { size: 9.5 }));

  return scene(720, 414, b, { label: '隔离利用率权衡：独占密度 8 利用率 0.08，MIG 密度 56 利用率 0.08 四重隔离搁浅 30% 显存，time-slicing 密度 80 利用率 0.80 零隔离，MPS 密度 32 利用率 0.32 配额强制；选型三规则' }).svg();
}

/* ============================================================
 * 1.2 §3（afterHeading）— MIG strategy 三值：通告 8 / 56 / 16
 * ============================================================ */
function migStrategyExposure() {
  const UID = 'c1o';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'MIG strategy 决定通告什么：none 8 个全卡 · single 56 个小 GPU · mixed 按 profile 各计各的', { size: 12, color: 'var(--ink-soft)' }));

  // none 列
  b.push(gradCard(UID, 'cool', 36, 48, 204, 190, ST.cool));
  b.push(cap(52, 70, 'none（默认）', { size: 11, weight: '650' }));
  for (let r = 0; r < 2; r++) for (let c = 0; c < 4; c++) {
    b.push(`<rect x="${52 + c * 44}" y="${82 + r * 30}" width="38" height="24" rx="5" fill="var(--paper-raised)" stroke="${ST.cool}" stroke-width="1"/>`);
  }
  b.push(cap(138, 160, '8', { mono: true, size: 24, anchor: 'middle', color: 'var(--ink-soft)', weight: '650' }));
  b.push(cap(52, 184, 'nvidia.com/gpu · 1 计数 = 1 全 GPU', { mono: true, size: 8 }));
  b.push(cap(52, 202, '不切分（或忽略 MIG 设备）', { size: 8.5 }));
  b.push(cap(52, 220, '通告 nvidia.com/gpu: 8', { size: 8.5, color: 'var(--ink-faint)' }));

  // single 列
  b.push(gradCard(UID, 'warm', 258, 48, 204, 190, ST.warm));
  b.push(cap(274, 70, 'single', { size: 11, weight: '650' }));
  for (let k = 0; k < 7; k++) {
    const x = 274 + (k % 4) * 44, y = 82 + Math.floor(k / 4) * 30;
    b.push(`<rect x="${x}" y="${y}" width="38" height="24" rx="5" fill="#f7edde" stroke="${ST.warm}" stroke-width="1"/>`);
    b.push(cap(x + 19, y + 16, `1g`, { mono: true, size: 7.5, anchor: 'middle' }));
  }
  b.push(cap(360, 160, '56', { mono: true, size: 24, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  b.push(cap(274, 184, 'nvidia.com/gpu · 1 计数 = 1 MIG 设备', { mono: true, size: 8 }));
  b.push(cap(274, 202, '所有卡切成相同尺寸（GFD 假设）', { size: 8.5 }));
  b.push(cap(274, 220, '每卡 7×1g.10gb → 8×7 = 56', { size: 8.5, color: 'var(--ink-faint)' }));

  // mixed 列
  b.push(gradCard(UID, 'sand', 480, 48, 204, 190, ST.sand));
  b.push(cap(496, 70, 'mixed', { size: 11, weight: '650' }));
  b.push(chip(496, 82, 84, 24, '4g.40gb ×8', 'var(--paper-raised)', ST.sand, { size: 8 }));
  b.push(chip(496, 112, 84, 24, '3g.40gb ×8', 'var(--paper-raised)', ST.sand, { size: 8 }));
  b.push(cap(582, 160, '16', { mono: true, size: 24, anchor: 'middle', color: 'var(--ink-soft)', weight: '650' }));
  b.push(cap(496, 184, 'nvidia.com/mig-<profile> 独立计数', { mono: true, size: 8 }));
  b.push(cap(496, 202, '允许异构几何：4g + 3g 双实例', { size: 8.5 }));
  b.push(cap(496, 220, 'SM 4+3 = 7/7 · 显存 4+4 = 8/8', { size: 8.5, color: 'var(--ink-faint)' }));

  b.push(cap(36, 260, '请求侧：single 写 nvidia.com/gpu: 1 拿到 1 个 MIG 设备（1.1 式 (1) 的 C_gpu 变为 56）；mixed 按 profile 名请求，各扣各的计数', { size: 9.5 }));
  b.push(cap(36, 278, '边界反例：single 节点上请求 nvidia.com/mig-1g.10gb 不会命中 —— 该资源名只在 mixed 下存在', { size: 9.5, color: 'var(--seal-deep)' }));

  // 几何先于通告
  b.push(cap(36, 304, '部署顺序：几何配置先于资源通告 —— plugin 不创建 MIG 实例，只暴露', { size: 9.5, weight: '650' }));
  const dep = [['MIG Manager / mig-parted 先配几何', 220], ['device plugin 只暴露已存在设备', 210], ['GFD 打标签 count/product/strategy', 200]];
  let dx = 36;
  dep.forEach(([t, w], i) => {
    b.push(chip(dx, 314, w, 28, t, 'var(--paper-raised)', i === 0 ? ST.warm : '#c6c0af', { mono: false, size: 8.5 }));
    if (i < 2) {
      b.push(`<path class="dia-edge strong" d="M ${dx + w} 328 H ${dx + w + 12}"/>`);
      b.push(easePulse(`M ${dx + w} 328 H ${dx + w + 12}`, 0.3 + i * 0.4, 1.0));
      b.push(arrowHead(dx + w + 12, 328, 1, 0));
    }
    dx += w + 12;
  });
  b.push(cap(36, 366, 'per-node 配置：节点标签 nvidia.com/device-plugin.config 指向 ConfigMap 命名配置，标签变更即触发重配置', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 382, b, { label: 'MIG strategy 三值设备暴露：none 通告 8 个全卡，single 每卡 7 个 1g 切片通告 56，mixed 按 4g 与 3g profile 各通告 8 共 16；MIG Manager 先配几何 device plugin 只暴露，GFD 打标签' }).svg();
}

/* ============================================================
 * 1.2 §4（afterHeading）— time-slicing 三个界：守恒 / 无争用 / 上界
 * ============================================================ */
function tsThreeBounds() {
  const UID = 'c1p';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'time-slicing 三个界：总吞吐守恒 · 无争用条件 · replica 上界（示例负载教学假设）', { size: 12.5, color: 'var(--ink-soft)' }));

  // 命题 1：100 req/s 公平分 4 份
  b.push(gradCard(UID, 'warm', 36, 48, 648, 96, ST.warm));
  b.push(cap(52, 70, '命题 1 算力守恒：k 个饱和 replica 分 100 req/s（TP_solo），公平分各 1/k', { size: 10, weight: '650' }));
  for (let i = 0; i < 4; i++) {
    b.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(1)}" x="${150 + i * 103}" y="82" width="100" height="18" rx="3" fill="#e8c9a8"/>`);
    b.push(cap(200 + i * 103, 95, '25', { mono: true, size: 9, anchor: 'middle' }));
  }
  b.push(cap(140, 95, 'k = 4', { mono: true, size: 9.5, anchor: 'end' }));
  b.push(cap(570, 95, '总和 ≤ 100', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  b.push(cap(52, 126, 'k = 10 时各 ≤ 10 —— n_replica 不出现在上界里：通告 80 个计数与物理吞吐无关，超卖只动准入计数', { size: 9 }));

  // 命题 2：占空比之和 vs 供给 1
  b.push(gradCard(UID, 'cool', 36, 160, 648, 110, ST.cool));
  b.push(cap(52, 182, '命题 2 无争用当且仅当 Σu_GPU,i ≤ 1（流体近似：吞吐与分得 GPU 时间成正比）', { size: 10, weight: '650' }));
  b.push(`<line class="dia-edge dash" x1="360" y1="192" x2="360" y2="248"/>`);
  b.push(cap(360, 260, '供给 1 GPU·秒', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  b.push(barRow('10 × 0.08 = 0.8', 250, 196, 0.8 * 110, '#a9bfa9', '', 0.6));
  b.push(cap(368, 207, '≤ 1 无争用 ✓', { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
  b.push(barRow('10 × 0.3 = 3.0', 250, 226, 3.0 * 110, 'var(--seal)', '> 1 必有争用 ✗', 0.9, { valColor: 'var(--seal-deep)', labelColor: 'var(--seal-deep)' }));
  b.push(cap(410, 260, '争用：分 0.1 而需求 0.3 → 吞吐 1/3、时间 3 倍（式 4）', { size: 8.5 }));

  // 命题 3：两约束取 min
  b.push(gradCard(UID, 'sand', 36, 286, 648, 96, ST.sand));
  b.push(cap(52, 308, '命题 3 replica 设计上界 = min(争用项, 显存项)（式 5）', { size: 10, weight: '650' }));
  b.push(barRow('争用项 ⌊1/0.08⌋', 190, 318, 12 * 24, '#c9c4b8', '= 12', 1.2));
  b.push(barRow('显存项 ⌊80/8⌋', 190, 342, 10 * 24, '#cbb98d', '= 10', 1.4));
  b.push(chip(520, 322, 148, 32, 'min(12,10) = 10', '#f8ebe6', ST.rose, { size: 11, color: 'var(--seal-deep)', weight: '650' }));
  b.push(cap(52, 372, 'u = 0.3 时争用项 ⌊1/0.3⌋ = 3，上界降到 3', { size: 8.5, color: 'var(--ink-faint)' }));

  b.push(`<rect x="36" y="398" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  b.push(cap(48, 414, '坑：显存项是需求预算不是隔离保证 —— 每 replica 可见全部 80 GB，超分把邻居推向 OOM', { size: 9, color: 'var(--seal-deep)' }));
  b.push(cap(48, 430, '共享卡同一 fault domain：GPU 级致命错误波及全部 replica；公平分按 CUDA 进程不按 replica', { size: 9, color: 'var(--seal-deep)' }));

  return scene(720, 452, b, { label: 'time-slicing 三个界：命题 1 饱和 k=4 各 25 总和不超过 100 req/s；命题 2 占空比之和 0.8 小于 1 无争用、3.0 大于 1 争用吞吐三分之一；命题 3 上界 min(12,10)=10，显存项是预算非隔离' }).svg();
}

/* ============================================================
 * 1.2 §5（afterHeading）— MPS：空间并发 + 配额强制 + 三条边界
 * ============================================================ */
function mpsQuota() {
  const UID = 'c1q';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'MPS：空间并发 + 配额强制 —— 显存/算力有硬上限，但没有错误隔离', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：4 client 空间并发
  b.push(gradCard(UID, 'sand', 36, 48, 340, 180, ST.sand));
  b.push(cap(52, 68, 'H100 80 GB · replicas=4（control daemon 强制配额）', { size: 9.5, weight: '650' }));
  for (let k = 0; k < 4; k++) {
    const x = 52 + (k % 2) * 160, y = 82 + Math.floor(k / 2) * 56;
    b.push(duo(UID, 'ok', x, y, 150, 48, `client ${k}`, '显存上限 20 GB · 算力 25%', '', '', { nameSize: 11, subSize: 8 }));
  }
  b.push(cap(52, 210, 'kernel 同时占 SM（空间并发），不是时间交错', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：隔离等级
  b.push(gradCard(UID, 'cool', 392, 48, 292, 180, ST.cool));
  b.push(cap(408, 68, '隔离等级（gpu 11.1 Table 3）', { size: 9.5, weight: '650' }));
  const iso = [['内存保护', '有', false], ['带宽 QoS', '无', true], ['错误隔离', '无', true]];
  iso.forEach(([t, v, hot], i) => {
    const y = 84 + i * 34;
    b.push(cap(408, y + 14, t, { size: 10.5 }));
    b.push(chip(600, y, 68, 24, v, hot ? '#f8ebe6' : '#ecf2ec', hot ? ST.rose : ST.ok, { mono: false, size: 10, color: hot ? 'var(--seal-deep)' : 'var(--ink)', weight: '650' }));
  });
  b.push(cap(408, 200, '一个 client 的致命错误仍可能波及共享者', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(408, 216, 'SM 侧是百分比限额，不是物理切片', { size: 8.5, color: 'var(--ink-faint)' }));

  // 三条边界
  b.push(cap(36, 252, '三条边界（README NOTE/WARNING 逐字，v0.20.2）：', { size: 9.5, weight: '650' }));
  const bounds = ['与 time-slicing 互斥（一节点只能其一）', 'MIG 开启的设备不支持 MPS', '仅 nvidia.com/gpu 全 GPU'];
  bounds.forEach((t, i) => {
    b.push(chip(36 + i * 222, 262, 204, 34, t, '#f8ebe6', ST.rose, { mono: false, size: 8.5, color: 'var(--seal-deep)' }));
  });
  b.push(cap(36, 318, '「空间分区」是配额意义的分区（显存/算力上限强制），不是 MIG 意义的物理隔离（性能与错误边界）', { size: 9.5 }));
  b.push(callout(36, 332, 648, '实验性（v0.15.0 起）：生产采用自担版本风险；DRA 轨 MPSSupport 同样 alpha 默认关（1.3），两条轨都未 GA'));

  return scene(720, 372, b, { label: 'MPS 空间共享：四 client 各 20 GB 与 25% 配额由 control daemon 强制；内存保护有、带宽 QoS 无、错误隔离无；与 time-slicing 互斥、MIG 卡不支持、仅全 GPU 三条边界，实验性' }).svg();
}

/* ============================================================
 * 1.3 §2（block 0）— DRA 结构化分配六步：四 kinds + claim.status.allocation
 * ============================================================ */
function draAllocationFlow() {
  const UID = 'c1f';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'DRA 结构化分配六步：分配结果写 claim.status.allocation（scheduler），不是 kubelet 本地 Allocate 响应', { size: 12, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'warm', 36, 48, 180, 52, 'DRA driver', 'DaemonSet · v0.5.1', '', '', { nameSize: 12.5, subSize: 8.5 }));
  b.push(duo(UID, 'cool', 252, 48, 200, 52, 'resourceclaim-controller', 'template → claim', '', '', { nameSize: 10, subSize: 8.5 }));
  b.push(duo(UID, 'rose', 488, 48, 196, 52, 'kube-scheduler', 'CEL 过滤 + 分配', '', '', { nameSize: 12.5, subSize: 8.5 }));

  b.push(duo(UID, 'sand', 36, 150, 648, 52, 'apiserver', 'ResourceSlice / ResourceClaim / DeviceClass / ResourceClaimTemplate', '', '', { nameSize: 12.5, subSize: 9 }));

  b.push(`<path class="dia-edge strong" d="M 126 100 V 150"/>`);
  b.push(easePulse('M 126 100 V 150', 0, 1.1));
  b.push(arrowHead(126, 150, 0, 1));
  b.push(cap(140, 130, '① 发布 ResourceSlice（设备池/属性/容量）', { size: 8.5 }));
  b.push(`<path class="dia-edge strong" d="M 352 100 V 150"/>`);
  b.push(easePulse('M 352 100 V 150', 0.4, 1.1));
  b.push(arrowHead(352, 150, 0, 1));
  b.push(cap(366, 130, '② template → claim（per-Pod 生成）', { size: 8.5 }));
  b.push(`<path class="dia-edge strong" d="M 536 100 V 150"/>`);
  b.push(easePulse('M 536 100 V 150', 0.8, 1.1));
  b.push(arrowHead(536, 150, 0, 1));
  b.push(cap(684, 130, '③ CEL 过滤 → ④ 写 allocation', { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));

  b.push(duo(UID, 'ok', 36, 252, 648, 56, 'kubelet ⇄ driver gRPC', '⑥ NodePrepareResources → CDI 注入设备节点/挂载 → 容器启动；删除时 NodeUnprepareResources 释放', '', '', { nameSize: 12.5, subSize: 9 }));
  b.push(`<path class="dia-edge strong" d="M 360 202 V 252"/>`);
  b.push(easePulse('M 360 202 V 252', 1.3, 1.2));
  b.push(arrowHead(360, 252, 0, 1));
  b.push(cap(374, 232, '⑤ Pod bind（spec.nodeName）', { size: 8.5 }));

  // 四 kinds 分工
  b.push(cap(36, 330, '四 kinds 分工（resource.k8s.io/v1 · GA 1.34、1.35 起常开；GA ≠ 全部子特性 GA）', { size: 9.5 }));
  const kinds = [
    ['warm', 'DeviceClass', 'cluster-scoped · admin/driver'],
    ['cool', 'ResourceSlice', 'driver 发布节点设备池'],
    ['rose', 'ResourceClaim', 'workload 请求 · 可共享引用'],
    ['sand', 'ResourceClaimTemplate', 'per-Pod 自动生成 claim'],
  ];
  kinds.forEach(([g, t, s], i) => {
    const x = 36 + i * 162;
    b.push(gradCard(UID, g, x, 340, 150, 48, ST[g], 8));
    b.push(cap(x + 75, 360, t, { mono: true, size: 9, anchor: 'middle', weight: '650' }));
    b.push(cap(x + 75, 376, s, { size: 7.5, anchor: 'middle' }));
  });

  b.push(cap(36, 412, 'CEL first-fit + pool/slice 名字典序；限额：每 slice ≤64 设备 · 每设备属性值 ≤48 · derived ≤32/request', { mono: true, size: 9.5 }));
  b.push(callout(36, 426, 648, 'DRA 无抢占（高优只能 pending 等设备释放）；pre-scheduled Pod（直写 nodeName）绕过分配 —— claim 无人写 status.allocation'));

  return scene(720, 466, b, { label: 'DRA 分配六步：driver 发布 ResourceSlice，controller 由模板生成 claim，scheduler CEL 过滤并写 claim.status.allocation，Pod bind 后 kubelet 经 NodePrepareResources CDI 注入设备；四 kinds 分工' }).svg();
}

/* ============================================================
 * 1.3 §6（block 1）— IMEX ComputeDomain 五步链（GB200 NVL72）
 * ============================================================ */
function imexComputeDomainChain() {
  const UID = 'c1g';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'IMEX ComputeDomain 五步链：72-GPU NVLink 域「域内可达 + 域外隔离」的 CR 编排（GB200 NVL72）', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['warm', 48, 'ComputeDomain CR', 'resource.nvidia.com/v1beta1 · spec immutable'],
    ['cool', 118, 'per-domain DaemonSet', '每节点一个 nvidia-imex daemon pod'],
    ['sand', 188, 'ComputeDomainClique CR', 'driver namespace · daemon 发布 IP/clique/readiness'],
    ['rose', 258, 'workload Pod claim channel', 'DeviceClass: compute-domain-default-channel.nvidia.com'],
    ['ok', 328, '容器注入', '/dev/nvidia-caps-imex-channels/chan* + /imexd socket'],
  ];
  steps.forEach(([g, y, t, s], i) => {
    b.push(gradCard(UID, g, 36, y, 340, 44, ST[g], 8));
    b.push(cap(52, y + 18, t, { mono: true, size: 11, weight: '650' }));
    b.push(cap(52, y + 34, s, { size: 7.5 }));
    if (i < 4) {
      b.push(`<path class="dia-edge strong" d="M 206 ${y + 44} V ${y + 70}"/>`);
      b.push(easePulse(`M 206 ${y + 44} V ${y + 70}`, i * 0.4, 1.1));
      b.push(arrowHead(206, y + 70, 0, 1));
    }
  });
  const notes = [
    'compute-domain-controller watch',
    'daemon 发布 IP / clique 成员 / readiness',
    'controller 建 per-channel ResourceClaimTemplate',
    'compute-domain-kubelet-plugin NodePrepareResources',
  ];
  notes.forEach((t, i) => b.push(cap(392, 105 + i * 70, t, { size: 8.5 })));
  b.push(cap(392, 352, '域内 MNNVL 可达 + 域外隔离', { size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  b.push(cap(392, 368, '（ephemeral · 生命周期随 workload）', { size: 8.5 }));
  b.push(cap(392, 388, 'CUDA 跨节点显存 export/import', { size: 8.5 }));

  b.push(cap(36, 408, 'CR API group resource.nvidia.com ≠ DRA driver 名 compute-domain.nvidia.com（channel device.driver）≠ gpu.nvidia.com（GPU）', { mono: true, size: 9 }));
  b.push(callout(36, 422, 648, 'numNodes=0 默认不等齐域成员 —— 域完整性归 gang（2.1）/ rendezvous（3.2）；裸机 channel mknod 重启不持久'));

  return scene(720, 462, b, { label: 'IMEX 五步链：ComputeDomain CR 经 controller 建 per-domain DaemonSet，daemon 发布成员成 Clique CR，controller 建 channel claim 模板，workload claim 后经 kubelet plugin 注入 imex channel 设备，域内 MNNVL 可达域外隔离' }).svg();
}

/* ============================================================
 * 1.3 §4（afterHeading）— NUMA 对齐准入不变式：min 计算 + R_slow
 * ============================================================ */
function numaAdmissionAccount() {
  const UID = 'c1h';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'NUMA 对齐准入：BW_H2D = min(64, 40) = 40 GB/s —— single-numa-node 把错配压成 0-1 决策', { size: 12, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'panel', 36, 52, 300, 120, ST.cool));
  b.push(cap(52, 72, 'NUMA node 0（socket 0）', { size: 9, color: 'var(--ink-faint)' }));
  b.push(gradCard(UID, 'panel', 384, 52, 300, 120, ST.cool));
  b.push(cap(400, 72, 'NUMA node 1（socket 1）', { size: 9, color: 'var(--ink-faint)' }));
  b.push(duo(UID, 'warm', 52, 84, 120, 40, 'host DRAM', 'buffer 本地', '', '', { nameSize: 10.5, subSize: 8 }));
  b.push(duo(UID, 'rose', 200, 84, 120, 40, 'GPU（x16）', 'PCIe Gen5 64 GB/s', '', '', { nameSize: 10.5, subSize: 7.5 }));
  b.push(duo(UID, 'rose', 400, 84, 120, 40, 'GPU（x16）', '64 GB/s', '', '', { nameSize: 10.5, subSize: 7.5 }));
  b.push(duo(UID, 'warm', 548, 84, 120, 40, 'host DRAM', 'buffer 错配在此', '', '', { nameSize: 10.5, subSize: 8 }));
  b.push(`<path class="dia-edge strong" d="M 172 104 H 200"/>`);
  b.push(easePulse('M 172 104 H 200', 0, 1.2));
  b.push(arrowHead(200, 104, 1, 0));
  b.push(cap(186, 98, '64', { mono: true, size: 8, anchor: 'middle' }));
  const cross = 'M 608 124 V 152 H 260 V 124';
  b.push(`<path class="dia-edge strong" d="${cross}"/>`);
  b.push(easePulse(cross, 0.6, 2.2));
  b.push(arrowHead(260, 124, 0, -1));
  b.push(cap(434, 148, '跨 socket：多一跳 inter-socket link → min(64, 40) = 40 GB/s', { size: 8.5, anchor: 'middle' }));
  b.push(cap(360, 190, 'inter-socket 有效 40 GB/s（教学假设，见 gpu 7.2）—— 只剩本地的 62.5%', { size: 8.5, anchor: 'middle' }));

  b.push(duo(UID, 'sand', 36, 216, 200, 52, 'r_H2D = 40/64 = 0.625', '跨/本地有效带宽比', '', '', { mono: true, nameSize: 11.5, subSize: 8.5 }));
  b.push(duo(UID, 'rose', 280, 216, 230, 52, 'R_slow(f) = 1 + 0.6f', '式 (2)：全错配后总时间比', '', '', { mono: true, nameSize: 12.5, subSize: 8.5 }));
  b.push(`<path class="dia-edge strong" d="M 236 242 H 280"/>`);
  b.push(easePulse('M 236 242 H 280', 1.0, 1.2));
  b.push(arrowHead(280, 242, 1, 0));
  b.push(cap(540, 234, 'f = 0.25 → 1.15（慢 15%）', { mono: true, size: 9.5 }));
  b.push(cap(540, 252, 'f = 0.5 → 1.3（慢 30%）', { mono: true, size: 9.5 }));

  b.push(cap(36, 294, '算一个传输：10 GB 本地 0.15625 s vs 跨 socket 0.25 s —— 多 93.75 ms（字节数不变，时间 = 字节 ÷ 带宽）', { mono: true, size: 9.5 }));

  b.push(cap(36, 318, 'Topology Manager（stable 1.27）policy 四档 —— CPU/Device/Memory Manager hint 取交集对齐：', { size: 9.5 }));
  const pol = [
    ['sand', 'none', '不对齐（默认）'],
    ['sand', 'best-effort', '尽力 · 仍准入'],
    ['cool', 'restricted', '必须对齐 · 否则拒'],
    ['rose', 'single-numa-node', '全落单 NUMA · 否则拒'],
  ];
  pol.forEach(([g, t, s], i) => {
    const x = 36 + i * 168;
    b.push(gradCard(UID, g, x, 328, 156, 44, ST[g], 8));
    b.push(cap(x + 78, 346, t, { mono: true, size: 10, anchor: 'middle', weight: '650' }));
    b.push(cap(x + 78, 362, s, { size: 8, anchor: 'middle' }));
  });

  b.push(callout(36, 396, 648, 'admission failure 不重调度（已 bind 成功，失败在 kubelet 准入）—— 靠控制环重建 Pod；best-effort 错配是概率事件，监控难归因'));

  return scene(720, 436, b, { label: 'NUMA 准入：本地 H2D 走 PCIe 64 GB/s，buffer 错配到另一 socket 多一跳取 min 得 40；R_slow 等于 1 加 0.6f，f 0.25 慢 15%；Topology Manager 四档 policy 把错配压成准入 0-1 决策' }).svg();
}

/* ============================================================
 * 1.3 §3（afterHeading）— dra-driver v0.5.1 成熟度三档 + 前提矩阵
 * ============================================================ */
function driverMaturity() {
  const UID = 'c1r';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'dra-driver v0.5.1 成熟度三档：GA 默认开 · Beta 启用 · Alpha 默认关（Operator docs 为准）', { size: 12, color: 'var(--ink-soft)' }));

  // 三档卡
  b.push(gradCard(UID, 'ok', 36, 48, 204, 110, ST.ok));
  b.push(cap(52, 70, 'GA', { size: 14, weight: '650' }));
  b.push(cap(52, 92, 'ComputeDomains（默认开可关）', { size: 8.5 }));
  b.push(cap(52, 108, '全 GPU + 静态 MIG（常开）', { size: 8.5 }));
  b.push(cap(52, 130, '静态 = Manager 预配置几何（1.2）', { size: 8, color: 'var(--ink-faint)' }));
  b.push(cap(52, 144, 'DRA 只分配已存在的 slice', { size: 8, color: 'var(--ink-faint)' }));

  b.push(gradCard(UID, 'cool', 258, 48, 204, 110, ST.cool));
  b.push(cap(274, 70, 'Beta / GA enabled', { size: 12, weight: '650' }));
  b.push(cap(274, 92, 'ComputeDomainCliques', { mono: true, size: 8 }));
  b.push(cap(274, 108, 'CrashOnNVLinkFabricErrors', { mono: true, size: 8 }));
  b.push(cap(274, 124, 'IMEXDaemonsWithDNSNames', { mono: true, size: 8 }));
  b.push(cap(274, 144, '两页标注不一致，「默认开」一致', { size: 8, color: 'var(--ink-faint)' }));

  b.push(gradCard(UID, 'rose', 480, 48, 204, 110, ST.rose));
  b.push(cap(496, 70, 'Alpha · 默认关', { size: 12, weight: '650', color: 'var(--seal-deep)' }));
  b.push(cap(496, 92, 'DynamicMIG / MPSSupport', { mono: true, size: 8 }));
  b.push(cap(496, 108, 'TimeSlicingSettings / Passthrough', { mono: true, size: 7.5 }));
  b.push(cap(496, 124, 'NVMLDeviceHealthCheck', { mono: true, size: 8 }));
  b.push(cap(496, 140, 'ConsumableShares / DeviceMetadata', { mono: true, size: 7.5 }));

  // 前提矩阵
  b.push(gradCard(UID, 'panel', 36, 174, 648, 106, ST.warm));
  b.push(cap(52, 194, '前提矩阵（prerequisites.md，v0.5.1 tarball 逐行核实）', { size: 9.5, weight: '650' }));
  b.push(cap(52, 214, 'GPU 分配：K8S ≥v1.34.2 · driver ≥565', { size: 8.5 }));
  b.push(cap(52, 230, 'toolkit ≥1.18.0 · containerd ≥2.0 / CRI-O ≥1.27（默认开）', { size: 8.5 }));
  b.push(cap(52, 246, 'NFD ≥0.18.2 · 数据中心卡', { size: 8.5 }));
  b.push(cap(380, 214, 'ComputeDomains：K8S ≥v1.32（推荐 1.34.2+）', { size: 8.5 }));
  b.push(cap(380, 230, 'driver ≥570.158.01（Operator v25.10.0+ 用 ≥580）', { size: 8.5 }));
  b.push(cap(380, 246, 'GFD ≥0.18.0 产 gpu.clique 标签 · Grace Blackwell MNNVL', { size: 8.5 }));
  b.push(cap(52, 266, 'CDI runtime 必须；1.32/1.33 须手开 gate + API group', { size: 8, color: 'var(--ink-faint)' }));

  b.push(cap(36, 300, 'DynamicMIG（alpha）按 claim 现场建几何：Ampere 切换需 GPU reset → 连带 validator / exporter pod pending（issue #1580）', { size: 9 }));
  b.push(cap(36, 318, 'alpha 项有互斥约束：DynamicMIG × {PassthroughSupport, NVMLDeviceHealthCheck, MPSSupport} 等（feature-gates.md 互斥表）', { size: 9, color: 'var(--ink-faint)' }));
  b.push(callout(36, 332, 648, '坑：repo README 仍写「GPU 分配非官方支持」—— 与同 tag docs site 冲突；README 视为 stale，成熟度以 docs site + Operator docs 为准'));

  return scene(720, 372, b, { label: 'dra-driver v0.5.1 成熟度：ComputeDomains 与全 GPU 静态 MIG 为 GA 默认开，三个 CD gate Beta 与 GA 标注不一致但默认开，DynamicMIG 等七项 alpha 默认关；前提矩阵 K8S、驱动、toolkit、CDI runtime、NFD/GFD 版本与 MNNVL 硬件' }).svg();
}

/* ============================================================
 * 1.3 §5（afterHeading）— matchAttribute 设备配对：见证 + 三属性 + 跨 driver
 * ============================================================ */
function affinityMatch() {
  const UID = 'c1s';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'matchAttribute 把「同 NUMA / 同 PCIe root」写进请求 —— 计数语言做不到的设备配对', { size: 12, color: 'var(--ink-soft)' }));

  // 左：命题 1 见证（2 NUMA × 2 GPU）
  b.push(gradCard(UID, 'panel', 36, 48, 300, 170, ST.sand));
  b.push(cap(52, 68, '命题 1 见证：2 NUMA × 2 GPU，请求 2 GPU', { size: 9, color: 'var(--ink-faint)' }));
  // A：同 NUMA（绿）
  b.push(cap(106, 92, '分配 A：同 NUMA', { size: 8.5, anchor: 'middle', weight: '650' }));
  for (let c = 0; c < 2; c++) {
    b.push(`<rect x="${62 + c * 50}" y="100" width="44" height="30" rx="6" fill="#ecf2ec" stroke="${ST.ok}" stroke-width="1.2"/>`);
    b.push(cap(84 + c * 50, 119, `GPU${c}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  b.push(cap(106, 148, '满足「同 NUMA」✓', { size: 8.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  // B：跨 NUMA（朱砂虚线）
  b.push(cap(246, 92, '分配 B：跨 NUMA', { size: 8.5, anchor: 'middle', weight: '650', color: 'var(--seal-deep)' }));
  b.push(`<rect x="202" y="100" width="44" height="30" rx="6" fill="#f8ebe6" stroke="${ST.rose}" stroke-width="1.2"/>`);
  b.push(cap(224, 119, 'GPU0', { mono: true, size: 8, anchor: 'middle' }));
  b.push(`<rect x="252" y="140" width="44" height="30" rx="6" fill="#f8ebe6" stroke="${ST.rose}" stroke-width="1.2"/>`);
  b.push(cap(274, 159, 'GPU2', { mono: true, size: 8, anchor: 'middle' }));
  b.push(`<path class="dia-edge dash" d="M 224 130 L 274 140"/>`);
  b.push(cap(246, 186, '不满足 ✗', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(cap(52, 206, '两者计数都是 2 —— 请求语言无法区分 A/B', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：claim 约束
  b.push(gradCard(UID, 'cool', 368, 48, 316, 170, ST.cool));
  b.push(cap(384, 68, '一行约束写进 claim（§5 教学 yaml）', { size: 9.5, weight: '650' }));
  b.push(cap(384, 92, 'requests: gpus · count: 2', { mono: true, size: 9 }));
  b.push(cap(384, 110, 'deviceClassName: gpu.nvidia.com', { mono: true, size: 9 }));
  b.push(cap(384, 128, 'constraints:', { mono: true, size: 9 }));
  b.push(`<rect x="380" y="136" width="288" height="22" rx="5" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  b.push(cap(392, 151, 'matchAttribute: resource.kubernetes.io/numaNode', { mono: true, size: 8.5, color: 'var(--seal-deep)', weight: '650' }));
  b.push(cap(384, 178, 'scheduler 在 ④（§2 流程）只产生满足约束的分配', { size: 8.5 }));
  b.push(cap(384, 196, '收益量化即式 (2)：f = 0.25 的作业避免 15% 错配惩罚', { size: 8.5, color: 'var(--ink-faint)' }));

  // 三个标准属性
  b.push(cap(36, 240, '三个标准属性（domain resource.kubernetes.io）：', { size: 9.5, weight: '650' }));
  const attrs = [['numaNode', 'sysfs numa_node · -1 不发布'], ['pciBusID', '扩展 BDF 地址'], ['pcieRoot', 'root complex 标识']];
  attrs.forEach(([t, s], i) => {
    const x = 36 + i * 222;
    b.push(gradCard(UID, 'sand', x, 250, 204, 44, ST.sand, 8));
    b.push(cap(x + 14, 268, t, { mono: true, size: 10.5, weight: '650' }));
    b.push(cap(x + 14, 284, s, { size: 8 }));
  });
  b.push(cap(36, 314, 'matchAttribute：属性类型与值全同（同 NUMA / 同 PCIe root）；distinctAttribute：值互异（跨 NUMA 分布优化内存带宽）', { size: 9 }));

  // GPU-NIC 跨 driver
  b.push(gradCard(UID, 'warm', 36, 328, 648, 62, ST.warm));
  b.push(cap(52, 348, 'GPU-NIC 跨 driver 配对：两 driver 属性名不必相同 —— 同 pcieRoot 共置 = 最低延迟路径', { size: 9.5, weight: '650' }));
  b.push(cap(52, 368, 'DRADerivedAttributes（alpha 1.37，默认关）：CEL 派生虚拟属性 derived/numa —— gpu 发 numa、nic 发 numaNode，派生后对齐', { size: 8.5 }));
  b.push(cap(36, 408, 'device-plugin 时代的对应机制是 Topology Manager hint + GFD 标签 nodeSelector（§4）：表达力止于节点级标签，写不出 per-device 配对', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 422, b, { label: 'matchAttribute 设备配对：2 NUMA 乘 2 GPU 见证分配 A 同 NUMA 满足、B 跨 NUMA 不满足而计数相同；claim 一行 matchAttribute numaNode 写进约束；numaNode、pciBusID、pcieRoot 三标准属性与跨 driver 派生对齐' }).svg();
}

/* ============================================================
 * 1.4 §2（block 0）— 运行时栈两代注入 + 启动路径串行分解
 * ============================================================ */
function runtimeStackBoot() {
  const UID = 'c1i';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '容器运行时栈两代注入 + 启动路径串行分解 —— 热节点的杠杆在镜像不在注入（时长为教学假设）', { size: 12, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'cool', 36, 48, 220, 36, 'kubelet', '', '', '', { nameSize: 12.5 }));
  b.push(duo(UID, 'warm', 36, 112, 220, 44, 'containerd / CRI-O', 'OCI spec 生成/应用环节', '', '', { nameSize: 11.5, subSize: 8 }));
  b.push(duo(UID, 'ok', 36, 208, 220, 44, 'runc → 容器进程', 'CUDA init：设备节点 + 驱动库', '', '', { nameSize: 11.5, subSize: 8 }));
  b.push(`<path class="dia-edge strong" d="M 146 84 V 112"/>`);
  b.push(easePulse('M 146 84 V 112', 0, 1.1));
  b.push(arrowHead(146, 112, 0, 1));
  b.push(cap(158, 102, 'CRI（gRPC）', { size: 8.5 }));
  b.push(`<path class="dia-edge strong" d="M 146 156 V 208"/>`);
  b.push(easePulse('M 146 156 V 208', 1.4, 1.1));
  b.push(arrowHead(146, 208, 0, 1));
  b.push(cap(158, 186, 'OCI runtime spec', { size: 8.5 }));

  // 两代注入面板
  b.push(gradCard(UID, 'panel', 300, 48, 384, 150, ST.sand));
  b.push(cap(316, 68, '两代注入（GPU 注入发生在 OCI spec 环节）', { size: 9, color: 'var(--ink-faint)' }));
  b.push(duo(UID, 'sand', 316, 76, 352, 44, 'legacy：nvidia-container-runtime（OCI prestart hook）', 'NVIDIA_VISIBLE_DEVICES envvar → libnvidia-container → 挂设备/驱动库', '', '', { nameSize: 9.5, subSize: 7.5 }));
  b.push(duo(UID, 'rose', 316, 132, 352, 44, 'CDI：runtime 读 /etc/cdi/ vendor JSON', 'containerEdits 施加 OCI spec（schema 七项）· DRA 强制 CDI', '', '', { nameSize: 10, subSize: 7.5 }));
  b.push(`<path class="dia-edge strong" d="M 256 128 C 280 120, 292 104, 316 98"/>`);
  b.push(easePulse('M 256 128 C 280 120, 292 104, 316 98', 0.3, 1.2));
  b.push(arrowHead(316, 98, 1, 0));
  b.push(`<path class="dia-edge strong" d="M 256 140 C 280 146, 292 150, 316 154"/>`);
  b.push(easePulse('M 256 140 C 280 146, 292 150, 316 154', 0.7, 1.2));
  b.push(arrowHead(316, 154, 1, 0));
  const out = 'M 600 198 V 230 H 256';
  b.push(`<path class="dia-edge strong" d="${out}"/>`);
  b.push(easePulse(out, 1.0, 1.6));
  b.push(arrowHead(256, 230, -1, 0));
  b.push(cap(430, 224, 'OCI spec（edits 已施加）', { size: 8.5, anchor: 'middle' }));

  // 启动路径：热节点（两行统一尺度 7.5 px/s，冷行 83.05 s ≈ 623 px、热行 21.05 s ≈ 158 px）
  b.push(cap(36, 268, '启动路径串行分解（命题 1）：相邻段数据依赖，不可重叠 —— 总时间 = 各段之和（两行同尺度 1 s = 7.5 px；不足 3 px 的段按 3 px 画）', { size: 9.5 }));
  b.push(cap(36, 286, '热节点 t_boot = 0.2 + 20 + 0.05 + 0.3 + 0.5 = 21.05 s', { mono: true, size: 9.5 }));
  const warmSegs = [[0.2, '#c9c4b8'], [20, 'var(--seal)'], [0.05, '#c9c4b8'], [0.3, '#cbb98d'], [0.5, '#8b867a']];
  let wx = 36;
  warmSegs.forEach(([v, fill], i) => {
    const w = Math.max(3, v * 7.5);
    b.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${wx}" y="294" width="${w}" height="18" rx="3" fill="${fill}"/>`);
    wx += w + 3;
  });
  b.push(cap(117, 307, '镜像拉取 20 s ≈ 95.0%', { size: 9.5, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  b.push(cap(36, 328, '杠杆在镜像（预热/模型加载归 5.1/5.2）；inject 仅 0.05 s 毫秒级 OCI 编辑；sched/runtime/start 合计 1 s', { size: 8.5 }));

  // 冷节点（同尺度 7.5 px/s：60→450、2→15、21.05→157.9）
  b.push(cap(36, 350, '冷节点 = 60（driver）+ 2（advertise）+ 21.05 = 83.05 s', { mono: true, size: 9.5 }));
  b.push(`<rect class="sig-bar" style="--i:0.8" x="36" y="358" width="450" height="18" rx="3" fill="#cbb98d"/>`);
  b.push(cap(261, 371, 'driver 容器加载 + 内核模块初始化 60 s（仅冷节点）', { size: 8.5, anchor: 'middle' }));
  b.push(`<rect class="sig-bar" style="--i:1.0" x="489" y="358" width="15" height="18" rx="3" fill="#c9c4b8"/>`);
  b.push(`<rect class="sig-bar" style="--i:1.2" x="507" y="358" width="157.9" height="18" rx="3" fill="#8b867a"/>`);
  b.push(cap(496.5, 390, 'advertise 2 s', { size: 8, anchor: 'middle' }));
  b.push(cap(586, 390, '热路径 21.05 s', { size: 8.5, anchor: 'middle' }));

  b.push(cap(36, 412, 'DRA 轨把 advertise 段换成 ResourceSlice 发布（串行结构相同）；版本门槛两档：containerd ≥1.7 CDI-capable / ≥2.0 默认启用', { size: 9 }));
  b.push(callout(36, 424, 648, 'CDI 模式 nvidia runtime 不得为 default —— DCGM exporter 等 utility pod 同样经 RuntimeClass nvidia 显式选择'));

  return scene(720, 464, b, { label: '运行时栈：kubelet 经 CRI 到 containerd，legacy OCI hook 或 CDI vendor JSON 两代注入后经 runc 起容器；启动分解热节点 21.05 秒镜像拉取占 95%，冷节点加驱动 60 秒与通告 2 秒得 83.05 秒' }).svg();
}

/* ============================================================
 * 1.4 §4（block 1）— 组件依赖 DAG：升级顺序 = 拓扑序（σ 见证）
 * ============================================================ */
function componentDependencyDag() {
  const UID = 'c1j';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '组件依赖 DAG：升级顺序 = 拓扑序（命题 2）—— 边 A→B = B 消费 A 的接口/输出', { size: 12, color: 'var(--ink-soft)' }));
  b.push(cap(36, 72, '14 组件一切容器化', { size: 9.5, weight: '650' }));
  b.push(cap(36, 88, '（含 driver）—— 标准 OS', { size: 8.5 }));
  b.push(cap(36, 104, '镜像 + 容器换组件', { size: 8.5 }));

  const cards = [
    ['dv', 'rose', 36, 140, 150, 56, 'NVIDIA driver', '内核模块 + 用户态库', 11.5],
    ['tk', 'warm', 250, 48, 160, 44, 'container toolkit', '消费驱动库 · 产 CDI spec', 10.5],
    ['dp', 'warm', 250, 120, 160, 44, 'device-plugin', '消费 NVML/设备节点', 10.5],
    ['dc', 'sand', 250, 192, 160, 44, 'DCGM / nv-hostengine', '消费驱动', 9.5],
    ['mg', 'cool', 250, 264, 160, 44, 'MIG Manager', 'mig-parted · 几何先于分配', 10.5],
    ['gf', 'ok', 250, 336, 160, 44, 'GFD', '消费 NVML 产标签', 11],
    ['nf', 'sand', 36, 336, 150, 44, 'NFD', '节点特征发现（不依赖 driver）', 11],
    ['va', 'ok', 470, 120, 170, 44, 'validator', '消费分配结果做验证', 10.5],
    ['ex', 'sand', 470, 192, 170, 44, 'dcgm-exporter', '消费 DCGM field', 10.5],
    ['lb', 'cool', 470, 336, 170, 44, '节点标签', 'gpu.* / clique → nodeSelector', 10.5],
  ];
  const P = {};
  cards.forEach(([id, g, x, y, w, h, t, s, ts]) => {
    b.push(duo(UID, g, x, y, w, h, t, s, '', '', { nameSize: ts, subSize: 7.5 }));
    P[id] = { x, y, w, h, cx: x + w / 2, cy: y + h / 2 };
  });

  // 九条组件边（σ 逐边前向）+ GFD→节点标签输出边（虚线，不计入九边）：[from, to, delay, vertical]
  const edges = [
    ['dv', 'tk', 0], ['dv', 'dp', 0.2], ['dv', 'dc', 0.4], ['dv', 'mg', 0.6], ['dv', 'gf', 0.8],
    ['tk', 'dp', 1.0, 'v'], ['dp', 'va', 1.2], ['dc', 'ex', 1.4], ['nf', 'gf', 1.6], ['gf', 'lb', 1.8],
  ];
  edges.forEach(([a, c, delay, vert], i) => {
    const A = P[a], C = P[c];
    let d;
    if (vert === 'v') {
      d = `M ${A.cx} ${A.y + A.h} V ${C.y}`;
      b.push(`<path class="dia-edge strong" d="${d}"/>`);
      b.push(easePulse(d, delay, 1.0));
      b.push(arrowHead(C.cx, C.y, 0, 1));
    } else {
      const ay = A.cy, cy = C.cy;
      d = `M ${A.x + A.w} ${ay} C ${A.x + A.w + 30} ${ay}, ${C.x - 30} ${cy}, ${C.x} ${cy}`;
      b.push(`<path class="dia-edge${a === 'dv' ? ' strong' : (a === 'gf' && c === 'lb' ? ' dash' : '')}" d="${d}"/>`);
      b.push(easePulse(d, delay, 1.2));
      b.push(arrowHead(C.x, cy, 1, 0));
    }
  });

  b.push(cap(440, 350, '输出边', { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  b.push(cap(36, 400, 'σ = (NFD, driver, toolkit, device-plugin, DCGM, MIG Manager, GFD, dcgm-exporter, validator) —— 九条组件边全前向 ⇒ 无环', { mono: true, size: 9 }));
  b.push(callout(36, 414, 648, '反例：device-plugin 先于 driver 升级 → NVML init 失败 → allocatable = 0，GPU Pod 全 pending；驱动重载须先 cordon/drain'));

  return scene(720, 454, b, { label: '组件依赖 DAG：driver 为根消费出 toolkit、device-plugin、DCGM、MIG Manager、GFD，toolkit 先于 device-plugin，DCGM 先于 exporter，NFD 先于 GFD，GFD 产节点标签（输出边）；拓扑序见证 σ 九条组件边全前向' }).svg();
}

/* ============================================================
 * 1.4 §3（afterHeading）— GPU Operator 双轨互斥：GPUCluster vs ClusterPolicy
 * ============================================================ */
function operatorDualTrack() {
  const UID = 'c1k';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'GPU Operator v26.7.3 双轨互斥：同一套节点软件栈的两种分配后端 —— 一集群只能选一个', { size: 12, color: 'var(--ink-soft)' }));
  b.push(`<text class="dia-cap sig-diag" style="--i:0;fill:var(--seal-deep)" x="360" y="46" text-anchor="middle" font-size="9.5" font-weight="650">互斥</text>`);

  b.push(gradCard(UID, 'panel', 36, 56, 316, 196, ST.cool));
  b.push(cap(52, 76, 'ClusterPolicy（device-plugin 轨）', { size: 9.5, weight: '650' }));
  b.push(duo(UID, 'cool', 52, 86, 284, 44, 'k8s-device-plugin', 'nvidia.com/gpu 整数计数（1.1）', '', '', { nameSize: 11.5, subSize: 8.5 }));
  b.push(cap(52, 152, '区分性组件：toolkit / GFD / MIG Manager', { size: 8.5 }));
  b.push(cap(52, 168, 'sandbox device plugin / Kata / KubeVirt / vGPU', { size: 8.5 }));
  b.push(cap(52, 190, '拓扑：Topology Manager hint + 标签', { size: 8.5 }));
  b.push(cap(52, 206, '健康：ListAndWatch unhealthy 上报', { size: 8.5 }));
  b.push(cap(52, 228, 'MIG：Manager 预配置几何 · 无单例名约束', { size: 8.5 }));

  b.push(gradCard(UID, 'panel', 368, 56, 316, 196, ST.warm));
  b.push(cap(384, 76, 'GPUCluster（DRA 轨）', { size: 9.5, weight: '650' }));
  b.push(duo(UID, 'rose', 384, 86, 284, 44, 'DRA driver（gpu/mig/vfio DeviceClass）', '结构化分配 · ComputeDomain API 仅此轨', '', '', { nameSize: 9.5, subSize: 8 }));
  b.push(cap(384, 152, '区分性组件：DRA driver + ComputeDomain', { size: 8.5 }));
  b.push(cap(384, 168, 'controller/kubelet plugin + DRA validator', { size: 8.5 }));
  b.push(cap(384, 190, 'DCGM Exporter 默认开 · standalone DCGM 默认关', { size: 8.5 }));
  b.push(cap(384, 206, '健康：NVMLDeviceHealthCheck alpha → device taint', { size: 8.5 }));
  b.push(cap(384, 228, 'cluster-scoped singleton · 名必须 gpu-cluster', { size: 8.5, color: 'var(--seal-deep)' }));

  b.push(cap(36, 276, '官方逐字："A cluster can have either a GPUCluster or a ClusterPolicy resource, but not both"', { mono: true, size: 9.5 }));
  b.push(duo(UID, 'sand', 36, 292, 648, 48, 'helm upgrade --install gpu-operator nvidia/gpu-operator --version=v26.7.3', '--set clusterPolicy.deployCR=false --set gpuCluster.deployCR=true', '', '', { mono: true, nameSize: 10, subSize: 9, subMono: true }));

  b.push(cap(36, 364, '迁移不是原地混跑：托管 gpu.nvidia.com DeviceClass 默认不设 extendedResourceName 桥（DRAExtendedResource GA 1.37）', { size: 9.5 }));
  b.push(callout(36, 378, 648, 'helm uninstall 时 GPUCluster 因 resource policy 保留不删 —— 切轨/卸载前须显式处理该 CR；驱动升级 = DaemonSet 滚动更新（§4）'));

  return scene(720, 418, b, { label: 'GPU Operator 双轨互斥：ClusterPolicy 轨走 device-plugin 整数计数，GPUCluster 轨走 DRA 结构化分配且 ComputeDomain API 仅此轨、单例名必须 gpu-cluster；helm 两个 deployCR 键切换，uninstall 保留 GPUCluster' }).svg();
}

/* ============================================================
 * 1.4 §5（afterHeading）— field-ID 主键与名漂移 + 基数计算
 * ============================================================ */
function exporterFieldId() {
  const UID = 'c1t';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'field-ID 是稳定主键，名字随版本漂移 —— 硬编码旧名的 dashboard 会静默缺指标', { size: 12, color: 'var(--ink-soft)' }));

  // 左：名漂移对照
  b.push(gradCard(UID, 'panel', 36, 48, 380, 190, ST.warm));
  b.push(cap(52, 68, '4.x 名漂移（核对一律以 ID 为准）', { size: 9.5, weight: '650' }));
  const drift = [
    ['1001', 'GR_ENGINE_ACTIVE', 'GR_ENGINE_UTIL_RATIO'],
    ['251/252', 'FB_FREE / FB_USED', '1626/1627 FB_*_BYTES'],
    ['1603', 'SM_CLOCK', 'SM_CLOCK_HERTZ'],
    ['1611', '156 是 mJ（另一 field）', 'GPU_ENERGY_JOULES_TOTAL（J）'],
  ];
  drift.forEach(([id, old, nw], i) => {
    const y = 80 + i * 36;
    b.push(chip(52, y, 52, 22, id, '#ecf2ec', ST.ok, { size: 8 }));
    b.push(cap(112, y + 10, old, { mono: true, size: 7.5, color: 'var(--seal-deep)' }));
    if (i < 3) b.push(`<line x1="112" y1="${y + 7}" x2="${112 + old.length * 4.5}" y2="${y + 7}" stroke="var(--seal)" stroke-width="0.8" opacity="0.6"/>`);
    b.push(cap(112, y + 22, '→ ' + nw, { mono: true, size: 7.5 }));
  });
  b.push(cap(52, 230, '1611（J）与 156（mJ）是两个不同 field，单位差 1000 倍；251/252 → 1626/1627 是新 ID 非改名', { size: 7.5, color: 'var(--ink-faint)' }));

  // 右：基数计算
  b.push(gradCard(UID, 'cool', 432, 48, 252, 190, ST.cool));
  b.push(cap(448, 68, '基数计算（式 3，教学参照）', { size: 9.5, weight: '650' }));
  b.push(cap(448, 90, 'S = n_GPU × k_fields', { mono: true, size: 9.5 }));
  b.push(cap(448, 108, '800 × 30 = 24000 序列', { mono: true, size: 9.5 }));
  b.push(barRow('field 30', 512, 120, 78, '#9fb0c6', '1600/s', 0.3, { h: 12 }));
  b.push(barRow('field 60', 512, 142, 156, 'var(--seal)', '', 0.6, { h: 12 }));
  b.push(cap(662, 151, '3200/s', { mono: true, size: 9, anchor: 'end', color: 'var(--paper-raised)' }));
  b.push(cap(448, 176, 'rate = S / t_scrape（15 s 抓取）', { mono: true, size: 8.5 }));
  b.push(cap(448, 194, 'field 数翻倍 → 48000 序列（线性）', { size: 8.5 }));
  b.push(cap(448, 212, 'pod/namespace 等 label 维度会再乘', { size: 8.5, color: 'var(--ink-faint)' }));
  b.push(cap(448, 230, '扩大 fleet / 加密采样前先核对 Prometheus 容量', { size: 8, color: 'var(--ink-faint)' }));

  // 采集限制
  b.push(gradCard(UID, 'sand', 36, 254, 648, 72, ST.sand));
  b.push(cap(52, 274, '采集限制（dcgm-docs）：profiling 默认 1 Hz、最小 100 ms；硬件计数器 multiplexing 分组共采', { size: 9.5, weight: '650' }));
  b.push(cap(52, 294, '例组 A.1 = 1002/1003/1004/1007，A.2 = 1006，B.0 = 1005，C.0 = 1009/1010 —— 高频采集会出 0；dcgmi profile -l -i 0 查分组', { size: 8.5 }));
  b.push(cap(52, 312, '须 admin 权限（nv-hostengine superuser）；与 Nsight 冲突须 pause/resume 共存 ——「全 field + 100 ms」不是免费选项', { size: 8.5 }));

  b.push(callout(36, 342, 648, '坑：告警规则硬编码旧 field 名 → 序列静默缺失，误判 GPU 故障；以 field-ID 生成规则，或挂 1.x-compatibility-metrics.csv 过渡'));
  b.push(cap(36, 382, 'exporter 仅导出 metrics，治理需上层（3.4）；须与配对 DCGM 版本运行（4.9.0 ↔ v4.7.0）；默认 5 个 DCP field：1001/1004/1005/1009/1010', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 398, b, { label: 'DCGM exporter field-ID 主键：1001 旧 ACTIVE 改 UTIL_RATIO，251/252 换 1626/1627 新 ID，1603 加单位后缀，1611 焦耳与 156 毫焦差千倍；基数 800 乘 30 得 24000 序列、15 秒抓取 1600  samples/s，翻倍线性；1 Hz 默认与 multiplexing 分组限制' }).svg();
}

/* ============================================================
 * 1.4 §6（afterHeading）— NFD → GFD 标签链 + 健康三路径
 * ============================================================ */
function labelHealth() {
  const UID = 'c1u';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '节点标签链：NFD 发现硬件 → GFD 打 GPU 标签 → nodeSelector 选节点', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'sand', 36, 48, 140, 56, 'NFD', '节点特征发现（不依赖 driver）', '', '', { nameSize: 12, subSize: 7 }));
  b.push(duo(UID, 'warm', 216, 48, 140, 56, 'GFD', '经 NFD 打 GPU 标签', '', '', { nameSize: 12, subSize: 8 }));
  b.push(duo(UID, 'cool', 396, 48, 150, 56, 'gpu.* 标签', 'product/count/memory/clique', '', '', { nameSize: 11.5, subSize: 7.5 }));
  b.push(duo(UID, 'rose', 586, 48, 98, 56, 'nodeSelector', '选节点', '', '', { nameSize: 9.5, subSize: 8 }));
  [[176, 216, 0], [356, 396, 0.4], [546, 586, 0.8]].forEach(([a, c, delay], i) => {
    b.push(`<path class="dia-edge strong" d="M ${a} 76 H ${c}"/>`);
    b.push(easePulse(`M ${a} 76 H ${c}`, delay, 1.1));
    b.push(arrowHead(c, 76, 1, 0));
  });
  b.push(cap(36, 126, '例：nvidia.com/gpu.product=NVIDIA-H100-80GB-HBM3 · clique = ClusterUUID.CliqueID（ComputeDomain 前提，1.3 §6）', { mono: true, size: 8.5 }));
  b.push(cap(36, 144, '版本事实：DRA driver 前提 NFD ≥0.18.2 / GFD ≥0.18.0；device-plugin chart 带 NFD v0.19.0', { size: 8.5, color: 'var(--ink-faint)' }));

  b.push(cap(36, 172, '健康检查三条路径（粒度从节点级到设备级；治理动作全部归 3.4，本节只列入口）：', { size: 9.5, weight: '650' }));
  const lanes = [
    ['warm', 'device-plugin', 'ListAndWatch unhealthy', '设备级 · GA（1.1）', 'allocatable 减', 'ResourceHealthStatus beta 1.36'],
    ['cool', 'DRA driver', 'NVMLDeviceHealthCheck alpha', '设备级 · 默认关', 'device taint：fatal NoSchedule', '从不 NoExecute —— 只挡新分配'],
    ['sand', 'NPD v1.37.0', '上游无原生 GPU 检查', '节点级', '须 vendor custom-plugin 脚本', '只报 Event/NodeCondition 不治'],
  ];
  lanes.forEach(([g, t, s, r, n1, n2], i) => {
    const x = 36 + i * 222;
    b.push(gradCard(UID, g, x, 182, 204, 100, ST[g]));
    b.push(cap(x + 14, 204, t, { size: 11.5, weight: '650' }));
    b.push(cap(x + 190, 204, r.split(' · ')[0], { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
    b.push(cap(x + 14, 222, s, { mono: true, size: 8 }));
    b.push(cap(x + 14, 244, n1, { size: 8.5 }));
    b.push(cap(x + 14, 260, n2, { size: 8, color: i === 1 ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });
  b.push(callout(36, 298, 648, '驱逐须 admin DeviceTaintRule（GA 1.37）或上层编排（3.4）；XID 码语义归 gpu 11.3 —— taint 只挡新分配，不驱逐在跑 Pod'));

  return scene(720, 338, b, { label: 'NFD 经 GFD 打 gpu 标签到 nodeSelector 的标签链，clique 标签是 ComputeDomain 前提；健康三路径 device-plugin GA 计数、DRA alpha device taint 从不 NoExecute、NPD 无原生 GPU 检查须 vendor 插件' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    replacesBlock: 0,
    title: 'device plugin 三步协作：注册 / ListAndWatch 推送 / Allocate 注入指令',
    svg: devicePluginFlow,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    replacesBlock: 1,
    title: 'Allocate 注入两路：envvar（OCI hook）vs cdi-cri（containerEdits 七项）',
    svg: cdiInjectPaths,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    afterHeading: /^## 3\. /,
    title: '整数计数三条规则：0.5/1500m 在 API 校验层被拒，3000m = 3 合法',
    svg: integerSemantics,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    afterHeading: /^## 5\. /,
    title: '节点 GPU 计数：allocatable = 8 − 2 = 6（GPU 无系统预留项）',
    svg: gpuResourceAccount,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    afterHeading: /^## 7\. /,
    title: 'GPU 健康三条路：计数级 / 设备级 / 节点级 —— 信号进入 K8S API 为止',
    svg: healthPaths,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    afterHeading: /^## 8\. /,
    title: '计数 vs 声明：同一整数编码两种语义（命题 2 见证）与 DRA 桥',
    svg: countingVsDra,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/02-gpu-sharing-partitioning-strategies',
    afterHeading: /^## 3\. /,
    title: 'MIG strategy 三值：通告 8 / 56 / 16 —— 几何先于通告',
    svg: migStrategyExposure,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/02-gpu-sharing-partitioning-strategies',
    afterHeading: /^## 4\. /,
    title: 'time-slicing 三个界：吞吐守恒 100 · 无争用 Σu ≤ 1 · 上界 min(12,10) = 10',
    svg: tsThreeBounds,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/02-gpu-sharing-partitioning-strategies',
    afterHeading: /^## 5\. /,
    title: 'MPS 配额边界：20 GB / 25% 强制 · 无错误隔离 · 三条边界',
    svg: mpsQuota,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/02-gpu-sharing-partitioning-strategies',
    replacesBlock: 0,
    title: '三策略设备视图：MIG 四重隔离 / TS 零隔离 / MPS 配额强制',
    svg: sharingDeviceViews,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/02-gpu-sharing-partitioning-strategies',
    afterHeading: /^## 7\. /,
    title: '隔离-利用率权衡：密度 8/56/80/32 × 利用率 0.08/0.08/0.80/0.32',
    svg: isolationUtilization,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/03-dra-topology-aware-allocation',
    replacesBlock: 0,
    title: 'DRA 结构化分配六步：四 kinds + claim.status.allocation',
    svg: draAllocationFlow,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/03-dra-topology-aware-allocation',
    afterHeading: /^## 3\. /,
    title: 'dra-driver v0.5.1 成熟度三档与前提矩阵（README stale 以 docs 为准）',
    svg: driverMaturity,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/03-dra-topology-aware-allocation',
    afterHeading: /^## 4\. /,
    title: 'NUMA 准入不变式：min(64,40) = 40 GB/s × R_slow = 1 + 0.6f',
    svg: numaAdmissionAccount,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/03-dra-topology-aware-allocation',
    afterHeading: /^## 5\. /,
    title: 'matchAttribute 设备配对：同 NUMA 见证 + 三标准属性 + 跨 driver 派生',
    svg: affinityMatch,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/03-dra-topology-aware-allocation',
    replacesBlock: 1,
    title: 'IMEX ComputeDomain 五步链：72-GPU NVLink 域 CR 编排',
    svg: imexComputeDomainChain,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/04-gpu-operator-runtime-stack',
    replacesBlock: 0,
    title: '运行时栈两代注入 + 启动分解：热 21.05 s（拉取 95%）/ 冷 83.05 s',
    svg: runtimeStackBoot,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/04-gpu-operator-runtime-stack',
    afterHeading: /^## 3\. /,
    title: 'GPU Operator 双轨互斥：GPUCluster（DRA）vs ClusterPolicy（计数）',
    svg: operatorDualTrack,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/04-gpu-operator-runtime-stack',
    replacesBlock: 1,
    title: '组件依赖 DAG：升级顺序 = 拓扑序（σ 见证九条组件边全前向）',
    svg: componentDependencyDag,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/04-gpu-operator-runtime-stack',
    afterHeading: /^## 5\. /,
    title: 'field-ID 主键与名漂移：基数 800 × 30 = 24000 序列 / 1600 samples/s',
    svg: exporterFieldId,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/04-gpu-operator-runtime-stack',
    afterHeading: /^## 6\. /,
    title: 'NFD → GFD 标签链 + 健康三路径（taint 从不 NoExecute）',
    svg: labelHealth,
  },
];