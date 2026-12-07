// cluster P9（09-agent-sandbox）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准试点 gpu-p02.mjs（渐变卡+软阴影+双栏扫读+缓动脉冲）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 0.8。kit edge 显式 portFrom 避端口变异穿卡。
// 彩色描边/文字用 inline style（.dia-cap/.dia-edge CSS 会覆盖 presentation attribute）。
// 防御性教学：图只表现隔离边界构成/机制/开销，禁攻击/逃逸示意（威胁模型只读边界与责任划分）。
// 数字与章节同步：warm p50 92ms = kops k8s 1.35.6（cold 42-50s = GKE 1.36.2，跨环境比值仅量级示意）/
// Firecracker 三个来源分离（paper <5MB/125ms/150/s v0.20.0 vs homepage <5MiB vs SPECIFICATION CI-enforced ≤5MiB/≤125ms/8CPU ms/>95%）/
// gVisor systrap 默认 ptrace 弃，双表平台不同不能跨表算比值 / restore 四层条件（FC 定性/SnapStart sub-second optimal/Vera 50ms warm sequential/agent-sandbox 92ms）不能直接归因 FC /
// 9.1 命题 3 精确式 (m_ov−m_runc)/(m_w+m_ov)，密度 10.10%/29.18%（忽略 m_runc 高估 12.74%/36.88%）/
// 9.3 t_boot 46s 冷 T_iter 113.2s（reward 81.5%）vs warm 21.4s，5.3×（跨环境组合教学对比）。
// census（无语言围栏 0 计）：9.1 block0 隔离边界层栈；9.2 block0 温池认领-补货流水线；
//   9.3 block0 code reward 数据流 / block1 agent tool use 数据流。
//   9.1 json/yaml、9.2 yaml 教学配置带语言豁免（管线纸面面板逐字保留）。
// 签名插入：9.1 §3 gVisor 开销 / §4 Kata VM-per-pod / §5 FC 三来源+jailer / §6 密度+K8S 接线；
//           9.2 §2 orchestrator 四 CRD / §3.1 两 regime / §3.2 watch-lag / §4 恢复四层 / §5 break-even / §6 密度双约束 / §7 三层边界 / §8 接线+roadmap；
//           9.3 §2.2 lite 五原语 / §4 三条正交边界 / §5.1 reward 瓶颈 / §5.2 启动摊薄 / §6 选型决策。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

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

// 渐变 defs + 软阴影（视觉语言沿试点 gpu-p02）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 设计化 callout：朱砂坑条 / 灰底要点条
const sealCallout = (x, y, w, lines, h = 26) => {
  const out = [`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`];
  lines.forEach((t, i) => out.push(cap(x + 12, y + 17 + i * 16, t, { size: 10, color: 'var(--seal-deep)' })));
  return out.join('');
};
const noteBar = (x, y, w, t, size = 10) =>
  `<rect x="${x}" y="${y}" width="${w}" height="26" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + 17, t, { size, weight: '650' });

/* ============================================================
 * 9.1 §2（block 0）— 隔离边界层栈：同一 workload 三种边界画法（命题 1）
 * ============================================================ */
function boundaryStack() {
  const UID = 'c9a';
  const body = [];
  body.push(gradDefs(UID, [['wl', '#f7edde', '#f0e1c8'], ['a', '#f8ebe6', '#f1d8cf'], ['b', '#f4f0e3', '#ece4d0'], ['c', '#eef1f4', '#e2e7ec'], ['host', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, '同一份不可信代码，三种隔离边界画法：A 减面不减内核 · B syscall 全经 Sentry · C 只留常量白名单', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'wl', 264, 44, 192, 40, '#cbb98d'));
  body.push(`<text class="dia-title" x="360" y="61" text-anchor="middle" font-size="11">workload（不可信代码）</text>`);
  body.push(`<text class="dia-sub" x="360" y="76" text-anchor="middle" font-size="8.5">模型生成的代码</text>`);

  // 三列渐变卡：左名/右判定双栏扫读
  const cols = [
    [36, 'a', '#cf9d92', 'A 原语组合（runc）',
      ['namespaces — 资源视图（8 类）', 'cgroups v2 — 资源用量', 'seccomp — syscall 白名单', 'capabilities — 特权操作类'],
      'S_allow ⊇ S_app · 224 起步', '仍直达同一个 host 内核', '视图隔离 ≠ 接口隔离', true],
    [256, 'b', '#c6c0af', 'B gVisor（应用内核）',
      ['Sentry — Go 应用内核', 'syscall 全拦截，不直通', 'Gofer 管文件系统、递 fd', 'systrap 默认（ptrace 弃）'],
      'workload host 面 = ∅', '例外：nvproxy GPU ioctl 白名单', '双内核不共享代码', false],
    [476, 'c', '#aebcd2', 'C Kata/FC（VM）',
      ['guest kernel — 完整 syscall 面', 'VM 内 ns/cgroup = 第一层', 'KVM 硬件虚拟化 = 第二层', 'host 只见 VMM 自身接口面'],
      'FC jailer 24+30 · Kata 270', '与 guest 里跑什么无关', 'QEMU 路线 VMM 面 270，宽一个量级', false],
  ];
  cols.forEach(([x, g, stroke, name, rows, verdict, n1, n2, hot]) => {
    body.push(gradCard(UID, g, x, 104, 208, 196, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="128" font-size="12">${name}</text>`);
    rows.forEach((r, i) => body.push(cap(x + 16, 150 + i * 18, r, { size: 9 })));
    body.push(`<rect x="${x + 16}" y="220" width="176" height="30" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
    body.push(cap(x + 104, 239, verdict, { mono: true, size: 8.5, anchor: 'middle', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: '650' }));
    body.push(cap(x + 16, 268, n1, { size: 8.5 }));
    body.push(cap(x + 16, 284, n2, { size: 8.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });

  // workload → 三列（显式点，避端口变异）
  [[312, 140, 0], [360, 360, 0.3], [408, 580, 0.6]].forEach(([fx, tx, dl], i) => {
    body.push(edge([fx, 84], [tx, 104], { pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(tx, 104, 0, 1));
  });
  // 三列 → host 内核
  [[140, '宽面直达', 0.9, true], [360, 'Sentry 自身最小子集', 1.2, false], [580, 'jailer 白名单', 1.5, false]].forEach(([x, lab, dl, hot], i) => {
    body.push(edge([x, 300], [x, 336], { pulse: true, dur: 0.9, delay: dl, uid: UID, eid: `h${i}` }));
    body.push(arrowHead(x, 336, 0, 1));
    body.push(cap(x + 8, 322, lab, { size: 8.5, color: hot ? 'var(--seal-deep)' : undefined }));
  });

  body.push(gradCard(UID, 'host', 36, 336, 648, 44, '#9fb0c6'));
  body.push(`<text class="dia-title" x="52" y="356" font-size="12.5">host Linux 内核（单体内核）</text>`);
  body.push(`<text class="dia-sub" x="52" y="372" font-size="9">A 宽面直达 · B/C 只见运行时自身面（Sentry 最小子集 / jailer 白名单）</text>`);

  body.push(noteBar(36, 396, 648, '命题 1：224/24 ≈ 9.3×（两数不同源、同单位，量级对照非同机实测）；平凡应用也要 15 个 syscalls', 10));
  body.push(sealCallout(36, 430, 648, ['假设越强（越不依赖单内核无缺陷），开销越大（§3/§5/§6）—— 隔离强度-开销权衡的结构来源']));
  body.push(cap(36, 470, '防御性教学：只读边界有几层、各层共享什么；沙箱不是安全架构的替代品（gVisor 官方列出不保护范围）', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 484, body, { label: '隔离边界层栈：同一不可信代码三种边界画法。A 原语组合 namespaces cgroups seccomp capabilities 减面不减内核，S_allow 包含 S_app 224 起步，仍直达 host 内核；B gVisor Sentry Go 应用内核 syscall 全拦截，Gofer 管文件系统，systrap 默认，workload host 面空集，例外 nvproxy GPU ioctl 白名单，双内核不共享代码；C Kata FC guest kernel 完整 syscall 面，VM 内 ns cgroup 第一层 KVM 第二层，FC host 面等于 jailer 常量 24 syscalls 加 30 ioctls，与 guest 解耦，Kata QEMU 路线 270 宽一个量级；命题 1 224 除 24 约 9.3 倍量级对照；假设越强开销越大' }).svg();
}

/* ============================================================
 * 9.1 §3（afterHeading）— gVisor 开销三项分解（命题 2）+ 双表分开读
 * ============================================================ */
function gvisorOverhead() {
  const UID = 'c9b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['wl', '#f7edde', '#f0e1c8'], ['plat', '#eef1f4', '#e2e7ec'], ['sen', '#ecf2ec', '#dfe9df'], ['hk', '#e9edf2', '#d9e1ea'], ['panel', '#fbf7ef', '#f4ecdd'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'gVisor 开销三项：启动 + 常驻内存 + syscall 拦截；CPU 指令直接在硬件执行，没有第四项', { size: 12, color: 'var(--ink-soft)' }));

  const wl = node({ id: 'wl', x: 36, y: 48, w: 130, h: 48, role: 'attn', title: 'workload', sub: 'syscall / CPU 指令', titleSize: 10.5, subSize: 8 });
  const plat = node({ id: 'plat', x: 206, y: 48, w: 180, h: 48, role: 'proj', title: 'platform：systrap（默认）', sub: 'TRAP→SIGSYS→共享内存通知', titleSize: 10, subSize: 7.5 });
  const sen = node({ id: 'sen', x: 426, y: 48, w: 130, h: 48, role: 'norm', title: 'Sentry', sub: 'Go 实现内核语义', titleSize: 10.5, subSize: 8 });
  const hk = node({ id: 'hk', x: 596, y: 48, w: 88, h: 48, role: 'data', title: 'host 内核', sub: '最小子集', titleSize: 10, subSize: 8 });
  nodes.push(wl, plat, sen, hk); body.push(wl.svg, plat.svg, sen.svg, hk.svg);
  [[wl, plat, 0], [plat, sen, 0.3], [sen, hk, 0.6]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  // CPU 指令旁路：不经 Sentry、也不进 host 内核——虚线终点挂独立「CPU 硬件」小卡（零开销）
  body.push(gradCard(UID, 'plat', 560, 112, 124, 26, '#aebcd2', 6));
  body.push(cap(622, 129, 'CPU 硬件（本机直接执行）', { size: 8.5, anchor: 'middle' }));
  const bypass = 'M101 96 V125 H560';
  body.push(`<path class="dia-edge dash" d="${bypass}"/>`);
  body.push(arrowHead(560, 125, 1, 0));
  body.push(cap(370, 148, 'CPU 指令直接在硬件执行：不模拟、零额外开销（官方逐字 "no runtime cost imposed for CPU operations"）', { size: 9, anchor: 'middle' }));

  // 左上：运行时项 + 频率网格（设计化小表）
  body.push(gradCard(UID, 'panel', 36, 154, 316, 158, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="176" font-size="10.5">运行时项（式 2）：η_ov = f_s·Δt·10⁻⁹</text>`);
  body.push(`<rect x="52" y="186" width="284" height="24" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(60, 202, '50000 次/s × 778 ns = 3.89% 墙钟', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  [['f_s（次/s）', 52], ['ptrace', 130], ['systrap', 196], ['opt', 262]].forEach(([t, x]) => body.push(cap(x, 228, t, { size: 8.5, color: 'var(--ink-faint)' })));
  [['10k', '15.16%', '2.14%', '0.78%', false], ['50k', '75.81%', '10.69%', '3.89%', false], ['100k', '151.61%†', '21.37%', '7.78%', true]].forEach(([a, b, c, d, hot], i) => {
    const y = 244 + i * 16;
    body.push(cap(52, y, a, { mono: true, size: 8.5 }));
    body.push(cap(130, y, b, { mono: true, size: 8.5, color: hot ? 'var(--seal-deep)' : undefined }));
    body.push(cap(196, y, c, { mono: true, size: 8.5 }));
    body.push(cap(262, y, d, { mono: true, size: 8.5 }));
  });
  body.push(cap(52, 296, '† 超过 100% 撑不住：tight-loop 上限 ≈ 64.9k 次/s', { size: 8, color: 'var(--ink-faint)' }));

  // 右上：双表分开读
  body.push(gradCard(UID, 'panel', 368, 154, 316, 158, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="176" font-size="10.5">两张表分开读：平台不同，不能跨表算比值</text>`);
  body.push(cap(384, 196, 'perf CSV（n1-standard-4 / 4.19，ptrace 时代）：', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 212, 'runc 1939 / ptrace 38219 / kvm 763 ns', { mono: true, size: 9 }));
  body.push(cap(384, 232, 'systrap blog（n2-standard-4 / debian-11）：', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 248, 'native 239 / ptrace 15400', { mono: true, size: 9 }));
  body.push(cap(384, 264, 'systrap 2376 / opt 1017 ns（getpid）', { mono: true, size: 9 }));
  body.push(cap(384, 290, '表内比值 64.4× / 9.9× / 4.3×；不能 38219÷239', { size: 8.5, color: 'var(--seal-deep)' }));

  // 左下：常驻内存 + 启动非主项
  body.push(gradCard(UID, 'panel', 36, 326, 316, 116, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="348" font-size="10.5">常驻内存（式 3，density.csv ptrace 时代）</text>`);
  body.push(cap(52, 366, '23695032.32 − 4092149.76 B', { mono: true, size: 9 }));
  body.push(cap(52, 382, '= 19602882.56 B ≈ 18.7 MiB（Sentry 固定）', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 402, '启动非主项：runc 1193 vs runsc 1144 ms', { size: 8.5 }));
  body.push(cap(52, 418, '（Docker 主导）；redis ~1GB 占比摊薄到 2.0%', { size: 8.5 }));

  // 右下：workload 结构（生长条，比例显式标注）
  body.push(gradCard(UID, 'panel', 368, 326, 316, 116, '#a9bfa9'));
  body.push(`<text class="dia-title" x="384" y="348" font-size="10.5">开销由 syscall 频率定（systrap/native）</text>`);
  [['编译 ABSL', 1.53, 0], ['Redis SET', 1.43, 0.15], ['Tensorflow', 1.16, 0.3], ['ffmpeg', 1.06, 0.45]].forEach(([name, v, di], i) => {
    const y = 364 + i * 18;
    body.push(cap(384, y, name, { size: 9 }));
    body.push(`<rect class="sig-bar" style="--i:${di}" x="448" y="${y - 9}" width="${(v * 120).toFixed(0)}" height="12" rx="3" fill="${i < 2 ? 'url(#c9b-warm)' : '#c9c4b8'}"/>`);
    body.push(cap(448 + v * 120 + 6, y, `${v}×`, { mono: true, size: 8.5, color: i < 2 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(384, 436, '条宽 ∝ 倍率（120 px = 1×）；agent 工具沙箱是主承担者', { size: 8, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 456, 648, ['坑：拿 ptrace 时代的 38219 ns 当现状 —— 高估一个量级；现状引 systrap blog 或自测，两表分引各带平台条件']));
  body.push(cap(36, 498, 'Δt 取表内增量：ptrace 15161 / systrap 2137 / opt 778 ns；getpid 是最便宜的 syscall，真实文件/网络经 Gofer/VFS 更贵 —— 此计算是下界量级', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 512, body, { label: 'gVisor 开销三项分解命题 2：启动加常驻加 f_s 乘 Δt 运行时，CPU 指令直接硬件执行零额外开销无第四项，旁路虚线从 workload 挂到独立 CPU 硬件小卡、不经 Sentry 也不进 host 内核；systrap 默认经 seccomp TRAP SIGSYS 共享内存通知 Sentry；式 2 η_ov 等于 f_s 乘 Δt 乘 10 负 9，50000 乘 778ns 等于 3.89%，频率网格 10k 50k 100k 对应 ptrace 15.16 75.81 151.61 不可持续，systrap-opt 0.78 3.89 7.78；双表分开读 perf CSV n1-standard-4 ptrace 时代 1939 38219 763 vs blog n2-standard-4 native 239 ptrace 15400 systrap 2376 opt 1017，不能跨表算比值；常驻 Sentry 18.7 MiB 启动非主项 Docker 主导；workload 编译 1.53 Redis 1.43 TF 1.16 ffmpeg 1.06 agent 工具沙箱主承担' }).svg();
}

/* ============================================================
 * 9.1 §4（afterHeading）— Kata VM-per-pod 双层边界 + shimv2 进程数
 * ============================================================ */
function kataVmPerPod() {
  const UID = 'c9c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['pod', '#f7edde', '#f0e1c8'], ['shim', '#eef1f4', '#e2e7ec'], ['virt', '#f0f0f4', '#e4e4ec'], ['hyp', '#ecf2ec', '#dfe9df'], ['gk', '#f5efe2', '#ece2cc'], ['panel', '#fbf7ef', '#f4ecdd'], ['warm', '#cbb98d', '#b3a077']]));

  body.push(cap(36, 28, 'Kata VM-per-pod：一个 Pod 一个 VM —— guest 内 ns/cgroup 是第一层，KVM 边界是第二层（不是替代）', { size: 12, color: 'var(--ink-soft)' }));

  const pod = node({ id: 'pod', x: 36, y: 48, w: 128, h: 48, role: 'attn', title: 'Pod（N=3 容器）', sub: 'CRI annotation: sandbox', titleSize: 9.5, subSize: 7 });
  const shim = node({ id: 'shim', x: 194, y: 48, w: 150, h: 48, role: 'proj', title: 'shimv2（1 shim/Pod）', sub: '旧架构 2N+1 = 7 shims', titleSize: 9.5, subSize: 7.5 });
  const virt = node({ id: 'virt', x: 374, y: 48, w: 128, h: 48, role: 'op', title: 'virtcontainers', sub: '核心库', titleSize: 9.5, subSize: 8 });
  const hyp = node({ id: 'hyp', x: 532, y: 48, w: 152, h: 48, role: 'norm', title: 'hypervisor 进程', sub: '独立 cgroup + netns', titleSize: 9.5, subSize: 7.5 });
  nodes.push(pod, shim, virt, hyp); body.push(pod.svg, shim.svg, virt.svg, hyp.svg);
  [[pod, shim, 0], [shim, virt, 0.3], [virt, hyp, 0.6]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  body.push(zone({ x: 36, y: 126, w: 648, h: 176, label: 'VM（第二层边界：KVM 硬件虚拟化）—— Pod 内多容器共享这个 VM' }));
  const gk = node({ id: 'gk', x: 52, y: 162, w: 180, h: 42, role: 'cache', title: 'guest kernel（Linux）', sub: '完整 syscall 面 · 兼容性好', titleSize: 9.5, subSize: 7.5 });
  const agent = node({ id: 'agent', x: 480, y: 162, w: 180, h: 42, role: 'norm', title: 'kata-agent（Rust）', sub: '每 VM 单进程 · ttRPC over VSOCK', titleSize: 9.5, subSize: 7 });
  nodes.push(gk, agent); body.push(gk.svg, agent.svg);
  body.push(edge(hyp, agent, { nodes, portFrom: hyp.bottom, portTo: agent.top, pulse: true, dur: 0.9, delay: 0.9, uid: UID, eid: 'v' }));
  body.push(arrowHead(agent.top[0], agent.top[1], 0, 1));
  [0, 1, 2].forEach((i) => {
    body.push(gradCard(UID, 'gk', 52 + i * 120, 226, 110, 28, '#cbb98d', 6));
    body.push(cap(107 + i * 120, 244, `container ${i + 1}`, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(52, 278, 'guest 内 ns/cgroup = 第一层边界（容器间隔离）', { size: 9 }));
  body.push(cap(480, 226, 'host 可达面 = hypervisor 自身接口面', { size: 8.5 }));
  body.push(cap(480, 242, '（命题 1 C 路线，guest syscall 困在 guest）', { size: 8 }));
  body.push(cap(480, 262, 'GPU/TDX/SEV-SNP 仅 QEMU 路线', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(480, 278, 'kata-qemu-nvidia-gpu-*（FC/CH 无 GPU）', { size: 8 }));

  // 左下：shimv2 进程数对比（生长条）
  body.push(gradCard(UID, 'panel', 36, 316, 316, 96, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="338" font-size="10.5">shimv2 进程数（控制面密度）</text>`);
  body.push(cap(230, 338, '条宽 ∝ 进程数（24 px/个）', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(52, 360, '旧架构', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="110" y="350" width="168" height="14" rx="3" fill="url(#c9c-warm)"/>`);
  body.push(cap(284, 361, '7 shims', { mono: true, size: 8.5 }));
  body.push(cap(52, 384, 'shimv2', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="110" y="374" width="24" height="14" rx="3" fill="var(--ink)"/>`);
  body.push(cap(140, 385, '1 个', { mono: true, size: 8.5 }));
  body.push(cap(52, 404, '节点侧管理开销随 Pod 数线性缩；内存密度见 §6 命题 3', { size: 8.5 }));

  // 右下：hypervisor 能力矩阵
  body.push(gradCard(UID, 'panel', 368, 316, 316, 96, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="338" font-size="10.5">hypervisor 矩阵（能力边界）</text>`);
  body.push(cap(384, 360, 'QEMU（C）：GPU ✓ TDX ✓ SEV-SNP ✓', { mono: true, size: 9 }));
  body.push(cap(384, 378, 'CH/FC/Dragonball/StratoVirt（Rust）：全 ✗', { mono: true, size: 8.5 }));
  body.push(cap(384, 398, '每 runtime 配置绑定单一 hypervisor', { size: 8.5 }));

  body.push(cap(36, 436, '与 gVisor 哲学相反：gVisor 用户态重写内核（不共享 host 代码），Kata 复用完整 guest 内核 —— 选型 = 愿意把信任放在哪层代码上', { size: 9.5 }));
  body.push(cap(36, 456, 'K8S 接线：RuntimeClass（1.12 alpha / containerd 1.2.0）；旧 io.kubernetes.cri.untrusted-workload annotation 已弃用（§6）', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 470, body, { label: 'Kata VM-per-pod 一个 Pod 一个 VM：CRI annotation sandbox 建新 VM，shimv2 one shim per Pod 旧架构 2N+1 等于 7 shims 降到 1，virtcontainers 核心库到 hypervisor 进程独立 cgroup netns；VM 内 guest kernel Linux 完整 syscall 面兼容性好，kata-agent Rust 每 VM 单进程 ttRPC over VSOCK，三容器共享 VM，guest 内 ns cgroup 第一层边界 KVM 第二层不是替代；host 可达面等于 hypervisor 自身接口面命题 1 C 路线；GPU TDX SEV-SNP 仅 QEMU kata-qemu-nvidia-gpu FC CH 无 GPU；与 gVisor 重写内核哲学相反信任放在哪层代码' }).svg();
}
/* ============================================================
 * 9.1 §5（afterHeading）— Firecracker 三个来源 + jailer + 快照安全边界
 * ============================================================ */
function firecrackerCalibers() {
  const UID = 'c9d';
  const body = [];
  body.push(gradDefs(UID, [['p', '#f7edde', '#f0e1c8'], ['h', '#f4f0e3', '#ece4d0'], ['s', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'Firecracker 的数字有三个来源，各量不同对象 —— 每个数字带来源 + 量的对象 + 条件', { size: 12, color: 'var(--ink-soft)' }));

  // 三个来源卡（暖→冷 ramp）
  body.push(gradCard(UID, 'p', 36, 44, 208, 148, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="66" font-size="10.5">paper §1（v0.20.0，2020）</text>`);
  body.push(cap(52, 82, 'm5d.metal · minimal guest kernel', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(52, 104, '<5 MB / <125 ms', { mono: true, size: 11, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 122, '150 microVMs/s/host', { mono: true, size: 9.5 }));
  body.push(cap(52, 142, '每容器整体承诺（含 guest 侧）', { size: 8.5 }));
  body.push(cap(52, 158, '§5.2 实测 VMM ~3 MB', { size: 8.5 }));
  body.push(cap(52, 174, '（CH ~13 / QEMU ~131 MB）', { size: 8 }));

  body.push(gradCard(UID, 'h', 256, 44, 208, 148, '#c6c0af'));
  body.push(`<text class="dia-title" x="272" y="66" font-size="10.5">homepage（营销说法）</text>`);
  body.push(cap(272, 82, '现状 homepage', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(272, 104, '<5 MiB / <125 ms / 150/s', { mono: true, size: 9.5, weight: '650' }));
  body.push(cap(272, 122, '每 VM 开销', { size: 8.5 }));
  body.push(cap(272, 140, '5 emulated devices', { size: 8.5 }));
  body.push(cap(272, 156, 'jailer second line of defense', { size: 8 }));

  body.push(gradCard(UID, 's', 476, 44, 208, 148, '#aebcd2'));
  body.push(`<text class="dia-title" x="492" y="66" font-size="10.5">SPECIFICATION（CI-enforced）</text>`);
  body.push(cap(492, 84, 'VMM threads ≤5 MiB', { mono: true, size: 8.5 }));
  body.push(cap(492, 100, 'InstanceStart→init ≤125 ms', { mono: true, size: 8 }));
  body.push(cap(492, 116, 'VMM 启动 ≤8 CPU ms', { mono: true, size: 8.5 }));
  body.push(cap(492, 132, 'compute-only guest CPU', { size: 8.5 }));
  body.push(cap(492, 148, '>95% bare-metal', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(492, 168, '1 vCPU+128 MiB+FC-tuned kernel', { size: 7.5 }));
  body.push(cap(492, 184, '每 PR/main merge 集成测试强制', { size: 7.5, color: 'var(--ink-faint)' }));

  // design.md 独立来源条（移出 homepage 卡：现状 repo docs，非营销说法）
  body.push(noteBar(36, 198, 648, 'repo design.md（独立 repo docs）：5/core/s 设计速率，36 核例 180/s —— 不能与 150/s/host 换算', 9));

  // 第二行：启动增量 / jailer
  body.push(gradCard(UID, 'panel', 36, 238, 316, 118, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="260" font-size="10.5">启动增量计算（官方增量项加减）</text>`);
  body.push(cap(52, 278, 'minimal 125 → production 150 ms（+25）', { mono: true, size: 8.5 }));
  body.push(cap(52, 292, 'Ubuntu 18.04 发行 kernel +900 → 1025 ms', { mono: true, size: 8.5 }));
  body.push(cap(52, 306, '关 serial 省 ≤70 → 55 ms', { mono: true, size: 8.5 }));
  body.push(cap(52, 320, '静态网络 FC/CH +~20 / QEMU +~35', { mono: true, size: 8.5 }));
  body.push(cap(52, 334, '并发 boot p99 不敏感：50→100 只 +7 ms', { size: 8.5 }));
  body.push(cap(52, 348, '（FC-pre 146→153 ms；kernel 解压 +~40 ms）', { size: 8 }));

  body.push(gradCard(UID, 'panel', 368, 238, 316, 118, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="260" font-size="10.5">jailer 第二道防线（防御性边界构成）</text>`);
  body.push(cap(384, 280, 'chroot + pid/net ns + 丢特权 + seccomp-bpf', { size: 8.5 }));
  body.push(cap(384, 298, '白名单 24 syscalls + 30 ioctls（22 KVM）', { mono: true, size: 8.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 316, 'chroot 仅 binary/tun/cgroup/该 VM 资源', { size: 8 }));
  body.push(cap(384, 334, 'jail 创建延迟随 host mount points 超线性', { size: 8.5 }));
  body.push(cap(384, 348, '（0 mount 2× / 500 mount 10×，10 jails 并行）', { size: 8 }));

  // 第三行：快照唯一性 / egress 责任
  body.push(gradCard(UID, 'panel', 36, 370, 316, 100, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="392" font-size="10.5">快照与唯一性税</text>`);
  body.push(cap(52, 412, 'MAP_PRIVATE + CoW anonymous，按需页加载', { size: 8.5 }));
  body.push(cap(52, 430, '多次 resume 同一快照 = insecure（官方逐字）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 448, 'VMGenID 只 reseed 内核 PRNG；应用层 token/', { size: 8 }));
  body.push(cap(52, 462, '随机数仍复制，唯一性应用层自保（9.2 fork）', { size: 8 }));

  body.push(gradCard(UID, 'panel', 368, 370, 316, 100, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="392" font-size="10.5">egress 责任外置 + 代码面</text>`);
  body.push(cap(384, 412, 'FC 不做网络过滤：guest egress 全 untrusted', { size: 8.5 }));
  body.push(cap(384, 430, 'host-level 过滤是 host 责任（9.2 §7 接）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 448, '~50k 行 Rust（比 QEMU >1.4M 少 96%）', { size: 8.5 }));
  body.push(cap(384, 462, '最小设备模型 = 边界窄 = 可审计面小', { size: 8 }));

  body.push(sealCallout(36, 484, 648, [
    '三个内存数字不是同一个量：<5 MB（整体承诺）≠ ≤5 MiB（VMM threads）≠ ~3 MB（实测 VMM 进程）',
    '150/s/host（paper 实测上限）≠ 5/core/s（设计速率），不能互相换算；125 ms 是 minimal config，production 150 ms',
  ], 42));
  return scene(720, 540, body, { label: 'Firecracker 三个来源分离：paper v0.20.0 2020 m5d.metal 小于 5MB 小于 125ms 150 microVMs 每秒每 host 每容器整体承诺含 guest 侧，§5.2 实测 VMM 约 3MB CH 13 QEMU 131；homepage 营销说法小于 5MiB 125ms 150 每秒 5 emulated devices jailer 第二道防线；repo design.md 独立来源 5 每核每秒 36 核 180 不能与 150 换算；SPECIFICATION CI-enforced VMM threads 小于等于 5MiB InstanceStart 到 init 小于等于 125ms VMM 启动 8 CPU ms compute-only guest CPU 大于 95% bare-metal；启动增量 minimal 125 production 150 Ubuntu kernel 加 900 得 1025 关 serial 省 70 得 55 静态网络 FC/CH 加约 20 QEMU 加约 35 并发 p99 50 到 100 只加 7ms；jailer chroot ns 丢特权 seccomp 24 syscalls 30 ioctls 22 KVM mount points 超线性 2 倍 10 倍；快照 MAP_PRIVATE CoW 多次 resume insecure VMGenID 只 reseed 内核 PRNG 应用层唯一性自保；egress 责任外置 host 50k 行 Rust 最小设备模型' }).svg();
}

/* ============================================================
 * 9.1 §6（afterHeading）— 密度命题 3（精确式）+ K8S PSS/RuntimeClass 接线
 * ============================================================ */
function densityK8sWiring() {
  const UID = 'c9e';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '密度 D = ⌊m_node/(m_w+m_overhead)⌋：隔离层常驻开销越大，单节点塞得越少', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '算例节点 48 核 / 384 GiB（m_node = 393216 MiB）、m_w = 128 MiB（教学设定；条宽 ∝ D，0.16 px/个）', { size: 9 }));
  const rows = [
    ['runc', 64, 477, 'var(--ink)', '2981 · ov 3.9 MiB', undefined, 0],
    ['Firecracker', 94, 473, 'var(--seal)', '2956 · −0.84%', undefined, 0.15],
    ['gVisor', 124, 429, '#cbb98d', '2680 · −10.10%', 'var(--seal-deep)', 0.3],
  ];
  rows.forEach(([name, y, w, fill, lab, col, di]) => {
    body.push(cap(36, y + 14, name, { mono: true, size: 9 }));
    body.push(`<rect class="sig-bar" style="--i:${di}" x="110" y="${y}" width="${w}" height="20" rx="4" fill="${fill}"${fill === 'var(--seal)' ? ' opacity="0.8"' : ''}/>`);
    body.push(cap(118 + w, y + 14, lab, { mono: true, size: 8.5, color: col }));
  });

  body.push(gradCard(UID, 'panel', 36, 162, 316, 112, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="184" font-size="10.5">m_w = 32 MiB：固定开销放大密度代价</text>`);
  body.push(cap(52, 204, 'runc D = 10952 / gVisor D = 7756', { mono: true, size: 9 }));
  body.push(cap(52, 222, '损失放大到 29.18%（下取整结果）', { size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 240, '精确式 (m_ov−m_runc)/(m_w+m_ov)：', { mono: true, size: 8.5 }));
  body.push(cap(52, 256, '连续值 128 MiB 10.08% / 32 MiB 29.18%', { mono: true, size: 8.5 }));
  body.push(cap(52, 270, '忽略 m_runc 高估：12.74%/36.88%（误差恒正）', { size: 8 }));

  body.push(gradCard(UID, 'panel', 368, 162, 316, 112, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="184" font-size="10.5">命题 3 读数</text>`);
  body.push(cap(384, 204, '损失随 m_w 增大单调减（分子正常数、分母增）', { size: 8.5 }));
  body.push(cap(384, 220, '—— 沙箱越小，固定开销的密度代价越大', { size: 8.5 }));
  body.push(cap(384, 240, '128 MiB 三路线密度差 ≤10.1%：隔离的价格', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 256, '主要不在内存密度，而在 syscall 延迟（§3）与启动（§5）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 270, '内存按承诺算：FC demand paging 物理可更低（超卖 >20×/10×）', { size: 7.5 }));

  body.push(gradCard(UID, 'panel', 36, 288, 316, 118, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="310" font-size="10.5">RuntimeClass overhead（stable 1.24）进调度器</text>`);
  body.push(cap(52, 330, 'handler runsc 映射 CRI；不存在 → Pod Failed', { size: 8.5 }));
  body.push(cap(52, 348, 'podFixed memory 20Mi（Sentry 18.7 圆整，教学）', { mono: true, size: 8 }));
  body.push(cap(52, 366, '有效 request = 128 + 20 = 148 Mi', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 384, '不声明 overhead → Sentry 占用无人计入，密度计算失真', { size: 8 }));
  body.push(cap(52, 400, 'scheduling nodeSelector admission 交集 / tolerations 并集', { size: 7.5 }));

  body.push(gradCard(UID, 'panel', 368, 288, 316, 118, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="310" font-size="10.5">PSS 三 profile + PSA（namespace label）</text>`);
  body.push(cap(384, 330, 'Privileged / Baseline / Restricted（cumulative）', { size: 8.5 }));
  body.push(cap(384, 348, 'PSA enforce/audit/warn × 三 level；enforce 只作用 Pod', { size: 8 }));
  body.push(cap(384, 366, 'sandboxed 无统一 profile：放宽由部署方威胁模型定', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 384, 'privileged: true always Unconfined（seccomp 不生效）', { size: 8 }));
  body.push(cap(384, 400, 'Restricted：seccompProfile 必须 + capabilities drop ALL', { size: 7.5 }));

  body.push(cap(36, 428, '舍入注：密度按精确 overhead（3.9026/18.6948 MiB）重算；圆整显示值 3.9/18.7 重算 32 MiB 行得 10953/7755（差 1），128 MiB 行不变（2981/2680）', { size: 8.5 }));
  body.push(cap(36, 450, '与 1.2 GPU 共享 / 7.2 CAT-MBA 权衡同构：硬边界保确定性、代价开销与密度；软边界保开销与密度、代价更宽可达面 —— 旋钮是「边界画在哪层内核」', { size: 9.5 }));
  return scene(720, 466, body, { label: '密度命题 3 加 K8S 接线：D 等于下取整 m_node 除 m_w 加 m_overhead，算例节点 393216 MiB m_w 128，runc 2981 Firecracker 2956 减 0.84% gVisor 2680 减 10.10%；m_w 32 MiB runc 10952 gVisor 7756 损失放大 29.18%；损失精确式 m_ov 减 m_runc 除 m_w 加 m_ov 基线减项不可省，连续值 10.08 与 29.18，忽略 m_runc 高估 12.74 36.88 误差恒正；128 MiB 密度差小于等于 10.1% 隔离价格主项在 syscall 延迟与启动非内存密度；RuntimeClass overhead stable 1.24 podFixed 20Mi 有效 request 128 加 20 等于 148Mi 不声明调度层失真；PSS 三 profile PSA enforce audit warn sandboxed 无统一 profile privileged always Unconfined；舍入注精确 overhead 重算' }).svg();
}

/* ============================================================
 * 9.2 §3（block 0）— 温池认领-补货流水线（Little's law，命题 1）
 * ============================================================ */
function warmPoolPipeline() {
  const UID = 'c9f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '温池认领-补货流水线（steady state）：K_pool = λ·t_boot（Little\'s law）—— 创建延迟是池尺寸的主导因子', { size: 12, color: 'var(--ink-soft)' }));

  const claim = node({ id: 'claim', x: 36, y: 56, w: 120, h: 48, role: 'attn', title: 'claim 到达 λ', sub: '45/s（算例，Poisson）', titleSize: 10, subSize: 7.5 });
  const pool = node({ id: 'pool', x: 216, y: 56, w: 160, h: 48, role: 'cache', title: 'Ready 池 K_pool', sub: 'pre-warmed 副本（controller 调谐）', titleSize: 10, subSize: 7 });
  const used = node({ id: 'used', x: 436, y: 56, w: 130, h: 48, role: 'norm', title: '沙箱在用', sub: '绑定一个 Ready pod', titleSize: 10, subSize: 7.5 });
  const refill = node({ id: 'refill', x: 216, y: 180, w: 160, h: 56, role: 'proj', title: '补货流水线', sub: '创建 t_boot · 在制 = λ×t_boot', titleSize: 10, subSize: 7.5 });
  nodes.push(claim, pool, used, refill); body.push(claim.svg, pool.svg, used.svg, refill.svg);
  body.push(edge(claim, pool, { nodes, portFrom: claim.right, portTo: pool.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(pool.left[0], pool.left[1], 1, 0));
  body.push(edge(pool, used, { nodes, portFrom: pool.right, portTo: used.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(used.left[0], used.left[1], 1, 0));
  body.push(cap(388, 70, '绑定', { size: 8.5 }));
  body.push(edge(pool, refill, { nodes, portFrom: pool.bottom, portTo: refill.top, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(arrowHead(refill.top[0], refill.top[1], 0, 1));
  body.push(cap(306, 146, 'drain 一个 → 触发补货一个', { size: 8.5 }));
  const loop = 'M376 208 H420 V120 H330 V104';
  body.push(`<path class="dia-edge" d="${loop}"/>`);
  body.push(arrowHead(330, 104, 0, -1));
  body.push(easePulse(loop, 0.9, 2.0));
  body.push(cap(428, 146, '回 Ready 池', { size: 8.5 }));

  body.push(gradCard(UID, 'panel', 36, 264, 316, 112, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="286" font-size="10.5">命题 1：K_pool = λ·t_boot（residence 下界）</text>`);
  body.push(cap(52, 306, 'FC paper：8/s × 0.125 s = 1 pooled VM', { mono: true, size: 9 }));
  body.push(cap(52, 324, '算例：45/s × 46 s = 2070 个', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 344, 't_boot 差 368×（125ms microVM vs 46s Pod 冷启动）', { size: 8 }));
  body.push(cap(52, 360, '创建延迟主导池尺寸 —— 快照/预启动要攻的量（§4）', { size: 8 }));

  body.push(gradCard(UID, 'panel', 368, 264, 316, 112, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="286" font-size="10.5">两 regime（§3.1，详见下图）</text>`);
  body.push(cap(384, 306, 'burst：只 drain 不补货，h = min(1, K/B)', { size: 8.5 }));
  body.push(cap(384, 324, '3600/3700 = 97.30%（~300 claims/s）', { mono: true, size: 8.5 }));
  body.push(cap(384, 344, 'sustained：补货须跟上，r_eff×n_pools ≥ λ', { size: 8.5 }));
  body.push(cap(384, 360, '~70-85/s/pool（workqueue + scheduler qps 50）', { mono: true, size: 8 }));

  body.push(cap(36, 398, '条件注：t_boot = 46s 是官方 cold 42-50s p50 中点（GKE 1.36.2，含调度+拉镜像+运行时+ready）；125ms 是 microVM 创建 —— 同公式不同层', { size: 9 }));
  body.push(cap(36, 416, '证明三步：每沙箱在池子系统必经历完整创建 t_boot（W ≥ t_boot）→ Little 恒等式 K = λW → 补货节奏恰好匹配认领（ready 等待 → 0）时取等', { size: 9 }));
  body.push(cap(36, 434, '温池是 first-class CRD（SandboxWarmPool）：尺寸/补货/认领绑定全由 controller 调谐，不是「自己写 Deployment 预启动」的民间方案（§2）', { size: 9 }));
  return scene(720, 452, body, { label: '温池认领补货流水线 steady state：claim 到达 λ 45 每秒绑定 Ready 池 K_pool 一个沙箱在用，drain 一个触发补货一个，补货流水线创建 t_boot 在制等于 λ 乘 t_boot 回 Ready 池；命题 1 K_pool 等于 λ 乘 t_boot，residence 下界 W 大于等于 t_boot，Little 恒等式取等条件 ready 等待趋零；FC paper 8 每秒乘 125ms 等于 1 pooled VM，算例 45 每秒乘 46s 等于 2070，t_boot 差 368 倍创建延迟主导池尺寸；burst 只 drain h 等于 3600 除 3700 等于 97.30%，sustained 70 到 85 每秒每池；t_boot 46s 是 GKE cold 42 到 50s 中点含调度拉镜像，125ms 是 microVM 创建同公式不同层；SandboxWarmPool first-class CRD' }).svg();
}

/* ============================================================
 * 9.2 §2（afterHeading）— agent-sandbox orchestrator 四 CRD + RuntimeClass 委托
 * ============================================================ */
function orchestratorCrds() {
  const UID = 'c9g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'agent-sandbox 是编排器，不是隔离实现：隔离委托 RuntimeClass 指向的运行时 —— 策略与机制分离', { size: 12, color: 'var(--ink-soft)' }));
  body.push(`<rect x="36" y="40" width="648" height="22" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 55, 'README Scope 逐字："It delegates low-level container isolation to secure \'Sandbox Runtimes\' ... (via RuntimeClass)"', { mono: true, size: 8 }));

  const crds = [
    ['sbx', 36, 150, 'Sandbox', 'single stateful pod', '稳定 identity + persistent storage', 'data'],
    ['tpl', 198, 150, 'SandboxTemplate', '可复用模板', 'runtimeClassName/resources 预置', 'proj'],
    ['clm', 360, 150, 'SandboxClaim', '从温池认领', '绑定一个已 Ready 的 warm pod', 'attn'],
    ['wpl', 522, 162, 'SandboxWarmPool', '预启动池（first-class）', 'controller 维护 pre-warmed 副本', 'cache'],
  ];
  crds.forEach(([id, x, w, title, l1, l2, role]) => {
    const n = node({ id, x, y: 76, w, h: 62, role, title, sub: l1, titleSize: 10, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    body.push(cap(x + w / 2, 152, l2, { size: 7.5, anchor: 'middle' }));
  });

  const rc = node({ id: 'rc', x: 198, y: 172, w: 150, h: 44, role: 'op', title: 'RuntimeClass', sub: 'handler 映射 CRI（9.1 §6）', titleSize: 10, subSize: 7.5 });
  const rt = node({ id: 'rt', x: 420, y: 172, w: 190, h: 44, role: 'norm', title: 'gVisor / Kata（9.1）', sub: 'orchestrator 不实现隔离', titleSize: 10, subSize: 7.5 });
  nodes.push(rc, rt); body.push(rc.svg, rt.svg);
  body.push(edge([204, 138], [204, 172], { pulse: true, dur: 0.9, delay: 0.3, uid: UID, eid: 'd' }));
  body.push(arrowHead(204, 172, 0, 1));
  body.push(edge(rc, rt, { nodes, portFrom: rc.right, portTo: rt.left, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'e' }));
  body.push(arrowHead(rt.left[0], rt.left[1], 1, 0));
  body.push(cap(36, 196, '隔离委托链：', { size: 9 }));
  body.push(cap(36, 212, 'Template 预置 runtimeClassName', { size: 8 }));

  body.push(gradCard(UID, 'panel', 36, 240, 316, 104, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="262" font-size="10.5">生命周期四态（core 已有）</text>`);
  body.push(cap(52, 282, '创建（冷启动或 warm adoption）→ 运行', { size: 8.5 }));
  body.push(cap(52, 300, 'pause/resume（state 存 persistent storage）', { size: 8.5 }));
  body.push(cap(52, 318, '销毁（scheduled deletion）', { size: 8.5 }));
  body.push(cap(52, 336, 'Auto Suspend/Resume = Planned（roadmap 非已实现）', { size: 8, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 368, 240, 316, 104, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="262" font-size="10.5">Sandbox Router（optional）+ 防御性校验</text>`);
  body.push(cap(384, 282, 'HTTP 反向代理：gVisor/Kata 下 port-forward 不可用补路', { size: 8 }));
  body.push(cap(384, 300, 'X-Sandbox-ID 校验 + 严格目标格式 <id>.<ns>.svc', { size: 8 }));
  body.push(cap(384, 318, 'Pod-IP 须 IP literal，禁 local/restricted（含 metadata）', { size: 7.5 }));
  body.push(cap(384, 336, 'default authorizer AllowAll caveat：生产建议自定义', { size: 7.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 366, '换隔离强度不改编排代码：只改 SandboxTemplate 的 runtimeClassName；池化/认领也不因运行时不同而变 —— 策略（要几个/何时/给谁）与机制（怎么隔开）分离', { size: 9 }));
  body.push(cap(36, 384, '项目状态：SIG Apps 子项目，controller 1.0.x / API v1beta1（agents.x-k8s.io）；K8S 1.25+（CRD CEL validation），1.29+ recommended', { size: 9 }));
  body.push(cap(36, 402, 'RL 动机官方逐字：High-throughput isolated execution sandboxes for training/evaluation loops（SWE-bench/R2E-Gym/Ray/RLlib）—— 9.3 在此展开', { size: 9 }));
  return scene(720, 420, body, { label: 'agent-sandbox orchestrator 非隔离实现 Scope 逐字委托 Sandbox Runtimes 经 RuntimeClass；四 CRD Sandbox single stateful pod 稳定 identity persistent storage，SandboxTemplate 可复用模板预置 runtimeClassName resources，SandboxClaim 从温池认领绑定 Ready warm pod，SandboxWarmPool 预启动池 first-class controller 调谐；隔离委托链 Template 到 RuntimeClass handler 映射 CRI 到 gVisor Kata；生命周期创建运行 pause resume 销毁四态 core 已有，Auto Suspend Resume 是 Planned 非已实现；Router optional HTTP 反向代理 X-Sandbox-ID 校验 Pod-IP 禁 local restricted AllowAll caveat；换隔离强度只改 runtimeClassName 策略机制分离；controller 1.0.x API v1beta1 K8S 1.25+' }).svg();
}
/* ============================================================
 * 9.2 §3.1（afterHeading）— 两 regime + warm/cold 跨环境条件
 * ============================================================ */
function twoRegimes() {
  const UID = 'c9h';
  const body = [];
  body.push(gradDefs(UID, [['burst', '#f7edde', '#f0e1c8'], ['sust', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '两个速率上限：burst ~300/s（只 drain）vs sustained ~70-85/s/pool（补货受限）—— warm/cold 跨环境，比值仅量级示意', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'burst', 36, 44, 316, 130, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="66" font-size="10.5">Burst warm adoption（只 drain 不补货）</text>`);
  body.push(cap(52, 86, '~300 claims/s per cluster，p90 ≤200 ms', { mono: true, size: 8.5 }));
  body.push(cap(52, 104, '3600 claims / 12s burst → 3700-replica pool', { size: 8.5 }));
  body.push(cap(52, 122, 'h = 3600/3700 = 97.30%，池剩 100', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 140, '限制：etcd 写冲突 + watch 传播', { size: 8.5 }));
  body.push(cap(52, 158, '3600/12 = 300/s 与官方 ~300 claims/s 互证', { size: 8 }));

  body.push(gradCard(UID, 'sust', 368, 44, 316, 130, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="66" font-size="10.5">Sustained（认领 + 并发补货）</text>`);
  body.push(cap(384, 86, '~70-85 sandboxes/s per SandboxWarmPool', { mono: true, size: 8 }));
  body.push(cap(384, 104, '限制：per-pool workqueue 串行 + expectations gate', { size: 8 }));
  body.push(cap(384, 122, '+ kube-scheduler --kube-api-qps=50（~70/s 上限）', { size: 8 }));
  body.push(cap(384, 140, '更高 sustained 吞吐只能分片多池（§3.2）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 158, '坑：把 burst 300/s 当 sustained 容量 → 池迅速 drain', { size: 8 }));

  // warm/cold 对照（条宽比例 + 显式尺度注）
  body.push(gradCard(UID, 'panel', 36, 188, 648, 116, '#c6c0af'));
  body.push(`<text class="dia-title" x="52" y="210" font-size="10.5">warm/cold 对照（跨环境条件注：不同测试环境的官方披露）</text>`);
  body.push(cap(52, 228, 'cold：Pod 冷启动 ~42-50 s p50（GKE 1.36.2，20× e2-standard-16，含调度+拉镜像）', { size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="236" width="400" height="14" rx="3" fill="var(--ink)"/>`);
  body.push(cap(460, 247, '42-50 s', { mono: true, size: 9 }));
  body.push(cap(52, 266, 'warm：adoption p50 92 ms（kops k8s 1.35.6，e2-standard-16 control plane，45/s Poisson、4 pools）', { size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="52" y="274" width="2" height="14" rx="1" fill="var(--seal)"/>`);
  body.push(cap(68, 285, '92 ms（sustained-tuned，p90 182 / p99 376 ms）', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 300, '条宽 ∝ 时间（8 px/s）：cold 50 s → 400 px；warm 92 ms 按同比例不足 1 px，画 2 px 仅为可见', { size: 8, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 318, 648, [
    '加速 42000/92 ≈ 456× 到 50000/92 ≈ 543×：两者跨环境，比值仅量级示意、非严格同环境对比',
    'k8s blog「about a second」条件不同（镜像/集群/是否含调度），不能与 42-50s 横比',
  ], 42));
  body.push(cap(36, 382, '容量规划按 sustained 条件分片多池；burst 条件只用于「预蓄多少池扛突发」（命题 1 的 B_burst 用法）', { size: 9 }));
  body.push(cap(36, 400, '补货约束（watch-lag / 分片 / 失效条件）见 §3.2 下图；etcd ~10KB/object，3700 池 ≈ 37MB，大池分批建', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 416, body, { label: '两 regime：burst warm adoption 只 drain 不补货约 300 claims/s 每 cluster p90 小于等于 200ms，3600 claims 12s 进 3700 池命中率 97.30% 剩 100，限制 etcd 写冲突 watch 传播；sustained 约 70 到 85 每秒每 SandboxWarmPool，per-pool workqueue 串行 expectations gate kube-scheduler qps 50 约 70 上限，更高吞吐分片多池；warm cold 对照 cold 42 到 50s GKE 1.36.2 含调度拉镜像，warm p50 92ms kops k8s 1.35.6 45/s Poisson 4 pools，条宽按 8px/s 比例 warm 不足 1px 画 2px 仅为可见，加速 456 到 543 倍跨环境仅量级示意非严格同环境对比，about a second 不能横比' }).svg();
}

/* ============================================================
 * 9.2 §3.2（afterHeading，新增）— 补货 watch-lag 与分片（式 2）
 * ============================================================ */
function refillWatchLag() {
  const UID = 'c9r';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['set', '#f7edde', '#f0e1c8'], ['lag', '#eef1f4', '#e2e7ec'], ['eff', '#f4f0e3', '#ece4d0'], ['drain', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '补货速率不是设了就有效：watch 滞后把有效补货压到 min(rate,batch)/L（式 2）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(noteBar(36, 42, 648, 'r_eff = min(r_refill, B_batch) / L_watch —— 要维持 λ 须 r_refill ≥ λ·L_watch/n_pools', 10));

  const set = node({ id: 'set', x: 36, y: 84, w: 150, h: 48, role: 'cache', title: '设定补货 100/s', sub: 'r_refill = 100', titleSize: 10, subSize: 8 });
  const lag = node({ id: 'lag', x: 226, y: 84, w: 150, h: 48, role: 'proj', title: 'watch 滞后 15 s', sub: 'L_watch = 15', titleSize: 10, subSize: 8 });
  const eff = node({ id: 'eff', x: 416, y: 84, w: 130, h: 48, role: 'op', title: '有效 6.67/s/pool', sub: '100/15', titleSize: 9.5, subSize: 8 });
  nodes.push(set, lag, eff); body.push(set.svg, lag.svg, eff.svg);
  body.push(gradCard(UID, 'drain', 586, 84, 98, 48, '#a83228'));
  body.push(`<text class="dia-title" x="635" y="104" text-anchor="middle" font-size="10" style="fill:var(--paper-raised)" fill="var(--paper-raised)">池被 drain</text>`);
  body.push(`<text class="dia-sub" x="635" y="120" text-anchor="middle" font-size="7.5" style="fill:var(--paper-raised)" fill="var(--paper-raised)">4 池 26.67 &lt; 45</text>`);
  [[set, lag, 0], [lag, eff, 0.3]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `w${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(edge([546, 108], [586, 108], { pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'w2' }));
  body.push(arrowHead(586, 108, 1, 0));

  // 需求 vs 供给（生长条，8 px 每 个/s）
  body.push(cap(36, 156, '需求 vs 供给（条宽 ∝ 速率，8 px 每 个/s）：', { size: 9.5 }));
  body.push(cap(140, 177, '需求 λ', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="150" y="166" width="360" height="14" rx="3" fill="var(--ink)"/>`);
  body.push(cap(518, 177, '45/s', { mono: true, size: 9 }));
  body.push(cap(140, 199, '4 池供给', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="150" y="188" width="213" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(371, 199, '26.67/s < 45 → 池被 drain', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 36, 216, 316, 104, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="238" font-size="10.5">怎么维持 45/s</text>`);
  body.push(cap(52, 258, 'r_refill ≥ 45×15/4 = 168.75/pool', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 276, '分片 4×450 优于 1×1800', { size: 8.5 }));
  body.push(cap(52, 292, 'concurrent-workers 匹配池数；max-refill-rate 50-100/pool', { size: 8 }));
  body.push(cap(52, 308, 'sustained >~30/s 或 pool >~500-1000 replicas → 分片', { size: 8 }));

  body.push(gradCard(UID, 'panel', 368, 216, 316, 104, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="238" font-size="10.5">两个失效条件</text>`);
  body.push(cap(384, 258, 'claim 设 spec.env/volumeClaimTemplates → 必冷启动', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 274, '（模板化预置进 SandboxTemplate，别在 claim 时改）', { size: 8 }));
  body.push(cap(384, 292, 'write-behind 250ms：conflicts −44%、burst p50 −13%', { size: 8 }));
  body.push(cap(384, 308, '但 sustained p50 +58% —— 调优一个 regime 伤另一个', { size: 8, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 36, 334, 316, 88, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="356" font-size="10.5">etcd 占用</text>`);
  body.push(cap(52, 376, '每 Sandbox ~10 KB（inlined podTemplate + managedFields）', { size: 8 }));
  body.push(cap(52, 392, '3700 池 ≈ 37 MB', { size: 8.5 }));
  body.push(cap(52, 408, 'batch 300 并行 create spike MVCC/watch ring —— 大池分批建', { size: 8 }));

  body.push(gradCard(UID, 'panel', 368, 334, 316, 88, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="356" font-size="10.5">replenish-delay 组合坑（GKE A/B）</text>`);
  body.push(cap(384, 376, '单独中性；组合下一次 transient timeout 致 pool drain', { size: 8 }));
  body.push(cap(384, 392, 'p90 205 s', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 408, '官方逐字："Do not enable this flag unless you can guarantee', { size: 7.5 }));
  body.push(cap(384, 418, 'zero claim creation failures under load."', { size: 7.5 }));

  body.push(cap(36, 444, '对照不限速（unpaced）：300/15 = 20/s/pool —— 即使放开补货限速，watch 滞后也把有效补货压到设定值的几分之一', { size: 9 }));
  return scene(720, 460, body, { label: '补货 watch-lag 式 2：r_eff 等于 min r_refill B_batch 除 L_watch，设定 100 每秒经 watch 滞后 15s 得有效 6.67 每秒每池，4 池合计 26.67 小于需求 45 池被 drain；维持 45 每秒须 r_refill 大于等于 45 乘 15 除 4 等于 168.75 每池，分片 4 乘 450 优于 1 乘 1800，workers 匹配池数；两个失效条件 claim 设 env volumeClaimTemplates 必冷启动须预置进 Template，write-behind 250ms conflicts 减 44% burst p50 减 13% 但 sustained p50 加 58%；etcd 每对象 10KB 3700 池 37MB batch 300 并行 spike 大池分批建；replenish-delay 单独中性组合 transient timeout 致 drain p90 205s 官方逐字警告' }).svg();
}

/* ============================================================
 * 9.2 §4（afterHeading）— 快照恢复分解（式 3）+ 四层条件分离
 * ============================================================ */
function restoreCalibers() {
  const UID = 'c9i';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '快照恢复：把加载移出关键路径 —— t_restore = t_state + t_map + N_crit·t_fault；恢复延迟四层条件分离', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 316, 150, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="66" font-size="10.5">式 (3) 教学代入（参数逐处标注）</text>`);
  body.push(cap(52, 84, 't_state=5ms、t_map=1ms、N_crit=50 页、t_fault=20µs', { mono: true, size: 7.5 }));
  body.push(cap(52, 100, 't_restore = 5 + 1 + 50×0.020 = 7 ms', { mono: true, size: 9 }));
  body.push(cap(52, 116, 't_cold = 125+200+500 = 825 ms（125 为 FC 官方锚）', { mono: true, size: 7.5 }));
  body.push(cap(52, 132, '加速 825/7 ≈ 117.9×（page cache 源）', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="142" width="248" height="12" rx="3" fill="var(--ink)"/>`);
  body.push(cap(306, 152, '825 ms', { mono: true, size: 8 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="52" y="160" width="3" height="12" rx="1" fill="var(--seal)"/>`);
  body.push(cap(61, 170, '7 ms', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 186, '条宽 ∝ 时间（0.3 px/ms）；7 ms 画 3 px 仅为可见', { size: 7.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 368, 44, 316, 150, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="66" font-size="10.5">懒加载：代价摊到执行期，不是消失</text>`);
  body.push(cap(384, 86, 'MAP_PRIVATE + CoW：映射建立 O(1)，与 guest 内存无关', { size: 8 }));
  body.push(cap(384, 104, '128 MiB = 32768 页 × 20µs = 655.36 ms 总页成本', { mono: true, size: 8 }));
  body.push(cap(384, 122, '分散在沙箱整个执行期，不在创建关键路径上', { size: 8.5 }));
  body.push(cap(384, 140, '官方代价：memory file 留存整个 resumed 生命周期', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 158, 'E2B create=resume：userfaultfd lazy pages + CoW rootfs', { size: 8 }));
  body.push(cap(384, 176, '控制面/数据面永不混合；fork ≤100/request 原沙箱继续', { size: 7.5 }));

  // 四层条件表（设计化行卡）
  body.push(gradCard(UID, 'panel', 36, 208, 648, 130, '#c6c0af'));
  body.push(`<text class="dia-title" x="52" y="230" font-size="10.5">恢复延迟四层条件（各量不同对象，逐数带层 + 条件）</text>`);
  const layers = [
    ['Firecracker 本体', '无数字披露', '定性 "very fast snapshot loading times"（repo docs 只有定性锚）'],
    ['AWS Lambda SnapStart', 'sub-second（optimal）', '含 Lambda 平台层（缓存/加密/运行时），非 FC 本体直接 resume'],
    ['E2B × NVIDIA Vera', 'warm start 50 ms', 'Vera bare metal、warm、sequential、低负载（非 fleet-load）'],
    ['agent-sandbox', 'warm p50 92 ms', 'K8S 认领绑定（kops 1.35.6），非 microVM resume'],
  ];
  layers.forEach(([name, num, cal], i) => {
    const y = 252 + i * 22;
    if (i > 0) body.push(`<line x1="52" y1="${y - 15}" x2="668" y2="${y - 15}" stroke="var(--rule-soft)" stroke-width="0.8"/>`);
    body.push(cap(52, y, name, { size: 9 }));
    body.push(cap(210, y, num, { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
    body.push(cap(360, y, cal, { size: 8 }));
  });

  body.push(cap(36, 360, '冷启动对照也要同层：FC 125ms boot（minimal）对 microVM 层；agent-sandbox cold 42-50s（GKE）对 K8S Pod 层 —— 同公式不同层', { size: 9 }));
  body.push(cap(36, 378, 'SnapStart provisioned concurrency double-digit ms 是 warm 常驻对照、非 restore（数字含 Lambda 平台层，optimal 条件必带）', { size: 9 }));
  body.push(cap(36, 396, 'fork 计算：100 个 fork 串行 100×7ms = 0.7s vs 100 次冷启动 82.5s（教学）—— 但唯一性税随之：多次 resume 同一快照 insecure', { size: 9 }));
  body.push(cap(36, 414, 'VMGenID 只 reseed 内核 PRNG；应用层唯一标识/缓存随机数/token 仍复制，须自己重生成（E2B fork「原沙箱继续运行」不豁免这条税）', { size: 9 }));
  body.push(sealCallout(36, 428, 648, ['温池与快照是同一问题的两种解法：温池把创建提前（预启动等认领），快照把创建变短（恢复代替启动）—— t_boot 是共同杠杆']));
  return scene(720, 468, body, { label: '快照恢复分解式 3 t_restore 等于 t_state 加 t_map 加 N_crit 乘 t_fault，教学代入 5ms 1ms 50 页 20µs 得 7ms，冷启动锚 125ms FC 官方加教学 init 200 warm 500 得 825ms，加速 117.9 倍 page cache 源，条宽按 0.3px/ms 比例；懒加载 MAP_PRIVATE CoW 映射 O1 与 guest 内存无关，128MiB 32768 页总成本 655.36ms 摊执行期不在关键路径，memory file 留存全生命周期；E2B create等于resume userfaultfd CoW rootfs 控制数据面永不混合 fork 小于等于 100；恢复延迟四层条件 FC 本体无数字定性 very fast，SnapStart sub-second optimal 含 Lambda 平台层非 FC 本体直接 resume，Vera 50ms warm sequential 低负载非 fleet-load，agent-sandbox 92ms kops 1.35.6 K8S 认领绑定非 microVM resume，不能直接归因 FC；冷启动对照同层 FC 125ms microVM 层 cold 42 到 50s K8S Pod 层；唯一性税应用层 token 随机数须重生成' }).svg();
}

/* ============================================================
 * 9.2 §5（afterHeading）— 温池 break-even 两 regime（命题 2）
 * ============================================================ */
function breakEven() {
  const UID = 'c9j';
  const body = [];
  body.push(gradDefs(UID, [['pipe', '#f7edde', '#f0e1c8'], ['sparse', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '温池 break-even：pipeline P_cold > t_boot·c_idle（λ 消掉）/ sparse λ > c_idle/P_cold —— 边界 1/t_boot 处连续', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(`<rect x="36" y="42" width="648" height="24" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 58, '成本算例（教学货币化）：c_idle = 0.05 USD/vCPU-hour × 0.1 vCPU / 3600 = 1.389×10⁻⁶ USD/s；P_cold = 0.0001 USD；t_boot = 46s', { mono: true, size: 8 }));

  body.push(gradCard(UID, 'pipe', 36, 80, 316, 122, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="102" font-size="10.5">pipeline regime（λ·t_boot ≥ 1）</text>`);
  body.push(cap(52, 122, 'K = λ·t_boot，每 claim 池成本 = t_boot·c_idle', { size: 8.5 }));
  body.push(cap(52, 140, '= 46×1.389×10⁻⁶ = 6.389×10⁻⁵ USD', { mono: true, size: 8.5 }));
  body.push(cap(52, 158, 'P_cold/成本 = 1.565× > 1 → 值得池', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 176, 'λ 消掉：每 claim 比较，与到达率无关（补货跟上）', { size: 8 }));
  body.push(cap(52, 192, '全命中近似 = 收益上界（按平均值算成立）', { size: 8 }));

  body.push(gradCard(UID, 'sparse', 368, 80, 316, 122, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="102" font-size="10.5">sparse regime（λ·t_boot < 1，K=1）</text>`);
  body.push(cap(384, 122, '每 claim 成本 = c_idle/λ（流量越稀摊得越高）', { size: 8.5 }));
  body.push(cap(384, 140, '阈值 λ > c_idle/P_cold = 0.01389/s = 50/h', { mono: true, size: 8.5 }));
  body.push(cap(384, 158, 'λ=18/h < 50/h → 不池，来一个冷启动一个', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 176, 'Poisson 真实命中率 ≈ e^(−λ·t_boot)：18/h ≈ 0.79', { size: 8 }));
  body.push(cap(384, 192, '真实净收益更负，50/h 是乐观下界', { size: 8 }));

  body.push(gradCard(UID, 'panel', 36, 216, 316, 112, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="238" font-size="10.5">regime 边界连续 + 算例代入</text>`);
  body.push(cap(52, 258, '边界 λ = 1/t_boot = 0.02174/s = 78.26/h', { mono: true, size: 8.5 }));
  body.push(cap(52, 276, '边界处两式相等 = t_boot·c_idle（连续）', { size: 8.5 }));
  body.push(cap(52, 294, 'λ=45/s：池成本 10.35 / 避免 16.2 / 净 5.85 USD/h', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 310, 'λ=0.005/s（18/h）：净 −0.0032 USD/h（净负）', { mono: true, size: 8 }));
  body.push(cap(52, 324, '2070 池（45×46），远在 pipeline regime', { size: 8 }));

  body.push(gradCard(UID, 'panel', 368, 216, 316, 112, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="238" font-size="10.5">创建延迟杠杆（microVM 结构贡献）</text>`);
  body.push(cap(384, 258, 't_boot = 125ms（FC）而非 46s：', { size: 8.5 }));
  body.push(cap(384, 276, '每 claim 成本降到 1.736×10⁻⁷ USD', { mono: true, size: 8.5 }));
  body.push(cap(384, 294, '阈值降 368× —— 快启动让温池几乎总是划算', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 310, '命题 1 池尺寸小 + 命题 2 每 claim 成本低，双重红利', { size: 8 }));
  body.push(cap(384, 324, '与 5.2 scale-to-zero 互为镜像：预付闲置 vs 释放闲置', { size: 7.5 }));

  body.push(cap(36, 348, '证明三步：pipeline 每秒净收益 λ(P_cold − t_boot·c_idle)，λ>0 故符号由括号定、λ 消掉；', { size: 9 }));
  body.push(cap(36, 364, 'sparse K=1 净收益 λP_cold − c_idle；边界 λ=1/t_boot 处两式相等、连续', { size: 9 }));
  body.push(sealCallout(36, 378, 648, ['坑：「到达率越高越该池」不是无条件 —— 先判 regime（λ 对 1/t_boot），sparse 用 λ > c_idle/P_cold 判据，别套 pipeline 判据']));
  body.push(cap(36, 422, '条件注：命题 2 按全命中算避免罚（λP_cold），是收益上界；sparse 真实命中率受「补货是否赶在下一个 claim 前完成」影响，真实阈值更高', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 438, body, { label: '温池 break-even 命题 2 两 regime：成本算例 c_idle 1.389e-6 USD/s P_cold 0.0001 t_boot 46s；pipeline λt_boot 大于等于 1 每 claim 池成本 t_boot 乘 c_idle 等于 6.389e-5 USD，P_cold 比成本 1.565 倍值得池，λ 消掉与到达率无关；sparse K等于1 每 claim 成本 c_idle 除 λ，阈值 λ 大于 c_idle 除 P_cold 等于 50/h，18/h 不划算净负 0.0032 USD/h，Poisson 命中率 e 负 λt_boot 约 0.79 真实阈值更高；边界 1/t_boot 等于 78.26/h 两式连续；45/s 池成本 10.35 避免 16.2 净 5.85 USD/h；t_boot 125ms 每 claim 成本 1.736e-7 阈值降 368 倍快启动双重红利；与 5.2 scale-to-zero 互为镜像；全命中近似收益上界' }).svg();
}
/* ============================================================
 * 9.2 §6（afterHeading）— 并发密度双约束（式 5）+ Vera 官方披露
 * ============================================================ */
function densityDual() {
  const UID = 'c9k';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '沙箱并发密度双约束：D = min(o·C_node/v_cpu, m_node/m_sandbox) —— CPU 是紧约束，超卖是主杠杆', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '算例节点 48 核 / 393216 MiB（与 9.1 一致）；官方默认规格（换设定原因：密度计算量官方默认沙箱，非池算例 0.1 vCPU）；条宽 ∝ D（1.1 px/个）', { size: 8.5 }));
  const rows = [
    ['E2B o=1', 64, 26, 'var(--ink)', 'D=24（CPU 48/2；内存 768 non-binding）', 0],
    ['E2B o=10', 92, 264, 'var(--seal)', 'D=min(240,768)=240', 0.15],
    ['FC o=1', 120, 53, 'var(--ink)', 'D=48（CPU 48/1；内存 3072）', 0.3],
    ['FC o=10', 148, 528, 'var(--seal)', 'D=480', 0.45],
  ];
  rows.forEach(([name, y, w, fill, lab, di]) => {
    body.push(cap(36, y + 14, name, { mono: true, size: 9 }));
    body.push(`<rect class="sig-bar" style="--i:${di}" x="110" y="${y}" width="${w}" height="20" rx="4" fill="${fill}"${fill === 'var(--seal)' ? ' opacity="0.8"' : ''}/>`);
    body.push(cap(118 + w, y + 14, lab, { mono: true, size: 8 }));
  });
  body.push(cap(36, 186, '创建速率约束：150 microVMs/s/host（9.1 §5 条件），填满 480 槽需 480/150 = 3.2s —— 密度定塞多少，创建速率定多快塞满', { size: 9 }));

  body.push(gradCard(UID, 'panel', 36, 200, 316, 104, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="222" font-size="10.5">内存项忽略 overhead 的条件</text>`);
  body.push(cap(52, 242, 'CPU 紧约束（内存 non-binding）：加 overhead 使', { size: 8 }));
  body.push(cap(52, 258, '内存项变化 <4%（FC 5/128）~ <15%（gVisor 18.7/128）', { size: 8 }));
  body.push(cap(52, 274, '不改 min 结果；若内存转为紧约束（大内存沙箱/', { size: 8 }));
  body.push(cap(52, 290, '高超卖），内存项须加 m_overhead（9.1 式 4 条件）', { size: 8, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 368, 200, 316, 104, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="222" font-size="10.5">隐藏变量 + 托管配额对照</text>`);
  body.push(cap(384, 242, 'jail 创建延迟随 mount points 超线性（2×/10×）', { size: 8 }));
  body.push(cap(384, 258, 'cgroup v1 restore 高延迟，强烈建议 v2', { size: 8 }));
  body.push(cap(384, 274, 'E2B 托管：默认 2vCPU/512MiB、max 8vCPU', { size: 8 }));
  body.push(cap(384, 290, '并发 Hobby 10 / Pro 100-1100；paused 无限期保存', { size: 7.5 }));

  body.push(gradCard(UID, 'panel', 36, 318, 648, 96, '#c6c0af'));
  body.push(`<text class="dia-title" x="52" y="340" font-size="10.5">官方并发密度披露（E2B × Vera，pre-production evaluation，企业披露条件）</text>`);
  body.push(cap(52, 360, 'dual-socket Vera 176 物理核 / 1479 GiB、512 MiB/sandbox：mixed load（10% always busy）1400-1550 loaded；all-busy 550；@1550 command RT p95 255ms', { size: 8 }));
  body.push(cap(52, 378, '配置梯 320（default）→ 1000（network tuned）→ 1400-1550（fully tuned）—— 配置对比，非 Vera-vs-x86 加速；loaded（含 idle）与 all-busy 不同条件不能横比', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 396, '内存理论上限 1479GiB/512MiB = 2958，loaded 约占其半；176 核承载 1400+ = CPU 重度超卖（式 5 o≫1），印证「CPU 超卖是密度主杠杆」', { size: 8 }));

  body.push(cap(36, 436, '读数：不超卖 CPU 紧约束（24/48 ≪ 内存 768/3072）；超卖 10×（paper §5.4 生产条件，测试 >20×）把 CPU 约束抬到 240/480，仍低于内存约束', { size: 9 }));
  body.push(cap(36, 456, 'CPU 超卖是沙箱密度主杠杆，内存超卖（demand fault paging，9.1 §6）是第二杠杆；教学算例（48 核/384 GiB）与官方披露机器不同，各带条件', { size: 9 }));
  return scene(720, 474, body, { label: '沙箱并发密度双约束式 5 D 等于 min o 乘 C_node 除 v_cpu 与 m_node 除 m_sandbox，算例 48 核 393216 MiB 官方默认规格；E2B 2vCPU 512MiB o1 D24 o10 D240，FC 1vCPU 128MiB o1 D48 o10 D480，CPU 紧约束内存 non-binding；创建速率 150 每秒每 host 填满 480 槽 3.2s；内存项忽略 overhead 条件 CPU 紧约束变化小于 4% 到 15% 不改 min，内存转紧须加 m_overhead；jail mount points 超线性 cgroup v1 restore 高延迟建议 v2；E2B 托管并发 Hobby 10 Pro 100 到 1100；Vera 官方 176 核 1479GiB 512MiB 每沙箱 mixed load 1400 到 1550 loaded all-busy 550 p95 255ms 配置梯 320 到 1000 到 1550 非硬件加速 loaded 与 all-busy 不能横比；CPU 超卖主杠杆内存超卖第二杠杆' }).svg();
}

/* ============================================================
 * 9.2 §7（afterHeading）— 三层责任划分：配额限量 / egress 限面 / 唯一性限克隆
 * ============================================================ */
function threeLayerBoundary() {
  const UID = 'c9l';
  const body = [];
  body.push(gradDefs(UID, [['q', '#f7edde', '#f0e1c8'], ['e', '#f4f0e3', '#ece4d0'], ['u', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '三层责任划分（防御性配置）：配额限量 / egress 限面 / 唯一性限克隆 —— 加上 9.1 内核边界，缺一条都不是完整边界', { size: 11.5, color: 'var(--ink-soft)' }));

  const cards = [
    [36, 'q', '#cbb98d', '资源配额（限量）', [
      ['cgroup v2：CPU 时间/内存字节/IO/pids', false],
      ['K8S：resources.limits/requests', false],
      ['+ namespace LimitRange + ResourceQuota', false],
      ['Template 默认/上限 = DoS 缓解', false],
      ['overhead 进调度器（128+20=148Mi）', true],
      ['配额计算不含 overhead 会失真', false]]],
    [256, 'e', '#c6c0af', '网络 egress（限面）', [
      ['FC：不过滤，责任外置 host', false],
      ['agent-sandbox：Managed NetworkPolicy', false],
      ['ingress 仅 Router；egress 仅 public Internet', false],
      ['禁 RFC1918 内网段 + cloud metadata', true],
      ['E2B：per-sandbox nftables + SNI/Host', false],
      ['default-deny 挡 sidecar，健康检查显式放行', false]]],
    [476, 'u', '#aebcd2', '快照唯一性（限克隆）', [
      ['多次 resume 同一快照 = insecure', false],
      ['VMGenID 只 reseed 内核 PRNG', false],
      ['应用层唯一标识/缓存随机数/', false],
      ['crypto tokens 仍会复制', false],
      ['fork/温池复用快照：应用层', true],
      ['必须自己重生成（9.1 §5 讲过）', false]]],
  ];
  cards.forEach(([x, g, stroke, name, rows]) => {
    body.push(gradCard(UID, g, x, 44, 208, 148, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="66" font-size="10.5">${name}</text>`);
    rows.forEach(([t, hot], i) => body.push(cap(x + 16, 86 + i * 17, t, { size: 8, color: hot ? 'var(--seal-deep)' : undefined })));
  });

  body.push(gradCard(UID, 'panel', 36, 206, 648, 76, '#c6c0af'));
  body.push(`<text class="dia-title" x="52" y="228" font-size="10.5">控制面边界：token 不进沙箱</text>`);
  body.push(cap(52, 248, 'automountServiceAccountToken 经 SandboxTemplate 默认 false（bare Sandbox 须 admission 强制）—— 沙箱内不挂 K8S API token', { size: 8.5 }));
  body.push(cap(52, 266, 'workload → control plane 默认禁 API 访问（threat model 五信任边界之一）；系统 label 保护（reserved key 禁用户 template 注入）', { size: 8.5 }));

  body.push(sealCallout(36, 296, 648, ['坑：「egress restricted to public Internet」不是「随便出」—— 默认禁内网+禁 metadata，业务报错不是 bug；确需内网访问要显式改策略']));
  body.push(cap(36, 344, '选了 microVM 不等于有了 egress 边界：host 侧 NetworkPolicy/nftables 必须另接（9.3 §4.1 跨源对照）；多租户场景这条边界是跨租户隔离的网络面', { size: 9 }));
  body.push(cap(36, 362, '三层合起来：配额限量、egress 限面、唯一性限克隆 —— 沙箱安全边界由这三条加上 9.1 的内核边界共同构成', { size: 9 }));
  return scene(720, 380, body, { label: '三层责任划分配额限量 egress 限面唯一性限克隆：资源配额 cgroup v2 CPU 时间内存字节 IO pids 加 K8S resources LimitRange ResourceQuota Template 默认上限 DoS 缓解 overhead 进调度器 148Mi；网络 egress FC 不过滤责任外置 host，agent-sandbox Managed NetworkPolicy ingress 仅 Router egress 仅 public Internet 禁 RFC1918 内网段 cloud metadata，E2B per-sandbox nftables SNI Host，default-deny 挡 sidecar 健康检查显式放行；快照唯一性多次 resume insecure VMGenID 只 reseed 内核 PRNG 应用层唯一标识随机数 token 仍复制须重生成；automountServiceAccountToken 默认 false token 不进沙箱 workload 禁控制面 API 系统 label 保护；选 microVM 不等于有 egress 边界 host 侧另接；三条加 9.1 内核边界共同构成完整边界' }).svg();
}

/* ============================================================
 * 9.2 §8（afterHeading，新增）— K8S 四条接线 + roadmap 状态
 * ============================================================ */
function k8sWiringRoadmap() {
  const UID = 'c9s';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '编排落到 K8S：四条接线（9.1 §6 讲过）+ roadmap 状态 —— 勿把 Planned 当已实现', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 316, 180, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="66" font-size="10.5">四条接线</text>`);
  body.push(cap(52, 88, 'RuntimeClass 委托隔离：handler 映射 CRI，', { size: 8.5 }));
  body.push(cap(52, 102, '不存在 → Pod Failed（terminal phase）', { size: 8.5 }));
  body.push(cap(52, 122, 'overhead stable 1.24 进调度器（沙箱自身开销计入）', { size: 8.5 }));
  body.push(cap(52, 142, 'scheduling nodeSelector admission 期取交集', { size: 8.5 }));
  body.push(cap(52, 156, '（沙箱只落装了运行时的节点）；tolerations 并集', { size: 8.5 }));
  body.push(cap(52, 178, '温池补货受 kube-scheduler --kube-api-qps=50 限', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 192, '（§3.1 sustained ~70/s 上限来源）', { size: 8 }));
  body.push(cap(52, 212, '分片多池 + concurrent-workers 匹配是平台侧对策', { size: 8 }));

  body.push(gradCard(UID, 'panel', 368, 44, 316, 180, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="66" font-size="10.5">roadmap 状态（roadmap.md 原文标记）</text>`);
  body.push(cap(384, 88, 'Auto Suspend/Resume = Planned', { size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 108, 'Smart Warmpool Selection = In Progress（#491）', { size: 8.5 }));
  body.push(cap(384, 128, 'Template/WarmPool Rolling Updates = In Progress（#323）', { size: 8 }));
  body.push(cap(384, 148, 'Decouple API from Runtime = In Progress（KEP #597/#747）', { size: 8 }));
  body.push(cap(384, 168, '1st Class Router / Multi-Sandbox per Pod / MCP = Planned', { size: 8 }));
  body.push(cap(384, 192, 'core 已有手动 pause/resume；自动挂起与 hibernation', { size: 8 }));
  body.push(cap(384, 206, '归档仍在 roadmap', { size: 8 }));

  body.push(gradCard(UID, 'panel', 36, 238, 648, 76, '#c6c0af'));
  body.push(`<text class="dia-title" x="52" y="260" font-size="10.5">读数</text>`);
  body.push(cap(52, 280, 'E2B 的 idle auto-pause + 流量透明唤醒（§4）是已实现的对照，agent-sandbox 的对应能力还在 Planned', { size: 8.5 }));
  body.push(cap(52, 298, '选型时「自动挂起省闲置」这条经济性（命题 2 的 sparse regime 延伸）在 agent-sandbox 上暂不能默认享有', { size: 8.5 }));

  body.push(cap(36, 336, '本章四个计算（Little 定尺寸 / 恢复分解 / break-even / 密度）共用一个杠杆 —— 创建延迟 t_boot；创建吞吐（150/s/host，9.1 §5）则限了密度多快塞满', { size: 9 }));
  return scene(720, 356, body, { label: 'K8S 四条接线加 roadmap：RuntimeClass 委托隔离 handler 映射 CRI 不存在 Pod Failed，overhead stable 1.24 进调度器，scheduling nodeSelector admission 交集沙箱只落装了运行时的节点，tolerations 并集；温池补货受 kube-scheduler qps 50 限分片多池 workers 匹配；roadmap Auto Suspend Resume Planned，Smart Warmpool Selection In Progress 491，Rolling Updates 323，Decouple API KEP 597 747，1st Class Router Multi-Sandbox MCP Planned；core 已有手动 pause resume，E2B idle auto-pause 流量唤醒是已实现对照，自动挂起省闲置经济性暂不能默认享有' }).svg();
}

/* ============================================================
 * 9.3 §2.1（block 0）— code execution reward 数据流（远程 CPU 池形态）
 * ============================================================ */
function codeRewardFlow() {
  const UID = 'c9m';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'code reward 数据流（远程 CPU 池形态）：rollout → sandbox → reward —— 移出 GPU 关键路径，reward 阶段降 10–30%', { size: 11.5, color: 'var(--ink-soft)' }));

  const roll = node({ id: 'roll', x: 36, y: 52, w: 140, h: 52, role: 'attn', title: 'rollout 引擎池（GPU）', sub: '生成代码补全', titleSize: 9.5, subSize: 7.5 });
  const asm = node({ id: 'asm', x: 216, y: 52, w: 150, h: 52, role: 'proj', title: '抽代码 + 组装单测', sub: 'reward_manager=prime', titleSize: 9.5, subSize: 7.5 });
  const sf = node({ id: 'sf', x: 406, y: 52, w: 170, h: 52, role: 'cache', title: 'SandboxFusion（独立 CPU 池）', sub: 'POST /run_code {code, language}', titleSize: 8.5, subSize: 7 });
  const exec = node({ id: 'exec', x: 406, y: 150, w: 170, h: 52, role: 'norm', title: '编译 + 跑单测', sub: 't_exec = 0.5s（教学）', titleSize: 9.5, subSize: 7.5 });
  const score = node({ id: 'score', x: 216, y: 150, w: 150, h: 52, role: 'data', title: 'reward score', sub: '全过=1（RLVR verify）', titleSize: 9.5, subSize: 7.5 });
  const buf = node({ id: 'buf', x: 36, y: 150, w: 140, h: 52, role: 'op', title: 'replay buffer', sub: 'TransferQueue（4.4 §2）', titleSize: 9.5, subSize: 7.5 });
  const trainer = node({ id: 'trainer', x: 36, y: 248, w: 140, h: 44, role: 'attn', title: 'trainer', sub: '消费就绪 batch', titleSize: 9.5, subSize: 7.5 });
  nodes.push(roll, asm, sf, exec, score, buf, trainer);
  body.push(roll.svg, asm.svg, sf.svg, exec.svg, score.svg, buf.svg, trainer.svg);
  body.push(edge(roll, asm, { nodes, portFrom: roll.right, portTo: asm.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(asm.left[0], asm.left[1], 1, 0));
  body.push(edge(asm, sf, { nodes, portFrom: asm.right, portTo: sf.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(sf.left[0], sf.left[1], 1, 0));
  body.push(cap(386, 44, 'HTTP POST /run_code', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(edge(sf, exec, { nodes, portFrom: sf.bottom, portTo: exec.top, pulse: true, dur: 0.9, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(arrowHead(exec.top[0], exec.top[1], 0, 1));
  body.push(edge(exec, score, { nodes, portFrom: exec.left, portTo: score.right, pulse: true, dur: 1.0, delay: 0.9, uid: UID, eid: 'd' }));
  body.push(arrowHead(score.right[0], score.right[1], -1, 0));
  body.push(cap(386, 142, 'compile_result / run_result', { mono: true, size: 7.5, anchor: 'end' }));
  body.push(edge(score, buf, { nodes, portFrom: score.left, portTo: buf.right, pulse: true, dur: 1.0, delay: 1.2, uid: UID, eid: 'e' }));
  body.push(arrowHead(buf.right[0], buf.right[1], -1, 0));
  body.push(edge(buf, trainer, { nodes, portFrom: buf.bottom, portTo: trainer.top, pulse: true, dur: 0.9, delay: 1.5, uid: UID, eid: 'f' }));
  body.push(arrowHead(trainer.top[0], trainer.top[1], 0, 1));

  body.push(gradCard(UID, 'panel', 36, 310, 330, 106, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="332" font-size="10.5">编排收益 + 护栏（verl 官方客户端）</text>`);
  body.push(cap(52, 352, 'CPU 池与 GPU 训练解耦：沙箱池独立扩缩，不占显存', { size: 8 }));
  body.push(cap(52, 370, '并发闸 max_concurrent=256 · memory_limit_mb=1024', { mono: true, size: 8 }));
  body.push(cap(52, 388, 'Semaphore 限流 + DEFAULT_TIMEOUT=10 + MAX_RETRIES', { size: 8 }));
  body.push(cap(52, 404, '—— 死循环/超时挡在 reward 关键路径外（同构 30s 超时）', { size: 8, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 406, 310, 278, 106, '#aebcd2'));
  body.push(`<text class="dia-title" x="422" y="332" font-size="10.5">lite 隔离（弱隔离边界注，§2.2）</text>`);
  body.push(cap(422, 352, 'overlayfs（lowerdir=/）+ chroot + cgroup v1', { size: 8 }));
  body.push(cap(422, 370, '+ netns + pid ns；无 nsjail、无 seccomp', { size: 8 }));
  body.push(cap(422, 388, '<100ms overhead · privileged 前提', { size: 8 }));
  body.push(cap(422, 404, '共享 host kernel：信任内网评测的显式取舍', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 438, '机制读法（4.4 §5.2）：降 10–30% 不是沙箱变快，而是远程 CPU 池流式并行、GPU 不等代码跑完（流式条件：rule-based reward 或 RM 有独立资源池）', { size: 9 }));
  body.push(cap(36, 456, 'lite 正例 = 内部评测平台跑自家模型代码、网络可信、租户单一；反例 = 公有云多租户 agent 平台 —— 共享内核 + 无 seccomp 须换内核方案（§4.3/§6）', { size: 9 }));
  return scene(720, 474, body, { label: 'code execution reward 数据流远程 CPU 池形态 verl sandbox-fusion：rollout 引擎池 GPU 生成代码补全到抽代码组装单测 reward_manager prime 经 HTTP POST run_code 到 SandboxFusion 独立 CPU 池，编译跑单测 t_exec 0.5s 教学，compile_result run_result 回 reward score 全过为 1 RLVR verify，到 replay buffer TransferQueue 到 trainer 消费就绪 batch；编排收益 CPU 池 GPU 解耦独立扩缩不占显存，并发闸 max_concurrent 256 memory_limit_mb 1024，Semaphore 限流 DEFAULT_TIMEOUT 10 MAX_RETRIES 护栏挡死循环超时；lite 隔离 overlayfs lowerdir 根 chroot cgroup v1 netns pid ns 无 nsjail seccomp 小于 100ms privileged 前提共享 host kernel 信任内网评测显式取舍；reward 阶段降 10 到 30% 是编排形态流式并行非沙箱变快；多租户不可信须换内核' }).svg();
}
/* ============================================================
 * 9.3 §2.2（afterHeading，新增）— lite 五原语：减面不减内核 + 正反例
 * ============================================================ */
function liteBoundary() {
  const UID = 'c9t';
  const body = [];
  body.push(gradDefs(UID, [['prim', '#f7edde', '#f0e1c8'], ['host', '#e9edf2', '#d9e1ea'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'lite 五原语：减面不减内核 —— <100 ms 创建开销换的是弱隔离，不等同 gVisor/Kata', { size: 12, color: 'var(--ink-soft)' }));

  const prims = [
    [36, 'overlayfs', 'lowerdir=/', 'host root 作 lower'],
    [168, 'chroot', '根目录视图', '文件系统入口'],
    [300, 'cgroup v1', '限用量', '默认 mem 4G / cpu 1'],
    [432, 'netns', '网络栈视图', '每 sandbox 一个'],
    [564, 'pid ns', '进程视图', '每 sandbox 一个'],
  ];
  prims.forEach(([x, t, s1, s2], i) => {
    body.push(gradCard(UID, 'prim', x, 48, 120, 64, '#cbb98d', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 60}" y="70" text-anchor="middle" font-size="10">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 60}" y="86" text-anchor="middle" font-size="8">${s1}</text>`);
    body.push(`<text class="dia-sub" x="${x + 60}" y="100" text-anchor="middle" font-size="7.5">${s2}</text>`);
    body.push(`<rect class="sig-cell" style="--i:${(i * 0.15).toFixed(2)}" x="${x}" y="48" width="120" height="64" rx="8" fill="none" stroke="#cbb98d" stroke-width="1.4"/>`);
  });

  body.push(`<path class="dia-edge strong" d="M 360 112 V 140"/>`);
  body.push(easePulse('M 360 112 V 140', 0.8, 1.2));
  body.push(arrowHead(360, 140, 0, 1));
  body.push(cap(372, 130, '五原语都仍在同一个内核上执行', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'host', 36, 140, 648, 56, '#9fb0c6'));
  body.push(`<text class="dia-title" x="52" y="162" font-size="12">host Linux 内核（共享）</text>`);
  body.push(`<text class="dia-mono" x="668" y="162" text-anchor="end" font-size="9.5" fill="var(--seal-deep)" font-weight="650">无 nsjail · 无 seccomp · privileged 前提（全经 sudo）</text>`);
  body.push(`<text class="dia-sub" x="52" y="182" font-size="9">workload 仍 one syscall away from host compromise —— 视图隔离 ≠ 接口隔离（9.1 命题 1）</text>`);

  body.push(gradCard(UID, 'ok', 36, 216, 316, 96, '#a9bfa9'));
  body.push(`<text class="dia-title" x="52" y="238" font-size="10.5">正例：内部评测平台</text>`);
  body.push(cap(52, 258, '跑自家模型生成的代码、网络可信、租户单一', { size: 8.5 }));
  body.push(cap(52, 276, '<100 ms 创建开销换吞吐是合理取舍', { size: 8.5 }));
  body.push(cap(52, 294, "'none' 模式存在即此取舍的极端", { size: 8 }));

  body.push(gradCard(UID, 'bad', 368, 216, 316, 96, '#cf9d92'));
  body.push(`<text class="dia-title" x="384" y="238" font-size="10.5" style="fill:var(--seal-deep)" fill="var(--seal-deep)">反例：公有云多租户 agent 平台</text>`);
  body.push(cap(384, 258, '跑任意用户代码，一个租户的代码与 host 内核', { size: 8.5 }));
  body.push(cap(384, 276, '之间只隔一层原语组合，不满足跨租户隔离', { size: 8.5 }));
  body.push(cap(384, 294, '必须升级换内核方案（gVisor/Kata/FC，§6）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 336, '隔离强度 tier 与完整边界命题见 9.1，本章直接引用结论：多租户不可信代码必须换内核边界（§4.3 论断）', { size: 9 }));
  body.push(cap(36, 354, '逐字机制与配置键详见 4.4 §5.1（isolation.py / base.py L162-171），此处不重复', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 372, body, { label: 'lite 五原语减面不减内核：overlayfs lowerdir 根 host root 作 lower，chroot 根目录视图，cgroup v1 限用量默认 mem 4G cpu 1，netns 网络栈视图，pid ns 进程视图，五原语都仍在同一个 host 内核上执行，无 nsjail 无 seccomp privileged 前提全经 sudo，workload 仍 one syscall away 视图隔离不等于接口隔离；正例内部评测平台自家模型代码网络可信租户单一小于 100ms 换吞吐合理，none 模式是极端；反例公有云多租户 agent 平台任意用户代码只隔一层原语组合不满足跨租户隔离必须换内核 gVisor Kata FC' }).svg();
}

/* ============================================================
 * 9.3 §3（block 1）— 多轮 agent tool use 数据流（session-affine）
 * ============================================================ */
function agentToolLoop() {
  const UID = 'c9n';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '多轮 agent tool use：tool call → sandbox 执行 → observation 回填 —— 序列 T 随轮数增长，session-affine 路由', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 400, h: 180, label: 'AgentLoopWorker（每 session 一个 agent loop）' }));
  const gen = node({ id: 'gen', x: 52, y: 80, w: 110, h: 44, role: 'attn', title: 'LLM generate', sub: 'AsyncLLMServer', titleSize: 9, subSize: 7 });
  const tool = node({ id: 'tool', x: 202, y: 80, w: 100, h: 44, role: 'proj', title: 'tool call', sub: '用户自理语义', titleSize: 9, subSize: 7 });
  const sbx = node({ id: 'sbx', x: 342, y: 80, w: 80, h: 44, role: 'cache', title: 'sandbox', sub: '执行', titleSize: 9, subSize: 7 });
  nodes.push(gen, tool, sbx); body.push(gen.svg, tool.svg, sbx.svg);
  body.push(edge(gen, tool, { nodes, portFrom: gen.right, portTo: tool.left, pulse: true, dur: 0.9, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(tool.left[0], tool.left[1], 1, 0));
  body.push(edge(tool, sbx, { nodes, portFrom: tool.right, portTo: sbx.left, pulse: true, dur: 0.9, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(sbx.left[0], sbx.left[1], 1, 0));
  const obs = 'M382 124 V156 H107 V124';
  body.push(`<path class="dia-edge" d="${obs}"/>`);
  body.push(arrowHead(107, 124, 0, -1));
  body.push(easePulse(obs, 0.6, 2.0));
  body.push(cap(245, 172, 'observation 回填 context（序列 T 随轮数增长）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(52, 204, '沙箱 session 保活：文件系统/变量/进程跨轮存活（pause/resume，9.2）', { size: 8 }));

  body.push(gradCard(UID, 'panel', 452, 44, 232, 180, '#aebcd2'));
  body.push(`<text class="dia-title" x="468" y="66" font-size="10.5">路由（verl LLMServerClient）</text>`);
  body.push(cap(468, 88, '首 turn：least-request 选 server', { size: 8.5 }));
  body.push(cap(468, 106, '后续 turn：sticky session 绑同 server', { size: 8 }));
  body.push(cap(468, 122, '（session-affine）', { size: 8 }));
  body.push(cap(468, 146, 'AReaL：Gateway→Router→DataProxy', { size: 8 }));
  body.push(cap(468, 162, '→Worker（session 状态 1:1）', { size: 8 }));
  body.push(cap(468, 186, '沙箱不能每轮销毁重建', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(468, 202, '—— warm pool + pause/resume 用武之地', { size: 7.5 }));

  const pool = node({ id: 'pool', x: 36, y: 244, w: 400, h: 44, role: 'norm', title: 'AsyncLLMServer 池（推理引擎）', sub: 'wake/sleep：wake_up 触发权重同步（4.3），sleep 释 KV + 权重 offload', titleSize: 9.5, subSize: 7 });
  nodes.push(pool); body.push(pool.svg);
  body.push(edge([236, 224], [236, 244], { pulse: true, dur: 0.9, delay: 0.9, uid: UID, eid: 'w' }));
  body.push(arrowHead(236, 244, 0, 1));

  body.push(gradCard(UID, 'panel', 36, 306, 648, 76, '#c6c0af'));
  body.push(`<text class="dia-title" x="52" y="328" font-size="10.5">多轮占用计算</text>`);
  body.push(cap(52, 348, '一次性并发计算 → session 数 × 每 session 轮数 × 每轮沙箱占用；observation 回填使 experience 字节随轮数涨（4.4 §3 容量计算 T 漂移）', { size: 8.5 }));
  body.push(cap(52, 366, '接回 4.4 §6 背压：在途 Q 涨 → staleness 涨 → 准入拒绝；tool 定义与调用用户自理（平台只管路由/保活/回填 —— 编排层与算法层的缝）', { size: 8.5 }));

  body.push(cap(36, 404, 'verl AgentLoop：generate_sequences 先 wake_up 全部 server（触发推理↔训练权重同步），batch chunk 给 worker，完成后 gather、sleep 全部 server', { size: 9 }));
  body.push(cap(36, 422, '数据流差异三条（4.4 §5.3）：observation 追加进 context，KV 与 experience 字节同步涨；沙箱从一次性判分器变多轮交互环境；路由要 session-affine', { size: 9 }));
  return scene(720, 440, body, { label: '多轮 agent tool use 数据流 verl AgentLoop AReaL agent_service：AgentLoopWorker 每 session 一个 agent loop，LLM generate 到 tool call 到 sandbox 执行，observation 回填 context 序列 T 随轮数增长，沙箱 session 保活文件系统变量进程跨轮存活 pause resume；路由首 turn least-request 选 server 后续 sticky session 绑同 server session-affine，AReaL Gateway Router DataProxy Worker session 状态 1 比 1；AsyncLLMServer 池 wake sleep 生命周期 wake_up 触发权重同步 sleep 释 KV 权重 offload；多轮占用计算 session 数乘轮数乘每轮沙箱占用，experience 字节随轮数涨接 4.4 容量计算 T 漂移与背压 staleness 准入拒绝；tool 定义调用用户自理平台只管路由保活回填' }).svg();
}

/* ============================================================
 * 9.3 §4（afterHeading，新增）— 三条正交边界 + 多租户论断
 * ============================================================ */
function securityBoundaries() {
  const UID = 'c9u';
  const body = [];
  body.push(gradDefs(UID, [['e', '#f7edde', '#f0e1c8'], ['f', '#f4f0e3', '#ece4d0'], ['r', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '三条正交边界：能连哪（egress）· 能读改哪（文件系统）· 能用多少（资源）—— 防御性教学，只读边界构成与责任', { size: 11.5, color: 'var(--ink-soft)' }));

  const cards = [
    [36, 'e', '#cbb98d', '网络 egress（能连哪）', [
      ['FC：不过滤，责任外置 host', false],
      ['E2B：per-sandbox nftables + SNI/Host', false],
      ['agent-sandbox：仅 public Internet', false],
      ['禁 RFC1918 + cloud metadata', true],
      ['gVisor：网络策略容器层施加', false],
      ['选 microVM ≠ 有 egress 边界', true]]],
    [256, 'f', '#c6c0af', '文件系统（能读改哪）', [
      ['通用结构：只读 lower + 可写 upper', false],
      ['E2B：CoW rootfs over read-only image', false],
      ['gVisor：Gofer 按请求递 fd', false],
      ['lite：overlayfs lowerdir=/ + tmpfs', false],
      ['Kata/FC：virtio-fs / virtio-block', false],
      ['lite lowerdir=/ 可见面宽；E2B 模板窄', true]]],
    [476, 'r', '#aebcd2', '资源限制（能用多少）', [
      ['cgroup 限量：CPU/内存/IO/pids', false],
      ['seccomp 限 syscall 面：号 + 参数', false],
      ['capabilities 限特权操作类', false],
      ['三者正交，组合才构成完整边界', false],
      ['只配 cgroup 不配 seccomp：', true],
      ['量受限但内核面仍宽', true]]],
  ];
  cards.forEach(([x, g, stroke, name, rows]) => {
    body.push(gradCard(UID, g, x, 44, 208, 150, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="66" font-size="10.5">${name}</text>`);
    rows.forEach(([t, hot], i) => body.push(cap(x + 16, 88 + i * 17, t, { size: 8, color: hot ? 'var(--seal-deep)' : undefined })));
  });

  body.push(gradCard(UID, 'panel', 36, 208, 648, 48, '#c6c0af'));
  body.push(`<text class="dia-title" x="52" y="228" font-size="10.5">多租户核心论断（可判定）</text>`);
  body.push(cap(52, 246, '跨租户运行不可信代码，隔离边界必须换内核（gVisor 应用内核 / Kata·FC 硬件虚拟化），原语组合（lite）不够 —— 租户 exploit 不能直达 host 内核', { size: 9 }));

  body.push(cap(36, 278, 'agent-sandbox 多租户编排接口：RuntimeClass 委托 gVisor/Kata、automountServiceAccountToken 默认 false、系统 label 保护', { size: 9 }));
  body.push(cap(36, 296, '（reserved key 禁用户 template 注入）、Router X-Sandbox-ID 校验 + SSRF IP-class check —— 编排层把隔离边界落到 K8S 对象', { size: 9 }));

  body.push(sealCallout(36, 310, 648, [
    '坑：沙箱不是安全架构的替代品 —— gVisor 官方三类不保护：sandbox 之前的高层组件、Spectre 类 CPU 侧信道、workload 内部 exploit',
    '沙箱是 defense-in-depth 的一层：egress 边界（§4.1）、资源限制（§4.2）、控制面 RBAC 与准入仍须各自接好',
  ], 42));
  body.push(cap(36, 374, '完整隔离边界命题见 9.1，本章直接引用结论；PSS Restricted 强制 seccompProfile + capabilities drop ALL（9.1 讲过）', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 392, body, { label: '三条正交边界：网络 egress 能连哪 FC 不过滤责任外置 host E2B per-sandbox nftables SNI Host agent-sandbox 仅 public Internet 禁 RFC1918 cloud metadata gVisor 容器层施加选 microVM 不等于有 egress 边界；文件系统能读改哪通用结构只读 lower 加可写 upper E2B CoW rootfs gVisor Gofer 递 fd lite overlayfs lowerdir 根 tmpfs Kata FC virtio-fs virtio-block lite 可见面宽 E2B 模板窄；资源限制能用多少 cgroup 限量 seccomp 限 syscall 面 capabilities 限特权三者正交组合才完整只配 cgroup 量受限内核面仍宽；多租户核心论断跨租户不可信代码必须换内核 gVisor Kata FC 原语组合不够；agent-sandbox RuntimeClass 委托 automount false 系统 label 保护 Router 校验；沙箱非安全架构替代品 gVisor 三类不保护高层组件 Spectre 侧信道 workload 内部 exploit defense-in-depth 各层接好' }).svg();
}

/* ============================================================
 * 9.3 §5.1（afterHeading）— reward 吞吐 + 瓶颈判据（命题 1）
 * ============================================================ */
function rewardBottleneck() {
  const UID = 'c9o';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']]));

  body.push(cap(36, 28, '沙箱 reward 瓶颈（命题 1）：iff n_sbx < λ_code·t_exec = 6.1 —— 并发低于 Little 需求，reward 拖停 rollout', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(`<rect x="36" y="42" width="648" height="24" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 58, '算例（与 4.4 一致）：Θ=2×10⁵ tokens/s、平均 response 4096 → r_roll=48.83 traj/s；f_code=0.25（教学）→ λ_code=12.21 req/s；t_exec=0.5s；B_code=128', { mono: true, size: 7.5 }));

  body.push(gradCard(UID, 'panel', 36, 80, 316, 104, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="102" font-size="10.5">供给速率与 reward 阶段（执行侧）</text>`);
  body.push(cap(52, 122, 'r_sbx = n_sbx/t_exec（闸满上界 256/0.5=512）', { mono: true, size: 8 }));
  body.push(cap(52, 140, 'T_reward = B_code·t_exec/n_sbx（pool-bound）', { mono: true, size: 8 }));
  body.push(cap(52, 158, 'T_rollout = B/r_roll = 512/48.83 = 10.49 s', { mono: true, size: 8 }));
  body.push(cap(52, 176, 'n_sbx=256：T_reward = 0.25 s ≪ 10.49 非瓶颈', { mono: true, size: 8, color: 'var(--seal-deep)' }));

  // 右：池子大小反转（条宽 ∝ T_reward，阈值虚线 = T_rollout）
  body.push(gradCard(UID, 'panel', 368, 80, 316, 104, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="102" font-size="10.5">缩小池子结论反转（条宽 ∝ T_reward，20 px/s）</text>`);
  const thrX = 430 + 10.49 * 20;
  body.push(`<line class="dia-edge dash" x1="${thrX}" y1="108" x2="${thrX}" y2="172"/>`);
  [['6', 10.67, 'var(--seal)', true, 0], ['7', 9.14, '#cbb98d', false, 0.15], ['64', 1.00, '#aebcd2', false, 0.3], ['256', 0.25, '#aebcd2', false, 0.45]].forEach(([n, v, fill, hot, di], i) => {
    const y = 118 + i * 16;
    body.push(cap(424, y, hot ? `n=${n} 瓶颈` : `n=${n}`, { mono: true, size: 8, anchor: 'end', color: hot ? 'var(--seal-deep)' : undefined }));
    body.push(`<rect class="sig-bar" style="--i:${di}" x="430" y="${y - 9}" width="${(v * 20).toFixed(0)}" height="11" rx="3" fill="${fill}"/>`);
    body.push(cap(430 + v * 20 + 6, y, `${v} s`, { mono: true, size: 8, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(thrX, 180, 'T_rollout 10.49s', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 36, 198, 648, 64, '#c6c0af'));
  body.push(`<text class="dia-title" x="52" y="220" font-size="10.5">命题 1（瓶颈判据）证明路线</text>`);
  body.push(cap(52, 240, 'T_reward > T_rollout ⟺ f_code·B·t_exec/n_sbx > B·T_out/Θ —— 约去 B 只剩 Little 需求：n_sbx < f_code·Θ·t_exec/T_out = λ_code·t_exec = 6.1', { size: 8.5 }));
  body.push(cap(52, 256, 'n_sbx ≤ 6 reward 拖停 rollout；n_sbx ≥ 7（向上取整）沙箱退出关键路径，reward 藏在 rollout 里（4.4 §4.1 流式形态）', { size: 8.5 }));

  body.push(cap(36, 284, '难题条件 t_exec=2s：需求下界升到 n_sbx=24.4、上界降到 128 req/s —— 执行时间涨既推高需求并发又压低吞吐上界，双向收紧', { size: 9 }));
  body.push(cap(36, 302, 'Little 需求 n_sbx = λ_code·t_exec = 6.1（与 4.4 的 C 是同一个量）；闸 max_concurrent=256 是吞吐上界闸，不是需求', { size: 9 }));
  body.push(cap(36, 320, '异步 RL（4.4 §4.1）：reward 不在 iteration 关键路径，判据改为供给速率 r_sbx ≥ λ_code 的稳态条件（速率匹配，非时长比较）', { size: 9 }));
  return scene(720, 340, body, { label: '沙箱 reward 吞吐命题 1 瓶颈判据：算例 Θ 2e5 tokens/s 平均 response 4096 r_roll 48.83 traj/s f_code 0.25 λ_code 12.21 req/s t_exec 0.5s B_code 128；r_sbx 等于 n_sbx 除 t_exec 闸满上界 512 req/s，T_reward 等于 B_code 乘 t_exec 除 n_sbx，T_rollout 10.49s；n_sbx 6 T_reward 10.67 瓶颈 7 9.14 非瓶颈 64 1.00 256 0.25，条宽按 20px/s 比例虚线为 T_rollout 阈值；证明约去 B 只剩 Little 需求 n_sbx 小于 λ_code 乘 t_exec 等于 6.1，小于等于 6 拖停 rollout 大于等于 7 退出关键路径 reward 藏 rollout 流式；难题 t_exec 2s 需求下界 n_sbx 24.4 上界 128 双向收紧；异步判据改速率匹配 r_sbx 大于等于 λ_code' }).svg();
}
/* ============================================================
 * 9.3 §5.2（afterHeading）— 启动开销 iteration 摊薄（冷 113.2s vs warm 21.4s，5.3×）
 * ============================================================ */
function bootAmortization() {
  const UID = 'c9p';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['ink', '#3a4048', '#181b20'], ['warm', '#cbb98d', '#b3a077']], true));

  body.push(cap(36, 28, '启动摊薄：T_boot = B_code·t_boot/n_create —— 冷启动 92s 主导 iteration（113.2s，5.3×），warm 移到后台', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'B_code=128；n_create=64（microVM）/256（lite，教学）；T_iter = T_rollout + T_reward + T_train；教学假设训练与 rollout 等长（各 10.49s），执行侧 0.25s', { mono: true, size: 7.5 }));

  // 堆叠条（4.95 px/s）：rollout 52 | 启动 stage | 执行 2 | train 52
  const seg = (x, y, w, g, di, rx = 3) => `<rect class="sig-bar" style="--i:${di}" x="${x}" y="${y}" width="${w}" height="18" rx="${rx}" fill="url(#c9p-${g})"/>`;
  body.push(cap(110, 68, 'microVM 冷启动：T_boot = 128×46/64 = 92s → T_iter = 113.2s（reward 占 81.5%）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 87, 'microVM 冷', { mono: true, size: 8 }));
  body.push(seg(110, 74, 52, 'ink', 0)); body.push(seg(162, 74, 455, 'seal', 0.1));
  body.push(seg(617, 74, 2, 'warm', 0.2, 1)); body.push(seg(619, 74, 52, 'ink', 0.25));
  body.push(cap(110, 104, 'microVM warm 认领：T_claim = 128×0.092/64 = 0.184s → T_iter = 21.4s（reward 占 2.0%）', { size: 8.5 }));
  body.push(cap(36, 123, 'microVM warm', { mono: true, size: 7 }));
  body.push(seg(110, 110, 52, 'ink', 0.3)); body.push(seg(162, 110, 2, 'seal', 0.35, 1));
  body.push(seg(164, 110, 2, 'warm', 0.35, 1)); body.push(seg(166, 110, 52, 'ink', 0.4));
  body.push(cap(110, 140, 'lite（n_create=256）：T_boot = 128×0.1/256 = 0.05s → T_iter = 21.3s（reward 占 1.4%）', { size: 8.5 }));
  body.push(cap(36, 159, 'lite', { mono: true, size: 8 }));
  body.push(seg(110, 146, 52, 'ink', 0.45)); body.push(seg(162, 146, 2, 'seal', 0.5, 1));
  body.push(seg(164, 146, 2, 'warm', 0.5, 1)); body.push(seg(166, 146, 52, 'ink', 0.55));
  body.push(cap(110, 176, '深 = rollout/train（各 10.49s）· 朱砂 = 启动 stage · 赭 = 执行 0.25s（条宽 ∝ 时间，4.95 px/s）', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(110, 189, '不足 1 px 的段画 2 px 仅为可见（warm 启动 0.184s 与执行 0.25s 两段）；冷启动 stage 92s 占条 81%', { size: 8, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 36, 194, 316, 112, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="216" font-size="10.5">跨环境条件注（教学对比）</text>`);
  body.push(cap(52, 236, 'warm 92ms 出自 kops k8s 1.35.6 PR-level', { size: 8 }));
  body.push(cap(52, 252, '（45/s Poisson、4 pools）；cold 46s 出自 GKE 1.36.2', { size: 8 }));
  body.push(cap(52, 268, 'live 集群（20× e2-standard-16）p50 区间中点', { size: 8 }));
  body.push(cap(52, 284, '两条件组合显摊薄量级，非同一环境实测；', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 296, '同环境精确摊薄须取同集群 warm/cold 对（9.2）', { size: 7.5 }));

  body.push(gradCard(UID, 'panel', 368, 194, 316, 112, '#aebcd2'));
  body.push(`<text class="dia-title" x="384" y="216" font-size="10.5">三启动条件不可直比（坑注）</text>`);
  body.push(cap(384, 236, 'lite <100ms：容器内原语组合创建（无 kernel boot）', { size: 7.5 }));
  body.push(cap(384, 252, 'FC 125ms：microVM boot（minimal；production 150）', { size: 7.5 }));
  body.push(cap(384, 268, 'agent-sandbox cold 42-50s：含 K8S 调度+拉镜像', { size: 7.5 }));
  body.push(cap(384, 284, '+pod 启动（GKE）——「lite 比 FC 快所以更好」是错选型', { size: 7.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 296, '选型矩阵按边界 × 同条件启动 × 开销三维比（§6）', { size: 7.5 }));

  body.push(sealCallout(36, 320, 648, ['冷启动 microVM iteration 113.2s 是 warm 21.4s 的 5.3 倍 —— 摊薄把启动移到后台 refill，这是 RL 沙箱必须预启动的定量理由']));
  body.push(cap(36, 364, 'verl reward 阶段降 10–30%（官方）是同一机制的另一兑现：流式并行 + 独立 CPU 池把沙箱执行移出 GPU 关键路径（§2.1）', { size: 9 }));
  body.push(cap(36, 382, '摊薄判据（启动节省 × 请求率 vs 预启动持有成本）与 warm pool 容量/命中率/break-even 见 9.2；本章把 warm/cold 时间差接回 RL iteration 时长', { size: 9 }));
  return scene(720, 400, body, { label: '启动开销 iteration 摊薄式 3 T_boot 等于 B_code 乘 t_boot 除 n_create，B_code 128 n_create 64 microVM 256 lite 教学；T_iter 等于 rollout 加 reward 加 train 教学假设训练与 rollout 等长各 10.49s 执行 0.25s；microVM 冷启动 t_boot 46s T_boot 92s T_iter 113.2s reward 占 81.5%，warm 认领 t_claim 92ms T_claim 0.184s T_iter 21.4s 占 2.0%，lite T_boot 0.05s T_iter 21.3s 占 1.4%，冷是 warm 5.3 倍，堆叠条宽按 4.95px/s 比例不足 1px 的段画 2px 仅为可见；跨环境条件注 warm 92ms kops k8s 1.35.6 PR-level 45/s Poisson 4 pools，cold 46s GKE 1.36.2 live 20 节点 p50 中点，两条件组合教学对比非同一环境实测；三启动条件不可直比 lite 小于 100ms 原语组合 FC 125ms microVM boot cold 42 到 50s 含调度拉镜像，lite 比 FC 快所以更好是错选型；warm pool 摊薄移启动到后台 refill RL 沙箱必须预启动定量理由' }).svg();
}

/* ============================================================
 * 9.3 §6（afterHeading）— 沙箱选型三维决策（lite/gVisor/Kata/FC）
 * ============================================================ */
function sandboxSelection() {
  const UID = 'c9q';
  const body = [];
  body.push(gradDefs(UID, [['lite', '#f3f1ea', '#e8e4d8'], ['gv', '#ecf0f6', '#dfe6ef'], ['kata', '#f5efe2', '#ece2cc'], ['fc', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '沙箱选型三维取舍：安全（换内核 vs 共享）× 开销（内存 + syscall）× 启动 —— GPU 路线仅 gVisor nvproxy / Kata QEMU', { size: 11.5, color: 'var(--ink-soft)' }));

  const cols = [[150, '隔离边界'], [280, '内存开销'], [400, '启动'], [500, 'GPU'], [592, '适用']];
  cols.forEach(([x, t]) => body.push(cap(x, 56, t, { size: 8.5, color: 'var(--ink-faint)' })));
  const rows = [
    [64, 'lite', '#c6c0af', 'lite 原语组合', '共享 host kernel（低）', '小（无独立内核）', '<100ms 创建', '经 privileged', '信任内网评测', '无 nsjail/seccomp · 五原语减面不减内核', false],
    [122, 'gv', '#aebcd2', 'gVisor', '应用内核双内核（高）', 'Sentry ~19.6MB 固定', 'syscall 拦截开销', 'nvproxy 无 DMA 校验', 'CPU-bound 不可信', 'CPU 指令无损 · ckpt/restore（GPU arm64 不支持）', false],
    [180, 'kata', '#cbb98d', 'Kata（QEMU）', 'VM-per-pod 虚拟化（高）', 'guest kernel+agent', 'VM boot', '仅 QEMU', '强隔离 + GPU', 'kata-qemu-nvidia-gpu-* · TDX/SEV-SNP', false],
    [238, 'fc', '#cf9d92', 'Firecracker', 'microVM KVM（高）', 'VMM ≤5 MiB（CI）', '125/150 ms', '无 GPU', '高密度多租户', 'snapshot CoW · 多次 resume insecure · 5/core/s', true],
  ];
  rows.forEach(([y, g, stroke, name, bnd, mem, boot, gpu, use, note, gpuHot]) => {
    body.push(gradCard(UID, g, 36, y, 648, 52, stroke, 8));
    body.push(`<text class="dia-title dia-mono" x="52" y="${y + 22}" font-size="9.5">${name}</text>`);
    body.push(cap(150, y + 22, bnd, { size: 8.5 }));
    body.push(cap(280, y + 22, mem, { size: 8 }));
    body.push(cap(400, y + 22, boot, { size: 8 }));
    body.push(cap(500, y + 22, gpu, { size: 8, color: gpuHot ? 'var(--seal-deep)' : undefined }));
    body.push(cap(592, y + 22, use, { size: 8 }));
    body.push(cap(150, y + 40, note, { size: 7.5, color: 'var(--ink-faint)' }));
  });

  body.push(zone({ x: 36, y: 304, w: 648, h: 98, label: '决策路线（可判定）' }));
  const branches = [
    [36, 150, '信任内网 + 单租户评测', '→ lite（<100ms 换吞吐）'],
    [198, 150, '不可信 + CPU-bound', '→ gVisor（双内核 + CPU 无损）'],
    [360, 150, '不可信 + GPU', '→ Kata QEMU / nvproxy'],
    [522, 162, '高密度多租户 + 快照复用', '→ FC（≤5MiB + CoW + 温池）'],
  ];
  branches.forEach(([x, w, l1, l2], i) => {
    body.push(gradCard(UID, 'panel', x, 336, w, 38, '#c6c0af', 6));
    body.push(cap(x + w / 2, 352, l1, { size: 8, anchor: 'middle' }));
    body.push(cap(x + w / 2, 366, l2, { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 392, 'GPU 沙箱在 gVisor nvproxy 与 Kata QEMU 间选，FC 路线排除（设备模型硬边界）；编排成熟度另注：agent-sandbox API 仍 v1beta1，经 RuntimeClass 委托隔离', { size: 8 }));

  body.push(cap(36, 424, '定量论断（9.1）：syscall-heavy gVisor 开销大（getpid ~4.3×）、CPU-bound 几乎无损 —— code reward/agent tool use（syscall 中等）gVisor 可接受', { size: 9 }));
  body.push(cap(36, 442, '密度双限：内存（VMM ≤5MiB）+ 创建速率（5/core/s，36 核例 180/s）—— 三个来源分开读（paper <5MB ≠ SPEC ≤5MiB ≠ 实测 ~3MB；150/s/host ≠ 5/core/s）', { size: 8.5 }));
  return scene(720, 460, body, { label: '沙箱选型三维决策表：lite 原语组合共享 host kernel 低安全小开销小于 100ms 创建经 privileged 信任内网评测无 nsjail seccomp 减面不减内核；gVisor 应用内核双内核高 Sentry 19.6MB 固定 syscall 拦截开销 nvproxy 无 DMA 校验 CPU-bound 不可信 CPU 指令无损 ckpt restore GPU arm64 不支持；Kata QEMU VM-per-pod 虚拟化高 guest kernel agent VM boot 仅 QEMU 强隔离 GPU kata-qemu-nvidia-gpu TDX SEV；Firecracker microVM KVM 高 VMM 小于等于 5MiB CI 125 150ms 无 GPU 高密度多租户 snapshot CoW 多次 resume insecure 5 每核每秒；决策路线信任内网单租户 lite 不可信 CPU-bound gVisor 不可信 GPU Kata QEMU nvproxy 高密度多租户快照 FC；GPU 沙箱 FC 排除设备模型硬边界；密度双限内存加创建速率三个来源分离' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/01-sandbox-isolation-mechanisms',
    replacesBlock: 0,
    title: '隔离边界层栈（命题 1）：A 减面不减内核 224 / B workload host 面=∅（除 nvproxy）/ C jailer 24+30 · 9.3×',
    svg: boundaryStack,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/01-sandbox-isolation-mechanisms',
    afterHeading: /^## 3\. /,
    title: 'gVisor 开销三项（命题 2）：η=f_s·Δt 50k×778ns=3.89% · CPU 零开销 · 两表分开读 · Sentry 18.7MiB',
    svg: gvisorOverhead,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/01-sandbox-isolation-mechanisms',
    afterHeading: /^## 4\. /,
    title: 'Kata VM-per-pod 双层边界：guest ns/cgroup 第一层 + KVM 第二层 · shimv2 7→1 · GPU/TDX/SEV 仅 QEMU',
    svg: kataVmPerPod,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/01-sandbox-isolation-mechanisms',
    afterHeading: /^## 5\. /,
    title: 'Firecracker 三个来源：paper <5MB/125ms/150/s vs SPEC CI ≤5MiB/8CPU ms · jailer 24+30 · 快照多次 resume insecure',
    svg: firecrackerCalibers,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/01-sandbox-isolation-mechanisms',
    afterHeading: /^## 6\. /,
    title: '密度（命题 3）：2981/2956/2680（−10.10%）· 32MiB −29.18% · 精确式 (m_ov−m_runc)/(m_w+m_ov) · overhead 148Mi',
    svg: densityK8sWiring,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    replacesBlock: 0,
    title: '温池认领-补货流水线（Little，命题 1）：K=λ·t_boot —— 8/s×125ms=1 vs 45/s×46s=2070',
    svg: warmPoolPipeline,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^## 2\. /,
    title: 'agent-sandbox 编排器非隔离：四 CRD（WarmPool first-class）· RuntimeClass 委托 · Auto Suspend Planned',
    svg: orchestratorCrds,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^### 3\.1 /,
    title: '两 regime：burst ~300/s h=97.30% vs sustained 70-85/s/pool · warm 92ms kops/cold 42-50s GKE 跨环境',
    svg: twoRegimes,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^### 3\.2 /,
    title: '补货 watch-lag（式 2）：100/15=6.67/s/pool · 4 池 26.67<45 drain · 维持须 rate≥168.75 · 分片 4×450',
    svg: refillWatchLag,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^## 4\. /,
    title: '恢复四层条件：825/7=117.9× · FC 定性/SnapStart sub-second/Vera 50ms/agent-sandbox 92ms · 不能直接归因 FC',
    svg: restoreCalibers,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^## 5\. /,
    title: '温池 break-even（命题 2）：pipeline margin 1.565×（λ 消掉）/ sparse 50/h · 边界 78.26/h · 45/s 净 5.85 USD/h',
    svg: breakEven,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^## 6\. /,
    title: '密度双约束（式 5）：E2B 24→240 / FC 48→480（CPU 紧，超卖主杠杆）· 填满 3.2s · Vera 1400-1550/550',
    svg: densityDual,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^## 7\. /,
    title: '三层边界：配额限量 / egress 限面（禁 RFC1918+metadata）/ 唯一性限克隆（VMGenID 只 reseed 内核 PRNG）· automount=false',
    svg: threeLayerBoundary,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^## 8\. /,
    title: 'K8S 四条接线 + roadmap：overhead 1.24 进调度器 / nodeSelector 交集 · Auto Suspend/Resume = Planned 非已实现',
    svg: k8sWiringRoadmap,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/03-sandbox-for-rl-agents',
    replacesBlock: 0,
    title: 'code reward 数据流：rollout→/run_code→SandboxFusion→全过=1→buffer · reward 阶段降 10–30% · lite 无 seccomp',
    svg: codeRewardFlow,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/03-sandbox-for-rl-agents',
    afterHeading: /^### 2\.2 /,
    title: 'lite 五原语减面不减内核：overlayfs/chroot/cgroup v1/netns/pid ns · 无 nsjail/seccomp · 正例与反例',
    svg: liteBoundary,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/03-sandbox-for-rl-agents',
    replacesBlock: 1,
    title: '多轮 agent tool use：generate→tool→sandbox→observation 回填（T 涨）· least-request/sticky · session 保活',
    svg: agentToolLoop,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/03-sandbox-for-rl-agents',
    afterHeading: /^## 4\. /,
    title: '三条正交边界：egress 责任分层 / 文件系统只读 lower+可写 upper / 资源 vs syscall 面 · 多租户必须换内核',
    svg: securityBoundaries,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/03-sandbox-for-rl-agents',
    afterHeading: /^### 5\.1 /,
    title: 'reward 瓶颈（命题 1）：iff n_sbx<λ_code·t_exec=6.1 —— 6 瓶颈（10.67s>10.49s）/7 非 · 闸 256 上界 512',
    svg: rewardBottleneck,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/03-sandbox-for-rl-agents',
    afterHeading: /^### 5\.2 /,
    title: '启动摊薄：冷 92s→T_iter 113.2s（81.5%）vs warm 0.184s→21.4s（5.3×）· kops warm/GKE cold 跨环境',
    svg: bootAmortization,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/03-sandbox-for-rl-agents',
    afterHeading: /^## 6\. /,
    title: '沙箱选型三维：安全 × 开销 × 启动 · GPU 仅 nvproxy/Kata QEMU（FC 排除）· 决策路线四分支',
    svg: sandboxSelection,
  },
];