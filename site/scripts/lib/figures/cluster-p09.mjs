// cluster P9（09-agent-sandbox）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 cluster-p07.mjs（浅色纸面 + 朱砂印章红 #A83228）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。kit edge 显式 portFrom 避端口变异穿卡。
// 彩色描边用 inline style（.dia-edge CSS stroke 会覆盖 stroke presentation attribute）。
// 防御性教学：图只表现隔离边界构成/机制/开销，禁攻击/逃逸示意（威胁模型只读边界与责任划分）。
// 图晚于章 fix（W5 章 fix 闭环 S2 全 addressed process-leak 0 后产图）：caption 与章正文同步——
// warm p50 92ms = kops k8s 1.35.6（cold 42-50s = GKE 1.36.2，跨环境比值仅量级示意）/
// Firecracker 三口径分离（paper <5MB/125ms/150/s v0.20.0 vs homepage <5MiB vs SPECIFICATION CI-enforced ≤5MiB/≤125ms/8CPU ms/>95%）/
// gVisor systrap 默认 ptrace 弃，双表平台不同禁跨混算比值 / restore 四层口径（FC 定性/SnapStart sub-second optimal/Vera 50ms warm sequential/agent-sandbox 92ms）禁裸归因 FC /
// 9.1 命题 3 精确式 (m_ov−m_runc)/(m_w+m_ov)，密度 10.10%/29.18%（忽略 m_runc 高估 12.74%/36.88%）/
// 9.3 t_boot 46s 冷 T_iter 113.2s（reward 81.5%）vs warm 21.4s，5.3×（跨环境组合教学对比）。
// census（无语言围栏 0 计）：9.1 block0 隔离边界层栈；9.2 block0 温池认领-补货流水线；
//   9.3 block0 code reward 数据流 / block1 agent tool use 数据流。
//   9.1 json/yaml、9.2 yaml 教学配置带语言豁免（管线纸面面板逐字保留）。
// 签名插入：9.1 §3 gVisor 开销账 / §4 Kata VM-per-pod / §5 FC 三口径+jailer / §6 密度+K8S 接线；
//           9.2 §2 orchestrator 四 CRD / §3.1 两 regime+watch-lag / §4 恢复四层口径 / §5 break-even / §6 密度双约束 / §7 三层边界；
//           9.3 §5.1 reward 瓶颈判据 / §5.2 启动摊薄 / §6 选型决策。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 cluster-p07 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（L 形/回环/折线通道用 path 直写；渐变引用页面级固定 id）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

/* ============================================================
 * 9.1 §2（block 0）— 隔离边界层栈：同一 workload 三种边界画法（命题 1）
 * ============================================================ */
function boundaryStack() {
  const UID = 'c9a';
  const body = [];
  body.push(cap(36, 24, '隔离边界层栈：同一 workload 三种边界画法 —— A 减面不减内核 / B workload host 面=∅（除 nvproxy）/ C host 面=常量白名单', { size: 11, color: 'var(--ink-soft)' }));

  const wl = node({ id: 'wl', x: 264, y: 42, w: 192, h: 40, role: 'attn', title: 'workload（不可信代码）', sub: '模型生成的代码', titleSize: 10.5, subSize: 7.5 });
  body.push(wl.svg);
  body.push(zone({ x: 36, y: 104, w: 208, h: 216, label: 'A 原语组合（runc）' }));
  body.push(zone({ x: 256, y: 104, w: 208, h: 216, label: 'B gVisor（应用内核）' }));
  body.push(zone({ x: 476, y: 104, w: 208, h: 216, label: 'C Kata/FC（VM）' }));
  // workload → 三列（显式点，避端口变异）
  [[312, 140, 0], [360, 360, 0.3], [408, 580, 0.6]].forEach(([fx, tx, dl], i) => {
    body.push(edge([fx, 82], [tx, 104], { pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(tx, 104, 0, 1));
  });

  // A 列：四原语各自限的对象（内核面全不变）
  body.push(cap(52, 140, 'namespaces — 资源视图（8 类）', { size: 8.3 }));
  body.push(cap(52, 158, 'cgroups v2 — 资源用量（recap 7.2）', { size: 8.3 }));
  body.push(cap(52, 176, 'seccomp — syscall 可达面（白名单）', { size: 8.3 }));
  body.push(cap(52, 194, 'capabilities — 特权操作类', { size: 8.3 }));
  body.push(cap(52, 218, '四原语内核面全不变（减面不减内核）', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(`<g class="dia-node dia-node-attn"><rect x="52" y="232" width="176" height="36" rx="6"/></g>`);
  body.push(cap(140, 247, 'S_allow ⊇ S_app', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(140, 261, '224 起步（下界由 workload 定）', { size: 7.3, anchor: 'middle' }));
  body.push(cap(52, 290, '仍直达本内核：one syscall away', { size: 8 }));
  body.push(cap(52, 306, '视图隔离 ≠ 接口隔离（边界反例）', { size: 8, color: 'var(--seal-deep)' }));

  // B 列：Sentry 应用内核
  const sentry = node({ id: 'sentry', x: 272, y: 130, w: 176, h: 34, role: 'proj', title: 'Sentry（Go 应用内核）', titleSize: 9.5 });
  body.push(sentry.svg);
  body.push(cap(272, 184, 'syscall 全拦截 · no-passthrough', { size: 8 }));
  body.push(cap(272, 200, 'Gofer sidecar 管文件系统递 fd', { size: 8 }));
  body.push(cap(272, 216, 'platform：systrap 默认（ptrace 弃）', { size: 8 }));
  body.push(`<g class="dia-node dia-node-norm"><rect x="272" y="232" width="176" height="36" rx="6"/></g>`);
  body.push(cap(360, 247, 'workload host 面 = ∅', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(360, 261, '例外：nvproxy GPU ioctl allowlist', { size: 7.3, anchor: 'middle' }));
  body.push(cap(272, 290, 'Sentry 自身仅最小 host syscall 子集', { size: 8 }));
  body.push(cap(272, 306, '双内核不共享代码（防御性边界）', { size: 8, color: 'var(--seal-deep)' }));

  // C 列：guest kernel + KVM 双层
  const guest = node({ id: 'guest', x: 492, y: 130, w: 176, h: 34, role: 'cache', title: 'guest kernel（完整 syscall 面）', titleSize: 8.8 });
  body.push(guest.svg);
  body.push(cap(492, 184, 'VM 内 ns/cgroup = 第一层边界', { size: 8 }));
  body.push(cap(492, 200, 'KVM 硬件虚拟化 = 第二层边界', { size: 8 }));
  body.push(cap(492, 216, 'host 只见 VMM 自身接口面', { size: 8 }));
  body.push(`<g class="dia-node dia-node-op"><rect x="492" y="232" width="176" height="36" rx="6"/></g>`);
  body.push(cap(580, 247, 'S_jail = 24 syscalls + 30 ioctls', { mono: true, size: 7.8, anchor: 'middle' }));
  body.push(cap(580, 261, '22 个 KVM ioctl · 与 workload 解耦', { size: 7.3, anchor: 'middle' }));
  body.push(cap(492, 290, 'QEMU 路线 VMM 面 270（宽一个量级）', { size: 8 }));
  body.push(cap(492, 306, 'FC 最小设备模型（5 devices）', { size: 8, color: 'var(--seal-deep)' }));

  // 三列 → host 内核
  const host = node({ id: 'host', x: 36, y: 344, w: 648, h: 40, role: 'data', title: 'host Linux 内核（单体内核）', sub: 'A：宽面直达 · B/C：只见运行时自身面（Sentry 最小子集 / jailer 白名单）', titleSize: 10.5, subSize: 7.5 });
  body.push(host.svg);
  [[140, '宽面直达', 0.9], [360, 'Sentry 自身面', 1.2], [580, 'jailer 白名单', 1.5]].forEach(([x, lab, dl], i) => {
    body.push(edge([x, 320], [x, 344], { pulse: true, dur: 0.9, delay: dl, uid: UID, eid: `h${i}` }));
    body.push(arrowHead(x, 344, 0, 1));
    body.push(cap(x + 8, 336, lab, { size: 7.5 }));
  });

  body.push(cap(36, 408, '命题 1：A S_allow⊇S_app 下界随 workload 增长；B workload host 面=∅（除 nvproxy GPU ioctl）；C host 面=S_jail 常量上界（与 guest 解耦）', { size: 9 }));
  body.push(cap(36, 426, '数字代入：典型 Ubuntu 224 syscalls + 52 ioctls vs jailer 24 → 224/24 ≈ 9.3×（两数不同源、同单位，量级对照非同机实测）；平凡应用也要 15', { size: 9 }));
  body.push(cap(36, 444, '防御性教学：只读边界有几层、各层共享什么；假设越强（越不依赖单内核无缺陷）开销越大（§3/§5/§6）—— 隔离强度-开销权衡的结构来源', { size: 9, color: 'var(--seal-deep)' }));
  return scene(720, 462, body, { label: '隔离边界层栈同一 workload 三种边界画法：A 原语组合 namespaces cgroups seccomp capabilities 减面不减内核 S_allow 包含 S_app 224 起步仍直达 host 内核 one syscall away；B gVisor Sentry Go 应用内核 syscall 全拦截 no-passthrough Gofer 管文件系统 systrap 默认 ptrace 弃 workload host 面空集除 nvproxy GPU ioctl allowlist 双内核不共享代码；C Kata FC guest kernel 完整 syscall 面 VM 内 ns cgroup 第一层 KVM 第二层 host 面等于 jailer 常量 24 syscalls 加 30 ioctls 其中 22 KVM 与 workload 解耦 QEMU 270 宽一个量级；命题 1 三种缩法 224 除 24 约 9.3 倍量级对照；防御性教学只读边界构成' }).svg();
}

/* ============================================================
 * 9.1 §3（afterHeading）— gVisor 开销三项分解（命题 2）+ 双表禁跨混
 * ============================================================ */
function gvisorOverhead() {
  const UID = 'c9b';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'gVisor 开销三项分解（命题 2）：启动 + 常驻 + f_s·Δt 运行时 —— CPU 指令执行本身零额外开销（无第四项）', { size: 11.5, color: 'var(--ink-soft)' }));

  const wl = node({ id: 'wl', x: 36, y: 48, w: 130, h: 48, role: 'attn', title: 'workload', sub: 'syscall / CPU 指令', titleSize: 9.5, subSize: 7 });
  const plat = node({ id: 'plat', x: 206, y: 48, w: 180, h: 48, role: 'proj', title: 'platform：systrap（默认）', sub: 'TRAP→SIGSYS→共享内存', titleSize: 9, subSize: 6.8 });
  const sen = node({ id: 'sen', x: 426, y: 48, w: 130, h: 48, role: 'norm', title: 'Sentry', sub: 'Go 实现内核语义', titleSize: 9.5, subSize: 7 });
  const hk = node({ id: 'hk', x: 596, y: 48, w: 88, h: 48, role: 'data', title: 'host 内核', sub: '最小子集', titleSize: 9, subSize: 7 });
  nodes.push(wl, plat, sen, hk); body.push(wl.svg, plat.svg, sen.svg, hk.svg);
  [[wl, plat, 0], [plat, sen, 0.3], [sen, hk, 0.6]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  // CPU 指令旁路：不经 Sentry，零开销（虚线静态 + 标注）
  const bypass = 'M101 96 V124 H640 V96';
  body.push(`<path class="dia-edge dash" d="${bypass}"/>`);
  body.push(arrowHead(640, 96, 0, -1));
  body.push(cap(370, 138, 'CPU 指令直接在硬件执行：不模拟、零额外开销（官方逐字 "no runtime cost imposed for CPU operations"）', { size: 8.3, anchor: 'middle' }));

  body.push(zone({ x: 36, y: 154, w: 316, h: 132, label: '式 (2) η_ov = f_s·Δt·10⁻⁹（运行时项）' }));
  body.push(cap(52, 188, 'f_s=50000、Δt=778 ns（systrap-opt）', { mono: true, size: 8.3 }));
  body.push(cap(52, 206, 'η_ov = 50000×778×10⁻⁹ = 3.89%', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 230, 'f_s      ptrace     systrap    opt', { mono: true, size: 7.5 }));
  body.push(cap(52, 246, '10k     15.16%     2.14%     0.78%', { mono: true, size: 7.5 }));
  body.push(cap(52, 262, '50k     75.81%    10.69%     3.89%', { mono: true, size: 7.5 }));
  body.push(cap(52, 278, '100k   151.61%†   21.37%     7.78%', { mono: true, size: 7.5 }));
  body.push(zone({ x: 368, y: 154, w: 316, h: 132, label: '双表分离：平台不同，禁跨表混算比值' }));
  body.push(cap(384, 188, 'perf CSV（n1-standard-4 / 4.19，ptrace 时代）：', { size: 7.8 }));
  body.push(cap(384, 204, 'runc 1939 / runsc-ptrace 38219 / kvm 763 ns', { mono: true, size: 7.8 }));
  body.push(cap(384, 224, 'systrap blog（n2-standard-4 / debian-11）：', { size: 7.8 }));
  body.push(cap(384, 240, 'native 239 / ptrace 15400 / systrap 2376', { mono: true, size: 7.8 }));
  body.push(cap(384, 256, '/ systrap-opt 1017 ns（getpid tight-loop）', { mono: true, size: 7.8 }));
  body.push(cap(384, 278, '表内比值 64.4×/9.9×/4.3×；禁 38219÷239', { size: 7.8, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 300, w: 316, h: 104, label: '常驻内存（式 3，density.csv ptrace 时代）' }));
  body.push(cap(52, 334, 'm_overhead = 23695032.32 − 4092149.76 B', { mono: true, size: 7.8 }));
  body.push(cap(52, 352, '= 19602882.56 B ≈ 18.7 MiB（Sentry 固定）', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 372, '启动非主项：runc 1193 vs runsc 1144 ms', { size: 7.8 }));
  body.push(cap(52, 388, '（Docker 主导）；redis ~1GB 占比摊薄到 2.0%', { size: 7.8 }));
  body.push(zone({ x: 368, y: 300, w: 316, h: 104, label: 'workload 结构：开销由 syscall 频率定' }));
  body.push(cap(384, 334, 'Build ABSL（编译）1.53× · Redis SET 1.43×', { size: 8 }));
  body.push(cap(384, 352, 'Tensorflow 1.16× · ffmpeg 1.06×（CPU-bound）', { size: 8 }));
  body.push(cap(384, 372, 'agent 工具沙箱（文件/网络/process）= 主承担者', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 388, 'CPU-bound 数值计算沙箱运行时开销小', { size: 8 }));

  body.push(cap(36, 424, 'Δt 取 blog 表内增量：ptrace 15161 / systrap 2137 / systrap-opt 778 ns；getpid 是最便宜 syscall，真实文件/网络经 Gofer/VFS 更贵 —— 此账是下界量级', { size: 9 }));
  body.push(cap(36, 442, '† ptrace 100k/s 需 1.516 s/s（>100% 不可持续，tight-loop 上限 ≈ 10⁹/15400 ≈ 64.9k/s）；systrap-opt 把同一负载压到个位数百分比', { size: 9 }));
  body.push(cap(36, 460, '坑：拿 CSV 38219 ns 当现状 —— ptrace 时代数字高估一个量级；现状引 systrap blog 或自测，两表分引各带平台条件', { size: 9, color: 'var(--seal-deep)' }));
  return scene(720, 478, body, { label: 'gVisor 开销三项分解命题 2：启动加常驻加 f_s 乘 Δt 运行时，CPU 指令直接硬件执行零额外开销无第四项；systrap 默认经 seccomp TRAP SIGSYS 共享内存通知 Sentry，Gofer 管文件系统；式 2 η_ov 等于 f_s 乘 Δt 乘 10 负 9 次方，50000 乘 778ns 等于 3.89%，频率网格 10k 50k 100k 对应 ptrace 15.16 75.81 151.61 不可持续 systrap-opt 0.78 3.89 7.78；双表分离 perf CSV n1-standard-4 ptrace 时代 1939 38219 763 vs blog n2-standard-4 native 239 ptrace 15400 systrap 2376 opt 1017 禁跨表混算；常驻 Sentry 18.7 MiB 启动非主项 Docker 主导；workload 编译 1.53 Redis 1.43 TF 1.16 ffmpeg 1.06 agent 工具沙箱主承担' }).svg();
}

/* ============================================================
 * 9.1 §4（afterHeading）— Kata VM-per-pod 双层边界 + shimv2 进程账
 * ============================================================ */
function kataVmPerPod() {
  const UID = 'c9c';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'Kata VM-per-pod：一个 Pod 一个 VM —— guest 内 ns/cgroup 是第一层，KVM VM 边界是第二层（不是替代第一层）', { size: 11.5, color: 'var(--ink-soft)' }));

  const pod = node({ id: 'pod', x: 36, y: 48, w: 128, h: 48, role: 'attn', title: 'Pod（N=3 容器）', sub: 'CRI annotation: sandbox', titleSize: 9, subSize: 6.5 });
  const shim = node({ id: 'shim', x: 194, y: 48, w: 150, h: 48, role: 'proj', title: 'shimv2（1 shim/Pod）', sub: '旧架构 2N+1 = 7 shims', titleSize: 9, subSize: 6.8 });
  const virt = node({ id: 'virt', x: 374, y: 48, w: 128, h: 48, role: 'op', title: 'virtcontainers', sub: '核心库', titleSize: 9, subSize: 7 });
  const hyp = node({ id: 'hyp', x: 532, y: 48, w: 152, h: 48, role: 'norm', title: 'hypervisor 进程', sub: '独立 cgroup + netns', titleSize: 9, subSize: 6.8 });
  nodes.push(pod, shim, virt, hyp); body.push(pod.svg, shim.svg, virt.svg, hyp.svg);
  [[pod, shim, 0], [shim, virt, 0.3], [virt, hyp, 0.6]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  body.push(zone({ x: 36, y: 126, w: 648, h: 176, label: 'VM（第二层边界：KVM 硬件虚拟化）—— Pod 内多容器共享这个 VM' }));
  const gk = node({ id: 'gk', x: 52, y: 162, w: 180, h: 42, role: 'cache', title: 'guest kernel（Linux）', sub: '完整 syscall 面 · 兼容性好', titleSize: 9, subSize: 6.8 });
  const agent = node({ id: 'agent', x: 480, y: 162, w: 180, h: 42, role: 'norm', title: 'kata-agent（Rust）', sub: '每 VM 单进程 · ttRPC over VSOCK', titleSize: 9, subSize: 6.5 });
  nodes.push(gk, agent); body.push(gk.svg, agent.svg);
  body.push(edge(hyp, agent, { nodes, portFrom: hyp.bottom, portTo: agent.top, pulse: true, dur: 0.9, delay: 0.9, uid: UID, eid: 'v' }));
  body.push(arrowHead(agent.top[0], agent.top[1], 0, 1));
  [0, 1, 2].forEach((i) => {
    body.push(`<g class="dia-node dia-node-data"><rect x="${52 + i * 120}" y="226" width="110" height="28" rx="6"/></g>`);
    body.push(cap(107 + i * 120, 244, `container ${i + 1}`, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(52, 278, 'guest 内 ns/cgroup = 第一层边界（容器间隔离）', { size: 8.3 }));
  body.push(cap(480, 226, 'host 可达面 = hypervisor 自身接口面', { size: 8 }));
  body.push(cap(480, 242, '（命题 1 C 路线，guest syscall 困在 guest）', { size: 7.6 }));
  body.push(cap(480, 262, 'GPU/TDX/SEV-SNP 仅 QEMU 路线', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(480, 278, 'kata-qemu-nvidia-gpu-*（FC/CH 无 GPU）', { size: 7.4 }));

  body.push(zone({ x: 36, y: 316, w: 316, h: 86, label: 'shimv2 进程账（控制面密度）' }));
  body.push(cap(52, 350, 'N=3：旧 2N+1 = 7 shims → shimv2 1 个', { mono: true, size: 8.3 }));
  body.push(cap(52, 368, '节点侧管理开销随 Pod 数线性缩', { size: 8.3 }));
  body.push(cap(52, 386, '数据面内存密度账归 §6 命题 3', { size: 8 }));
  body.push(zone({ x: 368, y: 316, w: 316, h: 86, label: 'hypervisor 矩阵（能力边界）' }));
  body.push(cap(384, 350, 'QEMU（C）：GPU ✓ TDX ✓ SEV-SNP ✓', { mono: true, size: 8 }));
  body.push(cap(384, 368, 'CH/FC/Dragonball/StratoVirt（Rust）：全 ✗', { mono: true, size: 7.6 }));
  body.push(cap(384, 386, '每 runtime 配置绑定单一 hypervisor', { size: 7.8 }));

  body.push(cap(36, 424, '与 gVisor 边界哲学相反：gVisor 用户态重写内核（不共享 host 代码），Kata 硬件虚拟化上复用完整 guest 内核 —— 选型 = 愿意把信任放在哪层代码上', { size: 9 }));
  body.push(cap(36, 442, 'K8S 接线：RuntimeClass（1.12 alpha / containerd 1.2.0）；旧 io.kubernetes.cri.untrusted-workload annotation 已弃用（§6）', { size: 9 }));
  return scene(720, 460, body, { label: 'Kata VM-per-pod 一个 Pod 一个 VM：CRI annotation sandbox 建新 VM，containerd-shim-kata-v2 one shim per Pod 旧架构 2N+1 等于 7 shims 降到 1，virtcontainers 核心库到 hypervisor 进程独立 cgroup netns；VM 内 guest kernel Linux 完整 syscall 面兼容性好，kata-agent Rust 每 VM 单进程 ttRPC over VSOCK，三容器共享 VM guest 内 ns cgroup 第一层边界 KVM 第二层不是替代；host 可达面等于 hypervisor 自身接口面命题 1 C 路线；GPU TDX SEV-SNP 仅 QEMU kata-qemu-nvidia-gpu FC CH 无 GPU；与 gVisor 重写内核哲学相反信任放在哪层代码' }).svg();
}

/* ============================================================
 * 9.1 §5（afterHeading）— Firecracker 三口径分离 + jailer + 快照安全边界
 * ============================================================ */
function firecrackerCalibers() {
  const UID = 'c9d';
  const body = [];
  body.push(cap(36, 24, 'Firecracker 三口径分离：paper（v0.20.0/2020）vs homepage vs SPECIFICATION（CI-enforced）—— 每个数字带来源 + 量的对象 + 条件', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 208, h: 148, label: 'paper §1（v0.20.0，m5d.metal）' }));
  body.push(cap(52, 78, '<5 MB / <125 ms', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 96, '150 microVMs/s/host', { mono: true, size: 8.5 }));
  body.push(cap(52, 116, '每容器整体承诺（含 guest 侧）', { size: 7.8 }));
  body.push(cap(52, 132, 'minimal guest kernel 配置', { size: 7.5 }));
  body.push(cap(52, 152, '§5.2 实测 VMM ~3 MB', { size: 7.8 }));
  body.push(cap(52, 168, '（CH ~13 / QEMU ~131 MB）', { size: 7.5 }));
  body.push(zone({ x: 256, y: 44, w: 208, h: 148, label: 'homepage（营销口径）' }));
  body.push(cap(272, 78, '<5 MiB / <125 ms / 150/s', { mono: true, size: 8.5 }));
  body.push(cap(272, 98, '每 VM 开销', { size: 7.8 }));
  body.push(cap(272, 116, '5 emulated devices', { size: 7.8 }));
  body.push(cap(272, 134, 'jailer second line of defense', { size: 7.5 }));
  body.push(cap(272, 154, 'design.md：5/core/s', { mono: true, size: 8 }));
  body.push(cap(272, 170, '（36 核例 180/s，禁与 150/s 换算）', { size: 7 }));
  body.push(zone({ x: 476, y: 44, w: 208, h: 148, label: 'SPECIFICATION（CI-enforced 现状）' }));
  body.push(cap(492, 78, 'VMM threads ≤5 MiB', { mono: true, size: 8.3 }));
  body.push(cap(492, 96, 'InstanceStart→init ≤125 ms', { mono: true, size: 7.6 }));
  body.push(cap(492, 114, 'VMM 启动 ≤8 CPU ms', { mono: true, size: 8.3 }));
  body.push(cap(492, 132, 'compute-only guest CPU', { size: 7.8 }));
  body.push(cap(492, 148, '>95% bare-metal', { mono: true, size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(492, 168, '1 vCPU+128 MiB+FC-tuned kernel', { size: 6.8 }));

  body.push(zone({ x: 36, y: 206, w: 316, h: 118, label: '启动增量账（官方增量项加减）' }));
  body.push(cap(52, 240, 'minimal 125 → production 150 ms（+25）', { mono: true, size: 8 }));
  body.push(cap(52, 258, 'Ubuntu 18.04 发行 kernel +900 → 1025 ms', { mono: true, size: 8 }));
  body.push(cap(52, 276, '关 serial 省 ≤70 → 55 ms；静态网络 +~20', { mono: true, size: 8 }));
  body.push(cap(52, 296, '并发 boot p99 不敏感：50→100 并发只 +7 ms', { size: 8 }));
  body.push(cap(52, 312, '（FC-pre 146→153 ms；kernel 解压 +~40 ms）', { size: 7.6 }));
  body.push(zone({ x: 368, y: 206, w: 316, h: 118, label: 'jailer 第二道防线（防御性边界构成）' }));
  body.push(cap(384, 240, 'chroot + pid/net ns + 丢特权 + seccomp-bpf', { size: 8 }));
  body.push(cap(384, 258, '白名单 24 syscalls + 30 ioctls（22 KVM）', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 276, 'chroot 仅 binary/tun/cgroup/该 VM 资源', { size: 7.8 }));
  body.push(cap(384, 296, 'jail 创建延迟随 host mount points 超线性', { size: 8 }));
  body.push(cap(384, 312, '（0 mount 2× / 500 mount 10×，10 jails 并行）', { size: 7.6 }));

  body.push(zone({ x: 36, y: 338, w: 316, h: 96, label: '快照与唯一性税' }));
  body.push(cap(52, 372, 'MAP_PRIVATE + CoW anonymous，按需页加载', { size: 8 }));
  body.push(cap(52, 390, '多次 resume 同一快照 = insecure（官方逐字）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 408, 'VMGenID 只 reseed 内核 PRNG；应用层 token/', { size: 7.8 }));
  body.push(cap(52, 424, '随机数仍复制，唯一性应用层自保（9.2 fork）', { size: 7.8 }));
  body.push(zone({ x: 368, y: 338, w: 316, h: 96, label: 'egress 责任外置 + 代码面' }));
  body.push(cap(384, 372, 'FC 不做网络过滤：guest egress 全 untrusted', { size: 8 }));
  body.push(cap(384, 390, 'host-level 过滤是 host 责任（9.2 §7 接）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 408, '~50k 行 Rust（比 QEMU >1.4M 少 96%）', { size: 8 }));
  body.push(cap(384, 424, '最小设备模型 = 边界窄 = 可审计面小', { size: 8 }));

  body.push(cap(36, 456, '三口径必注：<5 MB（整体承诺）≠ ≤5 MiB（VMM threads）≠ ~3 MB（实测 VMM 进程）；150/s/host（paper 实测上限）≠ 5/core/s（设计速率），禁互相换算', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 474, '125 ms 是 minimal config（serial 关、最小 kernel+rootfs）；production kernel+userland 是 150 ms（paper §5.4 逐字）；快照锚只引 repo docs（paper 无快照章节）', { size: 9 }));
  return scene(720, 492, body, { label: 'Firecracker 三口径分离：paper v0.20.0 2020 m5d.metal 小于 5MB 小于 125ms 150 microVMs 每秒每 host 每容器整体承诺含 guest 侧，§5.2 实测 VMM 约 3MB CH 13 QEMU 131；homepage 营销口径小于 5MiB 125ms 150 每秒 5 emulated devices jailer 第二道防线，design.md 5 每核每秒 36 核 180 禁与 150 换算；SPECIFICATION CI-enforced VMM threads 小于等于 5MiB InstanceStart 到 init 小于等于 125ms VMM 启动 8 CPU ms compute-only guest CPU 大于 95% bare-metal；启动增量 minimal 125 production 150 Ubuntu kernel 加 900 得 1025 关 serial 省 70 得 55 并发 p99 50 到 100 只加 7ms；jailer chroot ns 丢特权 seccomp 24 syscalls 30 ioctls 22 KVM mount points 超线性 2 倍 10 倍；快照 MAP_PRIVATE CoW 多次 resume insecure VMGenID 只 reseed 内核 PRNG 应用层唯一性自保；egress 责任外置 host 50k 行 Rust 最小设备模型' }).svg();
}

/* ============================================================
 * 9.1 §6（afterHeading）— 密度账命题 3（精确式）+ K8S PSS/RuntimeClass 接线
 * ============================================================ */
function densityK8sWiring() {
  const UID = 'c9e';
  const body = [];
  body.push(cap(36, 24, '密度账（命题 3）+ K8S 接线：D = ⌊m_node/(m_w+m_overhead)⌋ —— 损失精确式 (m_ov−m_runc)/(m_w+m_ov)，基线减项不可省', { size: 11, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, '脊节点 48 核 / 384 GiB（m_node = 393216 MiB）、m_w = 128 MiB（教学几何；条宽 ∝ D，unit 0.17 px/个）', { size: 9 }));
  const rows = [
    ['runc', 64, 507, 'dia-bar-ink', '2981 · ov 3.9 MiB', undefined],
    ['Firecracker', 94, 503, 'dia-bar-seal', '2956 · −0.84%', undefined],
    ['gVisor', 124, 456, 'dia-bar-warm', '2680 · −10.10%', 'var(--seal-deep)'],
  ];
  rows.forEach(([name, y, w, cls, lab, col]) => {
    body.push(cap(36, y + 14, name, { mono: true, size: 8.5 }));
    body.push(`<rect class="dia-bar ${cls}" x="110" y="${y}" width="${w}" height="20" rx="3"${cls === 'dia-bar-seal' ? ' opacity="0.8"' : ''}/>`);
    body.push(cap(118 + w, y + 14, lab, { mono: true, size: 8, color: col }));
  });

  body.push(zone({ x: 36, y: 162, w: 316, h: 112, label: 'm_w = 32 MiB：固定开销放大密度代价' }));
  body.push(cap(52, 196, 'runc D = 10952 / gVisor D = 7756', { mono: true, size: 8.5 }));
  body.push(cap(52, 214, '损失放大到 29.18%（式 4 下取整口径）', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(52, 234, '精确式 (m_ov−m_runc)/(m_w+m_ov)：', { mono: true, size: 8 }));
  body.push(cap(52, 252, '连续值 128 MiB 10.08% / 32 MiB 29.18%', { mono: true, size: 8 }));
  body.push(cap(52, 268, '忽略 m_runc 高估：12.74%/36.88%（误差恒正）', { size: 7.5 }));
  body.push(zone({ x: 368, y: 162, w: 316, h: 112, label: '命题 3 读数' }));
  body.push(cap(384, 196, '损失比对 m_w 单调减（分子正常数、分母随 m_w 增）', { size: 8 }));
  body.push(cap(384, 214, '—— 沙箱越小，固定开销的密度代价越大', { size: 8 }));
  body.push(cap(384, 234, '128 MiB 三路线密度差 ≤10.1%：隔离的价格', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(384, 250, '主要不在内存密度，而在 syscall 延迟（§3）与启动（§5）', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(384, 268, '内存承诺口径：FC demand paging 物理可更低（超卖 >20×/10×）', { size: 7.2 }));

  body.push(zone({ x: 36, y: 288, w: 316, h: 118, label: 'RuntimeClass overhead（stable 1.24）进调度器' }));
  body.push(cap(52, 322, 'handler runsc 映射 CRI；不存在 → Pod Failed', { size: 8 }));
  body.push(cap(52, 340, 'podFixed memory 20Mi（Sentry 18.7 圆整，教学）', { mono: true, size: 7.6 }));
  body.push(cap(52, 358, '有效 request = 128 + 20 = 148 Mi', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 376, '不声明 overhead → Sentry 占用无人记账，密度账失真', { size: 7.8 }));
  body.push(cap(52, 394, 'scheduling nodeSelector admission 交集 / tolerations 并集', { size: 7.2 }));
  body.push(zone({ x: 368, y: 288, w: 316, h: 118, label: 'PSS 三 profile + PSA（namespace label）' }));
  body.push(cap(384, 322, 'Privileged / Baseline / Restricted（cumulative）', { size: 8 }));
  body.push(cap(384, 340, 'PSA enforce/audit/warn × 三 level；enforce 只作用 Pod', { size: 7.6 }));
  body.push(cap(384, 358, 'sandboxed 无统一 profile：放宽由部署方威胁模型定', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 376, 'privileged: true always Unconfined（seccomp 不生效）', { size: 7.6 }));
  body.push(cap(384, 394, 'Restricted：seccompProfile 必须 + capabilities drop ALL', { size: 7.2 }));

  body.push(cap(36, 428, '舍入注：密度按精确 overhead（3.9026/18.6948 MiB）重算；圆整显示值 3.9/18.7 重算 32 MiB 行得 10953/7755（差 1），128 MiB 行不变（2981/2680）', { size: 8.5 }));
  body.push(cap(36, 446, '与 1.2 GPU 共享 / 7.2 CAT-MBA 权衡同构：硬边界保确定性、代价开销与密度；软边界保开销与密度、代价更宽可达面 —— 旋钮是「边界画在哪层内核」', { size: 9 }));
  return scene(720, 464, body, { label: '密度账命题 3 加 K8S 接线：D 等于下取整 m_node 除 m_w 加 m_overhead，脊节点 393216 MiB m_w 128，runc 2981 Firecracker 2956 减 0.84% gVisor 2680 减 10.10%；m_w 32 MiB runc 10952 gVisor 7756 损失放大 29.18%；损失精确式 m_ov 减 m_runc 除 m_w 加 m_ov 基线减项不可省，连续值 10.08 与 29.18，忽略 m_runc 高估 12.74 36.88 误差恒正；128 MiB 密度差小于等于 10.1% 隔离价格主项在 syscall 延迟与启动非内存密度；RuntimeClass overhead stable 1.24 podFixed 20Mi 有效 request 128 加 20 等于 148Mi 不声明调度层失真；PSS 三 profile PSA enforce audit warn sandboxed 无统一 profile privileged always Unconfined；舍入注精确 overhead 重算' }).svg();
}

/* ============================================================
 * 9.2 §3（block 0）— 温池认领-补货流水线（Little's law，命题 1）
 * ============================================================ */
function warmPoolPipeline() {
  const UID = 'c9f';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, '温池认领-补货流水线（steady state）：K_pool = λ·t_boot（Little\'s law）—— 创建延迟是池尺寸的主导因子', { size: 11.5, color: 'var(--ink-soft)' }));

  const claim = node({ id: 'claim', x: 36, y: 56, w: 120, h: 48, role: 'attn', title: 'claim 到达 λ', sub: '45/s（脊，Poisson）', titleSize: 9.5, subSize: 7 });
  const pool = node({ id: 'pool', x: 216, y: 56, w: 160, h: 48, role: 'cache', title: 'Ready 池 K_pool', sub: 'pre-warmed 副本（controller 调谐）', titleSize: 9.5, subSize: 6.5 });
  const used = node({ id: 'used', x: 436, y: 56, w: 130, h: 48, role: 'norm', title: '沙箱在用', sub: '绑定一个 Ready pod', titleSize: 9.5, subSize: 7 });
  const refill = node({ id: 'refill', x: 216, y: 180, w: 160, h: 56, role: 'proj', title: '补货流水线', sub: '创建 t_boot · 在制 = λ×t_boot', titleSize: 9.5, subSize: 6.8 });
  nodes.push(claim, pool, used, refill); body.push(claim.svg, pool.svg, used.svg, refill.svg);
  body.push(edge(claim, pool, { nodes, portFrom: claim.right, portTo: pool.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(pool.left[0], pool.left[1], 1, 0));
  body.push(edge(pool, used, { nodes, portFrom: pool.right, portTo: used.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(used.left[0], used.left[1], 1, 0));
  body.push(cap(388, 70, '绑定', { size: 8 }));
  body.push(edge(pool, refill, { nodes, portFrom: pool.bottom, portTo: refill.top, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(arrowHead(refill.top[0], refill.top[1], 0, 1));
  body.push(cap(306, 146, 'drain 一个 → 触发补货一个', { size: 8 }));
  const loop = 'M376 208 H420 V120 H330 V104';
  body.push(`<path class="dia-edge" d="${loop}"/>`);
  body.push(arrowHead(330, 104, 0, -1));
  body.push(pathPulse(loop, { dur: 2.0, delay: 0.9 }));
  body.push(cap(428, 146, '回 Ready 池', { size: 8 }));

  body.push(zone({ x: 36, y: 264, w: 316, h: 112, label: '命题 1：K_pool = λ·t_boot（residence 下界）' }));
  body.push(cap(52, 298, 'FC paper：8/s × 0.125 s = 1 pooled VM', { mono: true, size: 8.3 }));
  body.push(cap(52, 316, '脊：45/s × 46 s = 2070 个', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 336, 't_boot 差 368×（125ms microVM vs 46s Pod 冷启动）', { size: 7.8 }));
  body.push(cap(52, 354, '创建延迟主导池尺寸 —— 快照/预启动要攻的量（§4）', { size: 7.8 }));
  body.push(zone({ x: 368, y: 264, w: 316, h: 112, label: '两 regime（§3.1，详见下图）' }));
  body.push(cap(384, 298, 'burst：只 drain 不补货，h = min(1, K/B)', { size: 8.3 }));
  body.push(cap(384, 316, '3600/3700 = 97.30%（~300 claims/s）', { mono: true, size: 8.3 }));
  body.push(cap(384, 336, 'sustained：补货须跟上，r_eff×n_pools ≥ λ', { size: 8.3 }));
  body.push(cap(384, 354, '~70-85/s/pool（workqueue + scheduler qps 50）', { mono: true, size: 7.6 }));

  body.push(cap(36, 398, '口径注：t_boot = 46s 是官方 cold 42-50s p50 区间中点（GKE 1.36.2，含调度+拉镜像+运行时+ready）；125ms 是 Firecracker microVM 创建 —— 同公式不同层', { size: 9 }));
  body.push(cap(36, 416, '证明三步：每沙箱在池子系统必经历完整创建 t_boot（W ≥ t_boot）→ Little 恒等式 K = λW → 补货节奏恰好匹配认领（ready 等待 → 0）时取等', { size: 9 }));
  body.push(cap(36, 434, '温池是 first-class CRD（SandboxWarmPool）：尺寸/补货/认领绑定全由 controller 调谐，不是「自己写 Deployment 预启动」的民间方案（§2）', { size: 9 }));
  return scene(720, 452, body, { label: '温池认领补货流水线 steady state：claim 到达 λ 45 每秒绑定 Ready 池 K_pool 一个沙箱在用，drain 一个触发补货一个，补货流水线创建 t_boot 在制等于 λ 乘 t_boot 回 Ready 池；命题 1 K_pool 等于 λ 乘 t_boot，residence 下界 W 大于等于 t_boot，Little 恒等式取等条件 ready 等待趋零；FC paper 8 每秒乘 125ms 等于 1 pooled VM，脊 45 每秒乘 46s 等于 2070，t_boot 差 368 倍创建延迟主导池尺寸；burst 只 drain h 等于 3600 除 3700 等于 97.30%，sustained 70 到 85 每秒每池；t_boot 46s 是 GKE cold 42 到 50s 中点含调度拉镜像，125ms 是 microVM 创建同公式不同层；SandboxWarmPool first-class CRD' }).svg();
}

/* ============================================================
 * 9.2 §2（afterHeading）— agent-sandbox orchestrator 四 CRD + RuntimeClass 委托
 * ============================================================ */
function orchestratorCrds() {
  const UID = 'c9g';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'agent-sandbox 是 orchestrator，不是隔离实现：隔离委托 RuntimeClass 指向的运行时（gVisor/Kata）—— 策略与机制分离', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(36, 48, 'README Scope 逐字："It delegates low-level container isolation to secure \'Sandbox Runtimes\' ... (via RuntimeClass)"', { mono: true, size: 8 }));

  const crds = [
    ['sbx', 36, 150, 'Sandbox', 'single stateful pod', '稳定 identity + persistent storage', 'data'],
    ['tpl', 198, 150, 'SandboxTemplate', '可复用模板', 'runtimeClassName/resources 预置', 'proj'],
    ['clm', 360, 150, 'SandboxClaim', '从温池认领', '绑定一个已 Ready 的 warm pod', 'attn'],
    ['wpl', 522, 162, 'SandboxWarmPool', '预启动池（first-class）', 'controller 维护 pre-warmed 副本', 'cache'],
  ];
  crds.forEach(([id, x, w, title, l1, l2, role]) => {
    const n = node({ id, x, y: 64, w, h: 62, role, title, sub: l1, titleSize: 9.5, subSize: 6.8 });
    nodes.push(n); body.push(n.svg);
    body.push(cap(x + w / 2, 118, l2, { size: 6.8, anchor: 'middle' }));
  });

  const rc = node({ id: 'rc', x: 198, y: 172, w: 150, h: 44, role: 'op', title: 'RuntimeClass', sub: 'handler 映射 CRI（9.1 §6）', titleSize: 9.5, subSize: 6.8 });
  const rt = node({ id: 'rt', x: 420, y: 172, w: 190, h: 44, role: 'norm', title: 'gVisor / Kata（9.1）', sub: 'orchestrator 不实现隔离', titleSize: 9.5, subSize: 6.8 });
  nodes.push(rc, rt); body.push(rc.svg, rt.svg);
  body.push(edge(nodes[1], rc, { nodes, portFrom: nodes[1].bottom, portTo: rc.top, pulse: true, dur: 0.9, delay: 0.3, uid: UID, eid: 'd' }));
  body.push(arrowHead(rc.top[0], rc.top[1], 0, 1));
  body.push(edge(rc, rt, { nodes, portFrom: rc.right, portTo: rt.left, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'e' }));
  body.push(arrowHead(rt.left[0], rt.left[1], 1, 0));
  body.push(cap(36, 196, '隔离委托链：', { size: 8.5 }));
  body.push(cap(36, 212, 'Template 预置 runtimeClassName', { size: 7.5 }));

  body.push(zone({ x: 36, y: 240, w: 316, h: 104, label: '生命周期四态（core 已有）' }));
  body.push(cap(52, 274, '创建（冷启动或 warm adoption）→ 运行', { size: 8.3 }));
  body.push(cap(52, 292, 'pause/resume（state 存 persistent storage）', { size: 8.3 }));
  body.push(cap(52, 310, '销毁（scheduled deletion）', { size: 8.3 }));
  body.push(cap(52, 330, 'Auto Suspend/Resume = Planned（roadmap 非已实现）', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 240, w: 316, h: 104, label: 'Sandbox Router（optional）+ 防御性校验' }));
  body.push(cap(384, 274, 'HTTP 反向代理：gVisor/Kata 下 port-forward 不可用补路', { size: 7.6 }));
  body.push(cap(384, 292, 'X-Sandbox-ID 校验 + 严格目标格式 <id>.<ns>.svc', { size: 7.6 }));
  body.push(cap(384, 310, 'Pod-IP 须 IP literal，禁 local/restricted（含 metadata）', { size: 7.4 }));
  body.push(cap(384, 330, 'default authorizer AllowAll caveat：生产建议自定义', { size: 7.4, color: 'var(--seal-deep)' }));

  body.push(cap(36, 366, '换隔离强度不改编排代码：只改 SandboxTemplate 的 runtimeClassName；池化/认领也不因运行时不同而变 —— 策略（要几个/何时/给谁）与机制（怎么隔开）分离', { size: 9 }));
  body.push(cap(36, 384, '项目状态：SIG Apps 子项目，controller 1.0.x / API v1beta1（agents.x-k8s.io）；K8S 1.25+（CRD CEL validation），1.29+ recommended', { size: 9 }));
  body.push(cap(36, 402, 'RL 动机官方逐字：High-throughput isolated execution sandboxes for training/evaluation loops（SWE-bench/R2E-Gym/Ray/RLlib）—— 9.3 吞吐账在此接口展开', { size: 9 }));
  return scene(720, 420, body, { label: 'agent-sandbox orchestrator 非隔离实现 Scope 逐字委托 Sandbox Runtimes 经 RuntimeClass；四 CRD Sandbox single stateful pod 稳定 identity persistent storage，SandboxTemplate 可复用模板预置 runtimeClassName resources，SandboxClaim 从温池认领绑定 Ready warm pod，SandboxWarmPool 预启动池 first-class controller 调谐；隔离委托链 Template 到 RuntimeClass handler 映射 CRI 到 gVisor Kata；生命周期创建运行 pause resume 销毁四态 core 已有，Auto Suspend Resume 是 Planned 非已实现；Router optional HTTP 反向代理 X-Sandbox-ID 校验 Pod-IP 禁 local restricted AllowAll caveat；换隔离强度只改 runtimeClassName 策略机制分离；controller 1.0.x API v1beta1 K8S 1.25+' }).svg();
}

/* ============================================================
 * 9.2 §3.1（afterHeading）— 两 regime + warm/cold 跨环境口径 + watch-lag
 * ============================================================ */
function twoRegimes() {
  const UID = 'c9h';
  const body = [];
  body.push(cap(36, 24, '两 regime：burst ~300 claims/s（只 drain）vs sustained ~70-85/s/pool（补货受限）—— warm/cold 跨环境，比值仅量级示意', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 316, h: 130, label: 'Burst warm adoption（只 drain 不补货）' }));
  body.push(cap(52, 78, '~300 claims/s per cluster，p90 ≤200 ms', { mono: true, size: 8.3 }));
  body.push(cap(52, 96, '3600 claims / 12s burst → 3700-replica pool', { size: 8 }));
  body.push(cap(52, 114, 'h = 3600/3700 = 97.30%，池剩 100', { mono: true, size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(52, 132, '限制：etcd 写冲突 + watch 传播', { size: 8 }));
  body.push(cap(52, 150, '3600/12 = 300/s 与官方 ~300 claims/s 互证', { size: 7.6 }));
  body.push(zone({ x: 368, y: 44, w: 316, h: 130, label: 'Sustained（认领 + 并发补货）' }));
  body.push(cap(384, 78, '~70-85 sandboxes/s per SandboxWarmPool', { mono: true, size: 7.8 }));
  body.push(cap(384, 96, '限制：per-pool workqueue 串行 + expectations gate', { size: 7.8 }));
  body.push(cap(384, 114, '+ kube-scheduler --kube-api-qps=50（~70/s 上限）', { size: 7.8 }));
  body.push(cap(384, 132, '更高 sustained 吞吐只能分片多池（§3.2）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 150, '坑：把 burst 300/s 当 sustained 容量 → 池迅速 drain', { size: 7.6 }));

  body.push(zone({ x: 36, y: 188, w: 648, h: 104, label: 'warm/cold 对照（跨环境口径注：不同测试环境的官方披露）' }));
  body.push(cap(52, 222, 'cold：Pod 冷启动 ~42-50 s p50（GKE 1.36.2，20× e2-standard-16，含调度+拉镜像）', { size: 8.3 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="52" y="230" width="400" height="14" rx="3"/>`);
  body.push(cap(460, 241, '42-50 s', { mono: true, size: 8.5 }));
  body.push(cap(52, 262, 'warm：adoption p50 92 ms（kops k8s 1.35.6，e2-standard-16 control plane，45/s Poisson、4 pools）', { size: 8.3 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="52" y="270" width="8" height="14" rx="3"/>`);
  body.push(cap(68, 281, '92 ms（sustained-tuned，p90 182 / p99 376 ms）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 304, '加速 42000/92 ≈ 456× 到 50000/92 ≈ 543×：两者跨环境，比值仅量级示意、非严格同环境对比', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 318, 'k8s blog「about a second」口径不同（镜像/集群/是否含调度），禁与 42-50s 横比', { size: 8.5 }));

  body.push(zone({ x: 36, y: 328, w: 316, h: 112, label: '§3.2 watch-lag：r_eff = min(rate,batch)/L' }));
  body.push(cap(52, 362, '例：r_refill=100、L=15s → r_eff = 6.67/s/pool', { mono: true, size: 7.8 }));
  body.push(cap(52, 380, '4 池合计 26.67 < λ=45 → 池被 drain', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 398, '维持 45/s：r_refill ≥ 45×15/4 = 168.75', { mono: true, size: 8 }));
  body.push(cap(52, 416, '分片 4×450 优于 1×1800 + workers 匹配池数', { size: 7.8 }));
  body.push(zone({ x: 368, y: 328, w: 316, h: 112, label: '失效条件 + write-behind 权衡' }));
  body.push(cap(384, 362, 'claim 设 spec.env/volumeClaimTemplates → 必冷启动', { size: 7.6 }));
  body.push(cap(384, 380, '（模板化预置进 SandboxTemplate，别在 claim 时改）', { size: 7.4 }));
  body.push(cap(384, 398, 'write-behind 250ms：conflicts −44%、burst p50 −13%', { size: 7.6 }));
  body.push(cap(384, 416, '但 sustained p50 +58% —— 调优一个 regime 伤另一个', { size: 7.6, color: 'var(--seal-deep)' }));

  body.push(cap(36, 460, 'etcd 账：每 Sandbox ~10 KB（inlined podTemplate + managedFields），3700 池 ≈ 37 MB；batch 300 并行 create spike MVCC/watch ring —— 大池分批建', { size: 9 }));
  body.push(cap(36, 478, 'replenish-delay 单独中性、组合下一次 transient timeout 致 pool drain → p90 205s：官方逐字 "Do not enable this flag unless you can guarantee zero claim creation failures under load."', { size: 8 }));
  return scene(720, 496, body, { label: '两 regime：burst warm adoption 只 drain 不补货约 300 claims/s 每 cluster p90 小于等于 200ms，3600 claims 12s 进 3700 池命中率 97.30% 剩 100，限制 etcd 写冲突 watch 传播；sustained 约 70 到 85 每秒每 SandboxWarmPool，per-pool workqueue 串行 expectations gate kube-scheduler qps 50 约 70 上限，更高吞吐分片多池；warm cold 对照 cold 42 到 50s GKE 1.36.2 含调度拉镜像，warm p50 92ms kops k8s 1.35.6 45/s Poisson 4 pools，加速 456 到 543 倍跨环境仅量级示意非严格同环境对比，about a second 禁横比；watch-lag r_eff 等于 min rate batch 除 L，100 除 15 等于 6.67 四池 26.67 小于 45 drain，维持须 rate 大于等于 168.75，分片 4 乘 450 优于 1 乘 1800；env volumeClaimTemplates 致 warm 失效；write-behind 250ms conflicts 减 44% burst 减 13% sustained 加 58%；etcd 每对象 10KB 3700 池 37MB batch 300 spike' }).svg();
}

/* ============================================================
 * 9.2 §4（afterHeading）— 快照恢复分解（式 3）+ 四层口径分离（禁裸归因 FC）
 * ============================================================ */
function restoreCalibers() {
  const UID = 'c9i';
  const body = [];
  body.push(cap(36, 24, '快照恢复：把加载移出关键路径 —— t_restore = t_state + t_map + N_crit·t_fault；恢复延迟四层口径分离，禁裸归因 FC', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 316, h: 130, label: '式 (3) 教学代入（参数逐处标注）' }));
  body.push(cap(52, 78, 't_state=5ms、t_map=1ms、N_crit=50 页、t_fault=20µs', { mono: true, size: 7.4 }));
  body.push(cap(52, 96, 't_restore = 5 + 1 + 50×0.020 = 7 ms', { mono: true, size: 8.5 }));
  body.push(cap(52, 114, 't_cold = 125+200+500 = 825 ms（125 为 FC 官方锚）', { mono: true, size: 7.6 }));
  body.push(cap(52, 132, '加速 825/7 ≈ 117.9×（page cache 源）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 150, 'NVMe 源 t_fault≈70µs → 9.5 ms → 86.8×', { size: 7.8 }));
  body.push(cap(52, 166, '（init 200ms / warm 500ms 为教学加项）', { size: 7.2 }));
  body.push(zone({ x: 368, y: 44, w: 316, h: 130, label: '懒加载：代价摊到执行期，不是消失' }));
  body.push(cap(384, 78, 'MAP_PRIVATE + CoW：映射建立 O(1)，与 guest 内存无关', { size: 7.6 }));
  body.push(cap(384, 96, '128 MiB = 32768 页 × 20µs = 655.36 ms 总页成本', { mono: true, size: 7.6 }));
  body.push(cap(384, 114, '分散在沙箱整个执行期，不在创建关键路径上', { size: 7.8 }));
  body.push(cap(384, 132, '官方代价：memory file 留存整个 resumed 生命周期', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 150, 'E2B create=resume：userfaultfd lazy pages + CoW rootfs', { size: 7.6 }));
  body.push(cap(384, 166, '控制面/数据面永不混合；fork ≤100/request 原沙箱继续', { size: 7.2 }));

  body.push(zone({ x: 36, y: 188, w: 648, h: 130, label: '恢复延迟四层口径（各量不同对象，逐数带层 + 条件）' }));
  const layers = [
    ['Firecracker 本体', '无数字披露', '定性 "very fast snapshot loading times"（repo docs 只有定性锚）'],
    ['AWS Lambda SnapStart', 'sub-second（optimal）', '含 Lambda 平台层（缓存/加密/运行时），非 FC 裸 resume'],
    ['E2B × NVIDIA Vera', 'warm start 50 ms', 'Vera bare metal、warm、sequential、低负载（非 fleet-load）'],
    ['agent-sandbox', 'warm p50 92 ms', 'K8S 认领绑定（kops 1.35.6），非 microVM resume'],
  ];
  layers.forEach(([name, num, cal], i) => {
    const y = 222 + i * 26;
    body.push(cap(52, y, name, { size: 8.3 }));
    body.push(cap(200, y, num, { mono: true, size: 8, color: 'var(--seal-deep)' }));
    body.push(cap(340, y, cal, { size: 7.5 }));
  });

  body.push(cap(36, 340, '冷启动对照也要同层：FC 125ms boot（minimal）对 microVM 层；agent-sandbox cold 42-50s（GKE）对 K8S Pod 层 —— 同公式不同层', { size: 8.5 }));
  body.push(cap(36, 356, 'SnapStart provisioned concurrency double-digit ms 是 warm 常驻对照、非 restore（数字含 Lambda 平台层，optimal 条件必带）', { size: 8.5 }));
  body.push(cap(36, 374, 'fork 账：100 个 fork 串行 100×7ms = 0.7s vs 100 次冷启动 82.5s（教学）—— 但唯一性税随之：多次 resume 同一快照 insecure，VMGenID 只 reseed 内核 PRNG', { size: 9 }));
  body.push(cap(36, 392, '应用层 unique identifiers/cached random numbers/cryptographic tokens 仍复制，须自己重生成（E2B fork「原沙箱继续运行」不豁免这条税）', { size: 9 }));
  body.push(cap(36, 410, '温池与快照是同一问题的两种解法：温池把创建提前（预启动等认领），快照把创建变短（恢复代替启动）—— t_boot 是命题 1/2 共同的杠杆', { size: 9, color: 'var(--seal-deep)' }));
  return scene(720, 428, body, { label: '快照恢复分解式 3 t_restore 等于 t_state 加 t_map 加 N_crit 乘 t_fault，教学代入 5ms 1ms 50 页 20µs 得 7ms，冷启动锚 125ms FC 官方加教学 init 200 warm 500 得 825ms，加速 117.9 倍 page cache 源，NVMe 70µs 得 9.5ms 86.8 倍；懒加载 MAP_PRIVATE CoW 映射 O1 与 guest 内存无关，128MiB 32768 页总成本 655.36ms 摊执行期不在关键路径，memory file 留存全生命周期；E2B create等于resume userfaultfd CoW rootfs 控制数据面永不混合 fork 小于等于 100；恢复延迟四层口径 FC 本体无数字定性 very fast，SnapStart sub-second optimal 含 Lambda 平台层非 FC 裸 resume，Vera 50ms warm sequential 低负载非 fleet-load，agent-sandbox 92ms kops 1.35.6 K8S 认领绑定非 microVM resume，禁裸归因 FC；冷启动对照同层 FC 125ms microVM 层 cold 42 到 50s K8S Pod 层；唯一性税应用层 token 随机数须重生成' }).svg();
}

/* ============================================================
 * 9.2 §5（afterHeading）— 温池 break-even 两 regime（命题 2）
 * ============================================================ */
function breakEven() {
  const UID = 'c9j';
  const body = [];
  body.push(cap(36, 24, '温池 break-even（命题 2）：pipeline P_cold > t_boot·c_idle（λ 消掉）/ sparse λ > c_idle/P_cold —— 边界 1/t_boot 处连续', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, '成本脊（教学货币化）：c_idle = 0.05 USD/vCPU-hour × 0.1 vCPU / 3600 = 1.389×10⁻⁶ USD/s；P_cold = 0.0001 USD；t_boot = 46s', { mono: true, size: 8.3 }));

  body.push(zone({ x: 36, y: 64, w: 316, h: 122, label: 'pipeline regime（λ·t_boot ≥ 1）' }));
  body.push(cap(52, 98, 'K = λ·t_boot，每 claim 池成本 = t_boot·c_idle', { size: 8 }));
  body.push(cap(52, 116, '= 46×1.389×10⁻⁶ = 6.389×10⁻⁵ USD', { mono: true, size: 8 }));
  body.push(cap(52, 134, 'P_cold/成本 = 1.565× > 1 → 值得池', { mono: true, size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(52, 152, 'λ 消掉：每 claim 比较，与到达率无关（补货跟上）', { size: 7.8 }));
  body.push(cap(52, 170, '全命中近似 = 收益上界（均值口径成立）', { size: 7.6 }));
  body.push(zone({ x: 368, y: 64, w: 316, h: 122, label: 'sparse regime（λ·t_boot < 1，K=1）' }));
  body.push(cap(384, 98, '每 claim 成本 = c_idle/λ（流量越稀摊得越高）', { size: 8 }));
  body.push(cap(384, 116, '阈值 λ > c_idle/P_cold = 0.01389/s = 50/h', { mono: true, size: 8 }));
  body.push(cap(384, 134, 'λ=18/h < 50/h → 不池，来一个冷启动一个', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 152, 'Poisson 真实命中率 ≈ e^(−λ·t_boot)：18/h ≈ 0.79', { size: 7.8 }));
  body.push(cap(384, 170, '真实净收益更负，50/h 是乐观下界', { size: 7.6 }));

  body.push(zone({ x: 36, y: 200, w: 316, h: 112, label: 'regime 边界连续 + 脊代入' }));
  body.push(cap(52, 234, '边界 λ = 1/t_boot = 0.02174/s = 78.26/h', { mono: true, size: 8 }));
  body.push(cap(52, 252, '边界处两式相等 = t_boot·c_idle（连续）', { size: 8 }));
  body.push(cap(52, 270, 'λ=45/s：池成本 10.35 / 避免 16.2 / 净 5.85 USD/h', { mono: true, size: 7.6, color: 'var(--seal-deep)' }));
  body.push(cap(52, 288, 'λ=0.005/s（18/h）：净 −0.0032 USD/h（净负）', { mono: true, size: 7.6 }));
  body.push(cap(52, 304, '2070 池（45×46），远在 pipeline regime', { size: 7.6 }));
  body.push(zone({ x: 368, y: 200, w: 316, h: 112, label: '创建延迟杠杆（microVM 结构贡献）' }));
  body.push(cap(384, 234, 't_boot = 125ms（FC）而非 46s：', { size: 8 }));
  body.push(cap(384, 252, '每 claim 成本降到 1.736×10⁻⁷ USD', { mono: true, size: 8 }));
  body.push(cap(384, 270, '阈值降 368× —— 快启动让温池几乎总是划算', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 288, '命题 1 池尺寸小 + 命题 2 每 claim 成本低，双重红利', { size: 7.8 }));
  body.push(cap(384, 304, '与 5.2 scale-to-zero 互为镜像：预付闲置 vs 释放闲置', { size: 7.4 }));

  body.push(cap(36, 334, '证明三步：pipeline 每秒净收益 λ(P_cold − t_boot·c_idle)，λ>0 故符号由括号定、λ 消掉；sparse K=1 净收益 λP_cold − c_idle；边界 λ=1/t_boot 处两式相等、连续', { size: 9 }));
  body.push(cap(36, 352, '坑：「到达率越高越该池」不是无条件结论 —— 先判 regime（λ 对 1/t_boot），sparse 用 λ > c_idle/P_cold 判据，别用 pipeline 判据套稀疏流量', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 370, '口径注：命题 2 按全命中算避免罚（λP_cold），是收益上界；sparse 真实命中率受「补货是否赶在下一个 claim 前完成」影响，真实阈值更高', { size: 9 }));
  return scene(720, 388, body, { label: '温池 break-even 命题 2 两 regime：成本脊 c_idle 1.389e-6 USD/s P_cold 0.0001 t_boot 46s；pipeline λt_boot 大于等于 1 每 claim 池成本 t_boot 乘 c_idle 等于 6.389e-5 USD，P_cold 比成本 1.565 倍值得池，λ 消掉与到达率无关；sparse K等于1 每 claim 成本 c_idle 除 λ，阈值 λ 大于 c_idle 除 P_cold 等于 50/h，18/h 不划算净负 0.0032 USD/h，Poisson 命中率 e 负 λt_boot 约 0.79 真实阈值更高；边界 1/t_boot 等于 78.26/h 两式连续；45/s 池成本 10.35 避免 16.2 净 5.85 USD/h；t_boot 125ms 每 claim 成本 1.736e-7 阈值降 368 倍快启动双重红利；与 5.2 scale-to-zero 互为镜像；全命中近似收益上界' }).svg();
}

/* ============================================================
 * 9.2 §6（afterHeading）— 并发密度双约束（式 5）+ Vera 官方披露
 * ============================================================ */
function densityDual() {
  const UID = 'c9k';
  const body = [];
  body.push(cap(36, 24, '沙箱并发密度双约束：D = min(o·C_node/v_cpu, m_node/m_sandbox) —— CPU 是紧约束，超卖是主杠杆', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, '脊节点 48 核 / 393216 MiB（recap 9.1）；官方默认规格（换口径原因：密度账量官方默认沙箱，非池账脊 0.1 vCPU）；条宽 ∝ D', { size: 8.5 }));
  const rows = [
    ['E2B o=1', 62, 26, 'dia-bar-ink', 'D=24（CPU 48/2；内存 768 non-binding）'],
    ['E2B o=10', 90, 264, 'dia-bar-seal', 'D=min(240,768)=240'],
    ['FC o=1', 118, 53, 'dia-bar-ink', 'D=48（CPU 48/1；内存 3072）'],
    ['FC o=10', 146, 528, 'dia-bar-seal', 'D=480'],
  ];
  rows.forEach(([name, y, w, cls, lab]) => {
    body.push(cap(36, y + 14, name, { mono: true, size: 8.5 }));
    body.push(`<rect class="dia-bar ${cls}" x="110" y="${y}" width="${w}" height="20" rx="3"${cls === 'dia-bar-seal' ? ' opacity="0.8"' : ''}/>`);
    body.push(cap(118 + w, y + 14, lab, { mono: true, size: 8 }));
  });
  body.push(cap(36, 184, '创建速率约束：150 microVMs/s/host（9.1 §5 口径），填满 480 槽需 480/150 = 3.2s —— 密度定塞多少，创建速率定多快塞满', { size: 9 }));

  body.push(zone({ x: 36, y: 198, w: 316, h: 104, label: '内存项忽略 overhead 的条件' }));
  body.push(cap(52, 232, 'CPU 紧约束（内存 non-binding）：加 overhead 使', { size: 7.8 }));
  body.push(cap(52, 250, '内存项变化 <4%（FC 5/128）~ <15%（gVisor 18.7/128）', { size: 7.8 }));
  body.push(cap(52, 268, '不改 min 结果；若内存转为紧约束（大内存沙箱/', { size: 7.8 }));
  body.push(cap(52, 286, '高超卖），内存项须加 m_overhead（9.1 式 4 口径）', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 198, w: 316, h: 104, label: '隐藏变量 + 托管配额对照' }));
  body.push(cap(384, 232, 'jail 创建延迟随 mount points 超线性（2×/10×）', { size: 7.8 }));
  body.push(cap(384, 250, 'cgroup v1 restore 高延迟，强烈建议 v2', { size: 7.8 }));
  body.push(cap(384, 268, 'E2B 托管：默认 2vCPU/512MiB、max 8vCPU', { size: 7.8 }));
  body.push(cap(384, 286, '并发 Hobby 10 / Pro 100-1100；paused 无限期保存', { size: 7.4 }));

  body.push(zone({ x: 36, y: 316, w: 648, h: 88, label: '官方并发密度披露（E2B × Vera，pre-production evaluation，企业披露口径）' }));
  body.push(cap(52, 350, 'dual-socket Vera 176 物理核 / 1479 GiB、512 MiB/sandbox：mixed load（10% always busy）1400-1550 loaded；all-busy 550；@1550 command RT p95 255ms', { size: 8 }));
  body.push(cap(52, 368, '配置梯 320（default）→ 1000（network tuned）→ 1400-1550（fully tuned）—— 配置对比，非 Vera-vs-x86 加速；loaded（含 idle）与 all-busy 不同口径禁横比', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 386, '内存理论上限 1479GiB/512MiB = 2958，loaded 约占其半；176 核承载 1400+ = CPU 重度超卖（式 5 o≫1），印证「CPU 超卖是密度主杠杆」', { size: 8 }));

  body.push(cap(36, 426, '读数：不超卖 CPU 紧约束（24/48 ≪ 内存 768/3072）；超卖 10×（paper §5.4 生产口径，测试 >20×）把 CPU 约束抬到 240/480，仍低于内存约束', { size: 9 }));
  body.push(cap(36, 444, 'CPU 超卖是沙箱密度主杠杆，内存超卖（demand fault paging，9.1 §6）是第二杠杆；教学脊（48 核/384 GiB）与官方披露机器不同，各带条件', { size: 9 }));
  return scene(720, 462, body, { label: '沙箱并发密度双约束式 5 D 等于 min o 乘 C_node 除 v_cpu 与 m_node 除 m_sandbox，脊 48 核 393216 MiB 官方默认规格；E2B 2vCPU 512MiB o1 D24 o10 D240，FC 1vCPU 128MiB o1 D48 o10 D480，CPU 紧约束内存 non-binding；创建速率 150 每秒每 host 填满 480 槽 3.2s；内存项忽略 overhead 条件 CPU 紧约束变化小于 4% 到 15% 不改 min，内存转紧须加 m_overhead；jail mount points 超线性 cgroup v1 restore 高延迟建议 v2；E2B 托管并发 Hobby 10 Pro 100 到 1100；Vera 官方 176 核 1479GiB 512MiB 每沙箱 mixed load 1400 到 1550 loaded all-busy 550 p95 255ms 配置梯 320 到 1000 到 1550 非硬件加速 loaded 与 all-busy 禁横比；CPU 超卖主杠杆内存超卖第二杠杆' }).svg();
}

/* ============================================================
 * 9.2 §7（afterHeading）— 三层责任划分：配额限量 / egress 限面 / 唯一性限克隆
 * ============================================================ */
function threeLayerBoundary() {
  const UID = 'c9l';
  const body = [];
  body.push(cap(36, 24, '三层责任划分（防御性配置）：配额限量 / egress 限面 / 唯一性限克隆 —— 加上 9.1 内核边界，缺一条都不是完整边界', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 208, h: 148, label: '资源配额（限量）' }));
  body.push(cap(52, 78, 'cgroup v2：CPU 时间/内存字节/IO/pids', { size: 7.4 }));
  body.push(cap(52, 96, 'K8S：resources.limits/requests', { size: 7.4 }));
  body.push(cap(52, 114, '+ namespace LimitRange + ResourceQuota', { size: 7.2 }));
  body.push(cap(52, 132, 'Template 默认/上限 = DoS 缓解', { size: 7.4 }));
  body.push(cap(52, 150, 'overhead 进调度器（128+20=148Mi）', { size: 7.4, color: 'var(--seal-deep)' }));
  body.push(cap(52, 168, '配额账不含 overhead 会失真', { size: 7.2 }));
  body.push(zone({ x: 256, y: 44, w: 208, h: 148, label: '网络 egress（限面）' }));
  body.push(cap(272, 78, 'FC：不过滤，责任外置 host', { size: 7.4 }));
  body.push(cap(272, 96, 'agent-sandbox：Managed NetworkPolicy', { size: 7.2 }));
  body.push(cap(272, 114, 'ingress 仅 Router；egress 仅 public Internet', { size: 7 }));
  body.push(cap(272, 132, '禁 RFC1918 内网段 + cloud metadata', { size: 7.4, color: 'var(--seal-deep)' }));
  body.push(cap(272, 150, 'E2B：per-sandbox nftables + SNI/Host', { size: 7.2 }));
  body.push(cap(272, 168, 'default-deny 挡 sidecar，健康检查显式放行', { size: 6.9 }));
  body.push(zone({ x: 476, y: 44, w: 208, h: 148, label: '快照唯一性（限克隆）' }));
  body.push(cap(492, 78, '多次 resume 同一快照 = insecure', { size: 7.4 }));
  body.push(cap(492, 96, 'VMGenID 只 reseed 内核 PRNG', { size: 7.4 }));
  body.push(cap(492, 114, '应用层唯一标识/缓存随机数/', { size: 7.4 }));
  body.push(cap(492, 132, 'crypto tokens 仍会复制', { size: 7.4 }));
  body.push(cap(492, 150, 'fork/温池复用快照：应用层', { size: 7.4, color: 'var(--seal-deep)' }));
  body.push(cap(492, 168, '必须自己重生成（9.1 §5 recap）', { size: 7.2 }));

  body.push(zone({ x: 36, y: 206, w: 648, h: 76, label: '控制面边界：token 不进沙箱' }));
  body.push(cap(52, 240, 'automountServiceAccountToken 经 SandboxTemplate 默认 false（bare Sandbox 须 admission 强制）—— 沙箱内不挂 K8S API token', { size: 8.3 }));
  body.push(cap(52, 260, 'workload → control plane 默认禁 API 访问（threat model 五信任边界之一）；系统 label 保护（reserved key 禁用户 template 注入）', { size: 8.3 }));

  body.push(cap(36, 304, '坑：「egress restricted to public Internet」不是「随便出」—— 默认禁内网 + 禁 metadata，业务报错不是 bug；确需内网访问要显式改策略并评估边界', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 322, '选了 microVM 不等于有了 egress 边界：host 侧 NetworkPolicy/nftables 是必须另接的一环（9.3 §4.1 跨源对照）；多租户场景这条边界是跨租户隔离的网络面', { size: 9 }));
  body.push(cap(36, 340, '三层合起来：配额限量、egress 限面、唯一性限克隆 —— 沙箱安全边界由这三条加上 9.1 的内核边界共同构成', { size: 9 }));
  return scene(720, 358, body, { label: '三层责任划分配额限量 egress 限面唯一性限克隆：资源配额 cgroup v2 CPU 时间内存字节 IO pids 加 K8S resources LimitRange ResourceQuota Template 默认上限 DoS 缓解 overhead 进调度器 148Mi；网络 egress FC 不过滤责任外置 host，agent-sandbox Managed NetworkPolicy ingress 仅 Router egress 仅 public Internet 禁 RFC1918 内网段 cloud metadata，E2B per-sandbox nftables SNI Host，default-deny 挡 sidecar 健康检查显式放行；快照唯一性多次 resume insecure VMGenID 只 reseed 内核 PRNG 应用层唯一标识随机数 token 仍复制须重生成；automountServiceAccountToken 默认 false token 不进沙箱 workload 禁控制面 API 系统 label 保护；选 microVM 不等于有 egress 边界 host 侧另接；三条加 9.1 内核边界共同构成完整边界' }).svg();
}

/* ============================================================
 * 9.3 §2.1（block 0）— code execution reward 数据流（远程 CPU 池形态）
 * ============================================================ */
function codeRewardFlow() {
  const UID = 'c9m';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'code reward 数据流（远程 CPU 池形态）：rollout → sandbox → reward —— 移出 GPU 关键路径，reward 阶段降 10–30%', { size: 11, color: 'var(--ink-soft)' }));

  const roll = node({ id: 'roll', x: 36, y: 52, w: 140, h: 52, role: 'attn', title: 'rollout 引擎池（GPU）', sub: '生成代码补全', titleSize: 9, subSize: 7 });
  const asm = node({ id: 'asm', x: 216, y: 52, w: 150, h: 52, role: 'proj', title: '抽代码 + 组装单测', sub: 'reward_manager=prime', titleSize: 9, subSize: 6.8 });
  const sf = node({ id: 'sf', x: 406, y: 52, w: 170, h: 52, role: 'cache', title: 'SandboxFusion（独立 CPU 池）', sub: 'POST /run_code {code, language}', titleSize: 8.5, subSize: 6.5 });
  const exec = node({ id: 'exec', x: 406, y: 150, w: 170, h: 52, role: 'norm', title: '编译 + 跑单测', sub: 't_exec = 0.5s（教学）', titleSize: 9, subSize: 7 });
  const score = node({ id: 'score', x: 216, y: 150, w: 150, h: 52, role: 'data', title: 'reward score', sub: '全过=1（RLVR verify）', titleSize: 9, subSize: 7 });
  const buf = node({ id: 'buf', x: 36, y: 150, w: 140, h: 52, role: 'op', title: 'replay buffer', sub: 'TransferQueue（4.4 §2）', titleSize: 9, subSize: 6.8 });
  const trainer = node({ id: 'trainer', x: 36, y: 248, w: 140, h: 44, role: 'attn', title: 'trainer', sub: '消费就绪 batch', titleSize: 9, subSize: 7 });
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

  body.push(zone({ x: 36, y: 310, w: 330, h: 106, label: '编排增量 + 护栏（verl 官方客户端）' }));
  body.push(cap(52, 344, 'CPU 池与 GPU 训练解耦：沙箱池独立扩缩，不占显存', { size: 7.8 }));
  body.push(cap(52, 362, '并发闸 max_concurrent=256 · memory_limit_mb=1024', { mono: true, size: 7.6 }));
  body.push(cap(52, 380, 'Semaphore 限流 + DEFAULT_TIMEOUT=10 + MAX_RETRIES', { size: 7.6 }));
  body.push(cap(52, 398, '—— 死循环/超时挡在 reward 关键路径外（同构 30s 超时）', { size: 7.6, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 406, y: 310, w: 278, h: 106, label: 'lite 隔离（弱隔离边界注，§2.2）' }));
  body.push(cap(422, 344, 'overlayfs（lowerdir=/）+ chroot + cgroup v1', { size: 7.4 }));
  body.push(cap(422, 362, '+ netns + pid ns；无 nsjail、无 seccomp', { size: 7.4 }));
  body.push(cap(422, 380, '<100ms overhead · privileged 前提', { size: 7.4 }));
  body.push(cap(422, 398, '共享 host kernel：信任内网评测的显式取舍', { size: 7.4, color: 'var(--seal-deep)' }));

  body.push(cap(36, 438, '机制读法（recap 4.4 §5.2）：降 10–30% 不是沙箱本身变快，而是远程 CPU 池流式并行、GPU 不再等代码跑完（流式条件：rule-based reward 或 RM 有独立资源池）', { size: 9 }));
  body.push(cap(36, 456, 'lite 正例 = 内部评测平台跑自家模型代码、网络可信、租户单一；边界反例 = 公有云多租户 agent 平台 —— 共享内核 + 无 seccomp 须升级换内核方案（§4.3/§6）', { size: 9 }));
  return scene(720, 474, body, { label: 'code execution reward 数据流远程 CPU 池形态 verl sandbox-fusion：rollout 引擎池 GPU 生成代码补全到抽代码组装单测 reward_manager prime 经 HTTP POST run_code 到 SandboxFusion 独立 CPU 池，编译跑单测 t_exec 0.5s 教学，compile_result run_result 回 reward score 全过为 1 RLVR verify，到 replay buffer TransferQueue 到 trainer 消费就绪 batch；编排增量 CPU 池 GPU 解耦独立扩缩不占显存，并发闸 max_concurrent 256 memory_limit_mb 1024，Semaphore 限流 DEFAULT_TIMEOUT 10 MAX_RETRIES 护栏挡死循环超时；lite 隔离 overlayfs lowerdir 根 chroot cgroup v1 netns pid ns 无 nsjail seccomp 小于 100ms privileged 前提共享 host kernel 信任内网评测显式取舍；reward 阶段降 10 到 30% 是编排形态流式并行非沙箱变快；多租户不可信须换内核' }).svg();
}

/* ============================================================
 * 9.3 §3（block 1）— 多轮 agent tool use 数据流（session-affine）
 * ============================================================ */
function agentToolLoop() {
  const UID = 'c9n';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, '多轮 agent tool use：tool call → sandbox 执行 → observation 回填 context —— 序列 T 随轮数增长，session-affine 路由', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 400, h: 180, label: 'AgentLoopWorker（每 session 一个 agent loop）' }));
  const gen = node({ id: 'gen', x: 52, y: 80, w: 110, h: 44, role: 'attn', title: 'LLM generate', sub: 'AsyncLLMServer', titleSize: 8.5, subSize: 6.5 });
  const tool = node({ id: 'tool', x: 202, y: 80, w: 100, h: 44, role: 'proj', title: 'tool call', sub: '用户自理语义', titleSize: 8.5, subSize: 6.5 });
  const sbx = node({ id: 'sbx', x: 342, y: 80, w: 80, h: 44, role: 'cache', title: 'sandbox', sub: '执行', titleSize: 8.5, subSize: 6.5 });
  nodes.push(gen, tool, sbx); body.push(gen.svg, tool.svg, sbx.svg);
  body.push(edge(gen, tool, { nodes, portFrom: gen.right, portTo: tool.left, pulse: true, dur: 0.9, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(tool.left[0], tool.left[1], 1, 0));
  body.push(edge(tool, sbx, { nodes, portFrom: tool.right, portTo: sbx.left, pulse: true, dur: 0.9, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(sbx.left[0], sbx.left[1], 1, 0));
  const obs = 'M382 124 V156 H107 V124';
  body.push(`<path class="dia-edge" d="${obs}"/>`);
  body.push(arrowHead(107, 124, 0, -1));
  body.push(pathPulse(obs, { dur: 2.0, delay: 0.6 }));
  body.push(cap(245, 172, 'observation 回填 context（序列 T 随轮数增长）', { size: 8, anchor: 'middle' }));
  body.push(cap(52, 204, '沙箱 session 保活：文件系统/变量/进程跨轮存活（pause/resume，9.2）', { size: 7.6 }));

  body.push(zone({ x: 452, y: 44, w: 232, h: 180, label: '路由（verl LLMServerClient）' }));
  body.push(cap(468, 80, '首 turn：least-request 选 server', { size: 8 }));
  body.push(cap(468, 98, '后续 turn：sticky session 绑同 server', { size: 7.8 }));
  body.push(cap(468, 116, '（session-affine）', { size: 7.6 }));
  body.push(cap(468, 140, 'AReaL：Gateway→Router→DataProxy', { size: 7.4 }));
  body.push(cap(468, 158, '→Worker（session 状态 1:1）', { size: 7.4 }));
  body.push(cap(468, 182, '沙箱不能每轮销毁重建', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(468, 200, '—— warm pool + pause/resume 用武之地', { size: 7.2 }));

  const pool = node({ id: 'pool', x: 36, y: 244, w: 400, h: 44, role: 'norm', title: 'AsyncLLMServer 池（推理引擎）', sub: 'wake/sleep：wake_up 触发权重同步（4.3），sleep 释 KV + 权重 offload', titleSize: 9, subSize: 6.5 });
  nodes.push(pool); body.push(pool.svg);
  body.push(edge([236, 224], [236, 244], { pulse: true, dur: 0.9, delay: 0.9, uid: UID, eid: 'w' }));
  body.push(arrowHead(236, 244, 0, 1));

  body.push(zone({ x: 36, y: 306, w: 648, h: 76, label: '本章增量：多轮占用账' }));
  body.push(cap(52, 340, '一次性并发账 → session 数 × 每 session 轮数 × 每轮沙箱占用；observation 回填使 experience 字节随轮数涨（4.4 §3 容量账 T 漂移）', { size: 8.3 }));
  body.push(cap(52, 360, '接回 4.4 §6 背压：在途 Q 涨 → staleness 涨 → 准入拒绝；tool 定义与调用用户自理（平台只管路由/保活/回填 —— 编排层与算法层的缝）', { size: 8.3 }));

  body.push(cap(36, 404, 'verl AgentLoop：generate_sequences 先 wake_up 全部 async LLM server（触发推理↔训练权重同步），batch chunk 给 worker，全部完成后 gather、sleep 全部 server', { size: 9 }));
  body.push(cap(36, 422, '数据流差异三条（recap 4.4 §5.3）：observation 追加进 context，KV 与 experience 字节同步涨；沙箱从一次性判分器变多轮交互环境；路由要 session-affine', { size: 9 }));
  return scene(720, 440, body, { label: '多轮 agent tool use 数据流 verl AgentLoop AReaL agent_service：AgentLoopWorker 每 session 一个 agent loop，LLM generate 到 tool call 到 sandbox 执行，observation 回填 context 序列 T 随轮数增长，沙箱 session 保活文件系统变量进程跨轮存活 pause resume；路由首 turn least-request 选 server 后续 sticky session 绑同 server session-affine，AReaL Gateway Router DataProxy Worker session 状态 1 比 1；AsyncLLMServer 池 wake sleep 生命周期 wake_up 触发权重同步 sleep 释 KV 权重 offload；多轮占用账 session 数乘轮数乘每轮沙箱占用，experience 字节随轮数涨接 4.4 容量账 T 漂移与背压 staleness 准入拒绝；tool 定义调用用户自理平台只管路由保活回填' }).svg();
}

/* ============================================================
 * 9.3 §5.1（afterHeading）— reward 吞吐账 + 瓶颈判据（命题 1）
 * ============================================================ */
function rewardBottleneck() {
  const UID = 'c9o';
  const body = [];
  body.push(cap(36, 24, '沙箱 reward 吞吐账（命题 1）：瓶颈 iff n_sbx < λ_code·t_exec = 6.1 —— provisioned 并发低于 Little 需求，reward 拖停 rollout', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, '章脊（recap 4.4）：Θ=2×10⁵ tokens/s、平均 response 4096 → r_roll=48.83 traj/s；f_code=0.25（教学）→ λ_code=12.21 req/s；t_exec=0.5s；B_code=128', { mono: true, size: 8 }));

  body.push(zone({ x: 36, y: 64, w: 316, h: 104, label: '供给速率与 reward 阶段（执行侧）' }));
  body.push(cap(52, 98, 'r_sbx = n_sbx/t_exec（闸满上界 256/0.5=512）', { mono: true, size: 7.6 }));
  body.push(cap(52, 116, 'T_reward = B_code·t_exec/n_sbx（pool-bound）', { mono: true, size: 7.6 }));
  body.push(cap(52, 134, 'T_rollout = B/r_roll = 512/48.83 = 10.49 s', { mono: true, size: 7.6 }));
  body.push(cap(52, 152, 'n_sbx=256：T_reward = 0.25 s ≪ 10.49 非瓶颈', { mono: true, size: 7.6, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 64, w: 316, h: 104, label: '缩小池子结论反转' }));
  body.push(cap(384, 98, 'n_sbx=6 → 10.67s > 10.49 瓶颈', { mono: true, size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 116, 'n_sbx=7 → 9.14s < 非瓶颈（向上取整阈值）', { mono: true, size: 7.8 }));
  body.push(cap(384, 134, 'n_sbx=64 → 1.00s 非瓶颈', { mono: true, size: 7.8 }));
  body.push(cap(384, 152, 'n_sbx=256 → 0.25s 非瓶颈', { mono: true, size: 7.8 }));

  body.push(zone({ x: 36, y: 182, w: 648, h: 88, label: '命题 1（瓶颈判据）证明路线' }));
  body.push(cap(52, 216, 'T_reward > T_rollout ⟺ f_code·B·t_exec/n_sbx > B·T_out/Θ —— 约去 B 只剩 Little 需求：n_sbx < f_code·Θ·t_exec/T_out = λ_code·t_exec = 6.1', { size: 8.3 }));
  body.push(cap(52, 236, 'n_sbx ≤ 6 reward 拖停 rollout；n_sbx ≥ 7（向上取整）沙箱退出关键路径，reward 藏在 rollout 里（4.4 §4.1 流式形态）', { size: 8.3 }));
  body.push(cap(52, 256, '难题口径 t_exec=2s：C=24.4、上界降到 128 req/s —— 执行时间涨既推高需求并发又压低吞吐上界，双向收紧', { size: 8.3 }));

  body.push(cap(36, 292, 'Little 需求 C = λ_code·t_exec = 6.1（4.4 局部字母 C 本章译为 n_sbx 需求下界，口径注 §5.1）；闸 max_concurrent=256 是吞吐上界闸，不是需求', { size: 9 }));
  body.push(cap(36, 310, '异步 RL（4.4 §4.1）：reward 不在 iteration 关键路径，判据改为供给速率 r_sbx ≥ λ_code 的稳态条件（速率匹配，非时长比较）', { size: 9 }));
  return scene(720, 328, body, { label: '沙箱 reward 吞吐账命题 1 瓶颈判据：章脊 Θ 2e5 tokens/s 平均 response 4096 r_roll 48.83 traj/s f_code 0.25 λ_code 12.21 req/s t_exec 0.5s B_code 128；r_sbx 等于 n_sbx 除 t_exec 闸满上界 512 req/s，T_reward 等于 B_code 乘 t_exec 除 n_sbx，T_rollout 10.49s；n_sbx 6 T_reward 10.67 瓶颈 7 9.14 非瓶颈 64 1.00 256 0.25；证明约去 B 只剩 Little 需求 n_sbx 小于 λ_code 乘 t_exec 等于 6.1，小于等于 6 拖停 rollout 大于等于 7 退出关键路径 reward 藏 rollout 流式；难题 t_exec 2s C 24.4 上界 128 双向收紧；异步判据改速率匹配 r_sbx 大于等于 λ_code' }).svg();
}

/* ============================================================
 * 9.3 §5.2（afterHeading）— 启动开销 iteration 摊薄（冷 113.2s vs warm 21.4s，5.3×）
 * ============================================================ */
function bootAmortization() {
  const UID = 'c9p';
  const body = [];
  body.push(cap(36, 24, '启动开销 iteration 摊薄：T_boot = B_code·t_boot/n_create —— 冷启动 92s 主导 iteration（113.2s，5.3×），warm 移到后台 refill', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, 'B_code=128；n_create=64（microVM）/256（lite）教学标注；T_iter = T_rollout + T_reward + T_train（T_train=T_rollout=10.49s 平衡口径，执行侧 0.25s）', { mono: true, size: 7.8 }));

  // 堆叠条（4.95 px/s）：rollout 52 | 启动 stage | 执行 2 | train 52
  body.push(cap(110, 64, 'microVM 冷启动：T_boot = 128×46/64 = 92s → T_iter = 113.2s（reward 占 81.5%）', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(36, 82, 'microVM 冷', { mono: true, size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="110" y="70" width="52" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="162" y="70" width="455" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="617" y="70" width="2" height="18"/>`);
  body.push(`<rect class="dia-bar dia-bar-ink" x="619" y="70" width="52" height="18" rx="3"/>`);
  body.push(cap(110, 100, 'microVM warm 认领：T_claim = 128×0.092/64 = 0.184s → T_iter = 21.4s（reward 占 2.0%）', { size: 7.8 }));
  body.push(cap(36, 118, 'microVM warm', { mono: true, size: 7.2 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="110" y="106" width="52" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="162" y="106" width="2" height="18"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="164" y="106" width="2" height="18"/>`);
  body.push(`<rect class="dia-bar dia-bar-ink" x="166" y="106" width="52" height="18" rx="3"/>`);
  body.push(cap(110, 136, 'lite（n_create=256）：T_boot = 128×0.1/256 = 0.05s → T_iter = 21.3s（reward 占 1.4%）', { size: 7.8 }));
  body.push(cap(36, 154, 'lite', { mono: true, size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="110" y="142" width="52" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="162" y="142" width="2" height="18"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="164" y="142" width="2" height="18"/>`);
  body.push(`<rect class="dia-bar dia-bar-ink" x="166" y="142" width="52" height="18" rx="3"/>`);
  body.push(cap(110, 176, 'ink = rollout/train（各 10.49s）· seal = 启动 stage · warm = 执行 0.25s（条宽 ∝ 时间，4.95 px/s；启动 stage 冷 92s 占条 81%）', { size: 7.5 }));

  body.push(zone({ x: 36, y: 190, w: 316, h: 104, label: '跨环境口径注（教学对比）' }));
  body.push(cap(52, 224, 'warm 92ms 出自 kops k8s 1.35.6 PR-level', { size: 7.8 }));
  body.push(cap(52, 242, '（45/s Poisson、4 pools）；cold 46s 出自 GKE 1.36.2', { size: 7.8 }));
  body.push(cap(52, 260, 'live 集群（20× e2-standard-16）p50 区间中点', { size: 7.8 }));
  body.push(cap(52, 278, '两口径组合显摊薄量级，非同一环境实测；', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 288, '同环境精确摊薄须取同集群 warm/cold 对（9.2）', { size: 7.4 }));
  body.push(zone({ x: 368, y: 190, w: 316, h: 104, label: '三启动口径不可直比（坑注）' }));
  body.push(cap(384, 224, 'lite <100ms：容器内原语组合创建（无 kernel boot）', { size: 7.4 }));
  body.push(cap(384, 242, 'FC 125ms：microVM boot（minimal；production 150）', { size: 7.4 }));
  body.push(cap(384, 260, 'agent-sandbox cold 42-50s：含 K8S 调度+拉镜像', { size: 7.4 }));
  body.push(cap(384, 278, '+pod 启动（GKE）——「lite 比 FC 快所以更好」是错选型', { size: 7.4, color: 'var(--seal-deep)' }));
  body.push(cap(384, 288, '选型矩阵按边界 × 同口径启动 × 开销三维比（§6）', { size: 7.4 }));

  body.push(cap(36, 316, '冷启动 microVM iteration 113.2s 是 warm 21.4s 的 5.3 倍 —— warm pool 摊薄把启动开销从 iteration 关键路径移到后台 refill，这是 RL 沙箱必须预启动的定量理由', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 334, 'verl reward 阶段降 10–30%（官方）是同一机制的另一兑现：流式并行 + 独立 CPU 池把沙箱执行移出 GPU 关键路径（§2.1）', { size: 9 }));
  body.push(cap(36, 352, '摊薄判据（启动节省 × 请求率 vs 预启动持有成本）与 warm pool 容量/命中率/break-even 归 9.2（recap）；本章增量 = 把 warm/cold 时间差接回 RL iteration 时长', { size: 9 }));
  return scene(720, 370, body, { label: '启动开销 iteration 摊薄式 3 T_boot 等于 B_code 乘 t_boot 除 n_create，B_code 128 n_create 64 microVM 256 lite 教学；T_iter 等于 rollout 加 reward 加 train 平衡口径各 10.49s 执行 0.25s；microVM 冷启动 t_boot 46s T_boot 92s T_iter 113.2s reward 占 81.5%，warm 认领 t_claim 92ms T_claim 0.184s T_iter 21.4s 占 2.0%，lite T_boot 0.05s T_iter 21.3s 占 1.4%，冷是 warm 5.3 倍；跨环境口径注 warm 92ms kops k8s 1.35.6 PR-level 45/s Poisson 4 pools，cold 46s GKE 1.36.2 live 20 节点 p50 中点，两口径组合教学对比非同一环境实测；三启动口径不可直比 lite 小于 100ms 原语组合 FC 125ms microVM boot cold 42 到 50s 含调度拉镜像，lite 比 FC 快所以更好是错选型；warm pool 摊薄移启动到后台 refill RL 沙箱必须预启动定量理由' }).svg();
}

/* ============================================================
 * 9.3 §6（afterHeading）— 沙箱选型三维决策（lite/gVisor/Kata/FC）
 * ============================================================ */
function sandboxSelection() {
  const UID = 'c9q';
  const body = [];
  body.push(cap(36, 24, '沙箱选型三维取舍：安全（换内核 vs 共享）× 开销（内存 + syscall）× 启动 —— GPU 路线仅 gVisor nvproxy / Kata QEMU', { size: 11, color: 'var(--ink-soft)' }));

  const cols = [[150, '隔离边界'], [280, '内存开销'], [400, '启动'], [500, 'GPU'], [592, '适用']];
  cols.forEach(([x, t]) => body.push(cap(x, 56, t, { size: 8, color: 'var(--ink-faint)' })));
  const rows = [
    [64, 'data', 'lite 原语组合', '共享 host kernel（低）', '小（无独立内核）', '<100ms 创建', '经 privileged', '信任内网评测', '无 nsjail/seccomp · 五原语减面不减内核'],
    [118, 'proj', 'gVisor', '应用内核双内核（高）', 'Sentry ~19.6MB 固定', 'syscall 拦截开销', 'nvproxy 无 DMA 校验', 'CPU-bound 不可信', 'CPU 指令无损 · ckpt/restore（GPU arm64 不支持）'],
    [172, 'cache', 'Kata（QEMU）', 'VM-per-pod 虚拟化（高）', 'guest kernel+agent', 'VM boot', '仅 QEMU', '强隔离 + GPU', 'kata-qemu-nvidia-gpu-* · TDX/SEV-SNP'],
    [226, 'attn', 'Firecracker', 'microVM KVM（高）', 'VMM ≤5 MiB（CI）', '125/150 ms', '无 GPU', '高密度多租户', 'snapshot CoW · 多次 resume insecure · 5/core/s'],
  ];
  rows.forEach(([y, role, name, bnd, mem, boot, gpu, use, note]) => {
    body.push(`<g class="dia-node dia-node-${role}"><rect x="36" y="${y}" width="648" height="48" rx="8"/></g>`);
    body.push(cap(52, y + 20, name, { mono: true, size: 8.5 }));
    body.push(cap(150, y + 20, bnd, { size: 7.6 }));
    body.push(cap(280, y + 20, mem, { size: 7.4 }));
    body.push(cap(400, y + 20, boot, { size: 7.4 }));
    body.push(cap(500, y + 20, gpu, { size: gpu.length > 8 ? 6.9 : 7.4, color: gpu === '无 GPU' ? 'var(--seal-deep)' : undefined }));
    body.push(cap(592, y + 20, use, { size: 7.2 }));
    body.push(cap(150, y + 38, note, { size: 7 }));
  });

  body.push(zone({ x: 36, y: 290, w: 648, h: 98, label: '决策路线（可判定）' }));
  const branches = [
    [36, 150, '信任内网 + 单租户评测', '→ lite（<100ms 换吞吐）'],
    [198, 150, '不可信 + CPU-bound', '→ gVisor（双内核 + CPU 无损）'],
    [360, 150, '不可信 + GPU', '→ Kata QEMU / nvproxy'],
    [522, 154, '高密度多租户 + 快照复用', '→ FC（≤5MiB + CoW + 温池）'],
  ];
  branches.forEach(([x, w, l1, l2]) => {
    body.push(`<g class="dia-node dia-node-op"><rect x="${x}" y="322" width="${w}" height="38" rx="6"/></g>`);
    body.push(cap(x + w / 2, 338, l1, { size: 7.6, anchor: 'middle' }));
    body.push(cap(x + w / 2, 352, l2, { size: 7, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 378, 'GPU 沙箱在 gVisor nvproxy 与 Kata QEMU 间选，FC 路线排除（设备模型硬边界）；编排成熟度另注：agent-sandbox API 仍 v1beta1，经 RuntimeClass 委托隔离', { size: 7.8 }));

  body.push(cap(36, 410, '定量论断（recap 9.1）：syscall-heavy gVisor 开销大（getpid ~4.3×）、CPU-bound 几乎无损 —— code reward/agent tool use（syscall 中等）gVisor 可接受', { size: 9 }));
  body.push(cap(36, 428, '密度上界双限：内存（VMM ≤5MiB）+ 创建速率（5/core/s，36 核例 180/s）—— 三口径分离必注（paper <5MB ≠ SPEC ≤5MiB ≠ 实测 ~3MB；150/s/host ≠ 5/core/s）', { size: 9 }));
  return scene(720, 446, body, { label: '沙箱选型三维决策表：lite 原语组合共享 host kernel 低安全小开销小于 100ms 创建经 privileged 信任内网评测无 nsjail seccomp 减面不减内核；gVisor 应用内核双内核高 Sentry 19.6MB 固定 syscall 拦截开销 nvproxy 无 DMA 校验 CPU-bound 不可信 CPU 指令无损 ckpt restore GPU arm64 不支持；Kata QEMU VM-per-pod 虚拟化高 guest kernel agent VM boot 仅 QEMU 强隔离 GPU kata-qemu-nvidia-gpu TDX SEV；Firecracker microVM KVM 高 VMM 小于等于 5MiB CI 125 150ms 无 GPU 高密度多租户 snapshot CoW 多次 resume insecure 5 每核每秒；决策路线信任内网单租户 lite 不可信 CPU-bound gVisor 不可信 GPU Kata QEMU nvproxy 高密度多租户快照 FC；GPU 沙箱 FC 排除设备模型硬边界；密度双限内存加创建速率三口径分离' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/01-sandbox-isolation-mechanisms',
    replacesBlock: 0,
    title: '隔离边界层栈（命题 1）：A 减面不减内核 224 / B host 面=∅（除 nvproxy）/ C jailer 24+30 · 9.3×',
    svg: boundaryStack,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/01-sandbox-isolation-mechanisms',
    afterHeading: /^## 3\. /,
    title: 'gVisor 开销三项（命题 2）：η=f_s·Δt 50k×778ns=3.89% · CPU 零开销 · 双表禁跨混 · Sentry 18.7MiB',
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
    title: 'Firecracker 三口径：paper <5MB/125ms/150/s vs SPEC CI ≤5MiB/8CPU ms · jailer 24+30 · 快照 insecure',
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
    title: 'agent-sandbox orchestrator 非隔离：四 CRD（WarmPool first-class）· RuntimeClass 委托 · Auto Suspend Planned',
    svg: orchestratorCrds,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^### 3\.1 /,
    title: '两 regime：burst ~300/s h=97.30% vs sustained 70-85/s/pool · warm 92ms kops/cold 42-50s GKE 跨环境 · rate≥168.75',
    svg: twoRegimes,
  },
  {
    dim: 'cluster',
    slug: '09-agent-sandbox/02-k8s-sandbox-orchestration',
    afterHeading: /^## 4\. /,
    title: '恢复四层口径：825/7=117.9× · FC 定性/SnapStart sub-second/Vera 50ms/agent-sandbox 92ms · 禁裸归因 FC',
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
    slug: '09-agent-sandbox/03-sandbox-for-rl-agents',
    replacesBlock: 0,
    title: 'code reward 数据流：rollout→/run_code→SandboxFusion→全过=1→buffer · reward 阶段降 10–30% · lite 无 seccomp',
    svg: codeRewardFlow,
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
