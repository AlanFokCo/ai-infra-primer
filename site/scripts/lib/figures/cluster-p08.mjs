// cluster P8（08-observability-reliability）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 cluster-p05.mjs（浅色纸面 + 朱砂印章红 #A83228）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。kit edge 显式 portFrom 避端口变异穿卡。
// 彩色描边用 inline style（.dia-edge CSS stroke 会覆盖 stroke  presentation attribute）。
// 图晚于章 fix（W4 章 fix 闭环 S2 全 addressed 后产图）：caption 与章正文同步——
// 8.1 注册表 26 启用 field（179 行 CSV 27 启用 = 26 指标 + 1 label）/ XID gauge 有损走事件路径 / 存储 27.6 GB/30d /
// 8.2 goodput G=95.7819% 四项 disjoint、重启项归一化 R/MTBF / fault domain 8× 缩放 1440.6 vs 1251.5（+15.1%）/
// 备机 G≥95% 须 8 节点（期望占用 4 不够）/ Unicron 三数三场景（68min=256 H800、1.9×=128-GPU 试验床、MTBF day-week=128-GPU）禁横比 /
// 8.3 统计复用 180→160 省 11.11% / break-even 纯 GPU 0.7742 / fleet 含 overhead 0.8446。
// census（无语言围栏 0 计）：P8 三章结构图均在 ```text 带语言围栏（8.1 §3 流水线 / 8.2 §4 故障域层级 / §5 goodput 时间轴 /
//   8.3 §1 容量-成本全链）→ 管线逐字保留代码面板（非 census 块），矢量签名全走 afterHeading 补全（沿 W3 先例）；
//   8.1 yaml/promql、8.2 python 教学代码带语言豁免。
// 签名插入：8.1 §2 field-ID 注册表 / §3 流水线 / §5 MFU 加权 / §7 误报率；
//           8.2 §3 min-exponential / §4 fault domain / §5 goodput 分解 / §7 备机 SLO / §8 Unicron+杠杆；
//           8.3 §2 统计复用 / §3 TCO / §4 quota 双约束 / §6 反比律+break-even。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 cluster-p05 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（渐变引用页面级固定 id）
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

// Catmull-Rom → 三次贝塞尔平滑曲线
const smoothPath = (pts) => {
  if (pts.length < 2) return '';
  let d = `M${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || p2;
    const c1x = p1[0] + (p2[0] - p0[0]) / 6, c1y = p1[1] + (p2[1] - p0[1]) / 6;
    const c2x = p2[0] - (p3[0] - p1[0]) / 6, c2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
  }
  return d;
};

/* ============================================================
 * 8.1 §2（afterHeading）— field-ID 主键注册表（26 启用 + 1 label）
 * ============================================================ */
function fieldIdRegistry() {
  const UID = 'c8a';
  const body = [];
  body.push(cap(36, 24, 'DCGM exporter 4.9.0 field-ID 主键注册表：179 行 CSV 27 启用 = 26 指标 + 1 label；名字漂移、ID 稳定', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 316, h: 122, label: '两种漂移模式（dcgm_fields.h）' }));
  body.push(cap(52, 80, '同 ID 改名（别名）：POWER_USAGE→BOARD_POWER_WATTS(155)', { size: 7.6 }));
  body.push(cap(52, 98, 'XID_ERRORS→XID_ERROR(230) · GPU_TEMP→GPU_TEMP_CELSIUS(150)', { size: 7.6 }));
  body.push(cap(52, 116, '新 ID 替换（弃用）：GPU_UTIL(203,%)→GPU_UTIL_RATIO(1613,0-1)', { size: 7.4 }));
  body.push(cap(52, 134, 'FB_USED(252,MiB)→FB_USED_BYTES(1627,B) 差 2^20；SM_CLOCK→1603', { size: 7.4 }));
  body.push(cap(52, 154, '处置：别名按 ID 查即可；弃用须换 ID + 换单位', { size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 44, w: 316, h: 122, label: '默认启用（开）vs 注释掉（关）' }));
  body.push(cap(384, 80, '开：利用率 1613/1614/1615/1616 + PROF 1001/1004/1005', { size: 7.4 }));
  body.push(cap(384, 98, '开：FB 1625-1628 · 温度 140/150 · 功耗 155/1611 · 时钟 1603/1604', { size: 7.2 }));
  body.push(cap(384, 116, '开：XID 230 · NVLink 1648 · remap 393-395 · PCIe 202/1009/1010 · vGPU 526', { size: 7 }));
  body.push(cap(384, 134, '关：ECC 310-313 · NVLink 错误 409/429/439 · PROF 1002/1003/1007/1008', { size: 7.2, color: 'var(--seal-deep)' }));
  body.push(cap(384, 154, 'ECC 趋势告警须显式启用 310-313（§7）', { size: 8, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 180, w: 648, h: 96, label: 'XID gauge（230）有损 → 故障检测走事件路径' }));
  body.push(cap(52, 216, 'gauge 存最近一次 XID 码：两次 scrape 间多个 XID 只留末值（中间丢失）；发生后 latch 非零，「!=0」告警一直响', { size: 8.3 }));
  body.push(cap(52, 236, '实验性 DCGM_EXP_XID_ERRORS_COUNT/TOTAL 默认注释掉，正是补有损性；gauge 适合 dashboard 看「最近出了什么事」', { size: 8.3 }));
  body.push(cap(52, 258, '权威故障检测 = 事件路径（NPD CustomPlugin grep kernel log / NVSentinel 直连 DCGM health），非 XID gauge（§4）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 296, '坑：能耗 156（mJ）vs 1611（J）差 1000 倍勿混；能耗积分用 1611（J，counter，自 driver reload）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 314, '26 启用逐族：利用率 7 + FB 4 + 温度 2 + 功耗 2 + 时钟 2 + XID 1 + NVLink 1 + remap 3 + PCIe 3 + vGPU 1 = 26（+1 label DRIVER_VERSION）', { size: 8.3 }));
  body.push(cap(36, 332, 'field-ID 是稳定主键：4.x 名带单位后缀漂移，硬编码旧名的 dashboard 静默缺数；按 ID + 单位核对', { size: 9.5 }));
  return scene(720, 350, body, { label: 'DCGM exporter 4.9.0 field-ID 主键注册表：179 行 default-counters.csv 27 启用等于 26 指标加 1 label DRIVER_VERSION；两种漂移模式同 ID 改名别名 POWER_USAGE 到 BOARD_POWER_WATTS 155 与新 ID 替换弃用 GPU_UTIL 203 到 GPU_UTIL_RATIO 1613、FB_USED 252 MiB 到 FB_USED_BYTES 1627 B 差 2 的 20 次方；默认开利用率 FB 温度功耗时钟 XID NVLink remap PCIe vGPU，默认关 ECC 310-313 与 NVLink 错误 409 429 439；XID gauge 230 有损存末值 latch，权威故障检测走事件路径 NPD 或 NVSentinel；能耗 156 mJ 与 1611 J 差 1000 倍勿混' }).svg();
}

/* ============================================================
 * 8.1 §3（afterHeading）— 观测流水线三路分流 + 存储开销账
 * ============================================================ */
function observabilityPipeline() {
  const UID = 'c8b';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'GPU fleet 观测流水线：指标路径（DCGM→exporter→Prometheus→告警）+ 事件路径（NPD）+ 健康直连（NVSentinel）', { size: 11.5, color: 'var(--ink-soft)' }));

  const chain = [
    ['hw', 36, 'GPU 硬件计数器', 'field watches', 'data'],
    ['dcgm', 172, 'DCGM/nv-hostengine', '1Hz 默认/100ms 最小', 'proj'],
    ['exp', 308, 'dcgm-exporter', '/metrics', 'op'],
    ['prom', 444, 'Prometheus scrape', '15s · TSDB', 'attn'],
    ['cons', 580, 'Grafana/Alertmgr', 'KEDA/HPA（5.2）', 'norm'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 52, w: 116, h: 48, role, title, sub, titleSize: 8.5, subSize: 6.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, portFrom: chain[i].right, portTo: chain[i + 1].left, pulse: true, dur: 1.0, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }

  body.push(zone({ x: 36, y: 130, w: 316, h: 96, label: '事件路径（并行，对 XID 完整）' }));
  body.push(cap(52, 166, 'kernel log / 自定义脚本 → NPD（kubernetes org）', { size: 8 }));
  body.push(cap(52, 184, '→ Event/NodeCondition → API server', { size: 8 }));
  body.push(cap(52, 204, '→ Descheduler/NHC 治理（3.4）；NPD 只报不治', { size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 130, w: 316, h: 96, label: '健康直连（NVSentinel，非 exporter）' }));
  body.push(cap(384, 166, 'DCGM health poll 15s → NVSentinel 直连 DCGM', { size: 8 }));
  body.push(cap(384, 184, 'fatal = action≠NONE → cordon/drain/reset（3.4）', { size: 8 }));
  body.push(cap(384, 204, '治理要 health incident 推荐动作，非 Prometheus 数值', { size: 7.8 }));

  body.push(cap(36, 246, '开销账（式 1）：Disk = t_retention · (n_GPU·k_fields / t_scrape) · b', { mono: true, size: 9.5 }));
  body.push(cap(36, 264, 'S = 4096×26 = 106496 序列 · rate ≈ 7100 样本/s · 30 天 × b=1.5B → Disk ≈ 27.6 GB', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 282, 'field 翻倍（52）或间隔减半（7.5s）都使磁盘翻倍 55.2 GB —— 式 (1) 对四因子各线性', { size: 9 }));
  body.push(cap(36, 300, '降磁盘优先减序列（官方：序列内压缩率高），不是放慢采样；metric_relabel 丢高基数 label + recording rule 预聚合', { size: 9 }));
  body.push(cap(36, 322, 'DCGM 硬约束：profiling 默认 1Hz、最小 100ms；计数器 multiplexing 分组共采（A.1=1002/1003/1004/1007、B.0=1005、C.0=1009/1010）', { size: 8.3 }));
  body.push(cap(36, 340, '冲突组同采出 0（V100 SM Activity|Occupancy 与 Tensor 不可共采）；「全 PROF+100ms」非免费；fleet 趋势 1Hz 够，100ms 只给短窗下钻', { size: 8.3 }));
  return scene(720, 358, body, { label: 'GPU fleet 观测流水线三路分流：指标路径 GPU 硬件计数器经 DCGM nv-hostengine field watches 1Hz 默认 100ms 最小到 dcgm-exporter metrics 到 Prometheus scrape 15s TSDB 到 Grafana Alertmanager KEDA HPA；事件路径 kernel log 自定义脚本经 NPD kubernetes org 报 Event NodeCondition 到 API server 供 Descheduler NHC 治理只报不治对 XID 完整；健康直连 DCGM health poll 15s 到 NVSentinel 非 exporter fatal action 非 NONE 触发 cordon drain reset；存储开销 Disk 等于保留期乘序列除抓取间隔乘每样本字节，4096 乘 26 等于 106496 序列约 7100 样本每秒 30 天 1.5B 约 27.6 GB，减序列优于放慢采样' }).svg();
}

/* ============================================================
 * 8.1 §5（afterHeading）— fleet MFU 峰值加权（命题 1）
 * ============================================================ */
function mfuFleetWeighted() {
  const UID = 'c8c';
  const body = [];
  body.push(cap(36, 24, 'fleet MFU = 峰值算力加权（命题 1）：异构 fleet 卡数加权有偏 —— 0.4234（峰值加权）vs 0.4333（卡数加权）', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'MFU_fleet = Σ n_j·P_peak,j·MFU_j / Σ n_j·P_peak,j（式 2，权重 = 峰值算力占比）', { mono: true, size: 9.5 }));

  body.push(zone({ x: 36, y: 76, w: 316, h: 110, label: '作业 A：1024 卡 H100（989.5 TFLOPS）MFU 0.45' }));
  body.push(cap(52, 112, '峰值权重 n_j·P_j = 1024×989.5 = 1,013,248', { mono: true, size: 8 }));
  body.push(cap(52, 130, '有效 FLOPs 率 = ×0.45 = 455,961.6', { mono: true, size: 8 }));
  body.push(cap(52, 154, 'H100 每卡峰值 989.5 TFLOPS（BF16 dense）', { size: 8 }));
  body.push(zone({ x: 368, y: 76, w: 316, h: 110, label: '作业 B：512 卡 B200（2250 TFLOPS）MFU 0.40' }));
  body.push(cap(384, 112, '峰值权重 n_j·P_j = 512×2250 = 1,152,000', { mono: true, size: 8 }));
  body.push(cap(384, 130, '有效 FLOPs 率 = ×0.40 = 460,800', { mono: true, size: 8 }));
  body.push(cap(384, 154, 'B200 每卡峰值是 H100 的 2.27 倍 → 权重应更大', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 206, '峰值加权 = 916761.6 / 2165248 = 0.4234；卡数加权 = (1024×0.45+512×0.40)/1536 = 0.4333', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 224, '偏差 +0.0099（卡数加权高估约 1pp）：把 B200 低 MFU 按卡数等权；方向取决于「高峰值卡 MFU 偏高还是偏低」，不固定', { size: 9 }));
  body.push(cap(36, 246, '一手锚（单作业口径，fleet 聚合须按式 2 加权不可直接平均）：MegaScale 55.2% MFU @12288 GPU；Llama3 405B 预训练 38-43% BF16 MFU', { size: 8.8 }));
  body.push(cap(36, 264, 'MFU ≠ u_GPU ≠ G：SM activity 时间口径（warp 驻留），MFU 算力口径（有效 FLOPs/峰值）；通信 kernel 占 SM 不产模型 FLOPs → u_GPU 高 MFU 低', { size: 8.8 }));
  body.push(cap(36, 282, '集群真实吞吐 = MFU × G（有效时间占比）；G 的故障/restart/straggler 分解归 8.2，本章只立边界', { size: 9 }));
  body.push(cap(36, 300, '口径注：式 (2) 是同一时间窗并行作业聚合；作业窗口不同须再按时间加权（fleet 日 MFU = 总有效 FLOPs/总峰值·时间，与 7.3 式 3 同构）', { size: 8.5 }));
  return scene(720, 318, body, { label: 'fleet MFU 峰值算力加权命题 1：MFU_fleet 等于 Sum n_j P_peak_j MFU_j 除 Sum n_j P_peak_j；作业 A 1024 卡 H100 989.5 TFLOPS MFU 0.45 峰值权重 1013248 有效 455961.6，作业 B 512 卡 B200 2250 TFLOPS MFU 0.40 峰值权重 1152000 有效 460800；峰值加权 916761.6 除 2165248 等于 0.4234，卡数加权 0.4333 高估约 1pp 因 B200 每卡峰值是 H100 2.27 倍；一手锚 MegaScale 55.2% MFU 12288 GPU Llama3 38-43% BF16 单作业口径须加权不可平均；MFU 不等于 u_GPU 不等于 G，通信 kernel 占 SM 不产 FLOPs' }).svg();
}

/* ============================================================
 * 8.1 §7（afterHeading）— 告警阈值误报率账 + for 压误报
 * ============================================================ */
function alertFalseAlarm() {
  const UID = 'c8d';
  const body = [];
  body.push(cap(36, 24, '告警阈值误报率账：fleet 规模 × 采样次数把小概率放大成告警风暴 —— for 持续判据压误报但拖慢真告警', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'p_fa = 1−Φ(z), z=(x_th−m0)/s0 · 脊 m0=70°C, s0=3, x_th=80 → z=3.33, p_fa=4.29e-4', { mono: true, size: 9 }));
  body.push(cap(36, 76, 'E[误报] = n_series · (H/t_scrape) · p_fa（式 4，期望线性性）', { mono: true, size: 9 }));

  const rows = [
    [92, '80°C 无 for', 440, 'seal', '≈10123 次/天（告警风暴）', true],
    [122, '85°C 无 for', 2, 'warm', '6.76 次/天（仍非零）', false],
    [152, '80°C for:1m', 2, 'soft', '≈8e-7 次/天 ≈ 0（压没）', true],
  ];
  rows.forEach(([y, lab, w, tone, note, hot]) => {
    body.push(cap(140, y + 13, lab, { size: 8.5, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone}" x="150" y="${y}" width="${w}" height="16" rx="3"/>`);
    body.push(cap(150 + w + 8, y + 13, note, { mono: true, size: 8.5, color: hot ? 'var(--seal-deep)' : undefined }));
  });

  body.push(zone({ x: 36, y: 190, w: 316, h: 110, label: 'for 持续判据（独立样本下）' }));
  body.push(cap(52, 226, 'for:1m（15s 评估，k=4）要求 4 连续越限才 firing', { size: 8 }));
  body.push(cap(52, 244, 'p_fa^4 = (4.29e-4)^4 = 3.39e-14', { mono: true, size: 8 }));
  body.push(cap(52, 262, '日期望 4096×5760×3.39e-14 ≈ 8e-7 ≈ 0', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 282, '未满足前 pending 态（官方逐字）', { size: 8 }));
  body.push(zone({ x: 368, y: 190, w: 316, h: 110, label: '代价与边界（非免费午餐）' }));
  body.push(cap(384, 226, 'for 把真告警拖慢 k·t_scrape（≥1min 才 firing）', { size: 8 }));
  body.push(cap(384, 244, '检测时延进 R_detect（recap 3.4 §7）', { size: 8 }));
  body.push(cap(384, 262, '独立性失效：同节点温度自相关（热惯性）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 282, 'p_fa^k 是上界估计（低估真实误报）；持续越限本就该报', { size: 7.6, color: 'var(--seal-deep)' }));

  body.push(cap(36, 320, '阈值定「正常基线 + 足够标准分」、for 压瞬时抖动、持续越限走真告警三者配合；阈值非全局常数（逐作业/逐设备类基线，recap training 7.3）', { size: 8.8 }));
  body.push(cap(36, 338, '拿固定温度阈值套全 fleet，会在不同代际/散热条件的卡上产生系统性误报偏差', { size: 9 }));
  return scene(720, 356, body, { label: '告警阈值误报率账：单样本误报 p_fa 等于 1 减 Φ(z)，脊 m0 70 s0 3 阈值 80 得 z 3.33 p_fa 4.29e-4；fleet 期望 E 等于 n_series 乘 H 除 t_scrape 乘 p_fa，4096 序列日采 5760 次得约 10123 次每天告警风暴；阈值抬 85 得 6.76 次每天仍非零；for 1m k 4 连续越限 p_fa 4 次方 3.39e-14 日期望约 8e-7 压没，但 for 拖慢真告警 k 乘 t_scrape 进 R_detect，且温度自相关使独立性失效 p_fa k 是上界估计；阈值非全局常数须逐作业基线' }).svg();
}

/* ============================================================
 * 8.2 §3（afterHeading）— min-of-independent-exponentials（命题 1）
 * ============================================================ */
function minExponential() {
  const UID = 'c8e';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'min-of-independent-exponentials（命题 1）：独立指数取最小仍指数、率相加 —— 「除以卡数」是结构结论非经验拟合', { size: 11, color: 'var(--ink-soft)' }));

  const steps = [
    ['s1', 36, 'Y>t ⟺ 所有 X_i>t', '最小值超 t 当且仅当每个超 t', 'data'],
    ['s2', 210, '∏ Pr(X_i>t)', '独立性分解为乘积（关键步）', 'proj'],
    ['s3', 384, 'e^(−(Σλ_i)t)', '指数相乘 = 指数相加', 'op'],
    ['s4', 558, 'E[Y] = 1/Σλ_i', '生存函数积分', 'norm'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 52, w: 150, h: 52, role, title, sub, titleSize: 9, subSize: 6.8 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, portFrom: steps[i].right, portTo: steps[i + 1].left, pulse: true, dur: 1.0, delay: i * 0.3, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(steps[i + 1].left[0], steps[i + 1].left[1], 1, 0));
  }

  body.push(cap(36, 130, 'n=8、λ_i=0.1/s：E[Y] = 1/(8×0.1) = 1.25 s，单卡 1/0.1 = 10 s —— 恰好 1/8（非近似）', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 148, '推论（规模律）：λ_fleet = n_GPU·λ_fail，MTBF_fleet = M1/n_GPU；M1 = 1/λ_fail = 1.640e8 GPU·s ≈ 5.20 GPU·年', { mono: true, size: 9 }));

  body.push(zone({ x: 36, y: 166, w: 316, h: 102, label: '两个缩放指数不同（口径注 3）' }));
  body.push(cap(52, 202, 'MTBF ∝ 1/n_GPU：16384→131072（8×）', { size: 8 }));
  body.push(cap(52, 220, 'MTBF 10012 → 1251.5 s（恰 1/8）', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 240, 'T* = √(2δ0·MTBF) ∝ 1/√n_GPU', { size: 8 }));
  body.push(cap(52, 258, 'T* 77.5 → 27.4 s（1/√8 ≈ 1/2.83）', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 166, w: 316, h: 102, label: '无记忆性（命题 2）+ 边界' }));
  body.push(cap(384, 202, 'Pr(Y>s+t | Y>s) = Pr(Y>t)：剩余寿命与役龄无关', { size: 7.6 }));
  body.push(cap(384, 220, '「老旧 fleet 不会更容易坏」的数学来源', { size: 8 }));
  body.push(cap(384, 240, '边界反例：磨损型寿命（Weibull 形状>1）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 258, '按役龄分桶统计故障率可检验；老桶高则换寿命分布', { size: 7.6 }));

  body.push(cap(36, 288, 'Monte Carlo（20 万样本）：独立 E[min] 1.25037 vs 理论 1.25000（0.030%）；率相加与期望倒数均通过', { size: 9 }));
  body.push(cap(36, 306, '提点：可迁移结论是「率相加」非「时间相加」—— 多一个独立失效通道就往总率加一项（§4 域事件正是这样加进来）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 324, 'M1 口径：含软件/计划内维护的「折算到单卡中断等效间隔」，非纯硬件寿命；纯硬件通道（60%）M1\'≈8.66 GPU·年，不可互换', { size: 8.5 }));
  return scene(720, 342, body, { label: 'min-of-independent-exponentials 命题 1：Y 大于 t 等价所有 X_i 大于 t，独立性分解为乘积 Prod e 的负 λ_i t，指数相乘等于指数相加得 e 的负 Sum λ t，生存函数积分得 E[Y] 等于 1 除 Sum λ；n 8 λ 0.1 得 E[Y] 1.25s 单卡 10s 恰好 1/8；规模律 λ_fleet 等于 n_GPU λ_fail MTBF_fleet 等于 M1 除 n_GPU，M1 1.640e8 GPU s 约 5.20 GPU 年；两个缩放指数 MTBF 正比 1/n_GPU 而 T* 正比 1/根号 n_GPU，8 倍 MTBF 10012 到 1251.5 而 T* 77.5 到 27.4；无记忆性命题 2 剩余寿命与役龄无关磨损型 Weibull 是边界反例；率相加非时间相加' }).svg();
}

/* ============================================================
 * 8.2 §4（afterHeading）— fault domain 层级 + 暴露账（命题 3）
 * ============================================================ */
function faultDomainExposure() {
  const UID = 'c8f';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'fault domain 暴露账（命题 3）：域事件率相加 + 鸽笼下界 —— 8× 缩放实际 1440.6 s vs 纯 1/d 1251.5 s（+15.1%）', { size: 11, color: 'var(--ink-soft)' }));

  const levels = [
    ['fac', 52, 'facility 域', '电厂/冷却回路', 'op'],
    ['rack', 96, '机架配电/ToR 域', 'k_dom=128', 'proj'],
    ['nod', 140, '节点域', 'k=8', 'data'],
    ['card', 184, '单卡', 'k=1', 'attn'],
  ].map(([id, y, title, sub, role]) => {
    const n = node({ id, x: 36, y, w: 180, h: 36, role, title, sub, titleSize: 9.5, subSize: 7 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    // 层级是包含关系（非数据流）：静态箭头，避免脉冲光点在 8px 层间隙压节点副标
    body.push(edge(levels[i], levels[i + 1], { nodes, portFrom: levels[i].bottom, portTo: levels[i + 1].top, uid: UID, eid: `l${i}` }));
    body.push(arrowHead(levels[i + 1].top[0], levels[i + 1].top[1], 0, 1));
  }
  body.push(cap(240, 74, 'facility：随 facility 数扩，不随 d_job 线性；一次杀整个 fleet（备机同 facility 救不回）', { size: 8 }));
  body.push(cap(240, 118, '机架配电域 k_dom=128（16 节点×8）：作业跨 n_dom = d_job/k_dom = 128 域（放满，鸽笼下界）', { size: 8 }));
  body.push(cap(240, 162, '节点域 k=8：作业跨 2048 节点', { size: 8 }));
  body.push(cap(240, 206, '单卡 k=1：独立卡率 λ_ind，随 d_job 严格线性', { size: 8 }));

  body.push(cap(36, 236, 'λ_job = d_job·λ_ind + n_dom·λ_dom + λ_sw + λ_plan（式 5，域间独立+域内完全相关+各过程指数）', { mono: true, size: 8.5 }));
  body.push(cap(36, 254, '教学拆分 60/25/10/5：5.993e-5 + 2.497e-5 + 9.988e-6 + 4.994e-6 = 9.988e-5 /s（与观测 MTBF 10012 s 闭合）', { size: 8.5 }));

  body.push(zone({ x: 36, y: 270, w: 316, h: 102, label: '8× 缩放（d→131072，域→1024）' }));
  body.push(cap(52, 306, 'λ\' = 8×5.993e-5 + 8×2.497e-5 + 1.498e-5', { mono: true, size: 7.8 }));
  body.push(cap(52, 324, '= 6.942e-4 → MTBF\' = 1440.6 s（24.0 min）', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 344, '纯 1/d 预测 10012/8 = 1251.5 s → 实际高 15.1%', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 362, '常数项份额 15.0%→2.16%；纯 1/d 是保守预测', { size: 7.8 }));
  body.push(zone({ x: 368, y: 270, w: 316, h: 102, label: '放置代价（鸽笼下界是目标函数）' }));
  body.push(cap(384, 306, '每域 128（放满）→128 域 MTBF 10012（100%）', { size: 7.8 }));
  body.push(cap(384, 324, '每域 64 →256 域 8010（80.0%）', { size: 7.8 }));
  body.push(cap(384, 344, '每域 32 →512 域 5721（57.1%，−42.9%）', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 362, '与 rail 对齐/NVLink 域放置（2.3）冲突须权衡', { size: 7.8 }));

  body.push(cap(36, 392, '相关域两出口：致死（λ_dom，cordon/drain/replace）与致慢（域级 straggler，Llama3 午间高温 DVFS 整域变慢，进 L_strag 非 L_restart）', { size: 8.5 }));
  body.push(cap(36, 410, '禁把昼夜吞吐波动当硬件故障隔离节点；完全相关极端（单域=d_job）有效独立单元 1，MTBF 与卡数无关，规模律失效', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 428, '坑：独立模型估 fleet MTBF 后配备机 —— 域事件按「一次杀 k_dom 卡」计 drainage 批量到达；NVSentinel 熔断（5min 窗 cordon 50% 跳闸）是相关误报安全阀', { size: 8.3 }));
  return scene(720, 446, body, { label: 'fault domain 层级与暴露账命题 3：facility 域 k 数万事件率极低不随 d_job 线性一次杀整个 fleet，机架配电 ToR 域 k_dom 128 作业跨 n_dom 等于 d_job 除 k_dom 等于 128 域鸽笼下界，节点域 k 8 跨 2048 节点，单卡 k 1 独立卡率严格线性；λ_job 等于 d λ_ind 加 n_dom λ_dom 加 λ_sw 加 λ_plan，教学拆分 60/25/10/5 合计 9.988e-5 与观测 MTBF 10012 闭合；8 倍缩放 λ 6.942e-4 MTBF 1440.6s vs 纯 1/d 1251.5s 高 15.1% 因常数项不随规模扩；放置每域 128/64/32 跨 128/256/512 域 MTBF 10012/8010/5721；相关域致死与致慢两出口，完全相关极端规模律失效' }).svg();
}

/* ============================================================
 * 8.2 §5（afterHeading）— goodput 时间轴四项 disjoint（命题 4）
 * ============================================================ */
function goodputDecomposition() {
  const UID = 'c8g';
  const body = [];
  body.push(cap(36, 24, 'Goodput 四项 disjoint（命题 4）：G = 1 − L_ckpt − L_lost − L_restart − L_strag = 95.7819%', { size: 11, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, '墙上时间 W = 100%：', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="36" y="64" width="620.7" height="22" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="656.7" y="64" width="27.3" height="22" rx="3"/>`);
  body.push(cap(346, 60, '有效推进 G = 95.7819%', { size: 8.5, anchor: 'middle' }));
  body.push(cap(684, 60, '损失 4.2181%', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));

  body.push(cap(36, 108, '损失 4.2181% 放大（四项 disjoint，下方为占损失份额）：', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="36" y="118" width="59" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="95" y="118" width="59" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="154" y="118" width="452" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="606" y="118" width="78" height="20" rx="3"/>`);
  body.push(cap(65, 152, 'ckpt 0.3871%', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(124, 152, 'lost 0.3871%', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(380, 152, 'restart 2.9465%', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(645, 152, 'strag 0.4975%', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(65, 166, '9.2%', { mono: true, size: 7, anchor: 'middle' }));
  body.push(cap(124, 166, '9.2%', { mono: true, size: 7, anchor: 'middle' }));
  body.push(cap(380, 166, '69.9%', { mono: true, size: 7, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(645, 166, '11.8%', { mono: true, size: 7, anchor: 'middle' }));

  body.push(zone({ x: 36, y: 180, w: 316, h: 110, label: 'disjoint 对账（式 9，防 R 双计）' }));
  body.push(cap(52, 216, 'ckpt+lost = 0.7742% = C(T*) 存档半+丢失', { mono: true, size: 7.8 }));
  body.push(cap(52, 234, 'C(T*) = √(2δ0/MTBF) = 0.7741%（舍入差）', { mono: true, size: 7.8 }));
  body.push(cap(52, 252, '+ restart 2.9465% = 前三项 3.7206%', { mono: true, size: 7.8 }));
  body.push(cap(52, 272, 'R 已含于 C(T*)，不得再单列扣第二次', { size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 180, w: 316, h: 110, label: 'disjoint 三组不交 + 边界' }));
  body.push(cap(384, 216, '恢复窗（六环不推进）与重算窗（追平）先后相接', { size: 7.6 }));
  body.push(cap(384, 234, '存档窗（D2H 不执行 step）与 straggler 窗不交', { size: 7.6 }));
  body.push(cap(384, 252, '重算窗内 straggler 不再二次扣（定义级划分）', { size: 7.6 }));
  body.push(cap(384, 272, '计划维护/评测/数据等待/排队不在四项（缺口须声明）', { size: 7.4, color: 'var(--seal-deep)' }));

  body.push(cap(36, 310, 'R 项 = R/MTBF = 295/10012 = 2.9465%（归一化占比，非 R 秒），占全部损失 69% —— 主攻压 R 不是压 τ_ckpt', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 328, 'fleet 聚合（式 11，GPU·时间加权）：8 卡 G0.99 + 16384 卡 G0.90 → G_fleet = 0.900044；作业数平均 0.945 高估 4.50pp', { size: 8.5 }));
  body.push(cap(36, 346, 'G 与 MFU 配对二选一禁双扣 straggler（口径一配理想 MFU / 口径二 G\'=1−C(T*)=96.2794% 配实测 MFU；交叉项 0.0185pp）', { size: 8.5 }));
  body.push(cap(36, 364, 'u_GPU 管「忙不忙」、G 管「有用没用」：混部提 u_GPU 不提 G（离线时间不算训练有效）；故障重启两者都降', { size: 9 }));
  return scene(720, 382, body, { label: 'Goodput 四项损失时间轴 disjoint 命题 4：G 等于 1 减 L_ckpt 减 L_lost 减 L_restart 减 L_strag 等于 95.7819%，墙上时间有效推进段加损失段 4.2181%；放大损失四项 ckpt 0.3871 lost 0.3871 restart 2.9465 strag 0.4975 占损失份额 9.2/9.2/69.9/11.8；disjoint 对账 ckpt 加 lost 等于 0.7742% 等于 C(T*) 存档半加丢失，C(T*) 根号 2δ0 除 MTBF 0.7741% 加 restart 2.9465% 等于前三项 3.7206%，R 已含于 C(T*) 不得双计；恢复窗与重算窗先后相接、存档窗与 straggler 窗不交、重算窗内 straggler 不二次扣；R 占损失 69% 主攻压 R；fleet 聚合 GPU 时间加权 0.900044 vs 作业数平均 0.945 高估 4.50pp' }).svg();
}

/* ============================================================
 * 8.2 §7（afterHeading）— 备机池-SLO-goodput 联动（式 12/13）
 * ============================================================ */
function sparePoolSlo() {
  const UID = 'c8h';
  const body = [];
  body.push(cap(36, 24, '备机池-SLO-goodput 联动：期望占用 4 台但备 4 台远远不够（缺口 37%）—— SLO G≥95% 反解最小备机 8 节点（64 GPU）', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'R_eff = R + E[W_spare], E[W_spare] = Pr(n_occ>n_spare)·T_repair/n_spare（式 12）· Λ=1/h, T_repair=4h → E[n_occ]=4', { mono: true, size: 8.3 }));

  body.push(zone({ x: 36, y: 76, w: 648, h: 152, label: '备机数扫描（章脊 Λ=1 节点/h、T_repair=4h）' }));
  const cols = [[60, 'n_spare'], [140, 'P(缺口)'], [240, 'E[W]s'], [330, 'R_eff s'], [420, 'G'], [510, 'SLO'], [600, 'USD/h']];
  cols.forEach(([x, t]) => body.push(cap(x, 112, t, { mono: true, size: 8 })));
  const tbl = [
    ['4', '37.116%', '1336.2', '1631.2', '82.436%', 'FAIL', '64', false],
    ['6', '11.067%', '265.6', '560.6', '93.129%', 'FAIL', '96', false],
    ['8', '2.136%', '38.5', '333.5', '95.398%', 'PASS', '128', true],
    ['10', '0.284%', '4.1', '299.1', '95.741%', 'PASS', '160', false],
    ['12', '0.027%', '0.3', '295.3', '95.779%', 'PASS', '192', false],
  ];
  tbl.forEach((r, i) => {
    const y = 132 + i * 20;
    r.slice(0, 7).forEach((v, j) => {
      const hot = r[7];
      const isSlo = j === 5;
      body.push(cap(cols[j][0], y, v, { mono: true, size: 8, color: isSlo ? (v === 'PASS' ? 'var(--seal-deep)' : 'var(--ink-faint)') : (hot ? 'var(--seal-deep)' : undefined) }));
    });
  });

  body.push(zone({ x: 36, y: 242, w: 316, h: 102, label: 'SLO 反解（式 13）' }));
  body.push(cap(52, 278, '预算 1−0.95 = 5%；固定三项 1.2716%', { size: 8 }));
  body.push(cap(52, 296, '留给重启 3.7284% → R_eff ≤ 373.3 s', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 316, 'n_spare=8 给 333.5 ✓；6 给 560.6 ✗', { size: 8 }));
  body.push(cap(52, 334, '最小备机 8 节点（64 GPU），非期望 4', { size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 242, w: 316, h: 102, label: '读数三条' }));
  body.push(cap(384, 278, '期望是均值，SLO 要尾（备 4 缺口 37%）', { size: 8 }));
  body.push(cap(384, 296, '边际递减：6→8 +2.27pp，8→10 +0.34，10→12 +0.04', { size: 7.4 }));
  body.push(cap(384, 316, '备机等待可超六环：n_spare=4 时 E[W]=1336s = 4.5×R', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 334, '先配备机再谈压 R', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 364, 'headroom 三层不可互挪：备机池（进 G 经 R_eff）/ 弹性余量（serving 侧不进训练 G）/ 拓扑碎片余量（间接）；备机只借可即时抢占离线', { size: 8.5 }));
  body.push(cap(36, 382, '口径注：本章 Λ=1/h（2048 节点）与 8.3 Λ=0.1/h（24 节点）不可互代；T_repair=4h 工艺时间与规模无关三章同取；跨章只比结构不比绝对台数', { size: 8.5 }));
  return scene(720, 400, body, { label: '备机池 SLO goodput 联动：R_eff 等于 R 加 E[W_spare]，E[W_spare] 等于 Pr(n_occ 大于 n_spare) 乘 T_repair 除 n_spare，Λ 1 节点每小时 T_repair 4h 期望占用 4；备机扫描 4/6/8/10/12 节点缺口概率 37.116/11.067/2.136/0.284/0.027%，G 82.436/93.129/95.398/95.741/95.779%，备 4 备 6 FAIL 备 8 起 PASS；SLO G 大于等于 95% 预算 5% 减固定三项 1.2716% 留重启 3.7284% 反解 R_eff 小于等于 373.3s 最小备机 8 节点 64 GPU 非期望 4；期望是均值 SLO 要尾，边际递减，备机等待可超六环先配备机再压 R；headroom 三层不可互挪，Λ 跨章不可互代' }).svg();
}

/* ============================================================
 * 8.2 §8（afterHeading）— Unicron 三数三场景 + 杠杆排序
 * ============================================================ */
function unicronLevers() {
  const UID = 'c8i';
  const body = [];
  body.push(cap(36, 24, '一手锚对照 + 杠杆排序：Unicron 三数三场景各带口径禁横比 —— 先看损失结构再选杠杆（备机 > 压 R > straggler > δ0）', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 648, h: 122, label: 'Unicron 三数三场景（逐行带条件，禁横比）' }));
  body.push(cap(52, 80, '68 min 人工恢复 = 256 H800 GPT-3 Megatron 恢复路径例（30 hang+9 resubmit+14 env/CUDA+15 recompute；recompute 属丢失工作）', { size: 7.6 }));
  body.push(cap(52, 100, '1.9× 效率 = 128-GPU 部署试验床；MTBF「a day to a week」= 128-GPU 集群口径 —— 三数三场景，非同一实验', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 120, '43.4% 异常终止 = top 5% 资源密集任务级终止率（非时间占比）；transient 73% / hardware 37% 需 drainage', { size: 7.8 }));
  body.push(cap(52, 140, '「2% downtime → 3× 吞吐损失」= 论文口径含二阶放大（重算/重排队/人工/调度碎片），不可用本章线性账复现或反驳', { size: 7.6, color: 'var(--seal-deep)' }));

  body.push(cap(36, 186, 'MegaScale：>90% 有效时间 / 55.2% MFU@12288（算力非 G）/ 检测+诊断 <10min / 追平 <15min（含重算非纯 R）；Llama3：>90% / 99.4% 自动', { size: 8.3 }));
  body.push(cap(36, 204, '口径差：教学 G=95.78% 只含四项，不含计划维护/评测/数据等待/排队/域相关额外暴露；高于观测 >90% 是模型缺口使然，禁把 95.78% 当实测', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(36, 222, 'M1 禁跨 fleet 代入：外推 128 卡得 14.8 天 vs Unicron 1-7 天同数量级但偏长 2-15 倍（H100 vs H800、成因构成不同）；规模律只给同 fleet 内缩放', { size: 8.3 }));

  body.push(zone({ x: 36, y: 238, w: 648, h: 130, label: '杠杆排序（基线 n_spare=6、G=93.129%，每行单杠杆）' }));
  [[60, '杠杆'], [250, 'G 变化'], [420, '增益 pp'], [520, '代价 / 前置']].forEach(([x, t]) => body.push(cap(x, 274, t, { size: 8 })));
  const lev = [
    ['备机 6→10 节点', '93.129→95.741', '+2.612', '+64 USD/h'],
    ['压 R 295→147.5 s', '93.129→94.602', '+1.473', 'InPlaceRestart+本地存档'],
    ['治 straggler φ0.05→0.01', '93.129→93.527', '+0.398', '误隔离风险须多信号'],
    ['压 δ0 0.3→0.15 s', '93.129→93.356', '+0.227', '存储带宽，收益最小'],
  ];
  lev.forEach((r, i) => {
    const y = 294 + i * 20;
    r.forEach((v, j) => body.push(cap([60, 250, 420, 520][j], y, v, { size: 7.8, mono: j === 1 || j === 2, color: j === 2 ? 'var(--seal-deep)' : undefined })));
  });

  body.push(cap(36, 388, '放置是最大负杠杆：128→256 域 −1.491pp、128→512 域 −4.450pp（超任何单项正向）；先保域集中（鸽笼下界）再谈其他', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 406, '备机 + 压 R 可加（R_eff = R六环 + E[W] disjoint 和）：+2.612+1.473 = +4.085 严格相加；但「压 R」若手段就是加备机则同一杠杆不可重复申报', { size: 8.5 }));
  body.push(cap(36, 424, '损失轴（restart 69.9%/strag 11.8%/ckpt·lost 各 9.2%）决定先优化哪个编排环节；成因轴（独立 60%/域 25%/常数 15%）决定故障率随规模/放置怎么变，两轴不可互代', { size: 8.3 }));
  return scene(720, 442, body, { label: 'Unicron 三数三场景禁横比：68 min 人工恢复是 256 H800 GPT-3 Megatron 恢复路径例含 30 hang 9 resubmit 14 env CUDA 15 recompute，1.9 倍效率是 128-GPU 部署试验床，MTBF a day to a week 是 128-GPU 集群口径，三数三场景非同一实验；43.4% 异常终止是 top 5% 任务级终止率非时间占比；2% downtime 到 3 倍吞吐损失是论文口径含二阶放大不可用线性账复现；教学 G 95.78% 高于观测大于 90% 是模型缺口使然禁当实测；杠杆排序备机 6 到 10 加 2.612pp 大于压 R 加 1.473 大于治 straggler 加 0.398 大于压 δ0 加 0.227，放置分散 512 域负 4.450pp 最大负杠杆，备机加压 R 可加 4.085' }).svg();
}

/* ============================================================
 * 8.3 §2（afterHeading）— 统计复用：峰值叠加 vs 复用（命题 1）
 * ============================================================ */
function statisticalMultiplexing() {
  const UID = 'c8j';
  const body = [];
  body.push(cap(36, 24, 'fleet 容量聚合：峰值叠加 180 vs 统计复用 160（省 20 = 11.11%）—— 标准差按平方和开根号合并，相关性吃掉红利', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'σ_tot = √(Σσ_i² + 2Σ r_ij σ_i σ_j)（式 1）· 独立 √(400+225) = √625 = 25（vs 直接相加 35）', { mono: true, size: 9 }));

  body.push(cap(140, 94, '峰值叠加', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="150" y="80" width="540" height="18" rx="3"/>`);
  body.push(cap(420, 112, '180 GPU（naive 逐租户峰值之和 100+80）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(140, 138, '统计复用', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="150" y="124" width="330" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="480" y="124" width="150" height="18" rx="3"/>`);
  body.push(cap(390, 156, '160 GPU（D_tot 110 + zσ_tot 50）· 省 20 = 11.11%', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 176, w: 316, h: 122, label: '相关性吃掉红利（式 1 代入）' }));
  [[60, 'r_corr'], [140, 'σ_tot'], [220, '峰值'], [300, '红利%']].forEach(([x, t]) => body.push(cap(x, 212, t, { mono: true, size: 8 })));
  [['0', '25.00', '160.00', '11.11%'], ['0.5', '30.41', '170.83', '5.10%'], ['0.8', '33.24', '176.48', '1.95%'], ['1.0', '35.00', '180.00', '0%']].forEach((r, i) => {
    const y = 232 + i * 18;
    r.forEach((v, j) => body.push(cap([60, 140, 220, 300][j], y, v, { mono: true, size: 7.8, color: i === 3 ? 'var(--seal-deep)' : undefined })));
  });
  body.push(zone({ x: 368, y: 176, w: 316, h: 122, label: '节点量子化再吃一口（8 卡/节点）' }));
  body.push(cap(384, 212, '复用 160→20 节点 +headroom2+备机2 = 24 节点 192', { size: 7.4 }));
  body.push(cap(384, 230, '叠加 180→23 节点(184) +4 = 27 节点 216', { size: 7.6 }));
  body.push(cap(384, 248, '量子化后省 3 节点 = 24 GPU（11.1%）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 268, '反例峰值 161→21 节点(168) 只省 16（8.70%）', { size: 7.6 }));
  body.push(cap(384, 286, '连续口径红利是上界，落地须过取整', { size: 7.8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 318, 'headroom 三层：在线峰值 160 + headroom 16（2 节点）+ 备机 16（2 节点）= C_cap 192；备 2 节点缺口 Pr(n_occ>2)=0.79%（Λ=0.1/h）', { size: 8.3 }));
  body.push(cap(36, 336, '负相关红利更大：白天在线推理 + 夜间离线训练需求负相关（r<0）→ 红利比独立更大，正是 7.3 潮汐的容量账来源', { size: 9 }));
  body.push(cap(36, 354, '坑：统计复用红利非无条件 —— 先估 r_corr（实测需求序列）再代式 1；昼夜同峰两在线租户按独立规划会撞穿；正态近似对重尾需求偏乐观', { size: 8.8, color: 'var(--seal-deep)' }));
  return scene(720, 372, body, { label: 'fleet 容量聚合统计复用命题 1：σ_tot 等于根号 Sum σ_i 平方加 2 Sum r_ij σ_i σ_j，独立根号 400 加 225 等于根号 625 等于 25 比直接相加 35 小 10；峰值叠加 180 GPU naive 逐租户峰值 100 加 80，统计复用 160 GPU 等于 D_tot 110 加 zσ_tot 50 省 20 即 11.11%；相关性 r 0/0.5/0.8/1 给 σ 25/30.41/33.24/35 峰值 160/170.83/176.48/180 红利 11.11/5.10/1.95/0%；节点量子化复用 20 节点加 headroom2 备机2 等于 24 节点 192，叠加 23 节点加 4 等于 27 节点 216 省 3 节点 24 GPU，反例峰值 161 只省 16；headroom 三层 160 加 16 加 16 等于 192；负相关红利更大是潮汐容量来源；红利非无条件须先估 r_corr' }).svg();
}

/* ============================================================
 * 8.3 §3（afterHeading）— TCO 五项分解 → 有效时价
 * ============================================================ */
function tcoFiveItems() {
  const UID = 'c8k';
  const body = [];
  body.push(cap(36, 24, 'TCO 五项 → 有效时价：折旧占 57.6% 大头 —— u_eff 1.5485 USD/GPU-h，满载 USD/M 0.04881 vs 租金 0.0578', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'c_TCO = 折旧 + 电力 + 网络存储 + 运维 + 机房（式 3，USD/年/GPU）：', { size: 9 }));
  // unit 0.0475 px/USD
  body.push(`<rect class="dia-bar dia-bar-ink" x="36" y="64" width="371" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="407" y="64" width="69" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="476" y="64" width="95" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="571" y="64" width="71" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="642" y="64" width="38" height="20" rx="3"/>`);
  body.push(cap(221, 98, '折旧 7812.5', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(441, 98, '电力 1452', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(523, 98, '网络 2000', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(606, 98, '运维 1500', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(661, 98, '机房 800', { mono: true, size: 7.5, anchor: 'middle' }));

  body.push(zone({ x: 36, y: 116, w: 316, h: 122, label: '五项（USD/年/GPU，教学）' }));
  body.push(cap(52, 152, '硬件折旧 7812.5（57.60%）= 250000÷4÷8', { size: 7.8 }));
  body.push(cap(52, 170, '电力 1452（10.70%）= 11616÷8（gpu 11.1）', { size: 7.8 }));
  body.push(cap(52, 188, '网络+存储 2000（14.74%）· 运维 1500（11.06%）', { size: 7.8 }));
  body.push(cap(52, 206, '机房 800（5.90%）· 合计 13564.5', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 226, '降 TCO 主杠杆：延折旧年限或提利用率，非省电费', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 116, w: 316, h: 122, label: '有效时价 + fleet 年成本' }));
  body.push(cap(384, 152, 'u_eff = 13564.5/8760 = 1.5485 USD/GPU-h（式 4）', { mono: true, size: 7.6 }));
  body.push(cap(384, 170, 'fleet 年 = 192×13564.5 = 2604384 ≈ 2.60M USD', { mono: true, size: 7.6 }));
  body.push(cap(384, 188, 'c_fix = 192×1.5485 = 297.30 USD/h', { mono: true, size: 7.8 }));
  body.push(cap(384, 206, 'u_eff 装机即付费（固定）vs 租金 2 随用量变', { size: 7.8 }));
  body.push(cap(384, 226, '这个差是 §6 break-even 的全部来源', { size: 7.8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 258, 'Ṫ_cap = 176×2.0408×4710.4×3600/1e6 ≈ 6090.8 M tokens/h（式 5）；满载 USD/M = 297.30/6090.8 = 0.04881', { mono: true, size: 8.3 }));
  body.push(cap(36, 276, '对照租金 0.0578（9.1 值）→ 自建满载便宜 15.5%；但满载是上界，实际 u_GPU<1 时分母缩小单位成本上升（§6 反比律）', { size: 9 }));
  body.push(cap(36, 294, '口径注：在线池自身 272.53/6090.8 = 0.04474（更低），与 fleet 口径差 overhead 192/176 = 1.0909；收入 38 USD/GPU-h 非成本禁互代', { size: 8.3 }));
  body.push(cap(36, 312, 'token 计数沿 9.1 全 token（输入+输出含命中）；换仅输出分母缩 7.67 倍 USD/M 同比例涨，跨系统比价先对齐', { size: 8.5 }));
  return scene(720, 330, body, { label: 'TCO 五项分解到有效时价：硬件折旧 7812.5 占 57.60% 等于 250000 除 4 除 8，电力 1452 占 10.70% 等于 11616 除 8，网络存储 2000 占 14.74%，运维 1500 占 11.06%，机房 800 占 5.90%，合计 13564.5 USD 每年每 GPU；u_eff 等于 13564.5 除 8760 等于 1.5485 USD/GPU-h，fleet 年 192 乘 13564.5 等于 2604384 约 2.60M，c_fix 297.30 USD/h；满载 USD/M 等于 297.30 除 6090.8 等于 0.04881 对照租金 0.0578 便宜 15.5%，在线池自身 0.04474 差 overhead 1.0909；降 TCO 主杠杆延折旧或提利用率非省电费' }).svg();
}

/* ============================================================
 * 8.3 §4（afterHeading）— quota 双约束 + 超卖风险 + 分摊激励
 * ============================================================ */
function quotaDoubleConstraint() {
  const UID = 'c8l';
  const body = [];
  body.push(cap(36, 24, 'quota 双约束：Σa ≤ min(Σq_quota, C_online) —— 180 > 176 物理绑定超卖 4 GPU（2.27%），超卖的是风险不是容量', { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'Σ a_i ≤ min(Σ q_quota,i, C_online)（式 6，命题 2 双约束取紧）', { mono: true, size: 9.5 }));

  body.push(cap(140, 94, 'Σq_quota', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="150" y="80" width="540" height="18" rx="3"/>`);
  body.push(cap(420, 112, '180 = q_A 100 + q_B 80（配额和）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(140, 138, 'C_online', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="150" y="124" width="528" height="18" rx="3"/>`);
  body.push(cap(414, 156, '176 = C_online（22 节点，物理绑定）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(`<line class="dia-edge dash" x1="678" y1="74" x2="678" y2="142" style="stroke:var(--seal)"/>`);
  body.push(cap(678, 156, '超卖 4', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 176, w: 316, h: 102, label: '撞穿概率（安全性由相关性定）' }));
  body.push(cap(52, 212, '独立：z=(176−110)/25=2.64 → Pr=0.41%', { size: 8 }));
  body.push(cap(52, 230, '完全相关：σ35, z=1.886 → Pr=2.97%（7.2×）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 250, '超卖 2.27% 额度，撞穿独立 0.41%/相关 2.97%', { size: 7.8 }));
  body.push(cap(52, 268, '撞穿后 gang all-or-nothing 全等或全拒（2.1）', { size: 7.8 }));
  body.push(zone({ x: 368, y: 176, w: 316, h: 102, label: '离线租户两条路（gang 64 GPU）' }));
  body.push(cap(384, 212, 'nominal q_C=64：需求 128 GPU 等效 > 64 → 持续过载', { size: 7.4 }));
  body.push(cap(384, 230, '拒绝分数 50%，积压 64 GPU/h 线性涨（6.3）', { size: 7.8 }));
  body.push(cap(384, 250, 'reclaim 无 nominal：谷均值 66，Pr(谷<64)=46.8%', { size: 7.6 }));
  body.push(cap(384, 268, '近半时间放不下 64-gang；在线一涨即被抢占', { size: 7.8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 298, '排队账（M/M/1 recap）：批 λ=0.2/h μ=0.25/h ρ=0.8 → W_q=16h（批可接受）；在线排队预算 q=0.2s（TTFT 0.5s 扣计算/传输 0.3s）差 5 数量级', { size: 8.3 }));
  body.push(cap(36, 316, '同一套排队公式两类负载可接受 ρ 与等待差 5 数量级 —— quota 须按负载类型分池的数学理由；λ=0.4 → ρ1.6 无稳态须扩 quota 或拒载', { size: 8.3 }));
  body.push(cap(36, 334, '分摊激励（命题 3）：配额保底单价随闲置率升（A 2.5234 > B 2.4225）；用量计费同 2.4775 与闲置无关；A 闲置 40 GPU 折 61.94 USD/h（22.7%）', { size: 8.3 }));
  body.push(cap(36, 352, '保底=为保留权付费（激励退回闲置），用量=为消耗付费（激励用满但可能囤积）；分摊须与「谁导致成本」对齐（6.3 归属口径）', { size: 8.5 }));
  return scene(720, 370, body, { label: 'quota 双约束命题 2：Sum a_i 小于等于 min(Sum q_quota_i, C_online)，q_A 100 加 q_B 80 等于 180 大于 C_online 176 物理绑定超卖 4 GPU 2.27%；撞穿概率独立 z 2.64 给 0.41% 完全相关 σ35 z1.886 给 2.97% 即 7.2 倍，超卖安全性由相关性定；撞穿后 gang all-or-nothing 全等或全拒；离线两条路 nominal 64 持续过载拒 50% 积压线性涨，reclaim 谷均值 66 但 46.8% 时间放不下 64-gang；排队批 ρ0.8 W_q 16h 可接受在线排队预算 q 0.2s 差 5 数量级须分池；分摊配额保底单价随闲置率升 A 2.5234 大于 B 2.4225 用量计费同 2.4775' }).svg();
}

/* ============================================================
 * 8.3 §6（afterHeading）— 反比律 + break-even + 采购窗口
 * ============================================================ */
function inverseLawBreakEven() {
  const UID = 'c8m';
  const body = [];
  body.push(cap(36, 24, '利用率-成本反比律 + 自建-租用 break-even：USD/M ∝ 1/u_GPU —— 纯 GPU 0.7742 / fleet 含 overhead 0.8446', { size: 11.5, color: 'var(--ink-soft)' }));

  // 反比曲线 u_GPU 0.3..1 → x80..640；USD/M y=240−1000·usd
  const X = (u) => 80 + 560 * u, Y = (c) => 240 - 1000 * c;
  body.push(`<line class="dia-edge strong" x1="80" y1="240" x2="640" y2="240"/>`);
  body.push(`<line class="dia-edge" x1="80" y1="240" x2="80" y2="60"/>`);
  [[0.4, '0.4'], [0.6, '0.6'], [0.8, '0.8'], [1.0, '1.0']].forEach(([u, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(u)}" y1="235" x2="${X(u)}" y2="245"/>`);
    body.push(cap(X(u), 258, lab, { mono: true, size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(360, 272, 'u_GPU（利用率）', { size: 8, anchor: 'middle' }));
  [['0.15', 90], ['0.10', 140], ['0.05', 190]].forEach(([lab, y]) => body.push(cap(74, y + 3, lab, { mono: true, size: 7.5, anchor: 'end' })));
  body.push(cap(40, 52, 'USD/M', { mono: true, size: 8 }));
  const pts = [[0.3, 0.1627], [0.4, 0.12203], [0.6, 0.08135], [0.8, 0.06101], [1.0, 0.04881]].map(([u, c]) => [X(u), Y(c)]);
  const d = smoothPath(pts);
  body.push(`<path class="dia-edge strong" d="${d}" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(pathPulse(d, { dur: 2.4, delay: 0.3 }));
  // 租金水平线 + fleet break-even 交点
  body.push(`<line class="dia-edge dash" x1="80" y1="${Y(0.0578)}" x2="640" y2="${Y(0.0578)}" style="stroke:var(--seal)"/>`);
  body.push(cap(640, Y(0.0578) - 5, '租金 0.0578', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="${X(0.8446)}" cy="${Y(0.0578)}" r="4.2" fill="var(--seal)"/>`);
  body.push(cap(X(0.8446), Y(0.0578) + 16, 'fleet break-even 0.8446', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(X(0.4), Y(0.12203) + 34, '0.4 → 0.12203（2.5×）', { size: 7.5, anchor: 'middle' }));

  body.push(cap(36, 292, 'u_be = u_eff/u_P = 1.5485/2 = 0.7742（式 9 纯 GPU）；× C_cap/C_online 1.0909 = 0.8446（式 10 fleet）', { mono: true, size: 8.5 }));
  body.push(cap(36, 310, '两路线对账：USD/M 侧反解 c_fix/(u_GPU·Ṫ_cap)=0.0577917 → u_GPU=0.8446 闭合；自建须 u_GPU≥84.5% 才比教学租金 2 划算，只算在线池 77.4%', { size: 8.8 }));
  body.push(cap(36, 328, '备机与 headroom 把门槛抬高 7pp —— 可靠性冗余不是免费的，直接进 break-even；0.4 相对 1.0 单位成本 2.5×（=1/0.4）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 344, w: 316, h: 102, label: '采购窗口（式 11）' }));
  body.push(cap(52, 380, 'k_hit = ln(176/160)/ln(1.03) = 3.224 月', { mono: true, size: 7.8 }));
  body.push(cap(52, 398, 'Δ_order = 3.224−3 = 0.224 月 ≈ 6.7 天', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 418, 'g=5% → k_hit 1.953 < 3 已迟须云补口', { size: 7.8 }));
  body.push(cap(52, 436, '宁早下单付闲置，不赌 lead time', { size: 7.8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 344, w: 316, h: 102, label: '云补口 + 两轴不可互替' }));
  body.push(cap(384, 380, 'lead 4 月反事实：缺口 0.776 月 ≈ 2279 USD', { size: 7.8 }));
  body.push(cap(384, 398, '= fleet 年 TCO 2.60M 的 0.09%（撞穿 SLO 代价更大）', { size: 7.4 }));
  body.push(cap(384, 418, '混部/潮汐/共享/弹性/复用提 u_GPU；备机降 u_GPU 提 G', { size: 7.4 }));
  body.push(cap(384, 436, '两轴不可互替（8.2 §6）：单看任一个都会做错', { size: 7.8, color: 'var(--seal-deep)' }));
  return scene(720, 464, body, { label: '利用率成本反比律命题 4 与自建租用 break-even：USD/M 等于 c_fix 除 u_GPU 乘 T_cap 正比 1/u_GPU，0.4 给 0.12203 相对 1.0 的 0.04881 是 2.5 倍；u_be 等于 u_eff 除 u_P 等于 1.5485 除 2 等于 0.7742 纯 GPU，乘 C_cap 除 C_online 1.0909 等于 0.8446 fleet 含 overhead；USD/M 侧反解闭合 0.8446；自建须利用率 84.5% 以上才比教学租金 2 划算只算在线池 77.4%，备机 headroom 抬门槛 7pp；采购窗口 k_hit ln(176/160)/ln(1.03) 3.224 月减 lead 3 等于 0.224 月约 6.7 天，g 5% 已迟须云补口约 2279 USD 占年 TCO 0.09%；u_GPU 与 G 两轴不可互替' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 2\. /,
    title: 'DCGM 4.9.0 field-ID 主键注册表：179 行 27 启用 = 26 指标 + 1 label · 两种漂移模式 · XID gauge 有损',
    svg: fieldIdRegistry,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 3\. /,
    title: '观测流水线三路分流：指标（DCGM→exporter→Prometheus）/ 事件（NPD）/ 健康直连（NVSentinel）· 27.6 GB/30d',
    svg: observabilityPipeline,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 5\. /,
    title: 'fleet MFU 峰值加权（命题 1）：0.4234 vs 卡数加权 0.4333（异构高估 ~1pp）· MegaScale 55.2%/Llama3 38-43%',
    svg: mfuFleetWeighted,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/01-gpu-fleet-observability',
    afterHeading: /^## 7\. /,
    title: '告警误报率账：80°C 无 for ≈10123/天（风暴）→ for:1m k=4 压至 ≈0 · 代价拖慢真告警 + 独立性上界',
    svg: alertFalseAlarm,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 3\. /,
    title: 'min-of-independent-exponentials（命题 1）：率相加、E[Y]=1/Σλ · 规模律 M1/n_GPU · MTBF∝1/n_GPU 而 T*∝1/√n_GPU',
    svg: minExponential,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 4\. /,
    title: 'fault domain 暴露账（命题 3）：k_dom=128 鸽笼下界 · 8× 缩放 1440.6 vs 纯 1/d 1251.5 s（+15.1%）· 放置代价',
    svg: faultDomainExposure,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 5\. /,
    title: 'Goodput 四项 disjoint（命题 4）：G=95.7819% · 重启归一化 R/MTBF=2.9465%（占损失 69%）· 防 R 双计对账',
    svg: goodputDecomposition,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 7\. /,
    title: '备机池-SLO：期望占用 4 但备 4 缺口 37%（G 82.4%）· SLO G≥95% 反解 R_eff≤373.3s → 最小备机 8 节点',
    svg: sparePoolSlo,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/02-fleet-reliability-goodput',
    afterHeading: /^## 8\. /,
    title: 'Unicron 三数三场景禁横比（68min=256 H800 / 1.9×=128-GPU / MTBF day-week=128-GPU）· 杠杆排序备机>压R',
    svg: unicronLevers,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 2\. /,
    title: '统计复用（命题 1）：峰值叠加 180 vs 复用 160（省 11.11%）· σ 平方和合并 · 相关性吃红利 · 节点量子化',
    svg: statisticalMultiplexing,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 3\. /,
    title: 'TCO 五项：折旧 57.6% 大头 · c_TCO 13564.5 → u_eff 1.5485 · 满载 USD/M 0.04881 vs 租金 0.0578（便宜 15.5%）',
    svg: tcoFiveItems,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 4\. /,
    title: 'quota 双约束（命题 2）：180>176 超卖 4 GPU（2.27%）· 撞穿 0.41%/2.97% · 排队 16h vs 0.2s · 分摊激励',
    svg: quotaDoubleConstraint,
  },
  {
    dim: 'cluster',
    slug: '08-observability-reliability/03-capacity-planning-cost',
    afterHeading: /^## 6\. /,
    title: '反比律 + break-even：USD/M∝1/u_GPU · 纯 GPU 0.7742 / fleet 0.8446 · 采购窗口 6.7 天 · u_GPU 与 G 两轴不可互替',
    svg: inverseLawBreakEven,
  },
];