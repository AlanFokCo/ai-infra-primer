// training Part 9（09-post-training）场景图：替换各章无语言围栏 ASCII 块 + 主要节签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言参考试点 gpu-p02.mjs / training-part06.mjs。
// 脉冲渐变用页面级 PULSE_GRAD_ID（勿自建 per-scene defs）；所有 pulse begin < 3.5s。
// 数字与机制措辞全部来自章节原文（9.1 §2-§5、9.2 §1-§5、9.3 §2-§8、9.4 §1-§4、9.5 §1-§6）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

const esc = (s) =>
  String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的缓动脉冲（spline 配速：端点慢中段快）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/>` +
  `</circle>`;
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

// 卡内左对齐标题 + 副标
const cardText = (body, x, y, title, sub, ts = 10.5, ss = 8.5, titleColor = 'var(--ink)', monoTitle = false) => {
  body.push(cap(x, y, title, { size: ts, weight: 650, color: titleColor, mono: monoTitle }));
  if (sub) body.push(cap(x, y + 15, sub, { size: ss, color: titleColor === 'var(--paper-raised)' ? 'var(--paper-raised)' : 'var(--ink-faint)', mono: monoTitle }));
};

// 底部设计化 callout（朱砂洗底）
const sealCallout = (body, y, text, h = 26) => {
  body.push(`<rect x="36" y="${y}" width="648" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, y + 17, text, { size: 10, color: 'var(--seal-deep)' }));
};

/* ============================================================
 * 9.1 §3（block 1）— 多轮样本 mask 两策略
 * ============================================================ */
function sftMask() {
  const UID = 't9a';
  const body = [];
  body.push(gradDefs(UID, [['seg', '#f3f1ea', '#e8e5dc'], ['ans', '#f7edde', '#f0e1c8'], ['hot', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, '多轮样本的两种掩码：prompt 轮恒不监督，forward 成本相同，差别全在哪些轮的回答计 loss', { size: 12, color: 'var(--ink-soft)' }));

  const segs = ['[sys]', '[u1]', '[a1]', '[u2]', '[a2]', '[u3]', '[a3]'];
  const isA = (i) => i === 2 || i === 4 || i === 6;
  const X0 = 130, CW = 72, GAP = 7;
  body.push(cap(118, 71, 'token 段', { size: 10, anchor: 'end' }));
  segs.forEach((s, i) => {
    const x = X0 + i * (CW + GAP);
    const hot = isA(i);
    body.push(gradCard(UID, hot ? 'ans' : 'seg', x, 52, CW, 30, hot ? '#cbb98d' : '#c6c0af', 7));
    body.push(cap(x + CW / 2, 71, s, { mono: true, size: 10.5, anchor: 'middle', color: hot ? 'var(--ink)' : 'var(--ink-faint)' }));
  });

  const rows = [
    { label: '全轮监督 m_s', y: 104, mask: [0, 0, 1, 0, 1, 0, 1] },
    { label: '末轮监督 m_s', y: 156, mask: [0, 0, 0, 0, 0, 0, 1] },
  ];
  rows.forEach((row, ri) => {
    body.push(cap(118, row.y + 19, row.label, { mono: true, size: 10, anchor: 'end' }));
    row.mask.forEach((v, i) => {
      const x = X0 + i * (CW + GAP);
      const dl = (0.3 + ri * 0.9 + i * 0.14).toFixed(2);
      if (v)
        body.push(
          `<rect class="dia-mx-hot sig-cell" style="--i:${dl}" x="${x}" y="${row.y}" width="${CW}" height="28" rx="5"/>` +
          `<text class="dia-mono sig-cell-text" style="--i:${dl}" x="${x + CW / 2}" y="${row.y + 19}" font-size="11" fill="var(--seal-deep)" text-anchor="middle" font-weight="700">1</text>`
        );
      else
        body.push(
          `<rect class="dia-mx-off" x="${x}" y="${row.y}" width="${CW}" height="28" rx="5"/>` +
          `<text class="dia-mono" x="${x + CW / 2}" y="${row.y + 19}" font-size="10.5" fill="var(--ink-faint)" text-anchor="middle">0</text>`
        );
    });
  });

  body.push(cap(36, 208, '全轮监督：a1 / a2 / a3 三轮回答都计 loss —— 一条序列喂 3 轮监督，监督密度 η 高（TRL assistant_only_loss 走这条）', { size: 10 }));
  body.push(cap(36, 226, '末轮监督：只计 a3 —— Llama-3 的 context + final response 形态（herd Table 7）；数据只能保证末轮质量时更稳妥', { size: 10 }));
  sealCallout(body, 244, 'EOS 必须被 m_s = 1 覆盖：否则模型从未学过「说完就停」，推理时只能靠 max_tokens 截断');
  body.push(cap(36, 288, '对 user 轮 u_k 计 loss = 训练模型续写用户提问，方向与部署相反 —— 两策略的 prompt 段都恒为 0', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 302, body, { label: '多轮 SFT 两种掩码：全轮监督揭开全部 assistant 段（0010101），末轮监督只揭最后一段（0000001），prompt 段恒 0，EOS 必须被覆盖' }).svg();
}

/* ============================================================
 * 9.1 §2（block 0）— chat template 两家结构对照
 * ============================================================ */
function chatTemplate() {
  const UID = 't9b';
  const body = [];
  body.push(gradDefs(UID, [['ll', '#f7edde', '#f0e1c8'], ['qw', '#eef1f4', '#e2e7ec'], ['chip', '#fbf7ef', '#f4ecdd'], ['gen', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'chat template：把消息列表确定性展平成 token 序列 —— 共同骨架「角色头 + 内容 + 轮终止符」', { size: 12, color: 'var(--ink-soft)' }));

  const rows = [
    ['角色头', '<|start_header_id|>role<|end_header_id|>', '<|im_start|>role'],
    ['轮终止符', '<|eot_id|>（≠ 文档结束 <|end_of_text|>）', '<|im_end|>（直接就是 EOS）'],
    ['generation prompt', '<|start_header_id|>assistant<|end_header_id|>\\n\\n', '<|im_start|>assistant\\n'],
  ];
  [[36, 'll', 'Llama-3 系', '#cbb98d'], [368, 'qw', 'Qwen2.5 系（ChatML）', '#aebcd2']].forEach(([x, g, name, stroke]) => {
    body.push(gradCard(UID, g, x, 52, 316, 150, stroke));
    body.push(cap(x + 16, 74, name, { size: 12, weight: 650 }));
    rows.forEach(([lab, lv, qv], i) => {
      const y = 96 + i * 36;
      body.push(cap(x + 16, y, lab, { size: 8.5, color: 'var(--ink-faint)' }));
      body.push(cap(x + 16, y + 13, g === 'll' ? lv : qv, { mono: true, size: 7.5 }));
    });
  });

  body.push(cap(36, 224, '推理时的序列（Llama-3 例）：尾部追加不闭合的 assistant 角色头，第一个采样 token 落在「assistant 内容」分布上', { size: 9.5 }));
  const strip = [
    ['seg', 36, 104, '<|begin_of_text|>', 'BOS · 单份'],
    ['chip', 150, 150, 'user 角色头', '包角色名的定界符'],
    ['chip', 310, 76, '{content}', '用户内容'],
    ['chip', 396, 84, '<|eot_id|>', '轮终止符'],
    ['gen', 490, 194, 'assistant 角色头（不闭合）', 'add_generation_prompt 追加'],
  ];
  strip.forEach(([g, x, w, t, s]) => {
    body.push(gradCard(UID, g, x, 236, w, 40, g === 'gen' ? '#cf9d92' : '#cbb98d', 7));
    body.push(cap(x + w / 2, 252, t, { size: 8.5, anchor: 'middle', weight: 650, color: g === 'gen' ? 'var(--seal-deep)' : 'var(--ink)' }));
    body.push(cap(x + w / 2, 266, s, { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(arrowHead(684, 256, 1, 0));
  body.push(cap(684, 230, '采样起点', { size: 8, anchor: 'end' }));

  body.push(gradCard(UID, 'gen', 36, 296, 316, 44, '#cf9d92', 8));
  cardText(body, 52, 314, '纪律一 · EOS 进 loss', '轮末终止符必须被 m_s = 1 覆盖，否则学不会停', 10.5, 8.5, 'var(--seal-deep)');
  body.push(gradCard(UID, 'll', 368, 296, 316, 44, '#cbb98d', 8));
  cardText(body, 384, 314, '纪律二 · BOS 单份', '模板已注入 BOS，tokenizer 侧 add_special_tokens=False', 10.5, 8.5);

  sealCallout(body, 356, '坑：模板渲染后又走一次默认参数 tokenize → 序列开头双 BOS，模型把双 BOS 学进条件分布');
  body.push(cap(36, 400, '训练与推理走同一个模板函数：训练时输出后接真实回答与终止符，推理时输出就是采样起点', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 414, body, { label: 'chat template 两家对照：Llama-3 与 Qwen2.5 的角色头、轮终止符、generation prompt；推理序列尾部不闭合 assistant 头；EOS 进 loss 与 BOS 单份两条纪律' }).svg();
}

/* ============================================================
 * 9.1 §4（afterHeading）— SFT 配方：LR / epoch / packing
 * ============================================================ */
function sftRecipe() {
  const UID = 't9c';
  const body = [];
  body.push(gradDefs(UID, [['a', '#f7edde', '#f0e1c8'], ['b', '#eef1f4', '#e2e7ec'], ['c', '#ecf2ec', '#dfe9df'], ['d', '#f0f0f4', '#e4e4ea'], ['warm', '#cbb98d', '#b3a077']]));

  body.push(cap(36, 28, 'SFT 配方：lr 远低于预训练峰值、epoch 远多于「一遍数据」—— checkpoint 按任务级评估选', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    ['a', 36, 52, 'InstructGPT 175B [B]', 'lr 5.03e-6 · 16 epoch · batch 8', 'cosine 降至 10% · 无 warmup'],
    ['b', 368, 52, 'Llama-2 [A]', 'lr 2e-5 · batch 64 · seq 4096', 'cosine · epoch 未披露'],
    ['c', 36, 130, 'Llama-3 405B [A]', 'lr 1e-5 · 8.5K–9K steps', '未按 epoch 报 · 跨轮次通用'],
    ['d', 368, 130, 'LIMA 65B [B]', 'lr 1e-5 → 1e-6 · 15 epoch · batch 32', '线性衰减 · 无 warmup'],
  ];
  cards.forEach(([g, x, y, t, s1, s2]) => {
    body.push(gradCard(UID, g, x, y, 316, 64, '#c6c0af'));
    body.push(cap(x + 16, y + 20, t, { size: 11, weight: 650 }));
    body.push(cap(x + 16, y + 37, s1, { mono: true, size: 8.5 }));
    body.push(cap(x + 16, y + 52, s2, { size: 8, color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 220, 'SFT lr ÷ 预训练峰值（逐家算，无普适规则）：', { size: 10 }));
  const ratios = [['Llama-3 405B', 1 / 8, '≈1/8（1e-5 对 8e-5）'], ['Llama-2 70B', 1 / 7.5, '≈1/7.5（2e-5 对 1.5e-4）']];
  ratios.forEach(([lab, r, note], i) => {
    const y = 232 + i * 24;
    body.push(cap(150, y + 11, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="160" y="${y}" width="${(r * 480).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-warm)"/>`);
    body.push(cap(160 + r * 480 + 8, y + 11, note, { mono: true, size: 9 }));
  });
  body.push(cap(36, 292, '条长 = SFT lr ÷ 预训练峰值，满刻度 1 = 480 px；预训练峰值随规模变，比值不是规则', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="306" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 322, 'SFT 过拟合不能用训练 loss 检测：loss 继续降、生成质量先升后降 —— InstructGPT 按 RM score 选、LIMA 用 50 条留出集手挑', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 338, '对照：RM 训 1 epoch 即过拟合、validation loss 直接可读 —— 生成式与判别式要用两套判据', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 366, 'packing：回答平均 846 token，padding 浪费比预训练更甚；BFD + padding-free；截断 keep_start 保住回答端（监督目标本体）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 380, body, { label: 'SFT 四家配方卡与 lr 比值条（Llama-3 约 1/8、Llama-2 约 1/7.5），过拟合判据 callout 与 packing 注记' }).svg();
}

/* ============================================================
 * 9.1 §5（afterHeading）— replay：式 (3) 与 InstructGPT 实证链
 * ============================================================ */
function replayMix() {
  const UID = 't9d';
  const body = [];
  body.push(gradDefs(UID, [['f', '#f7edde', '#f0e1c8'], ['s1', '#eef1f4', '#e2e7ec'], ['s2', '#ecf2ec', '#dfe9df'], ['cost', '#f8ebe6', '#f1d8cf'], ['warm', '#cbb98d', '#b3a077'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'replay：把预训练 CE 加回目标 —— InstructGPT 的实证链与吞吐代价', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'f', 36, 52, 648, 52, '#cbb98d'));
  body.push(cap(360, 74, 'L = L_SFT + γ_pt · E_{x~D_pretrain}[ −log π_θ(x) ]', { mono: true, size: 11.5, anchor: 'middle', weight: 650 }));
  body.push(cap(360, 92, '式 (3)：γ_pt 控制混入多少预训练分布，保住旧分布的似然', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  const chain = [
    ['s1', 36, '① SFT 初始化', '混入 10% 预训练数据', 'App. C.3：对后续 PPO 有帮助'],
    ['s2', 260, '② RL 阶段 PPO-ptx', 'γ = 27.8 预训练项', '拉回 SQuADv2 / DROP 回退'],
    ['cost', 484, '③ 代价', '8 倍预训练数据混入', '训练时间 ≈ 2 倍（App. E.11）'],
  ];
  chain.forEach(([g, x, t, s1, s2], i) => {
    body.push(gradCard(UID, g, x, 128, 200, 72, g === 'cost' ? '#cf9d92' : '#aebcd2'));
    body.push(cap(x + 16, 148, t, { size: 11, weight: 650, color: g === 'cost' ? 'var(--seal-deep)' : 'var(--ink)' }));
    body.push(cap(x + 16, 166, s1, { size: 9.5 }));
    body.push(cap(x + 16, 184, s2, { size: 8, color: 'var(--ink-faint)' }));
    if (i < 2) {
      body.push(edge([x + 200, 164], [x + 224, 164], { pulse: true, dur: 1.2, delay: i * 0.4, uid: UID, eid: `c${i}`, arrow: false }));
      body.push(arrowHead(x + 224, 164, 1, 0));
    }
  });

  body.push(cap(36, 226, '训练时间对比（replay 的对价是吞吐，不是显存）：', { size: 10 }));
  body.push(cap(150, 245, '不带混合', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="234" width="200" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(368, 245, '1×', { mono: true, size: 9.5 }));
  body.push(cap(150, 269, '8 倍混入', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="258" width="400" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(568, 269, '≈2×', { mono: true, size: 9.5, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(36, 292, '条长 ∝ 训练时间（1× = 200 px）', { size: 8.5, color: 'var(--ink-faint)' }));

  sealCallout(body, 306, 'KL 系数加大 100 倍修不回基准回退 —— 修回它的是预训练项，不是锚（9.2 §5 展开完整目标式）');
  body.push(cap(36, 350, '纯 SFT 阶段的 forgetting 消融证据弱于 RL 阶段（本书注记）；Llama-3 另用多模型权重平均缓冲单一配方漂移', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 364, body, { label: 'replay 式 (3) 与 InstructGPT 实证链：SFT 初始化混 10%、PPO-ptx γ=27.8、8 倍数据换约 2 倍训练时间；KL 加大百倍修不回' }).svg();
}

/* ============================================================
 * 9.2 §1（block 0）— RLHF 三阶段全景
 * ============================================================ */
function rlhfPipeline() {
  const UID = 't9e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['sft', '#f7edde', '#f0e1c8'], ['rm', '#eef1f4', '#e2e7ec'], ['actor', '#f8ebe6', '#f1d8cf'], ['critic', '#ecf0f6', '#dfe6ef']]));

  body.push(cap(36, 22, 'RLHF 三段链（InstructGPT Figure 2）：监督形态 示范 → 排序 → 无标注；模型角色跨段继承', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 14, y: 40, w: 222, h: 252, label: '阶段一 SFT（offline）' }));
  body.push(zone({ x: 250, y: 40, w: 222, h: 252, label: '阶段二 RM（offline）' }));
  body.push(zone({ x: 486, y: 40, w: 222, h: 252, label: '阶段三 PPO（on-policy）' }));

  body.push(cap(30, 78, '13k prompts', { size: 11, weight: 650, color: 'var(--ink)' }));
  body.push(cap(30, 96, '标注员撰写 + API', { size: 10 }));
  body.push(cap(30, 112, '标注员写示范回答', { size: 10 }));
  body.push(gradCard(UID, 'sft', 30, 196, 190, 52, '#cbb98d'));
  cardText(body, 46, 216, 'π_SFT', '兼作阶段三初始化与 π_ref', 12, 8.5, 'var(--ink)', true);

  body.push(cap(266, 78, '33k prompts', { size: 11, weight: 650, color: 'var(--ink)' }));
  body.push(cap(266, 96, '每 prompt K=4~9 条采样回答', { size: 10 }));
  body.push(cap(266, 112, '标注员排序 → C(K,2) 偏好对', { size: 10 }));
  body.push(gradCard(UID, 'rm', 266, 196, 190, 52, '#aebcd2'));
  cardText(body, 282, 216, 'RM r_θ · 6B', '去 unembedding 换 scalar head', 12, 8.5, 'var(--ink)', true);

  body.push(cap(502, 78, '31k prompts', { size: 11, weight: 650, color: 'var(--ink)' }));
  body.push(cap(502, 96, '只含 prompt · 无人工标签', { size: 10 }));
  body.push(cap(502, 112, 'rollout：π_θ 对 prompt 采样', { size: 10 }));
  body.push(cap(502, 136, '打分 r_θ(x,y) − β·log(π_θ/π_ref)', { mono: true, size: 9 }));
  body.push(cap(502, 152, '更新：PPO clip + γ·预训练项', { size: 9.5 }));
  body.push(gradCard(UID, 'actor', 502, 164, 190, 40, '#cf9d92', 8));
  cardText(body, 518, 180, 'actor π_θ', 'init = π_SFT', 11, 8, 'var(--ink)', true);
  body.push(gradCard(UID, 'critic', 502, 216, 190, 40, '#aebcd2', 8));
  cardText(body, 518, 232, 'critic · 6B', 'init = RM', 11, 8, 'var(--ink)', true);

  const sft = { id: 'sft', right: [220, 222], left: [30, 222] };
  const rm = { id: 'rm', right: [456, 222], left: [266, 222] };
  nodes.push(sft, rm);
  body.push(edge(sft, rm, { nodes, pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 0 }));
  body.push(cap(243, 216, '采样回答', { size: 9, anchor: 'middle' }));
  body.push(edge(rm, [502, 184], { nodes, portFrom: rm.right, pulse: true, dur: 2.0, delay: 0.4, uid: UID, eid: 1 }));
  body.push(cap(479, 216, '打分', { size: 9, anchor: 'middle' }));

  const inh1 = 'M125 248 V318 H700 V184 H694';
  const inh2 = 'M361 248 V282 H650 V258';
  body.push(`<path class="dia-edge dash" d="${inh1}" style="stroke:rgb(168 50 40 / 0.55)"/>`);
  body.push(`<polygon points="694,184 702,180 702,188" fill="var(--seal)"/>`);
  body.push(pathPulse(inh1, { dur: 3.4, delay: 0.7, r: 3.8 }));
  body.push(`<path class="dia-edge dash" d="${inh2}" style="stroke:rgb(168 50 40 / 0.55)"/>`);
  body.push(`<polygon points="650,255 644,263 656,263" fill="var(--seal)"/>`);
  body.push(pathPulse(inh2, { dur: 3.0, delay: 1.1, r: 3.8 }));
  body.push(cap(360, 312, '参数继承：actor ← π_SFT · π_ref = π_SFT 冻结副本', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(505, 278, 'critic ← RM（初始化）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 372, '数据量 13k → 33k → 31k（SFT→RM 扩、RM→PPO 微缩）；RM 与 critic 同为 6B，服务 1.3B–175B 全部 policy 档（App. C）', { size: 10 }));
  body.push(cap(36, 389, '「打分与估值用小模型、被优化对象随便大」是这条链的原始形态；四模型驻留与引擎拆分的开销见 8.5', { size: 10 }));

  return scene(720, 402, body, { label: 'RLHF 三段链：SFT 13k 教格式，RM 33k 把排序蒸成标量，PPO 31k 以 SFT 为锚在线优化；参数沿底部继承线流转' }).svg();
}

/* ============================================================
 * 9.2 §2（afterHeading）— 偏好数据：排序扇出 + 一致性地板
 * ============================================================ */
function prefFloor() {
  const UID = 't9f';
  const body = [];
  body.push(gradDefs(UID, [['pair', '#f7edde', '#f0e1c8'], ['floor', '#eef1f4', '#e2e7ec'], ['warm', '#cbb98d', '#b3a077'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '偏好数据：一次排序产出 C(K,2) 个对；标注员间一致率是整条链的精度地板', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'pair', 36, 52, 300, 176, '#cbb98d'));
  body.push(cap(52, 74, '同一 prompt 的 K 条回答并排排序（K=4~9）', { size: 9.5, weight: 650 }));
  const pts = [[96, 116], [216, 116], [96, 176], [216, 176]];
  const pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
  pairs.forEach(([a, b], i) => {
    body.push(`<line class="dia-edge" x1="${pts[a][0]}" y1="${pts[a][1]}" x2="${pts[b][0]}" y2="${pts[b][1]}"/>`);
    if (i === 2) body.push(easePulse(`M ${pts[a][0]} ${pts[a][1]} L ${pts[b][0]} ${pts[b][1]}`, 0.3, 1.6));
  });
  pts.forEach(([x, y], i) => {
    body.push(`<g filter="url(#${UID}-sh)"><circle cx="${x}" cy="${y}" r="15" fill="url(#${UID}-pair)" stroke="#cbb98d" stroke-width="1.1"/></g>`);
    body.push(cap(x, y + 4, `y${i + 1}`, { mono: true, size: 9.5, anchor: 'middle' }));
  });
  body.push(cap(186, 212, 'K=4 → 6 个偏好对；每条边一个对', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'floor', 368, 52, 316, 176, '#aebcd2'));
  body.push(cap(384, 74, '一致率与 RM 精度（留出数据）', { size: 9.5, weight: 650 }));
  const bars = [
    ['训练组一致率', 72.6, '72.6±1.5%', false],
    ['held-out 一致率', 77.3, '77.3±1.3%', false],
    ['RM 精度（训练组）', 72.4, '72.4±0.4%', true],
    ['RM 精度（held-out）', 69.6, '69.6±0.9%', true],
  ];
  bars.forEach(([lab, v, txt, hot], i) => {
    const y = 88 + i * 28;
    body.push(cap(384, y + 10, lab, { size: 8 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="384" y="${y + 14}" width="${(v * 2.4).toFixed(1)}" height="9" rx="2" fill="${hot ? 'url(#t9f-seal)' : 'url(#t9f-warm)'}"/>`);
    body.push(cap(668, y + 22, txt, { mono: true, size: 8, anchor: 'end', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(384, 212, '条长 ∝ 百分比（100% = 240 px）；RM 精度贴一致率下沿', { size: 8, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'pair', 36, 244, 316, 44, '#cbb98d', 8));
  cardText(body, 52, 262, 'Llama-2：四档偏好强度', 'significantly better 等 → 直接进 margin 损失（§3.2）', 10, 8);
  body.push(gradCard(UID, 'floor', 368, 244, 316, 44, '#aebcd2', 8));
  cardText(body, 384, 262, 'Llama-3：edited 第三条', 'edited ≻ chosen ≻ rejected 三元组，顺带修正答案', 10, 8);

  sealCallout(body, 304, 'RM 学的是标注员集体判断：堆容量先撞上标注噪声，不是表达力 —— 改进杠杆在协议与筛选一侧');
  body.push(cap(36, 348, 'Llama-2 偏好数据 >100 万条二元比较 ≈ InstructGPT 33k prompt 的 30 倍；被排序回答来自最新模型，数据随策略滚动', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 362, body, { label: '偏好数据：K=4 排序扇出 6 个偏好对；一致率 72.6/77.3 与 RM 精度 72.4/69.6 条形对比，RM 贴一致率下沿；Llama-2 四档强度与 Llama-3 edited 三元组' }).svg();
}

/* ============================================================
 * 9.2 §3.1（afterHeading）— 全 pair 单 batch 元素 + 梯度语义
 * ============================================================ */
function rmPairBatch() {
  const UID = 't9g';
  const body = [];
  body.push(gradDefs(UID, [['batch', '#f7edde', '#f0e1c8'], ['grad', '#eef1f4', '#e2e7ec'], ['up', '#ecf2ec', '#dfe9df'], ['down', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, '同 prompt 全 pair 作单个 batch 元素：每条回答只前向一次；梯度模长 = 当前判反该对的概率', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 52, w: 320, h: 176, label: '单个 batch 元素（1 个 prompt，K=4）' }));
  const ys = [88, 124, 160, 196];
  ys.forEach((y, i) => {
    body.push(gradCard(UID, 'batch', 56, y - 12, 120, 26, '#cbb98d', 7));
    body.push(cap(116, y + 5, `回答 y${i + 1} · 1 次前向`, { size: 8.5, anchor: 'middle' }));
  });
  const pr = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
  pr.forEach(([a, b], i) => {
    const y1 = ys[a], y2 = ys[b];
    body.push(`<path class="dia-edge" d="M 176 ${y1} C 230 ${y1}, 230 ${y2}, 176 ${y2}"/>`);
    if (i === 0) body.push(easePulse(`M 176 ${y1} C 230 ${y1}, 230 ${y2}, 176 ${y2}`, 0.2, 1.6));
  });
  body.push(cap(250, 140, '6 个对', { size: 9, anchor: 'middle' }));
  body.push(cap(250, 156, '一起训练', { size: 9, anchor: 'middle' }));

  body.push(gradCard(UID, 'grad', 380, 52, 304, 176, '#aebcd2'));
  body.push(cap(396, 74, '逐回答梯度：两股力归并', { size: 9.5, weight: 650 }));
  body.push(gradCard(UID, 'batch', 470, 128, 120, 30, '#cbb98d', 7));
  body.push(cap(530, 147, '得分 r_i', { mono: true, size: 10, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="530" y1="128" x2="530" y2="96"/>`);
  body.push(arrowHead(530, 96, 0, -1));
  body.push(cap(544, 104, '胜出对：往上推', { size: 8.5, color: 'var(--ink-soft)' }));
  body.push(`<line class="dia-edge strong" x1="530" y1="158" x2="530" y2="190"/>`);
  body.push(arrowHead(530, 190, 0, 1));
  body.push(cap(544, 182, '落败对：往下压', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(396, 214, '每股力的模长 = 判反概率；已拉开的对梯度趋零', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'up', 36, 244, 316, 44, '#a9bfa9', 8));
  cardText(body, 52, 262, '全 pair 单元素：1 次前向、不过拟合', '打散混入：每条回答被消费 K−1 次，单 epoch 即过拟合', 9.5, 8);
  body.push(gradCard(UID, 'down', 368, 244, 316, 44, '#cf9d92', 8));
  cardText(body, 384, 262, '争议样本：收正负两股满力', '得分被推向「两股力恰好抵消」的中间值', 9.5, 8, 'var(--seal-deep)');

  sealCallout(body, 304, '训练信号自动集中在当前分不开的难对上；单对标注噪声被 K−1 个对的聚合稀释 —— 难样本加权是 sigmoid 导数自带的');

  return scene(720, 344, body, { label: 'RM 全 pair 单 batch 元素：K=4 回答各一次前向、6 对一起训练；逐回答梯度为胜出上推与落败下压两股力，模长等于判反概率' }).svg();
}

/* ============================================================
 * 9.2 §4（afterHeading）— Goodhart gap：ε 正向选择器 + 驼峰
 * ============================================================ */
function goodhart() {
  const UID = 't9h';
  const body = [];
  body.push(gradDefs(UID, [['f', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'Goodhart gap：优化器是 ε 的正向选择器 —— KL 预算越宽，选中的「分高但并非真好」区域越多', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'f', 36, 52, 648, 48, '#cbb98d'));
  body.push(cap(360, 72, 'Ĝ(π) − G(π) = E_π[ε] − E_ref[ε]', { mono: true, size: 11.5, anchor: 'middle', weight: 650 }));
  body.push(cap(360, 90, '式 (4)：ε = RM 分 − 真实偏好；训练分布上被数据锚住，分布外不受约束', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 36, 116, 300, 150, '#cbb98d'));
  body.push(cap(52, 138, 'KL 球内专挑 Ĝ 高的区域', { size: 9.5, weight: 650 }));
  body.push(`<circle cx="186" cy="204" r="52" fill="none" stroke="var(--ink-faint)" stroke-width="1.1" stroke-dasharray="5 5"/>`);
  body.push(`<circle cx="186" cy="204" r="3.5" fill="var(--ink)"/>`);
  body.push(cap(186, 222, 'π_ref', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(`<ellipse cx="166" cy="184" rx="24" ry="15" fill="url(#${UID}-ok)" stroke="#a9bfa9" stroke-width="1"/>`);
  body.push(cap(166, 188, 'r* 真高', { size: 7.5, anchor: 'middle' }));
  body.push(`<ellipse cx="212" cy="192" rx="22" ry="14" fill="url(#${UID}-bad)" stroke="#cf9d92" stroke-width="1"/>`);
  body.push(cap(212, 196, 'ε 恰好为正', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 274, '优化压力越大，ε>0 区域占比越高', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 368, 116, 316, 150, '#cbb98d'));
  body.push(cap(384, 138, '代理收益与真实收益（示意）', { size: 9.5, weight: 650 }));
  body.push(`<line class="dia-edge" x1="392" y1="244" x2="668" y2="244"/>`);
  body.push(`<line class="dia-edge" x1="392" y1="244" x2="392" y2="152"/>`);
  body.push(cap(668, 258, '优化压力（KL 预算 / 步数）', { size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 392 236 C 480 210, 560 180, 660 158" stroke="var(--ink-soft)"/>`);
  body.push(`<path class="dia-edge strong" d="M 392 236 C 460 200, 520 186, 570 190 C 610 194, 640 208, 660 220" stroke="var(--seal)"/>`);
  body.push(cap(600, 150, '代理 Ĝ 持续涨', { size: 8, color: 'var(--ink-soft)' }));
  body.push(cap(600, 232, '真实 G 先升后平再落', { size: 8, color: 'var(--seal-deep)' }));

  const mit = [['压 d', 'KL 项 β（§5.3）'], ['缩小 ε', 'RM 随策略滚动重采（§3.4）'], ['换奖励', '规则验证器（9.5）']];
  mit.forEach(([t, s], i) => {
    const x = 36 + i * 220;
    body.push(gradCard(UID, 'ok', x, 282, 208, 40, '#a9bfa9', 8));
    cardText(body, x + 14, 298, t, s, 10, 8);
  });

  sealCallout(body, 338, '监控盯代理奖励与 KL 的联合曲线，不是奖励单线；d→0 时 gap 归零 —— KL 锚把策略按在 RM 可信的流形附近');

  return scene(720, 378, body, { label: 'Goodhart gap 式 (4)：KL 球内优化器选中 r* 真高与 ε 为正两类区域，代理收益持续涨而真实收益驼峰；三个缓解作用点' }).svg();
}

/* ============================================================
 * 9.2 §5.2（afterHeading）— 逐 token 落地：末端 RM 分 + 逐 token KL
 * ============================================================ */
function tokenKL() {
  const UID = 't9i';
  const body = [];
  body.push(gradDefs(UID, [['tok', '#f7edde', '#f0e1c8'], ['last', '#f8ebe6', '#f1d8cf'], ['sum', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '逐 token 落地：RM 分只加在最后一个 token，KL 惩罚逐 token 扣 —— 求和恰好回到序列目标', { size: 12, color: 'var(--ink-soft)' }));

  const toks = [['t=1', 36], ['t=2', 136], ['t=3', 236], ['t=4', 336]];
  toks.forEach(([lab, x], i) => {
    body.push(gradCard(UID, 'tok', x, 64, 88, 40, '#cbb98d', 8));
    body.push(cap(x + 44, 82, lab, { mono: true, size: 10, anchor: 'middle' }));
    body.push(cap(x + 44, 96, '回答 token', { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
    body.push(cap(x + 44, 122, '−β·D_KL,t', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    if (i === 0) body.push(easePulse(`M ${x + 44} 104 V 112`, 0.2, 1.2));
  });
  body.push(cap(452, 88, '⋯', { size: 14, anchor: 'middle' }));
  body.push(gradCard(UID, 'last', 492, 64, 192, 40, '#cf9d92', 8));
  body.push(cap(588, 82, 't = T（回答末端）', { size: 10, anchor: 'middle', weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(588, 96, '唯一拿到 RM 分的位置', { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(588, 122, 'r_θ(x,y) − β·D_KL,T', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: 650 }));

  body.push(gradCard(UID, 'sum', 36, 140, 648, 44, '#aebcd2'));
  body.push(cap(360, 158, 'Σ_t r̃_t = r_θ(x,y) − β·Σ_t D_KL,t', { mono: true, size: 11, anchor: 'middle', weight: 650 }));
  body.push(cap(360, 174, '逐 token 求和回到式 (5) 第一项的序列形态；KL 用低方差无偏的 k3 估计器（8.4 §3）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(36, 208, 'RM 分集中在末端，「哪个 token 为最终得分负责」靠 GAE 回溯（8.2 §5）；逐 token KL 给每个位置「别跑远」的即时信号，部分代偿末端稀疏', { size: 9.5 }));
  body.push(gradCard(UID, 'tok', 36, 224, 648, 40, '#cbb98d', 8));
  cardText(body, 52, 240, '工程实现：veRL apply_kl_penalty', 'token_level_rewards = token_level_scores − β·kld，β 来自 kl_ctrl；另有 use_kl_loss 开关（loss 侧注入）', 10, 8);

  sealCallout(body, 280, 'GRPO 一脉把 KL 整个搬进 loss，PPO 一脉留在 reward —— 两路梯度语义差异见 8.4 §3，本章只用结论');

  return scene(720, 320, body, { label: '逐 token 奖励分解：每个 token 扣 β·KL，末端 token 独拿 RM 分，求和回到序列目标；veRL apply_kl_penalty 实现' }).svg();
}

/* ============================================================
 * 9.3 §1（block 0）— DPO 推导链五站
 * ============================================================ */
function dpoChain() {
  const UID = 't9j';
  const body = [];
  body.push(gradDefs(UID, [['s1', '#f7edde', '#f0e1c8'], ['s2', '#eef1f4', '#e2e7ec'], ['s3', '#ecf0f6', '#dfe6ef'], ['s4', '#f0f0f4', '#e4e4ea'], ['s5', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 24, 'DPO 推导链：五步全是严格的代数恒等变形，没有一步近似 —— 走完 RM 与 RL 同时消失', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    ['s1', '① KL 约束 RLHF 目标（式 1）', 'max_π E_{x∼D, y∼π}[ r(x,y) ] − β·KL(π ‖ π_ref)', '#cbb98d', 9],
    ['s2', '② 闭式最优解（式 3）', 'π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y)/β)', '#aebcd2', 9],
    ['s3', '③ reward 重参数化（式 4）', 'r(x,y) = β·log( π*(y|x)/π_ref(y|x) ) + β·log Z(x)', '#aebcd2', 9],
    ['s4', '④ 偏好概率只含策略（式 5）', '代入 Bradley-Terry：β·log Z(x) 逐 prompt 相消', '#b6b6c4', 9],
    ['s5', '⑤ DPO 目标（式 6）', 'L = −E_D log σ( β·log(π_θ(y_w|x)/π_ref(y_w|x)) − β·log(π_θ(y_l|x)/π_ref(y_l|x)) )', '#cf9d92', 7.5],
  ];
  const notes = ['§2 逐 prompt 变分（Gibbs 取等）', '§3 两边取 log 解出 r', '代入 Bradley-Terry（式 5）', '对 π_θ 极大似然（监督式分类损失）'];
  const ys = [46, 118, 190, 262, 334];
  cards.forEach(([g, t, s, stroke, ss], i) => {
    body.push(gradCard(UID, g, 30, ys[i], 470, 54, stroke));
    body.push(cap(46, ys[i] + 21, t, { size: 11.5, weight: 650 }));
    body.push(cap(46, ys[i] + 40, s, { mono: true, size: ss }));
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge([265, ys[i] + 54], [265, ys[i + 1]], { pulse: true, dur: 1.6, delay: i * 0.3, uid: UID, eid: i, arrow: false }));
    body.push(arrowHead(265, ys[i + 1], 0, 1));
    body.push(cap(516, ys[i] + 68, notes[i], { size: 9.5 }));
  }

  body.push(
    `<g class="sig-diag" style="--i:0.8">` +
    `<text class="dia-mono" x="620" y="290" font-size="11.5" fill="var(--seal-deep)" text-anchor="middle" font-weight="600">β·log Z(x)</text>` +
    `<line x1="578" y1="287" x2="662" y2="287" stroke="var(--seal)" stroke-width="1.8" stroke-linecap="round"/>` +
    `</g>`
  );
  body.push(cap(620, 306, '逐 prompt 相消', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 406, '③ 的 β·log Z(x) 只含 x：在 Bradley-Terry 的成对差里自行消去 —— 这正是 3.2 §3 平移不可识别性起作用的地方', { size: 10 }));
  body.push(cap(36, 423, '链条走完：偏好数据直接约束策略，训练循环退化为带冻结 π_ref 的监督式分类损失（无 RM 训练、无 rollout 引擎）', { size: 10 }));

  return scene(720, 436, body, { label: 'DPO 推导链：KL 约束目标经闭式解、reward 重参数化、Bradley-Terry 相消，直达 DPO 损失；β·log Z(x) 划去表示逐 prompt 相消' }).svg();
}

/* ============================================================
 * 9.3 §2（afterHeading）— 闭式解 = 指数倾斜（全数字例）
 * ============================================================ */
function closedForm() {
  const UID = 't9k';
  const body = [];
  body.push(gradDefs(UID, [['card', '#fbf7ef', '#f4ecdd'], ['a', '#cbb98d', '#b3a077'], ['b', '#9fb0c6', '#8a9cb4'], ['chip', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, '闭式最优解 = 指数倾斜：参考分布逐点乘 exp(r/β) 再归一化（全数字例，两条候选回答）', { size: 12, color: 'var(--ink-soft)' }));

  const cols = [
    [36, 140, 'π_ref（参考）', [['a', 40], ['b', 40]], ['1/2', '1/2']],
    [200, 140, '× exp(r/β)', null, null],
    [364, 140, '未归一权重', [['a', 120], ['b', 40]], ['3/2', '1/2']],
    [528, 156, '÷ Z(x)=2 → π*', [['a', 60], ['b', 20]], ['3/4', '1/4']],
  ];
  cols.forEach(([x, w, title, bars, labs]) => {
    body.push(gradCard(UID, 'card', x, 64, w, 170, '#cbb98d'));
    body.push(cap(x + w / 2, 84, title, { size: 10, anchor: 'middle', weight: 650 }));
    if (bars) {
      bars.forEach(([g, h], i) => {
        const bx = x + 25 + i * 50;
        body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${bx}" y="${218 - h}" width="34" height="${h}" rx="3" fill="url(#${UID}-${g})"/>`);
        body.push(cap(bx + 17, 230, labs[i], { mono: true, size: 8.5, anchor: 'middle' }));
      });
    } else {
      [['×3', 'r/β = ln 3'], ['×1', 'r/β = 0']].forEach(([t, s], i) => {
        const bx = x + 18 + i * 62;
        body.push(gradCard(UID, 'chip', bx, 120, 54, 44, '#cbb98d', 7));
        body.push(cap(bx + 27, 140, t, { mono: true, size: 12, anchor: 'middle', weight: 650 }));
        body.push(cap(bx + 27, 156, s, { mono: true, size: 7, anchor: 'middle', color: 'var(--ink-faint)' }));
      });
    }
  });
  [[176, 200], [340, 364], [504, 528]].forEach(([a, b], i) => {
    body.push(edge([a, 150], [b, 150], { pulse: true, dur: 1.2, delay: i * 0.35, uid: UID, eid: `f${i}`, arrow: false }));
    body.push(arrowHead(b, 150, 1, 0));
  });

  body.push(cap(36, 252, '回答 A（r/β=ln 3）暖色 · 回答 B（r/β=0）冷色；条高 ∝ 概率（1 = 80 px）；Z(x) = 3/2 + 1/2 = 2', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'chip', 36, 266, 316, 44, '#cbb98d', 8));
  cardText(body, 52, 284, 'β → 0', '全部质量压到 reward 最高点（argmax）', 10.5, 8.5);
  body.push(gradCard(UID, 'chip', 368, 266, 316, 44, '#cbb98d', 8));
  cardText(body, 384, 284, 'β → ∞', 'exp(r/β) → 1，π* → π_ref（不倾斜）', 10.5, 8.5);

  body.push(cap(36, 330, '最优目标值 = β·log Z(x)；Z(x) 只依赖 prompt —— §3 里它在偏好差分中自行消去', { size: 9.5 }));
  sealCallout(body, 344, '这个闭式解不是 DPO 的发明，是 KL 正则化 RL 的标准最优形式；DPO 的贡献是把它反解成 r 再消掉');

  return scene(720, 384, body, { label: '指数倾斜全数字例：π_ref 各 1/2，乘 exp(r/β) 得 3/2 与 1/2，除以 Z=2 得 3/4 与 1/4；β 趋于 0 与无穷的语义' }).svg();
}

/* ============================================================
 * 9.3 §4（afterHeading）— DPO 梯度自动加权 + 两个结构性偏置
 * ============================================================ */
function dpoWeight() {
  const UID = 't9l';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['warm', '#cbb98d', '#b3a077'], ['seal', '#c4503f', '#a83228'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'DPO 梯度的自动加权：排序越错权重越大 —— 后面四家修正都从它出发', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 52, 400, 180, '#cbb98d'));
  body.push(cap(52, 72, '权重 σ(−u) 随隐式 reward 差 u 单调降', { size: 9.5, weight: 650 }));
  body.push(cap(60, 90, '排错 → 权重趋 1', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(412, 90, '排对 → 权重趋 0', { size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(`<line class="dia-edge" x1="60" y1="210" x2="412" y2="210"/>`);
  body.push(`<path class="dia-edge strong" d="M 60 95.7 C 98 99, 140 110, 177.3 122.3 C 205 131, 220 141, 236 150 C 252 159, 267 168, 294.7 177.7 C 325 187, 375 200, 412 204.3" stroke="var(--seal)"/>`);
  [[107, 102, '9/10', 'var(--seal)', 120, 118], [236, 150, '1/2', 'var(--ink-soft)', 236, 142], [365, 198, '1/10', '#cbb98d', 365, 190]].forEach(([x, y, lab, c, lx, ly]) => {
    body.push(`<circle cx="${x}" cy="${y}" r="4" fill="${c}"/>`);
    body.push(cap(lx, ly, lab, { mono: true, size: 8.5, anchor: 'middle', color: c }));
  });
  [['−ln 9', 107], ['0（打平）', 236], ['+ln 9', 365]].forEach(([t, x]) => body.push(cap(x, 224, t, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' })));

  body.push(gradCard(UID, 'panel', 460, 52, 224, 180, '#cbb98d'));
  body.push(cap(476, 72, '全数字例（权重值）', { size: 9.5, weight: 650 }));
  [['排序恰好打平', 0.5, '1/2'], ['chosen 高出 ln 9', 0.1, '1/10'], ['chosen 落后 ln 9', 0.9, '9/10']].forEach(([lab, v, txt], i) => {
    const y = 88 + i * 44;
    body.push(cap(476, y + 10, lab, { size: 8.5 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="476" y="${y + 16}" width="${v * 120}" height="10" rx="2" fill="${i === 2 ? 'url(#t9l-seal)' : 'url(#t9l-warm)'}"/>`);
    body.push(cap(668, y + 25, txt, { mono: true, size: 9, anchor: 'end', color: i === 2 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(476, 224, '条长 ∝ 权重（1 = 120 px）', { size: 8, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 36, 248, 316, 64, '#cf9d92'));
  cardText(body, 52, 268, '偏置一 · 无界性', '−log σ(u) 无驻点，确定性偏好把 margin 推向无穷', 10.5, 8.5, 'var(--seal-deep)');
  body.push(cap(52, 298, '→ IPO 换有界靶值（§6）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 248, 316, 64, '#cf9d92'));
  cardText(body, 384, 268, '偏置二 · 长度耦合', 'logp 是逐 token 求和，长回答总 logp 天然更低', 10.5, 8.5, 'var(--seal-deep)');
  body.push(cap(384, 298, '→ SimPO 换平均 logp（§8）', { size: 8.5, color: 'var(--ink-faint)' }));

  sealCallout(body, 328, '去掉这个权重（朴素对两支做符号相反的似然梯度）会使模型退化（DPO 论文附录 Table 3）—— 加权是承重结构');

  return scene(720, 368, body, { label: 'DPO 自动加权：σ(−u) 曲线打平权重 1/2、排错 ln9 权重 9/10、排对 ln9 权重 1/10；无界性与长度耦合两个结构性偏置' }).svg();
}

/* ============================================================
 * 9.3 §6（afterHeading）— IPO：无界分类 → 有界回归
 * ============================================================ */
function ipoBounded() {
  const UID = 't9m';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['chip', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, 'IPO：把无界的分类换成有界回归 —— 对数似然比差回归到固定靶值 1/(2τ)', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'bad', 36, 52, 316, 170, '#cf9d92'));
  body.push(cap(52, 72, 'DPO：−log σ(u) 单调降、无驻点', { size: 9.5, weight: 650, color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge" x1="60" y1="200" x2="332" y2="200"/>`);
  body.push(`<line class="dia-edge dash" x1="60" y1="200" x2="332" y2="200"/>`);
  body.push(`<path class="dia-edge strong" d="M 60 168 C 120 182, 200 194, 332 198" stroke="var(--seal)"/>`);
  body.push(cap(332, 190, '损失 → 0', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(60, 160, 'h=0：ln 2', { mono: true, size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(196, 214, '差越大越好，永远不「拟合完成」', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'ok', 368, 52, 316, 170, '#a9bfa9'));
  body.push(cap(384, 72, 'IPO：(h − 1/(2τ))² 抛物线、有靶值', { size: 9.5, weight: 650 }));
  body.push(`<line class="dia-edge" x1="392" y1="200" x2="660" y2="200"/>`);
  body.push(`<path class="dia-edge strong" d="M 392 154 Q 492 246 592 154" stroke="var(--ink-soft)"/>`);
  body.push(`<line class="dia-edge dash" x1="492" y1="96" x2="492" y2="200"/>`);
  body.push(cap(492, 90, '靶值 1/(2τ) = 1', { size: 8.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  [[392, 154, 'h=0 → 损失 1'], [592, 154, 'h=2 → 损失 1']].forEach(([x, y, lab]) => {
    body.push(`<circle cx="${x}" cy="${y}" r="4" fill="var(--ink-soft)"/>`);
    body.push(cap(x, y - 10, lab, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(`<circle cx="492" cy="200" r="4" fill="var(--seal)"/>`);
  body.push(cap(492, 214, 'h=1 → 损失 0（驻点）', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 238, '示意曲线，非按数值比例；τ = 1/2 时靶值 = 1，偏离靶值无论方向都受罚', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'chip', 36, 252, 316, 44, '#cbb98d', 8));
  cardText(body, 52, 270, 'logit 映射 q→1 发散', '确定性偏好把 rejected 概率压成零，KL 正则形同虚设', 9.5, 8);
  body.push(gradCard(UID, 'chip', 368, 252, 316, 44, '#cbb98d', 8));
  cardText(body, 384, 270, '有界 Ψ(q)=q 让 KL 仍有效', '强正则 ⇒ 小靶值（τ 大 ⇒ 1/(2τ) 小）', 9.5, 8);

  body.push(`<rect x="36" y="312" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 328, '坑：TRL IPO 分支对 h_π 按 completion 长度做 token 平均再平方（论文未写明、已与作者确认）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 344, '照论文文本写序列级求和的平方损失，会随长度缩放、与论文报告数字对不上', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 366, body, { label: 'IPO 有界回归对照 DPO 无界分类：DPO 损失单调降无驻点，IPO 抛物线回归靶值 1/(2τ)，h=0 与 h=2 损失同为 1；TRL token 平均坑' }).svg();
}

/* ============================================================
 * 9.3 §7（afterHeading）— KTO：价值函数 + 单边数据 + z₀
 * ============================================================ */
function ktoValue() {
  const UID = 't9n';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['chip', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'KTO：单边标签 + 前景理论价值函数 —— 收益凹、损失更陡，都相对参考点 z₀', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 52, 380, 180, '#cbb98d'));
  body.push(cap(52, 72, '价值函数 v(z)（经典值 α=0.88、λ=2.25）', { size: 9.5, weight: 650 }));
  body.push(`<line class="dia-edge" x1="60" y1="130" x2="400" y2="130"/>`);
  body.push(`<line class="dia-edge dash" x1="226" y1="80" x2="226" y2="220"/>`);
  body.push(cap(232, 88, '参考点 z₀', { size: 8.5, color: 'var(--ink-soft)' }));
  body.push(`<path class="dia-edge strong" d="M 226 130 C 250 108, 300 96, 400 88" stroke="#a9bfa9"/>`);
  body.push(`<path class="dia-edge strong" d="M 226 130 C 200 160, 150 196, 60 220" stroke="var(--seal)"/>`);
  body.push(cap(330, 112, '收益侧：凹（边际递减）', { size: 8.5, color: 'var(--ink-soft)' }));
  body.push(cap(120, 176, '损失侧：更陡（损失厌恶）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 440, 52, 244, 180, '#cbb98d'));
  body.push(cap(456, 72, '单边标签，不要求成对', { size: 9.5, weight: 650 }));
  body.push(gradCard(UID, 'ok', 456, 84, 212, 28, '#a9bfa9', 7));
  body.push(cap(562, 102, '(x, y, +)：点赞 / 采纳', { size: 9, anchor: 'middle' }));
  body.push(gradCard(UID, 'chip', 456, 118, 212, 28, '#cf9d92', 7));
  body.push(cap(562, 136, '(x, y, −)：点踩 / 拒绝', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(456, 166, 'z₀ 估计：batch 内错位配对', { size: 8.5, weight: 650 }));
  body.push(cap(456, 182, 'x_i 配 y_{i+1}，log 比均值、clamp ≥ 0', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(456, 198, '不回传梯度；microbatch ≥ 2 才有错位对', { size: 8, color: 'var(--ink-faint)' }));

  body.push(cap(36, 248, '横轴：隐式 reward r_θ 相对参考点的位置；desirable 推到 z₀ 之上、undesirable 压到 z₀ 之下', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'chip', 36, 262, 316, 44, '#cbb98d', 8));
  cardText(body, 52, 280, 'desirable 高出参考点 ln 3', '价值 = λ_D·σ(ln 3) = 3λ_D/4', 9.5, 8.5);
  body.push(gradCard(UID, 'chip', 368, 262, 316, 44, '#cbb98d', 8));
  cardText(body, 384, 280, 'undesirable 低于参考点 ln 3', '价值 = 3λ_U/4 —— 同距离各乘各的权重', 9.5, 8.5);

  sealCallout(body, 322, '坑：microbatch=1 时参考点无从估计；lr 推荐起点 5e-6（DPO 默认 5e-7 的 2-10 倍），β 分两档 0.01–0.10 / 0.10–1.00');

  return scene(720, 362, body, { label: 'KTO 价值函数：参考点 z₀ 右侧收益凹、左侧损失更陡；单边正负标签与 batch 错位配对估计 z₀；全数字例 3λ/4' }).svg();
}

/* ============================================================
 * 9.3 §8（afterHeading）— SimPO：sum vs 平均 logp
 * ============================================================ */
function simpoLength() {
  const UID = 't9o';
  const body = [];
  body.push(gradDefs(UID, [['ans', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['chip', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'SimPO：平均 logp 直接当 reward —— 与生成时的决策指标对齐，还省掉 reference 模型', { size: 12, color: 'var(--ink-soft)' }));

  [[36, 'chosen · 4 token', 4, 'sum logp = −6 · 平均 = −3/2'], [368, 'rejected · 8 token', 8, 'sum logp = −12 · 平均 = −3/2']].forEach(([x, t, n, s]) => {
    body.push(gradCard(UID, 'ans', x, 52, 316, 72, '#cbb98d'));
    body.push(cap(x + 16, 72, t, { size: 10.5, weight: 650 }));
    for (let i = 0; i < n; i++) body.push(`<rect x="${x + 16 + i * 16}" y="82" width="12" height="12" rx="2" fill="#cbb98d" opacity="0.8"/>`);
    body.push(cap(x + 16, 112, s, { mono: true, size: 9 }));
  });

  body.push(gradCard(UID, 'bad', 36, 140, 648, 44, '#cf9d92', 8));
  cardText(body, 52, 158, 'sum 定义（去掉 γ）：输入 ∝ (−6) − (−12) = +6', '更短的 chosen 被直接奖成正 margin —— 长度被当 reward 代理榨取', 10, 8.5, 'var(--seal-deep)');
  body.push(gradCard(UID, 'ok', 36, 192, 648, 44, '#a9bfa9', 8));
  cardText(body, 52, 210, 'SimPO 定义（β=2、γ=1）：2×(−3/2) − 2×(−3/2) − 1 = −1', '平均定义下打不平的差值被 margin 吃掉，损失 = ln(1+e)', 10, 8.5);

  body.push(gradCard(UID, 'chip', 36, 252, 648, 44, '#cbb98d', 8));
  cardText(body, 52, 270, '训练指标与生成指标不匹配的实测', 'DPO 训完的模型在训练集三元组上只有约 50% 满足 reward 排序与似然排序一致（Figure 4(b)）', 10, 8.5);

  body.push(cap(36, 316, 'γ 增大 → 留出排序准确率单调升，但 AlpacaEval 2 胜率先升后降；推荐 β∈[2.0,2.5]、γ∈[0.5,1.5]', { size: 9.5 }));
  sealCallout(body, 330, '坑：SimPO 的 β 与 DPO 的 β 差一个数量级（0.1 对 2.5）—— 跨方法搬数值，正则强度整个错位');

  return scene(720, 370, body, { label: 'SimPO 全数字例：chosen 4 token sum −6、rejected 8 token sum −12，平均同为 −3/2；sum 定义奖短 chosen 正 margin，SimPO 平均定义输入 −1；约 50% 排序一致率' }).svg();
}

/* ============================================================
 * 9.4 §1（block 0）— RFT 一轮循环
 * ============================================================ */
function rftLoop() {
  const UID = 't9p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['pi', '#f7edde', '#f0e1c8'], ['op', '#eef1f4', '#e2e7ec'], ['pick', '#f8ebe6', '#f1d8cf'], ['sft', '#ecf0f6', '#dfe6ef']]));

  body.push(cap(36, 24, 'RFT 一轮：特异性全在数据生产侧 —— 训练阶段消费冻结数据集 D⁺，与 9.1 的 SFT 无形式差别', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 16, y: 44, w: 404, h: 196, label: '推理栈 · 采样后冻结' }));
  body.push(zone({ x: 436, y: 44, w: 268, h: 196, label: '训练栈' }));

  const mk = (g, id, x, y, w, h, t, s, stroke, mono = false) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 8));
    body.push(cap(x + w / 2, y + (s ? h / 2 - 2 : h / 2 + 4), t, { size: 11, anchor: 'middle', weight: 650, mono }));
    if (s) body.push(cap(x + w / 2, y + h / 2 + 13, s, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
    const n = { id, x, y, w, h, right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] };
    nodes.push(n);
    return n;
  };
  const pi0 = mk('pi', 'pi0', 30, 112, 96, 48, 'π_θ(t)', null, '#cbb98d', true);
  const samp = mk('op', 'samp', 154, 62, 122, 46, '采 n 条', 'y_1..y_n ~ π_θ', '#aebcd2');
  const score = mk('op', 'score', 154, 158, 122, 46, '打分', 's_i = V(x,y_i) · 规则/RM', '#aebcd2');
  const pick = mk('pick', 'pick', 306, 110, 100, 52, 'top-k 筛选', '→ D⁺', '#cf9d92');
  const sft = mk('sft', 'sft', 466, 110, 96, 52, 'SFT 回灌', 'CE（9.1）', '#aebcd2');
  const pi1 = mk('pi', 'pi1', 592, 110, 100, 52, 'π_θ(t+1)', null, '#cbb98d', true);

  body.push(edge(pi0, samp, { nodes, pulse: true, dur: 1.8, delay: 0, uid: UID, eid: 0 }));
  body.push(edge(samp, pick, { nodes, portFrom: samp.right, portTo: [306, 122], pulse: true, dur: 1.8, delay: 0.25, uid: UID, eid: 1 }));
  body.push(edge(pi0, score, { nodes, pulse: true, dur: 1.8, delay: 0.15, uid: UID, eid: 2 }));
  body.push(edge(score, pick, { nodes, portFrom: score.right, portTo: [306, 148], pulse: true, dur: 1.8, delay: 0.4, uid: UID, eid: 3 }));
  body.push(cap(356, 100, 'n → k', { mono: true, size: 9, anchor: 'middle' }));
  body.push(edge(pick, sft, { nodes, pulse: true, dur: 1.8, delay: 0.55, uid: UID, eid: 4, strong: true }));
  body.push(edge(sft, pi1, { nodes, pulse: true, dur: 1.8, delay: 0.7, uid: UID, eid: 5 }));

  const back = 'M642 162 V262 H78 V162';
  body.push(`<path class="dia-edge strong" d="${back}"/>`);
  body.push(`<polygon points="78,154 73,164 83,164" fill="var(--ink-soft)"/>`);
  body.push(pathPulse(back, { dur: 3.2, delay: 1.0, r: 4 }));
  body.push(cap(360, 280, '下一轮：D⁺ 的分布随策略漂移 —— 离线目标 + 滚动数据源（§3 / §7）', { size: 10, anchor: 'middle' }));

  return scene(720, 292, body, { label: 'RFT 循环：当前策略采 n 条，验证器或 RM 打分，top-k 筛出 D⁺，SFT 回灌成下一轮策略；数据采样后冻结' }).svg();
}

/* ============================================================
 * 9.4 §2（afterHeading）— 截断-再归一化：硬截断 vs 软加权
 * ============================================================ */
function truncDist() {
  const UID = 't9q';
  const body = [];
  body.push(gradDefs(UID, [['card', '#fbf7ef', '#f4ecdd'], ['a', '#cbb98d', '#b3a077'], ['b', '#9fb0c6', '#8a9cb4'], ['c', '#c9c4b8', '#b3ada0'], ['seal', '#c4503f', '#a83228'], ['chip', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, '筛选后的分布 = 截断-再归一化：硬截断把质量全压给幸存者，软加权按得分指数倾斜', { size: 12, color: 'var(--ink-soft)' }));

  const cols = [
    [36, '当前策略 π_θ', [[50, 'a'], [100 / 3, 'b'], [100 / 6, 'c']], ['1/2', '1/3', '1/6'], null],
    [265, '硬截断（只留第一条）', [[100, 'seal'], [0, 'b'], [0, 'c']], ['1', '0', '0'], 'p_A(x) = 1/2'],
    [494, '软加权 exp(s/α)', [[900 / 14, 'a'], [200 / 7, 'b'], [100 / 14, 'c']], ['9/14', '2/7', '1/14'], '权重比 3:2:1'],
  ];
  cols.forEach(([x, title, bars, labs, sub]) => {
    body.push(gradCard(UID, 'card', x, 64, 190, 170, '#cbb98d'));
    body.push(cap(x + 95, 84, title, { size: 9.5, anchor: 'middle', weight: 650 }));
    bars.forEach(([h, g], i) => {
      const bx = x + 25 + i * 50;
      if (h > 0) body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${bx}" y="${210 - h}" width="34" height="${h}" rx="3" fill="url(#${UID}-${g})"/>`);
      else body.push(`<rect x="${bx}" y="204" width="34" height="6" rx="2" fill="none" stroke="var(--rule)" stroke-dasharray="2 3"/>`);
      body.push(cap(bx + 17, 224, labs[i], { mono: true, size: 8.5, anchor: 'middle' }));
    });
    if (sub) body.push(cap(x + 95, 104, sub, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  [[226, 265], [455, 494]].forEach(([a, b], i) => {
    body.push(edge([a, 150], [b, 150], { pulse: true, dur: 1.2, delay: i * 0.4, uid: UID, eid: `t${i}`, arrow: false }));
    body.push(arrowHead(b, 150, 1, 0));
  });

  body.push(cap(36, 250, '条高 ∝ 概率（1 = 100 px）；三条回答跨列同色；软例未归一权重 3/2、2/3、1/6，总和 7/3', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'chip', 36, 264, 316, 44, '#cbb98d', 8));
  cardText(body, 52, 282, '支撑集只缩不涨', '不能发明当前策略采不出的行为，探索外包给 n 次采样', 9.5, 8);
  body.push(gradCard(UID, 'chip', 368, 264, 316, 44, '#cbb98d', 8));
  cardText(body, 384, 282, 'p_A(x) 是难度仪表盘', '保留质量低 ⇒ 信号由侥幸样本主导（§4 停滞入口）', 9.5, 8);

  sealCallout(body, 324, '软加权正是 9.3 式 (3) 闭式解：当前策略当 π_ref、s 当 reward、α 当 β；硬截断是 α→0⁺ 的极限');

  return scene(720, 364, body, { label: '截断-再归一化三列：原策略 1/2、1/3、1/6，硬截断 1、0、0（p_A=1/2），软加权 9/14、2/7、1/14；支撑集只缩不涨' }).svg();
}

/* ============================================================
 * 9.4 §4（afterHeading）— STaR 循环：停滞 + rationalization
 * ============================================================ */
function starLoop() {
  const UID = 't9r';
  const body = [];
  body.push(gradDefs(UID, [['step', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['num', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'STaR 循环：只留答对的样本训练 —— 解不出新题就断信号，rationalization 用 hint 反向生成推理', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['① few-shot 提示', '约 10 个带 rationale 的例子'],
    ['② 生成推理 + 答案', '对每道题采样'],
    ['③ 只留答案正确的', '（rationale, answer）对'],
    ['④ 从基座重新微调', '每轮重训，避免过拟合'],
  ];
  steps.forEach(([t, s], i) => {
    const x = 36 + i * 166;
    body.push(gradCard(UID, 'step', x, 64, 150, 56, '#cbb98d'));
    body.push(cap(x + 75, 86, t, { size: 10, anchor: 'middle', weight: 650 }));
    body.push(cap(x + 75, 104, s, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
    if (i < 3) {
      body.push(edge([x + 150, 92], [x + 166, 92], { pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `s${i}`, arrow: false }));
      body.push(arrowHead(x + 166, 92, 1, 0));
    }
  });
  const back = 'M 609 120 V 148 H 111 V 120';
  body.push(`<path class="dia-edge strong" d="${back}"/>`);
  body.push(`<polygon points="111,120 106,130 116,130" fill="var(--ink-soft)"/>`);
  body.push(pathPulse(back, { dur: 2.8, delay: 1.0, r: 3.8 }));
  body.push(cap(360, 164, '下一轮：用新模型再采；终止条件是性能 plateau', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 36, 184, 316, 64, '#cf9d92'));
  cardText(body, 52, 204, '停滞：解不出新题', 'p_A(x)≈0、截断分布为空 ⇒ 零训练信号', 10.5, 8.5, 'var(--seal-deep)');
  body.push(cap(52, 234, '信号供给被当前能力上限钳住（原文 §3.2）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'ok', 368, 184, 316, 64, '#a9bfa9'));
  cardText(body, 384, 204, 'rationalization：标准答案当 hint', '反向生成通往答案的推理，入集前去掉 hint', 10, 8.5);
  body.push(cap(384, 234, 'hint 保证结论对、不保证推理对', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(edge([352, 216], [368, 216], { pulse: true, dur: 1.2, delay: 1.4, uid: UID, eid: 'fix', arrow: false }));
  body.push(arrowHead(368, 216, 1, 0));

  body.push(gradCard(UID, 'num', 36, 264, 648, 44, '#aebcd2', 8));
  cardText(body, 52, 282, 'CommonsenseQA（GPT-J 6B 基座）', 'STaR 72.5% vs 直接答案微调 60.0% vs 30 倍大的微调 GPT-3 73.0% —— 高 12.5 个百分点、与 30 倍模型持平', 10, 8.5);

  sealCallout(body, 324, '用信号量换信号质：rationalization 样本的推理没有正确性背书 —— 这是恢复信号供给的代价');

  return scene(720, 364, body, { label: 'STaR 四步循环与回环；停滞（p_A≈0 零信号）与 rationalization（hint 反向生成、去 hint 入集）对照；CommonsenseQA 72.5/60.0/73.0' }).svg();
}

/* ============================================================
 * 9.5 §3（block 0）— DeepSeek-R1 配方全流程树
 * ============================================================ */
function r1Recipe() {
  const UID = 't9s';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['base', '#f7edde', '#f0e1c8'], ['st1', '#eef1f4', '#e2e7ec'], ['st2', '#f8ebe6', '#f1d8cf'], ['st3', '#f0f0f4', '#e4e4ea'], ['st4', '#f8ebe6', '#f1d8cf'], ['r1', '#ecf2ec', '#dfe9df'], ['dist', '#f5efe2', '#ece1cc']]));

  body.push(cap(36, 22, 'R1 配方：四阶段主线 + 两条支线（论文 §2.3 four stages；R1-Zero 支线兼作对照实验与数据上游）', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (g, id, x, y, w, h, t, s, stroke, mono = false, ts = 11.5) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke));
    body.push(cap(x + w / 2, y + (s ? h / 2 - 3 : h / 2 + 4), t, { size: ts, anchor: 'middle', weight: 650, mono }));
    if (s) body.push(cap(x + w / 2, y + h / 2 + 13, s, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
    const n = { id, x, y, w, h, right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] };
    nodes.push(n);
    return n;
  };
  const base = mk('base', 'base', 270, 36, 180, 44, 'DeepSeek-V3-Base', '基座', '#cbb98d', true);

  body.push(zone({ x: 20, y: 108, w: 224, h: 152, label: '支线 · 对照实验', tone: 'seal' }));
  body.push(cap(36, 148, 'R1-Zero：直接 GRPO（规则 reward 式 1）', { size: 9.5, weight: 650, color: 'var(--ink)' }));
  body.push(cap(36, 168, 'AIME 15.6% → 71.0%（cons@64 86.7%）', { mono: true, size: 9 }));
  body.push(cap(36, 186, '长度随训练增长 · 反思 / 换路涌现', { size: 9 }));
  body.push(cap(36, 204, '缺陷：可读性差 · 语言混杂', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 222, '→ 主线冷启动数据的来源之一', { size: 9, color: 'var(--seal-deep)' }));

  const st1 = mk('st1', 'st1', 330, 102, 250, 54, '阶段 1 · 冷启动 SFT', '数千条长 CoT · 推理+summary 两段式', '#aebcd2');
  body.push(cap(588, 120, '① few-shot 长 CoT 示例', { size: 9 }));
  body.push(cap(588, 133, '② 直接提示生成反思回答', { size: 9 }));
  body.push(cap(588, 146, '③ R1-Zero 输出可读化', { size: 9 }));
  const st2 = mk('st2', 'st2', 330, 194, 250, 54, '阶段 2 · 推理导向 RL', 'GRPO · 规则正确性 + 语言一致性（式 2）', '#cf9d92');
  body.push(cap(588, 214, '任务域：数学/代码/科学/逻辑', { size: 9 }));
  const st3 = mk('st3', 'st3', 330, 286, 250, 54, '阶段 3 · 拒绝采样 + SFT', '回 V3-Base 重训 · 600k+200k ≈ 800k · 2 epoch', '#b6b6c4');
  body.push(cap(588, 306, '滤除混杂语/长段落/代码块', { size: 9 }));
  body.push(cap(588, 320, '非推理 200k 复用 V3 管线', { size: 9 }));
  const st4 = mk('st4', 'st4', 330, 378, 250, 54, '阶段 4 · 全场景 RL', '推理：规则 reward · 通用：RM（V3 偏好管线）', '#cf9d92');
  body.push(cap(588, 398, 'helpfulness 只评 summary', { size: 9 }));
  body.push(cap(588, 412, 'harmlessness 评整段', { size: 9 }));
  const r1 = mk('r1', 'r1', 330, 470, 250, 48, 'DeepSeek-R1', 'AIME 79.8% · MATH-500 97.3%', '#a9bfa9', false, 12.5);
  const dist = mk('dist', 'dist', 606, 452, 100, 48, '蒸馏支线', '800k · 无 RL（§7）', '#cbb98d', false, 10.5);

  const ckpt = (cy, label, i) =>
    `<g class="sig-cell" style="--i:${i}"><circle cx="455" cy="${cy}" r="10" fill="var(--paper)" stroke="var(--seal)" stroke-width="1.4"/>` +
    `<text class="dia-mono" x="455" y="${cy + 3}" font-size="7.5" fill="var(--seal-deep)" text-anchor="middle" font-weight="700">ckpt</text></g>` +
    cap(475, cy + 4, label, { size: 9, color: 'var(--seal-deep)' });
  body.push(ckpt(270, '数据发生器：采 600k 推理数据', 0.9));
  body.push(ckpt(362, '', 1.2));

  body.push(edge(base, st1, { nodes, portFrom: [410, 80], portTo: st1.top, pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 0 }));
  body.push(edge(base, [132, 108], { nodes, portFrom: [300, 80], pulse: true, dur: 2.0, delay: 0.15, uid: UID, eid: 1 }));
  const cross = 'M244 168 C280 168, 290 138, 328 131';
  body.push(`<path class="dia-edge dash" d="${cross}" style="stroke:rgb(168 50 40 / 0.55)"/>`);
  body.push(pathPulse(cross, { dur: 2.4, delay: 0.6, r: 3.4 }));
  body.push(cap(287, 184, '输出整理', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge(st1, st2, { nodes, portFrom: st1.bottom, portTo: st2.top, pulse: true, dur: 2.0, delay: 0.3, uid: UID, eid: 2 }));
  body.push(edge(st2, st3, { nodes, portFrom: st2.bottom, portTo: st3.top, uid: UID, eid: 3 }));
  body.push(edge(st3, st4, { nodes, portFrom: st3.bottom, portTo: st4.top, uid: UID, eid: 4 }));
  body.push(edge(st4, r1, { nodes, portFrom: st4.bottom, portTo: r1.top, pulse: true, dur: 2.0, delay: 0.9, uid: UID, eid: 5, strong: true }));
  body.push(edge(r1, dist, { nodes, pulse: true, dur: 2.0, delay: 1.2, uid: UID, eid: 6, dash: true }));
  body.push(cap(593, 442, '800k 数据复用', { size: 9, anchor: 'middle' }));

  body.push(cap(36, 540, 'R1-Zero 证明「纯 RL 可涌现推理」；R1 主线回答「产物可用」：冷启动压住 RL 早期不稳 + 可读性先验，两轮 RL 之间用拒绝采样把能力转写成数据', { size: 10 }));

  return scene(720, 552, body, { label: 'DeepSeek-R1 配方：V3-Base 出发，冷启动 SFT、推理 RL、拒绝采样 SFT、全场景 RL 四阶段，R1-Zero 与蒸馏两条支线' }).svg();
}

/* ============================================================
 * 9.5 §1（afterHeading）— RLVR：规则验证器 + 残余攻击面
 * ============================================================ */
function rlvrVerify() {
  const UID = 't9t';
  const body = [];
  body.push(gradDefs(UID, [['step', '#f7edde', '#f0e1c8'], ['res', '#c4503f', '#a83228'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'RLVR：reward 由规则程序直接判 —— 移走「代理奖励被过优化」这类失效，但留三个残余攻击面', { size: 12, color: 'var(--ink-soft)' }));

  const pipe = [
    ['step', 36, 150, '模型回答 o', '含 \\boxed{} 的数学卷', '#cbb98d'],
    ['step', 220, 130, '提取表达式', '取 \\boxed{} 内的内容', '#cbb98d'],
    ['step', 384, 150, '符号等价判定', 'a²−4 与 (a+2)(a−2) 判同', '#cbb98d'],
  ];
  pipe.forEach(([g, x, w, t, s, stroke]) => {
    body.push(gradCard(UID, g, x, 64, w, 56, stroke));
    body.push(cap(x + w / 2, 86, t, { size: 10.5, anchor: 'middle', weight: 650 }));
    body.push(cap(x + w / 2, 104, s, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(gradCard(UID, 'res', 568, 64, 116, 56, '#a83228'));
  body.push(cap(626, 88, 'reward 1 / 0', { mono: true, size: 12, anchor: 'middle', color: 'var(--paper-raised)', weight: 650 }));
  body.push(cap(626, 106, 'verify pass → 1', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  [[186, 220], [350, 384], [534, 568]].forEach(([a, b], i) => {
    body.push(edge([a, 92], [b, 92], { pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `p${i}`, arrow: false }));
    body.push(arrowHead(b, 92, 1, 0));
  });

  body.push(cap(36, 140, '代码题：补全放进沙箱跑预定义单测，全过为 1；R1-Zero 另有 format reward（思考过程落在 think 标签对内）', { size: 9.5 }));

  const risks = [
    ['① 验证器假阳性', '可猜题蒙对也得 1；排除选择/判断/证明题', '+ N=8 次内猜对即剔除该题（K1.5）'],
    ['② outcome 不看过程', '错误推理撞上正确答案同样得 1', '噪声以正 reward 形式进入梯度'],
    ['③ format 弱信号', '形式约束本身可被模式化利用', '防 hacking ≠ 防一切'],
  ];
  risks.forEach(([t, s1, s2], i) => {
    const x = 36 + i * 222;
    body.push(gradCard(UID, 'bad', x, 156, 210, 72, '#cf9d92'));
    body.push(cap(x + 14, 176, t, { size: 10, weight: 650, color: 'var(--seal-deep)' }));
    body.push(cap(x + 14, 194, s1, { size: 8 }));
    body.push(cap(x + 14, 210, s2, { size: 8, color: 'var(--ink-faint)' }));
  });

  body.push(`<rect x="36" y="244" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 260, '验证器挂在 rollout 打分关键路径：畸形回答让符号判定死循环会拖停整个 batch', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 276, '护栏：verl 把判定放进 4 worker 子进程，30 秒超时返回 0（超时按判错计）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 304, '开放式写作没有可判定标准答案，不在 RLVR 覆盖域，reward 退回 RM；K1.5 prompt 集三性质：多样覆盖、难度均衡、可被准确评估', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 318, body, { label: 'RLVR 验证管线：提取 boxed 表达式做符号等价判定得 1/0；三个残余攻击面与子进程超时护栏' }).svg();
}

/* ============================================================
 * 9.5 §2（afterHeading）— R1-Zero：能力与长度同涨
 * ============================================================ */
function r1Zero() {
  const UID = 't9u';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'R1-Zero：基座上直接 GRPO —— 能力与长度同涨，但产物不可读', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 52, 316, 170, '#cbb98d'));
  body.push(cap(52, 72, 'AIME 2024 能力曲线（Figure 2 / Table 2）', { size: 9.5, weight: 650 }));
  body.push(`<line class="dia-edge" x1="60" y1="200" x2="332" y2="200"/>`);
  body.push(`<line class="dia-edge" x1="60" y1="200" x2="60" y2="80"/>`);
  body.push(`<path class="dia-edge strong" d="M 60 180 C 120 168, 200 130, 300 108" stroke="var(--seal)"/>`);
  body.push(`<circle cx="60" cy="180" r="4" fill="var(--seal)"/>`);
  body.push(`<circle cx="300" cy="108" r="4" fill="var(--seal)"/>`);
  body.push(`<circle cx="320" cy="87" r="4" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(cap(66, 192, '15.6%', { mono: true, size: 8.5 }));
  body.push(cap(296, 98, '71.0%（pass@1）', { mono: true, size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(320, 78, 'cons@64 86.7%', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(196, 214, '训练进程（示意，端点值取自论文）', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 368, 52, 316, 170, '#cbb98d'));
  body.push(cap(384, 72, '平均 response 长度（Figure 3）', { size: 9.5, weight: 650 }));
  body.push(`<line class="dia-edge" x1="392" y1="200" x2="664" y2="200"/>`);
  body.push(`<line class="dia-edge" x1="392" y1="200" x2="392" y2="80"/>`);
  body.push(`<path class="dia-edge strong" d="M 392 190 C 460 176, 560 130, 660 100" stroke="#cbb98d"/>`);
  body.push(cap(400, 182, '数百 token', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(656, 92, '数千 token', { size: 8.5, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(528, 214, 'thinking time 随训练持续增长', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'ok', 36, 238, 316, 56, '#a9bfa9', 8));
  cardText(body, 52, 256, '行为涌现：反思 / 换路自发出现', '「Wait, wait. Wait.」aha moment（Table 3）', 9.5, 8);
  body.push(cap(52, 284, '§6 重审：基座本身已带自反关键词', { size: 8, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 238, 316, 56, '#cf9d92', 8));
  cardText(body, 384, 256, '缺陷：可读性差 · 语言混杂', 'AIME 再高，混语无结构的 CoT 交不到用户手里', 9.5, 8, 'var(--seal-deep)');
  body.push(cap(384, 284, '→ R1 主线动机：修缺陷 + 进一步增强推理', { size: 8, color: 'var(--ink-faint)' }));

  sealCallout(body, 310, '配方只有一行：V3-Base（无 SFT）直接 GRPO，reward 用两类规则；模板只约束结构、不加内容偏置');

  return scene(720, 350, body, { label: 'R1-Zero 三观测：AIME 15.6→71.0（cons@64 86.7）、长度数百到数千 token、反思换路涌现；缺陷可读性差与语言混杂' }).svg();
}

/* ============================================================
 * 9.5 §4（afterHeading）— K1.5 长度奖励
 * ============================================================ */
function k15Length() {
  const UID = 't9v';
  const body = [];
  body.push(gradDefs(UID, [['f', '#f7edde', '#f0e1c8'], ['ok', '#cbb98d', '#b3a077'], ['bad', '#c4503f', '#a83228'], ['chip', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'K1.5 长度奖励：正确回答组内按长度线性退火，错误只罚不奖 —— 「错了还写长」双重惩罚', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'f', 36, 52, 648, 52, '#cbb98d'));
  body.push(cap(360, 74, 'λ = 0.5 − (len(i) − min_len) / (max_len − min_len)', { mono: true, size: 11.5, anchor: 'middle', weight: 650 }));
  body.push(cap(360, 92, '正确 → len_reward = λ；错误 → min(0, λ)；组内全等长 → 全组长度奖励为零', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(36, 124, '一组具体数：长度 200 / 400 / 800 / 1600，判定 对 / 对 / 错 / 错', { size: 10 }));
  const rows = [[200, '对', 'ok', '+1/2'], [400, '对', 'ok', null], [800, '错', 'bad', null], [1600, '错', 'bad', '−1/2']];
  rows.forEach(([len, verdict, g, lab], i) => {
    const y = 136 + i * 26;
    body.push(cap(140, y + 13, `${len} · ${verdict}`, { mono: true, size: 9, anchor: 'end', color: g === 'bad' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="150" y="${y}" width="${len * 0.3}" height="18" rx="4" fill="url(#${UID}-${g})" opacity="${g === 'bad' ? 0.75 : 0.9}"/>`);
    if (lab) body.push(cap(150 + len * 0.3 + 8, y + 13, `λ = ${lab}`, { mono: true, size: 9, weight: 650, color: g === 'bad' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(36, 252, '条长 ∝ token 数（1600 = 480 px）；λ 从最短 +0.5 线性退火到最长 −0.5；中间两条与错误两条的最终奖励见练习 2', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 274, '训练初期上长度惩罚会拖慢学习：先跑无惩罚的标准阶段，再切到恒定惩罚（warmup 式调度）', { size: 9.5 }));
  body.push(gradCard(UID, 'chip', 36, 288, 648, 44, '#aebcd2', 8));
  cardText(body, 52, 306, 'long2short RL：加长度惩罚 + 砍最大 rollout，超长即使正确也罚', 'k1.5-short w/ rl：AIME 60.8（8 次平均）@ 平均 3272 token；长模型本体 AIME 77.5', 10, 8.5);

  sealCallout(body, 348, '错误回答取 min(0, λ)：λ>0 时取 0、λ<0 时取负 —— 最短正确 +0.5、最长错误 −0.5，激励结构把算力往短而对的答案上赶');

  return scene(720, 388, body, { label: 'K1.5 长度奖励：组内 200/400/800/1600 四条按长度线性退火，最短正确 +1/2、最长错误 −1/2，错误只罚不奖；warmup 调度与 long2short' }).svg();
}

/* ============================================================
 * 9.5 §6（afterHeading）— 长度增长双归因 + entropy 塌缩
 * ============================================================ */
function lengthDyn() {
  const UID = 't9w';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd'], ['chip', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, '长度增长有两种来源：能力内化与归一化伪影 —— 拿长度曲线当能力证据之前，先除伪影', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'ok', 36, 52, 316, 80, '#a9bfa9'));
  cardText(body, 52, 72, '归因一 · 能力侧', '长度增长与 reward 增长同步（GRPO 与 Dr.GRPO 都呈现）', 10.5, 8.5);
  body.push(cap(52, 102, '全部回答类别都增加、含正确回答 —— 真实的', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 116, 'test-time 计算内化（R1 Table 5 / Fig 6）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 52, 316, 80, '#cf9d92'));
  cardText(body, 384, 72, '归因二 · 优化伪影', 'GRPO 的 1/|o_i| 归一摊薄错误回答的惩罚、推向变长', 10, 8.5, 'var(--seal-deep)');
  body.push(cap(384, 102, 'reward 改善放缓后长度仍涨；Dr.GRPO 去掉偏置后', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 116, '长度不再疯长、错误回答长度回落（Fig 6）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 36, 148, 648, 110, '#cbb98d'));
  body.push(cap(52, 168, '长度曲线对照（示意，证据来自 Dr.GRPO Figure 6）', { size: 9.5, weight: 650 }));
  body.push(`<line class="dia-edge" x1="60" y1="240" x2="664" y2="240"/>`);
  body.push(`<line class="dia-edge dash" x1="360" y1="178" x2="360" y2="240"/>`);
  body.push(cap(360, 174, 'reward 改善放缓', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<path class="dia-edge strong" d="M 60 232 C 160 214, 280 196, 360 190 C 460 184, 560 176, 660 172" stroke="var(--seal)"/>`);
  body.push(`<path class="dia-edge strong" d="M 60 232 C 160 214, 280 198, 360 194 C 460 192, 560 192, 660 192" stroke="var(--ink-soft)"/>`);
  body.push(cap(660, 164, 'GRPO：仍持续上涨', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(660, 206, 'Dr.GRPO：趋稳', { size: 8, anchor: 'end', color: 'var(--ink-soft)' }));

  body.push(cap(36, 278, 'entropy 塌缩是第二条失效线：策略熵快速下降、组内样本趋同、探索被截断（DAPO Fig 2(b)）—— 两种干预位置：', { size: 9.5 }));
  body.push(gradCard(UID, 'chip', 36, 292, 316, 44, '#cbb98d', 8));
  cardText(body, 52, 310, 'DAPO clip-higher（clip 几何侧）', 'ε_low 0.2 / ε_high 0.28，上界放宽让低概率探索 token 能涨', 9.5, 8);
  body.push(gradCard(UID, 'chip', 368, 292, 316, 44, '#cbb98d', 8));
  cardText(body, 384, 310, 'Qwen3 阶段 2（调度侧）', '控制 entropy 稳定上升或保持平稳', 9.5, 8);

  body.push(`<rect x="36" y="352" width="648" height="40" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 368, '「aha moment」重审：基座回答已能采到自反关键词（"a decent amount"）—— RL 放大预训练已有模式，不是从无到有的创造', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(48, 384, '这不削弱 RL 的功劳：15.6% → 71.0% 的能力曲线是硬的，叙事从「创造」修正为「选择压力」', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 406, body, { label: '长度增长双归因：能力内化与 GRPO 归一化伪影，曲线对照示意；entropy 塌缩的 DAPO clip-higher 与 Qwen3 调度两种干预；aha moment 重审' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { dim: 'training', slug: '09-post-training/01-sft', replacesBlock: 0, title: 'chat template：角色头 + 内容 + 轮终止符', svg: chatTemplate },
  { dim: 'training', slug: '09-post-training/01-sft', replacesBlock: 1, title: '多轮掩码：全轮监督 vs 末轮监督', svg: sftMask },
  { dim: 'training', slug: '09-post-training/01-sft', afterHeading: /^## 4\. /, title: 'SFT 配方：lr 比值与过拟合判据', svg: sftRecipe },
  { dim: 'training', slug: '09-post-training/01-sft', afterHeading: /^## 5\. /, title: 'replay：预训练 CE 加回目标与吞吐代价', svg: replayMix },
  { dim: 'training', slug: '09-post-training/02-rlhf-pipeline', replacesBlock: 0, title: 'RLHF 三段链：13k → 33k → 31k 与角色继承', svg: rlhfPipeline },
  { dim: 'training', slug: '09-post-training/02-rlhf-pipeline', afterHeading: /^## 2\. /, title: '偏好数据：排序扇出与一致性地板', svg: prefFloor },
  { dim: 'training', slug: '09-post-training/02-rlhf-pipeline', afterHeading: /^### 3\.1 /, title: 'RM 全 pair 单 batch 元素与梯度两股力', svg: rmPairBatch },
  { dim: 'training', slug: '09-post-training/02-rlhf-pipeline', afterHeading: /^## 4\. /, title: 'Goodhart gap：ε 正向选择器与驼峰', svg: goodhart },
  { dim: 'training', slug: '09-post-training/02-rlhf-pipeline', afterHeading: /^### 5\.2 /, title: '逐 token 落地：末端 RM 分 + 逐 token KL', svg: tokenKL },
  { dim: 'training', slug: '09-post-training/03-dpo-family', replacesBlock: 0, title: 'DPO 推导链：五步恒等变形，RM 与 RL 同时消失', svg: dpoChain },
  { dim: 'training', slug: '09-post-training/03-dpo-family', afterHeading: /^## 2\. /, title: '闭式解 = 指数倾斜（全数字例）', svg: closedForm },
  { dim: 'training', slug: '09-post-training/03-dpo-family', afterHeading: /^## 4\. /, title: 'DPO 自动加权与两个结构性偏置', svg: dpoWeight },
  { dim: 'training', slug: '09-post-training/03-dpo-family', afterHeading: /^## 6\. /, title: 'IPO：无界分类换有界回归', svg: ipoBounded },
  { dim: 'training', slug: '09-post-training/03-dpo-family', afterHeading: /^## 7\. /, title: 'KTO：价值函数、单边数据与参考点', svg: ktoValue },
  { dim: 'training', slug: '09-post-training/03-dpo-family', afterHeading: /^## 8\. /, title: 'SimPO：sum vs 平均 logp（全数字例）', svg: simpoLength },
  { dim: 'training', slug: '09-post-training/04-rejection-sampling-and-rft', replacesBlock: 0, title: 'RFT 一轮：采样 → 打分 → 筛选 → SFT 回灌', svg: rftLoop },
  { dim: 'training', slug: '09-post-training/04-rejection-sampling-and-rft', afterHeading: /^## 2\. /, title: '截断-再归一化：硬截断 vs 软加权', svg: truncDist },
  { dim: 'training', slug: '09-post-training/04-rejection-sampling-and-rft', afterHeading: /^## 4\. /, title: 'STaR 循环：停滞与 rationalization', svg: starLoop },
  { dim: 'training', slug: '09-post-training/05-rlvr-and-reasoning', replacesBlock: 0, title: 'R1 配方：四阶段主线 + 两条支线', svg: r1Recipe },
  { dim: 'training', slug: '09-post-training/05-rlvr-and-reasoning', afterHeading: /^## 1\. /, title: 'RLVR：规则验证器与残余攻击面', svg: rlvrVerify },
  { dim: 'training', slug: '09-post-training/05-rlvr-and-reasoning', afterHeading: /^## 2\. /, title: 'R1-Zero：能力与长度同涨', svg: r1Zero },
  { dim: 'training', slug: '09-post-training/05-rlvr-and-reasoning', afterHeading: /^## 4\. /, title: 'K1.5 长度奖励：组内线性退火', svg: k15Length },
  { dim: 'training', slug: '09-post-training/05-rlvr-and-reasoning', afterHeading: /^## 6\. /, title: '长度增长双归因与 entropy 塌缩', svg: lengthDyn },
];
