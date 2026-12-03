// Playwright 截图套件：关键页面 × 桌面/移动 → qa/ 目录，供人眼审阅迭代
import { chromium } from 'playwright';
import { mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const SITE = path.dirname(fileURLToPath(import.meta.url)).replace(/\/scripts$/, '');
const OUT = path.join(SITE, 'qa');
const BASE_URL = process.env.QA_URL || 'http://localhost:4321/ai-infra-primer';

const PAGES = [
  ['home', '/'],
  ['models', '/models/'],
  ['references', '/models/references/'],
  ['part-p2', '/models/02-transformer-anatomy/'],
  ['ch-attention', '/models/02-transformer-anatomy/03-attention-mechanism/'], // 公式密
  ['ch-moe', '/models/04-modern-architectures/05-moe/'], // 表格密
  ['ch-ddpm', '/models/07-diffusion-image-generation/02-ddpm/'], // 推导重章
  ['ch-assembly', '/models/02-transformer-anatomy/08-assembly/'], // 代码+ASCII
  // training 维度（W1 起；spec §8：公式密 / 表格密 / 推导重章各一）
  ['training', '/training/'],
  ['tr-references', '/training/references/'],
  ['tr-ch-mixed-precision', '/training/01-autograd-and-backprop/03-mixed-precision/'], // 公式密
  ['tr-ch-adamw', '/training/02-optimizers/02-adam-and-adamw/'], // 表格密（超参对照）
  ['tr-ch-muon', '/training/02-optimizers/05-muon-and-spectral/'], // 推导重章
  // inference 维度（W1 起；spec §8：公式密 / 表格图密 / 推导重章各一，取本波已落地代表章）
  ['inference', '/inference/'],
  ['inf-references', '/inference/references/'],
  ['inf-ch-prefill-decode', '/inference/01-principles-and-accounting/02-prefill-decode-accounting/'], // 公式密（1.2【重】）
  ['inf-ch-paged-attention', '/inference/02-kv-cache-systems/01-paged-attention/'], // 表格/图密（2.1【重】，块表场景图）
  ['inf-ch-kv-offload', '/inference/02-kv-cache-systems/04-kv-offload-and-tiering/'], // 推导重章（2.4【重】，分层命中成本账）
  // inference W2 样章（P3/P4 落地代表章：公式密 / 表格图密 / 推导重章各一）
  ['inf-ch-weight-quant', '/inference/03-inference-operators/02-weight-quantization/'], // 公式密（3.2【重】，量化格点 / GPTQ 补偿 / AWQ 等价）
  ['inf-ch-gemm-moe', '/inference/03-inference-operators/03-quantized-gemm-and-moe-kernels/'], // 表格/图密（3.3，W4A16 mainloop / MoE dispatch 场景图）
  ['inf-ch-speculative', '/inference/04-scheduling-and-batching/04-speculative-decoding/'], // 推导重章（4.4【重】，分布保持 / 加速比定理 / tree verify）
  // inference W3 样章（P5/P6 引擎走读落地代表章：调度/KV 走读 / 特性表格密 / 推导重章各一）
  ['inf-ch-vllm-scheduler-kv', '/inference/05-vllm/02-vllm-scheduler-kv/'], // 表格/图密（5.2，scheduler 钳位链 / hybrid KV 不动点场景图）
  ['inf-ch-vllm-features', '/inference/05-vllm/04-vllm-features/'], // 特性表格密（5.4，spec_decode 继承链 / LoRA SGMV / sleep 边界）
  ['inf-ch-sglang-overlap', '/inference/06-sglang/02-sglang-overlap-scheduler/'], // 推导重章（6.2【重】，bubble 消除账 + FutureMap resolve 证明）
  // inference W4 样章（P7 DeepInfer 与 DeepSeek 栈落地代表章：架构走读 / 推导重章 / 表格图密各一）
  ['inf-ch-deepinfer-arch', '/inference/07-deepinfer-and-deepseek/01-deepinfer-architecture/'], // 架构走读（7.1，release 边界签名图 / config 字段表）
  ['inf-ch-dspark-swa', '/inference/07-deepinfer-and-deepseek/02-dspark-and-swa-replay/'], // 推导重章（7.2【重】，DSpark 期望吞吐 / SWA 恒定成本 / hit policy 命题）
  ['inf-ch-large-ep', '/inference/07-deepinfer-and-deepseek/04-deepseek-large-scale-ep/'], // 表格/图密（7.4，Wide-EP 账 / EPLB 两套算法对照 / 三 LB）
  // inference W5 样章（P8 分布式推理与 PD 分离落地代表章：公式密 / 表格图密 / 推导重章各一）
  ['inf-ch-pd-disagg', '/inference/08-distributed-and-pd/02-pd-disaggregation/'], // 公式密（8.2【重】，goodput 调和分解 / xPyD 配比 / BW* 带宽阈值）
  ['inf-ch-kv-transfer', '/inference/08-distributed-and-pd/03-kv-transfer/'], // 表格/图密（8.3，NIXL descriptor 三型 / bounce buffer / egress-ingress 带宽账）
  ['inf-ch-elasticity', '/inference/08-distributed-and-pd/05-elasticity-and-fault-tolerance/'], // 推导重章（8.5，迁移 downtime 账 / 命题 4 故障吸收下界 / EP failover）
  // inference W6 样章（P9 生产全流程落地代表章：公式密 / 推导重章 / 表格图密各一）
  ['inf-ch-capacity-cost', '/inference/09-production/01-capacity-and-cost/'], // 公式密（9.1【重】，排队余量三上界 / 两闸 sizing / EC 四口径 / USD/M 成本账）
  ['inf-ch-rl-rollout', '/inference/09-production/03-rl-rollout-serving/'], // 推导重章（9.3，sleep level 语义 / colocate-disagg GPU·时间判据 / partial rollout / 吞吐账）
  ['inf-ch-multimodal', '/inference/09-production/04-multimodal-and-special-serving/'], // 表格/图密（9.4，patch 账 / VE 算力 / encoder cache / SO 专用机 / pooling）
  // gpu 维度 W1 样章（P1/P2 落地代表章：index + 公式密 + 推导重章，spec §8）
  ['gpu', '/gpu/'],
  ['gpu-ch-sm-internals', '/gpu/01-gpu-microarchitecture/02-sm-internals/'], // 公式密（1.2【重】，occupancy 四约束取 min + 五案例表）
  ['gpu-ch-roofline', '/gpu/02-memory-hierarchy/04-bandwidth-accounting-roofline/'], // 推导重章（2.4【重】，层级全表 + roofline ASCII + 三区判定）
  // gpu 维度 W2 样章（P3/P4 落地代表章：occupancy 推导重章 + tiling 推导重章，spec §8）
  ['gpu-ch-occupancy', '/gpu/03-cuda-programming-model/04-occupancy-resource-constraints/'], // 推导重章（3.4，粒度修正四约束取 min + register 悬崖 + 隐藏反解 + NCU 三态）
  ['gpu-ch-tiling', '/gpu/04-kernel-memory-optimization/03-tiling-data-reuse/'], // 推导重章（4.3【重】，tiling 强度 O(1)→O(T) + 三级层级账 + double buffering + 教学 GEMM）
  // gpu 维度 W3 样章（P5/P6 代码走读密代表章：GEMM 走读重章 + FA 走读重章，spec §8）
  ['gpu-ch-gemm-kernel', '/gpu/05-kernel-compute-primitives/02-gemm-kernel-design/'], // 代码走读密（5.2【重】，CUTLASS 五层实体 + L2 波前修正 + MMA 利用率分解场景图）
  ['gpu-ch-flashattention', '/gpu/06-low-precision-attention-kernels/03-flashattention-kernel/'], // 代码走读密（6.3【重】，FA2/FA3 指令级走读 + tile 预算 + 精确 HBM 流量场景图）
  // gpu 维度 W4 样章（P7/P8 通信落地代表章：互连带宽账密 + ring 下界推导重章，spec §8）
  ['gpu-ch-gpudirect-p2p', '/gpu/07-nvlink-nvswitch/03-gpudirect-p2p/'], // 带宽账密（7.3，bounce 两跳半谐波均值 + PCIe 三道门 + GDS min 账场景图）
  ['gpu-ch-ring-algorithms', '/gpu/08-nccl-collectives/02-ring-algorithms/'], // 推导重章（8.2【重】，带宽最优性下界证明 + 多 ring 聚合 + 分层 ring 场景图）
  // gpu 维度 W5 样章（P9/P10 通信落地代表章：GDR 带宽账重章 + EP a2a 代码走读密，spec §8）
  ['gpu-ch-gpudirect-rdma', '/gpu/09-rdma-gpudirect/02-gpudirect-rdma/'], // 带宽账密（9.2【重】，NIC→HBM min regime 判定 + 多 NIC 聚合 + bounce 对比 + BAR1 三道门场景图）
  ['gpu-ch-ep-alltoall', '/gpu/10-fabric-and-scale-communication/03-ep-alltoall-implementation/'], // 代码走读密（10.3，DeepEP 双锚 v1.2.1/main V2.5 走读 + incast 命题 + LL 带宽重算场景图）
  // gpu 维度 W6 样章（P11 系统集成与生产落地代表章：公式密 + 推导重章，spec §8）
  ['gpu-ch-server-forms-mig', '/gpu/11-system-integration/01-server-forms-mig/'], // 公式密（11.1，MIG 切片几何命题 2 + N+N 供电命题 1 + 散热介质账 + TCO 三形态表）
  ['gpu-ch-profiling-tuning', '/gpu/11-system-integration/02-profiling-tuning/'], // 推导重章（11.2，三段账 + 四因子分解命题 1 + 带宽饱和加速命题 2 + achieved roofline 场景图）
  // cluster 维度 W1 样章（P1/P2 落地代表章：index + 公式密 + 推导重章，spec §8）
  ['cluster', '/cluster/'],
  ['cluster-ch-device-plugin', '/cluster/01-gpu-resource-model/01-device-plugin-resource-model/'], // 公式密（1.1，extended resources 三硬规则 + allocatable 命题 1 + CDI 四注入场景图）
  ['cluster-ch-fair-sharing', '/cluster/02-batch-scheduling/04-fair-sharing-multi-tenancy/'], // 推导重章（2.4【重】，DRF 五性质命题-证明骨架 + 9 CPU/18 GB 例 + 离散 GPU 桥）
  // cluster 维度 W2 样章（P3/P4 落地代表章：checkpoint 推导重章 + RL 集群架构，spec §8）
  ['cluster-ch-checkpoint', '/cluster/03-training-orchestration/03-checkpoint-orchestration/'], // 推导重章（3.3【重】，存储逐跳分解命题 1 瓶颈跳 + 争用 W≤τ J*≈27.3 + 频率-容量耦合 ×8.64 场景图）
  ['cluster-ch-rl-cluster', '/cluster/04-ray-rl-orchestration/02-rl-cluster-architecture/'], // RL 集群架构（4.2，verl RayResourcePool 放置链 + colocate 谱系 + 异步重叠命题 1 + experience 带宽命题 2 场景图）
  // cluster 维度 W3 样章（P5/P6 落地代表章：autoscaling 推导重章 + GIE 公式密，spec §8）
  ['cluster-ch-serving-autoscaling', '/cluster/05-serving-platform/02-serving-autoscaling-elasticity/'], // 推导重章（5.2【重】，break-even I* 三档 + 冷启动分解 + KEDA 0↔1/HPA 1↔N 接线 + drain 时间线场景图）
  ['cluster-ch-gie', '/cluster/06-ai-gateway/01-gateway-api-inference-extension/'], // 公式密（6.1，EPP ext_proc 外挂决策 + T_be 决策延迟 + 命中放大毛 42.9/净 41.9 场景图）
  // cluster 维度 W4 样章（P7/P8 落地代表章：干扰隔离推导重章 + fleet goodput 推导重章，spec §8）
  ['cluster-ch-interference-isolation', '/cluster/07-colocation/02-interference-isolation/'], // 推导重章（7.2【重】，CAT 容量守恒命题 1 + MBA 每核命题 2 + 干扰-利用率 Pareto 命题 3 + CPU suppress 命题 4 场景图）
  ['cluster-ch-fleet-goodput', '/cluster/08-observability-reliability/02-fleet-reliability-goodput/'], // 推导重章（8.2【重】，min-exp 形式证明 + fault domain + goodput 四项 disjoint + 备机 SLO 反解场景图）
  // cluster 维度 W5 样章（P9/P10 落地代表章：隔离开销推导重章 + 端到端 SLO 分解公式/表格密，spec §8）
  ['cluster-ch-sandbox-isolation', '/cluster/09-agent-sandbox/01-sandbox-isolation-mechanisms/'], // 推导重章（9.1【重】，隔离边界命题 1 + gVisor 拦截开销命题 2 + 密度命题 3 + Firecracker 三口径分离场景图）
  ['cluster-ch-cluster-builds', '/cluster/10-production-integration/02-end-to-end-cluster-builds/'], // 公式/表格密（10.2，三参考架构 wiring + 分池守恒命题 1 + SLO 排队残差命题 2 + 成本账场景图）
];

const VIEWPORTS = [
  ['desktop', { width: 1440, height: 900 }],
  ['mobile', { width: 390, height: 844 }],
];

mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch({ channel: 'chrome' });
let failures = 0;

for (const [vpName, viewport] of VIEWPORTS) {
  const ctx = await browser.newContext({
    viewport,
    deviceScaleFactor: vpName === 'mobile' ? 2 : 1.5,
    reducedMotion: 'reduce', // 截图取静态终态，动效存在性单独验证
  });
  const page = await ctx.newPage();
  const consoleErrors = [];
  page.on('console', (m) => {
    if (m.type() === 'error') consoleErrors.push(m.text());
  });
  page.on('pageerror', (e) => consoleErrors.push(String(e)));

  for (const [name, route] of PAGES) {
    const url = BASE_URL + route;
    const resp = await page.goto(url, { waitUntil: 'networkidle' });
    if (!resp || resp.status() !== 200) {
      console.error(`[qa] ${name} ${url} → HTTP ${resp?.status()}`);
      failures += 1;
      continue;
    }
    await page.screenshot({ path: path.join(OUT, `${vpName}-${name}.png`), fullPage: false });
    // 章节页追加一张中部（公式区）与末尾（pager）
    if (name.startsWith('ch-')) {
      await page.evaluate(() => scrollTo(0, document.body.scrollHeight * 0.4));
      await page.waitForTimeout(200);
      await page.screenshot({ path: path.join(OUT, `${vpName}-${name}-mid.png`) });
      await page.evaluate(() => scrollTo(0, document.body.scrollHeight));
      await page.waitForTimeout(200);
      await page.screenshot({ path: path.join(OUT, `${vpName}-${name}-end.png`) });
    }
    // 横向溢出检查：以 document.scrollWidth 为准；定位未被任何 overflow 祖先裁剪的肇事元素
    const overflow = await page.evaluate(() => {
      const doc = document.documentElement;
      const over = doc.scrollWidth - doc.clientWidth;
      if (over <= 1) return { over, culprits: [] };
      const clipped = (el) => {
        let cur = el.parentElement;
        while (cur) {
          const ox = getComputedStyle(cur).overflowX;
          if (ox !== 'visible') {
            const cr = cur.getBoundingClientRect();
            const er = el.getBoundingClientRect();
            if (er.right <= cr.right + 1) return true; // 被祖先裁住
          }
          cur = cur.parentElement;
        }
        return false;
      };
      const culprits = [];
      document.querySelectorAll('body *').forEach((el) => {
        if (el.closest('svg') && el.tagName !== 'svg') return; // SVG 内部坐标系不参评
        const r = el.getBoundingClientRect();
        if (r.right > doc.clientWidth + 1 && !clipped(el)) {
          culprits.push(
            `${el.tagName}.${String(el.className).split(' ')[0]} right=${Math.round(r.right)}`
          );
        }
      });
      return { over, culprits: culprits.slice(0, 5) };
    });
    if (overflow.over > 1) {
      console.error(`[qa] ${vpName}/${name} 横向溢出 ${overflow.over}px — ${overflow.culprits.join(' | ')}`);
      failures += 1;
    }
    // 章节页桌面端：正文与右栏 TOC 不得交叠
    if (name.startsWith('ch-') && vpName === 'desktop') {
      const overlap = await page.evaluate(() => {
        const art = document.querySelector('article.prose');
        const toc = document.querySelector('.toc-rail');
        const nav = document.querySelector('.part-nav');
        if (!art) return null;
        const a = art.getBoundingClientRect();
        const bad = [];
        for (const [label, el] of [['toc', toc], ['nav', nav]]) {
          if (!el) continue;
          const r = el.getBoundingClientRect();
          if (r.width > 0 && a.right > r.left + 1 && a.left < r.right - 1) bad.push(`${label}(相交 ${Math.round(a.right - r.left)}px)`);
        }
        return bad.length ? bad.join(' ') : null;
      });
      if (overlap) {
        console.error(`[qa] desktop/${name} 栏间交叠 — ${overlap}`);
        failures += 1;
      }
    }
    // 回归断言：正文必须在主轨（宽 ≥560 桌面 / ≈视口-2gutter 移动），且与章头左缘对齐。
    // （grid 自动放置曾把正文塞进 240px 侧轨：无交叠/无溢出但不可读，旧检查看不见。）
    if (name.includes('ch-')) {
      const place = await page.evaluate(() => {
        const art = document.querySelector('article.prose');
        const head = document.querySelector('.chapter-head .head-inner');
        if (!art || !head) return null;
        const a = art.getBoundingClientRect();
        const h = head.getBoundingClientRect();
        return { w: Math.round(a.width), dx: Math.round(Math.abs(a.x - h.x)), vw: innerWidth };
      });
      if (place) {
        const expectW = place.vw > 960 ? 560 : place.vw - 2 * Math.min(48, Math.max(20, place.vw * 0.04));
        if (place.w < expectW - 4 || place.dx > 2) {
          console.error(`[qa] ${vpName}/${name} 正文 placement 异常 w=${place.w} dx=${place.dx} (期望 w≥${Math.round(expectW)} dx≤2)`);
          failures += 1;
        }
      }
    }
    console.log(`[qa] ${vpName}/${name} ok`);
  }
  if (consoleErrors.length > 0) {
    console.error(`[qa] ${vpName} 控制台错误 ${consoleErrors.length} 条:`);
    consoleErrors.slice(0, 5).forEach((e) => console.error('  ' + e));
    failures += consoleErrors.length;
  }
  await ctx.close();
}

// OG 卡片：重新生成 public/og.png
{
  const ctx = await browser.newContext({ viewport: { width: 1200, height: 630 } });
  const page = await ctx.newPage();
  const resp = await page.goto(`${BASE_URL}/og-card/`, { waitUntil: 'networkidle' });
  if (resp?.ok()) {
    await page.waitForTimeout(600);
    await page.screenshot({ path: path.join(SITE, 'public', 'og.png') });
    console.log('[qa] og.png 已生成');
  }
  await ctx.close();
}

await browser.close();
console.log(failures === 0 ? '[qa] 全部通过' : `[qa] ${failures} 处问题`);
process.exit(failures === 0 ? 0 : 1);
