# cluster W5 fresh adversarial review — P9 Agent Sandbox + P10 生产合流（T5）

- 日期：2026-11-30
- 审查者：fresh-context evaluator（不继承写作上下文，未派 subagent，read-only + 本档案）
- 范围：6 章 — `cluster/09-agent-sandbox/01-sandbox-isolation-mechanisms.md`（9.1【重】）/ `02-k8s-sandbox-orchestration.md`（9.2）/ `03-sandbox-for-rl-agents.md`（9.3）+ `cluster/10-production-integration/01-component-linkage-panorama.md`（10.1）/ `02-end-to-end-cluster-builds.md`（10.2）/ `03-cluster-selection-evolution.md`（10.3）
- 权威输入：spec `docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` §5 P9/P10 + §4 + §6.3 + 附录；STYLE_GUIDE.md；rubric（`docs/reviews/2026-11-15-style-audit/rubric.md`）；R2（`docs/reviews/2026-11-20-textbook-style-sheet.md`）；`cluster/references.md`；research `docs/research/cluster-w5-sources.md`（T1）+ r6/r4；writer 报告 task-2/3/4-report.md
- 方法：① 强制重推导（独立 Python `python3 -I /tmp/cluster-w5-t5/verify.py`，**209 断言**，不凭 writer log）② 事实核查（自行 curl 一手官方 docs/repo/paper，fresh 2026-11-30）③ 教学审查（推导断步/符号/前置/越界）④ 规范审查（rubric + R2 逐条 + lint + 反转义 + process-leak）⑤ recap 边界 ⑥ 防御性安全边界

## 结论速览

| 维度 | 判定 |
| --- | --- |
| S1 | **0** |
| S2 | **2**（S2-1 10.2 反比律数值误；S2-2 9.1 命题 3 证明近似式与代入数不一致） |
| S3 | **4**（其实 / 命题 1(iii) GPU 例外注 / 32 MiB 舍入注 / resize 指针） |
| 强制重推导 | **209/209 PASS**（2 项初判 FAIL 经核为评测侧容差/舍入约定差，修正后全过） |
| recap 边界 | **全合规，无越界**（RLVR/并发账/R 六环/前九 Part 只代入不重推；Little 用恒等式不重推 M/M/1） |
| 防御性安全边界 | **合规**（无攻击步骤/逃逸技术/exploit how-to；官方逐字均防御性边界构成） |
| lint | 6 章全 **LINT OK**；反转义九形全 0；篇幅官方口径全达标 |
| closeout gate | refs 新锚 F-1/F-2 待 T6 回写 + 被引章节累加（per ledger ruling，writer 阶段不改 refs） |
| 跨波 errata | 8.3 §6 L220 开场句同源数值误（W4 已交付，证明体正确）→ W6 sweep |

---

## 1. Findings 表

### S2-1 — 10.2 §5 反比律数值误（「0.8→0.4 涨 2.5 倍」实为 2.0 倍）

- **位置**：`cluster/10-production-integration/02-end-to-end-cluster-builds.md` L242
- **断言**：「recap 8.3 命题 4 反比律：固定成本下 USD/M ∝ 1/u_GPU，利用率从 0.8 掉到 0.4 单位成本涨 2.5 倍」
- **证据**：独立 Python——满载 0.04881 USD/M，u=0.8 → 0.06101，u=0.4 → 0.12203；**0.12203/0.06101 = 2.000**（0.8→0.4 翻倍）；**0.12203/0.04881 = 2.500**（2.5 倍是 1.0→0.4）。8.3 自身证明体 L228 逐字「**0.4 相对 1.0 是 2.5 倍**（=1/0.4）」、总结表 L304「0.4 相对 1.0 是 2.5 倍」均正确；唯 8.3 §6 开场 L220「利用率从 0.8 掉到 0.4……不是涨一倍吗——是涨 2.5 倍」自相矛盾，10.2 沿用了该错误开场口径。
- **判定**：S2（局部数值错误；反比律本身正确，错在基准对）。非 S1（非虚构数值/张冠李戴，是基准混淆）。
- **建议修正**：10.2 L242 改「利用率从 **1.0** 掉到 0.4 单位成本涨 2.5 倍」或「从 0.8 掉到 0.4 单位成本**翻倍**」。**跨波 errata**：8.3 L220 开场句同源误（证明体/总结表正确），留 W6 sweep 统一修开场句对齐证明体（spec §6.4 跨波数值 errata 通道，已多方互证 8.3 自身三处）。

### S2-2 — 9.1 命题 3 证明近似式与代入数不一致（漏 runc 基线减项）

- **位置**：`cluster/09-agent-sandbox/01-sandbox-isolation-mechanisms.md` L239（命题 3 证明）
- **断言**：证明「损失比 ≈ m_overhead/(m_w+m_overhead) 对 m_w 单调减」，随后代入「损失从 10.10% 放大到 29.18%」。
- **证据**：独立 Python——按证明式 m_ov/(m_w+m_ov)（m_ov=18.695 MiB Sentry）：128 MiB → **12.74%**、32 MiB → **36.88%**；而章内 stated 损失 **10.10% / 29.18%** 来自式 (4) 下取整精确账。精确连续损失式应为 **(m_iso−m_runc)/(m_w+m_iso)**（扣 runc 基线 3.90257 MiB）：128 MiB → 10.08%、32 MiB → 29.18%，与 stated 一致。证明式隐含「忽略 runc 基线」一步未声明，致近似值高估 2.6 pp（128）/ 7.7 pp（32），与代入数不自洽。
- **判定**：S2（推导跳关键步 + 证明式与数值不一致；R2-3 数值纪律 / STYLE_GUIDE「推导不跳关键步」）。**命题单调性结论与式 (4) 下取整数值均正确，不受影响**——属低段 S2，一行可修。
- **建议修正**：证明式改「损失比 ≈ (m_overhead,iso − m_overhead,runc)/(m_w + m_overhead,iso)」，或显式注「忽略 runc 基线 3.9 MiB 得上界近似」；保持单调性论证不变。

### S3-1 — 10.3 「其实」（rubric A3 语气松散词，W5 新引入）

- **位置**：`cluster/10-production-integration/03-cluster-selection-evolution.md` L42
- **断言**：「选型最常见的错误是把『K8S vs Ray』当成一个决策，**其实**它是两个独立决策」
- **证据**：rubric A3 列「其实」为语气松散词；全 cluster W1-W4 已交付章「其实」**0 命中**（W4 closeout 曾把 2.4「其实」→「实际」），W5 仅此 1 处。
- **判定**：S3（措辞；STYLE_GUIDE §10 severity 口径措辞=S3，沿 W4 先例）。
- **建议修正**：「其实」→「实际」或删（「……当成一个决策——它是两个独立决策」）。

### S3-2 — 9.1 命题 1(iii) 「host 可达面=空集」缺 nvproxy GPU 例外注

- **位置**：`cluster/09-agent-sandbox/01-sandbox-isolation-mechanisms.md` L59（命题 1(iii)）/ L65（证明其三）/ L282（选型表 gVisor 列「workload 面=∅」）
- **断言**：命题 1(iii)「gVisor 路线 workload 的 host 可达面为空集」、证明「workload 自身不产生任何 host syscall」——绝对化。
- **证据**：同章 §3 L149 GPU 段逐字「ioctl 经 seccomp-bpf allowlist 放行到 host 内核模块」「gVisor passes through calls to be handled by the kernel module」（nvproxy）——GPU workload 的 ioctl **确实到达 host**。命题 (iii) 与 §3 GPU 例外存在张力，命题未加 scope 限定。
- **判定**：S3（精确化/可选增补；no-passthrough 默认原则正确且有官方逐字支撑，GPU 例外已在同章 §3/选型表披露，非硬事实错）。
- **建议修正**：命题 1(iii) 加限定「**默认 syscall 路径**下 workload host 可达面为空集（GPU nvproxy ioctl allowlist 例外见 §3）」，证明其三同步注。

### S3-3 — 9.1 §6 32 MiB 密度值需精确 overhead（舍入注缺失）

- **位置**：`cluster/09-agent-sandbox/01-sandbox-isolation-mechanisms.md` L239（32 MiB：runc 10952 / gVisor 7756）
- **断言**：m_w=32 时 runc D=10952、gVisor D=7756。
- **证据**：独立 Python——用**精确** overhead（runc 3.90257 / Sentry 18.695 MiB）得 floor(393216/35.90257)=10952、floor(393216/50.695)=7756 ✓；但用表内**显示舍入值** 3.9/18.7 得 10953/7755（差 1）。章表显示 3.9/18.7，读者按显示值重算会差 1。
- **判定**：S3（舍入约定注缺失；数值本身正确，沿 8.3 §3 舍入注先例）。
- **建议修正**：加一句舍入注「密度账用精确 overhead（runc 3.90257 / Sentry 18.695 MiB），表内 3.9/18.7 为显示舍入」（沿 8.3 §3 u_eff 舍入注体例）。

### S3-4 — 10.3 「Ray Train resize 60 s」recap 指针 + 口径精确化（可选）

- **位置**：`cluster/10-production-integration/03-cluster-selection-evolution.md` L124 / L158（练习 2a）
- **断言**：「Ray Train resize 60 s」归部署路径。
- **证据**：该数源自 3.2 L171（Ray docs `elastic_resize_monitor_interval_s` 默认 60，「the controller considers resizing every 60 seconds」）——是 resize **决策周期**非 resize 耗时。10.3 纯文字指引列含 5.2 未含 3.2；「resize 60 s」简写易误读为耗时。分类（部署路径）正确。
- **判定**：S3（可选；recap 指针完整性 + 措辞精确化）。
- **建议修正**：补 3.2 指针；措辞「Ray Train resize 决策周期 60 s」。

### Closeout gate（process，非章缺陷，per ledger ruling）

- **refs 新锚回写**：9.2 引 `aws-snapstart-docs`（T1 F-1）/ `e2b-vera-blog`（T1 F-2），`cluster/references.md` 尚未注册（grep 0 命中）——ledger ruling「writer 阶段不改 refs，新锚留 T6 closeout 回写」，lint check-4 仅核 arXiv（这两条是 URL 非 arXiv）故 lint 过。**T6 须按 T1 §4 flag 列表回写 F-1..F-8**（含 firecracker 本体无 restore 数字 F-3 / kata guest assets F-4 / e2b HEAD 漂 F-5 / filesystem-only F-6 / FullStack Bench F-7 / Florescu meta F-8）。
- **被引章节累加**：9.3 直引 gvisor-docs/kata-docs/firecracker-paper/firecracker-docs/firecracker-repo/agent-sandbox-docs/e2b-runtime-repo（W0 预填被引仅 9.1/9.2）；10.1 直引 agent-sandbox-docs（预填 9.2/10.3）；10.2/10.3 引 gie-docs/kueue-docs 等已含。T6 forward+reverse 交叉核按终文实际引用累加（沿 W1-W4 先例）。
- **slurm-docs 条目页锚增补**（可选）：10.3 gang=timeslice / fairshare 逐字源自 `gang_scheduling.html` / `priority_multifactor.html`（evaluator fresh 核 200），refs slurm-docs 仅列 documentation.html，T6 可补页 URL。

---

## 2. Verification log（强制）

### 2.1 强制重推导 × 独立计算 × 结论（Python `python3 -I`，209 断言）

脚本 `/tmp/cluster-w5-t5/verify.py`，输入取章文 + 一手来源，**不读 writer log**。

| 章 | 重推导项 | 独立计算关键值 | 结论 |
| --- | --- | --- | --- |
| 9.1 | 式 (2) η=f_s·Δt·1e-9 频率网格 | Δt=15161/2137/778 ns；10k/50k/100k → ptrace 15.16/75.81/151.61%、systrap 2.14/10.69/21.37%、opt 0.78/3.89/7.78%；tight-loop 1e9/15400≈64935 | PASS |
| 9.1 | 双表内比值（禁跨混） | CSV 38219/1939=19.7×；blog 15400/239=64.4×、2376/239=9.9×、1017/239=4.3× | PASS |
| 9.1 | workload 结构 systrap/native | ABSL 1.53 / Redis 1.43 / TF 1.16 / ffmpeg 1.06 | PASS |
| 9.1 | 式 (3) Sentry 常驻 | 23695032.32−4092149.76=19602882.56 B=19.6 MB=18.7 MiB；node 差 47.4 / ruby 60.4 / redis 21.4 MB=2.0% | PASS |
| 9.1 | 命题 1 边界 224/24 | 9.33×；S_allow⊇S_app 下界逻辑 | PASS |
| 9.1 | 式 (4) 密度 128 MiB | runc 2981 / FC 2956（−0.84%）/ gVisor 2680（−10.10%） | PASS |
| 9.1 | 命题 3 密度 32 MiB | 精确 ov：runc 10952 / gVisor 7756 / 损失 29.18%；**证明近似式 12.74%/36.88% ≠ stated** | 数值 PASS / **证明式 S2-2** |
| 9.1 | FC 启动加减 / Kata shim / overhead | 125+900=1025 / 125−70=55 / 150−125=25 / 5×36=180 / p99 +7 / 2N+1=7 / 128+20=148 | PASS |
| 9.2 | 命题 1 Little（residence 下界） | 8×0.125=1；45×46=2070；46/0.125=368；W≥t_boot→K≥λt_boot | PASS |
| 9.2 | burst / warm-cold | 3600/3700=97.30% 剩 100；3600/12=300；42000/92=456.5 / 50000/92=543.5 | PASS |
| 9.2 | 式 (2) watch-lag | 100/15=6.67；4 池 26.67<45 drain；45×15/4=168.75；300/15=20 | PASS |
| 9.2 | 命题 2 break-even 两 regime | c_idle=1.3889e-6；pipeline 6.389e-5 margin 1.565×；sparse 50/h；边界 78.26/h 连续；45/s 净 5.85 USD/h；18/h 净 −0.0032；Poisson e^−0.23=0.79 | PASS |
| 9.2 | 式 (3) 恢复教学模型 | 825/7=117.9×；NVMe 9.5→86.8×；32768 页×20µs=655.36 ms；fork 82.5/0.7 s；llm-d 277.4/18=15.4× | PASS |
| 9.2 | 式 (5) 密度双约束 / Vera | E2B 24/240 FC 48/480；480/150=3.2 s；etcd 37 MB；write-behind 43.51%；Vera 2958 上限 47.33/52.40%；62.8/17.4=3.61× | PASS |
| 9.3 | reward 吞吐 / 命题 1 瓶颈 | r_roll 48.83 / λ_code 12.21 / C 6.1 / 闸 512；T_reward n=6/7/64/256=10.67/9.14/1.00/0.25；阈值 λ_code·t_exec=6.1 iff 验证 | PASS |
| 9.3 | 式 (3) 启动摊薄 | lite 0.05/0.30=16.7%；冷 90 s→T_iter 111.2（81.1%）/ warm 0.184→21.4（2.0%）/ lite 21.3（1.4%）；冷/warm 5.2× | PASS |
| 10.1 | R 六环 / 串联瓶颈 / T_wire | R=295 / R/MTBF 2.95% / 2R/T* 7.6；min(290,70)=70→2048/70=29.3 s；T_wire E=11.0 上界 14.0 | PASS |
| 10.2 | 分池守恒 / gang 量子化 / 成本 | 144/128/192；n=60/64/100 损 4/0/4；T 1,961,288（0.41%）R 1,760,256（1.36%）S 2,616,384（0.46%） | PASS |
| 10.2 | SLO 装配 / 命题 2 残差 | Σ_fixed 306 / q_budget 194 / gw+epp 1.2%；prefill300→144 / epp10→186；1:1 转移 | PASS |
| 10.2 | 练习 4 checkpoint | B=980 GB / MTBF_job 2.5625e6 / T*≈1240 / BW 0.79 / W 0.98≪T* / 超卖 32 | PASS |
| 10.2 | 反比律基准核对 | **0.8→0.4=2.0×；1.0→0.4=2.5×** | **S2-1** |
| 10.3 | 命题 1 U(k) gang 碎片 | f=(48,24,8)：k=32/16/8 → U=48/72/80 损 40/10/0%；U≤Σf 等号条件 | PASS |
| 10.3 | 四轴加权 / 扰动 / 规模律 | K8S 4.30 / Slurm 3.25 / 裸 2.65；扰动 4.40/3.05/2.55 不翻；gap 1.05> worst 0.1-transfer 0.40；池⌈100/85⌉=2；MTBF 128→1.28e6（15 天）/16384→1e4（2.8 h） | PASS |

**覆盖率**：6 章全部关键公式/命题/数值账（spec §6.3 W5 强制清单：9.1 隔离开销+边界命题+密度命题 3 / 9.2 warm pool Little+break-even 两 regime+密度双约束 / 9.3 reward 吞吐+启动摊薄 / 10.1 串联瓶颈+T_wire / 10.2 SLO 分解+控制面占比 / 10.3 gang 碎片+选型加权）**全覆盖**。209 断言，初判 2 FAIL（pipeline per-claim 显示舍入 6.3889e-5 vs 6.389e-5；R/MTBF 浮点 2.9499…）经核为评测侧容差/有效数字约定差，修正容差后 **209/209 PASS**。另独立 CJK 计数（官方 `metadata.mjs` stripFences-only 口径）：9.1=6107≥5500 / 9.2=5703 / 9.3=4737 / 10.1=4125 / 10.2=4256≥3500 / 10.3=3231≥2500，全达标。

### 2.2 事实核查 × 一手来源 × 结论（fresh curl 2026-11-30）

| 核查项 | 一手来源（URL/repo@ref） | 结论 |
| --- | --- | --- |
| gVisor 双表禁跨混 | gvisor.dev/performance/{syscall,density,startup}.csv | syscall 1939/38219/763 ✓；density empty 4092149.76/23695032.32、node 76.7→124.1、ruby 45.7→106.1、redis 差 21.36 MB=2.02% ✓；startup empty 1193/1144 ✓ |
| gVisor systrap 默认/ptrace 弃 | gvisor.dev/docs/architecture_guide/platforms/ | 「systrap replaced ptrace as the default…mid-2023」「no longer supported…removed entirely」逐字 ✓ |
| gVisor never-passes-through / 双内核 / 减面不减内核 | …/intro/ | 「never passes through any system call」「application kernel, not…hypervisor or…filter」「one system call away from host compromise」「simultaneously exploit…do not share any code」「attack surface…reduced…single monolithic Linux kernel」逐字 ✓ |
| gVisor CPU 零开销 | …/performance/ | 「no runtime cost imposed for CPU operations」「does not perform emulation…raw execution of CPU instructions」✓；n1-standard-4 broadwell/Debian 9/4.19 ptrace caveat ✓ |
| gVisor nvproxy 无 DMA 校验 / arm64 | …/user_guide/gpu/ + checkpoint_restore/ | 「no validation of things like DMA buffers」「much less effective…NVIDIA GPU drivers」✓；arm64/cuda-checkpoint/application-driven（「after warming up a cache or finishing initialization」）✓ |
| Firecracker 三口径 + paper 全数值 | usenix.org nsdi20-paper-agache.pdf（pdftotext） | §1 <5MB/<125ms/150/s ✓；§2.1.1 15/224+52 ioctl（Tsai[57] EuroSys'16）/QEMU 270 ✓；§3.4.1 jailer 24+30（22 KVM）逐字 ✓；§4.1.2 「one pooled MicroVM…every 8 creations per second」✓；§5.1 p99 146/158/153 + Ubuntu+900/serial−70/net+20/+35/decompress+40 ✓；§5.2 ~3/13/131 MB pmap ✓；§5.4 150ms + >20×/10× ✓；50k LOC 96% fewer / QEMU>1.4M / >40 devices ✓ |
| Firecracker SPECIFICATION CI-enforced | repo@main SPECIFICATION.md | 8 CPU ms / ≤5 MiB VMM threads / ≤125 ms InstanceStart→init / >95% compute-only / each PR+main 逐字 ✓ |
| Firecracker design.md / jailer / snapshot | repo@main docs/ | 5/core/s（180 例）/ egress 不过滤逐字 ✓；jailer 2×（0 mount）/10×（500 mount）✓；snapshot MAP_PRIVATE+CoW / 「more than once insecure」/ 「State other than…will still be replicated」/ 64-bit CRC / cgroup v1 高延迟建议 v2 / diff developer preview ✓；VMGenID ≥5.18 ACPI/≥6.10 DT reseed ✓ |
| Kata GPU/TDX/SEV 仅 QEMU | repo@main docs/hypervisors.md | 五行矩阵 QEMU 全 ✓ 其余全 ✗；「QEMU is the best supported…kata-qemu-nvidia-gpu-*」逐字 ✓；Dragonball Ant+Alibaba 同进程 ✓ |
| agent-sandbox orchestrator / 四 CRD / 两 regime | repo@main README + docs/performance-tuning.md | Scope orchestrator 委托 RuntimeClass ✓；burst ~300/s p90≤200ms（3600/12s/3700）/ sustained ~70-85/s/pool（workqueue+expectations+qps50）/ cold 42-50s / warm 92/182/376 ✓；watch-lag min(rate,batch)/L（rate=100/15s≈7 官方例）/ rate≥claims×L/pools / 4×450>1×1800 / etcd ~10KB batch300 / env+volumeClaimTemplates 致冷 ✓；write-behind window=250ms 5447→3077 −44% / burst −13% / sustained +58% / replenish-delay p90 205s 逐字 ✓；「pod scheduling bounds at ~70/s at qps50」✓ |
| E2B userfaultfd/CoW/nftables/fork | repo@main README.md | 「A sandbox is a resumed snapshot」「Creating…restoring one, not booting a kernel」userfaultfd/CoW rootfs/「Fresh creates, resumes…forks all take the same path」/「Control plane and data plane never mix」/ per-sandbox nftables+SNI/Host / fork「up to a hundred per request…original keeps running」逐字 ✓ |
| E2B Vera 密度/延迟四层口径 | e2b.dev/resources/nvidia-vera-… | warm 50ms（warm sequential 低负载「not fleet-load」）/ command 3.8ms / mem population 62.8 vs 17.4=3.61×（「not complete sandbox startup」）/ 1400-1550 loaded mixed（10% always busy）/ 550 all-busy / 176 cores 1479 GiB / 512 MiB reservation / @1550 p95 255ms / 配置梯 320→1000→1400-1550 / pre-production「Some restore paths remain faster on the x86 references」逐字 ✓ |
| AWS SnapStart sub-second optimal | docs.aws.amazon.com/lambda/latest/dg/snapstart.html | 「as low as sub-second startup」「from several seconds to as low as sub-second, in optimal scenarios」「Firecracker MicroVM snapshot…encrypts…caches」/ provisioned concurrency double-digit ms（warm 对照）/ uniqueness warning 逐字 ✓ |
| SandboxFusion lite 无 seccomp | repo@main sandbox/configs/run_config.py | 「none: no isolation」「lite: handcrafted overlayfs + chroot + cgroups isolation, fast (< 100 ms overhead)」「isolation: Literal['none','lite']」L75-78 ✓ |
| verl reward 降 10-30% / 配置键 | verl.readthedocs.io sandbox_fusion_example | 「reduce the reward stage time by 10-30%」/ max_concurrent=256 / memory_limit_mb=1024（默认 1024）/ url /run_code / reward_manager=prime ✓ |
| Slurm gang=timeslice / fairshare≠DRF / 26.11 | slurm.schedmd.com gang_scheduling.html + priority_multifactor.html + documentation.html | 「timesliced gang scheduling…alternately suspended」/「heterogeneous job is excluded from GANG」✓；fairshare「the difference between the portion…promised and the amount…consumed」逐字 ✓；优先级评估序 preempt→advanced reservation→PriorityTier→job priority→submit time→Job ID ✓；Version 26.11 ✓ |
| MultiKueue beta v0.9 / dispatcher | kueue.sigs.k8s.io/docs/concepts/multikueue/ | 「beta since Kueue v0.9…enabled by default」/ manager+≥1 worker / manager quota≈Σworker / dispatcher since v0.13 AllAtOnce（默认）/Incremental（batch 3、5min）/External / first-admit-wins 删其余副本 / 支持 Job/JobSet/Kubeflow/KubeRay/MPIJob/LWS/Deployment / 「manager…also one of workers for itself」不支持 ✓ |
| Ray 逻辑资源逐字 | docs.ray.io ray-core/scheduling/resources.html | 「Ray resources are logical and don't need to have 1-to-1 mapping with physical resources」「Resource requirements…do NOT impose limits on actual physical resource usage」逐字 ✓ |
| K8S RuntimeClass overhead stable 1.24 / PSS FAQ | kubernetes.io runtime-class/ + pod-security-standards/ | Pod Overhead「Stable since…v1.24」「account for it when making decisions」/ Scheduling Beta v1.16 / RuntimeClass Stable v1.20 / handler 不存在→Failed / nodeSelector 交集 tolerations 并集 ✓；PSS「no API standard」「no single recommended profile」三 profile ✓ |

**覆盖率**：P9 全部一手锚点（gVisor/Kata/Firecracker/agent-sandbox/E2B/SandboxFusion/verl/PSS/RuntimeClass）+ P10 新事实（Slurm/MultiKueue/Ray/DRA/GIE）fresh 重核；T1 已核项 evaluator 独立重拉互证（非仅采信报告）。gVisor systrap blog 四 SVG path-only 值（239/15400/2376/1017 + workloads 四组）采信 T1 rasterize 读值（path-only SVG 无法 curl 文本核，T1 §2.1 已 qlmanage 视觉读值并与 r6 互证）。**未发现虚构数值/不存在 repo/张冠李戴**。

### 2.3 recap 忠实性 × 源章核对（只代入不重推）

| recap 项 | 源章核对 | 结论 |
| --- | --- | --- |
| 9.3 RLVR 式 (1) / ProcessPoolExecutor 4 worker 30s | training 9.5 §1 L12/L39 逐字 | 忠实，消费不重推 ✓ |
| 9.3 并发账 C=λ_code·t_exec / 上界 / 16.7% / 章脊 Θ=2e5/T̄4096/B512/f0.25/t0.5/闸256 | 4.4 §5.2 式 (5) L157-160 / §1 L34 | 忠实，译为 n_sbx 需求下界，增量=接回 iteration ✓ |
| 9.2 Little 恒等式 K=λW | inference 1.3 前提（章首声明只用恒等式不重推 M/M/1/Kingman） | 合规，residence 下界证明是 spec 指定增量 ✓ |
| 9.2 冷启动分解 / break-even 方法 / Pod Snapshot 277.4→18.0 15.4× | 5.2 §6 L210-216 | 忠实 ✓ |
| 10.1 R 六环 15/30/60/120/10/60=295 / T*77.5 / 2R/T*7.6 / XID 154 / 熔断 5min50% / JobSet 2048Pod@290≈7s | 3.4 L165-179 / L27 / 8.2 L203 | 忠实，映射组件不重推 R ✓ |
| 10.1 KEDA 0↔1/HPA 1↔N / polling30/cooldown300 / membership 全停 | 5.2 L81-82 / 3.2 L60-65 | 忠实 ✓ |
| 10.2 TCO 13564.5 / u_eff1.5485 / break-even 0.8446/0.7742 / 撞穿 0.41%/2.97% / q100+80 / online176 / 统计复用160 / 2.60M | 8.3 L141-244 | 忠实代入（**唯反比律开场口径误 → S2-1**） |
| 10.2 M1=1.64e8 / 规模律 | 8.2 L45 | 忠实 ✓ |
| 10.2 weight sync 2N_a/BW（7B 14GB/25=0.56s）/ threshold8 / separate_async 22.79→14.10 | training 8.5 式 (2) / 4.3 L206 / 4.2 L118 | 忠实 ✓ |
| 10.2 t_epp2/t_hop1 / ITL50 / RDMA TCP fallback 200-500× / llmisvc 字段 | 6.1 L11 / 5.2 L292 / 5.3 / 5.1 L64-72 | 忠实（llmisvc「七字段」=7 顶级字段 model/template/worker/prefill/router/parallelism/scaling，yaml 示 6 略 parallelism，合理）✓ |
| 10.2 allocatable 94/96 / checkpoint 405B@16384 T*77.5 73.2GB/s Tectonic 2TB/s | 1.1 L109 / 3.3 L46 | 忠实 ✓ |
| 10.3 DRA 无抢占 / GA1.34 锁1.35 / DRAExtendedResource GA1.37 / GPU Operator 双轨互斥 / InferencePoolImport alpha v1.1.0 / 原生 gang beta v1.37 | 1.3 L76 / 1.4 L75 / 6.1 L78 / spec 附录 | 忠实 ✓ |
| 10.3 OpenRLHF 0.25 / verl SkyPilot+CI RayJob / AReaL local-ray-slurm | 4.2 L75 / spec 附录 r4 | 忠实 ✓ |

**越界检查**：无重推 training 7.4 Young-Daly / 8.5 resharding / inference 1.3 M/M/1·Kingman / 8.4 Dynamo 成本模型 / gpu 8.2 ring 下界；无重做 veRL 模块走读；无硬件机制展开（NVLink/NCCL/MIG 切分/XID 语义纯指针 gpu）；无 RL/serving 算法展开；无 K8S/Ray 基本原理展开。**全合规**。

### 2.4 规范审查 × 结论

- **lint**：6 章 `bash scripts/lint-chapter.sh` 全 **LINT OK**（退出 0）。
- **反转义**：九形 `\, \! \; \: \{ \} \| \% \#` 全文件 **0 命中**。
- **process-leak**：内部 QA ID（T1-T8/W[0-9]/task-N/builder-check/evaluator/⟨verify⟩/D-S2 等）**0 命中**。「cluster spec §4.3」符号表注沿 21 个 W1-W4 已交付章先例（非 W5 新引入，book-wide 约定，不计 W5 finding）。
- **rubric A 禁词**：「其实」1 处（S3-1）；其余 A1/A2/A4/A5 0 命中。
- **R2 逐条**：R2-1 节首设问/数值/元问题 ✓；R2-2 章脊口径表（9.1 多平台对比/9.2 池账脊+成本脊/9.3 recap 4.4/10.1 recap 3.4/10.2 三架构/10.3 对比章）✓；R2-3 公式后 300 字数字实例 ✓；R2-4 命题-证明骨架（9.1×3 / 9.2×2 / 9.3×1 / 10.1×2 / 10.2×2 / 10.3×1）✓；R2-5 路线句 ✓；R2-6 定义配例+反例 ✓；R2-7 口径注（双表禁跨混/三口径/四层恢复/t_boot 两层/全命中近似/Vera loaded vs all-busy/T_wire vs R 重叠）✓；R2-8 术语判断句 ✓；R2-9 关节词 ✓；R2-10/11 提点+坑注块引用 ✓；R2-12 总结表回指列全带 ✓。
- **练习**：6 章四档非递减（9.x/10.1 [10][20][30][40]；10.2/10.3 [10][20][30][30]）；≥1 [10]/[20]、≤1 [40] 带 (a)(b)(c)(d) 脚手架；每计算题校验锚；≥1 题证正文命题（9.1 练 2/4、9.2 练 2/4、9.3 练 3、10.1 练 3、10.2 练 3、10.3 练 3）✓。
- **ASCII 图**：每章 ≥1（9.1 边界层栈/9.2 温池流水线/9.3×2/10.1×5/10.2×3 wiring/10.3×2）✓。
- **篇幅**：官方口径全达标（§2.1）。

### 2.5 防御性安全边界（P9）× 结论

- 9.1/9.2/9.3 章首均有**防御性教学边界声明**（只讲边界构成/开销/选型/防御配置，不讲攻击与逃逸技术）。
- 官方逐字引用均防御性边界构成：gVisor 双内核「simultaneously exploit…do not share any code」（明标「防御性引用，只读边界构成」，读作「边界有几层、各层共享什么」）；「one system call away from host compromise」（原语组合残余风险陈述，隔离动机）；jailer「second line of defense in case the virtualization barrier is ever compromised」（不展开突破路径）；FC「more than once insecure」（唯一性税防御）。
- seccomp profile JSON / PSA label / RuntimeClass / SandboxTemplate yaml 均白名单/限制式防御配置，标「教学用，非生产配置」。
- Router SSRF 段只读校验规则（X-Sandbox-ID/IP literal/禁 169.254.169.254）+ AllowAll caveat，无攻击步骤；NetworkPolicy 禁 RFC1918/metadata 释为「防触达内网/防读云凭证」；selector spoofing 仅述防御（系统 label 保护）。
- 攻击 how-to 扫描（逃逸步骤/攻击步骤/exploit 代码/payload/绕过步骤/攻击 syscall 序列）：**仅命中防御性声明本身，无实质攻击内容**。
- **判定：合规，无 S2 违例**。

---

## 3. Writer concerns 复核（task-2/3/4 移交）

| concern | 复核结论 |
| --- | --- |
| 9.2 恢复账式 (3) 教学结构模型（825/7=117.9× 非官方披露） | **诚实标注合规**：式 (3) 明标「教学结构模型」，t_state/t_map/N_crit/t_fault 逐处教学参数，冷启动锚 125ms 官方 + init200/warm500 教学加项；四层口径表（FC 定性/SnapStart sub-second optimal/Vera 50ms warm sequential/agent-sandbox 92ms）分离官方数字，坑注禁裸归因 FC。evaluator fresh 核 SnapStart/Vera 逐字一致。无虚构归因。 |
| 9.2 新锚 aws-snapstart/e2b-vera-blog 待 refs 回写 | **属预期 pending**（ledger ruling writer 阶段不改 refs）；列 closeout gate，T6 须回写 F-1/F-2。 |
| 9.1 未引 Kata guest assets（F-4 移动靶） | **接受**：writer 避条件债（@main 移动靶 + 4.4.0 release pin 未核），brief 未要求；F-4 留 T6 条件补。非缺陷。 |
| 10.1 T_wire 与 R 重叠口径注 | **诚实合规**：§6 口径注明示「两者部分重叠……不可简单相加……精确合并留练习 4 讨论」，练习 2(c)/4 兑现。教学诚实非缺口。 |
| 10.2/10.3 教学假设（c_cpu4000/SLO 份额/四轴权重） | **全标注合规**：c_cpu=4000 明标教学（购置 12000 折旧 4 年 + 分摊）；prefill250/KV50 标「教学分配（inference 9.1 0.3s 份额内）」；四轴权重 (0.30,0.25,0.25,0.20) 标「权重与打分为教学口径」。evaluator 重算全 PASS。 |
| 9.3 对 9.1/9.2 大纲级 recap（节号待对齐） | **已对齐**：9.3 终文用「9.1 §5/§6」「9.2」章级 + 节级指针，与 9.1/9.2 定稿节号一致（三口径 §5/密度 §6/warm pool §3/恢复 §4），无悬空指针。 |

## 4. 处置建议

- **S2-1 / S2-2 必须修复**（fix round 1）：S2-1 改 10.2 L242 基准（1.0→0.4 或「翻倍」）；S2-2 改 9.1 L239 证明式扣 runc 基线或注忽略基线。两者均一行级，修后 scoped re-review。
- **S3-1..4 建议修**（可随 fix round 1）：其实→实际；命题 1(iii) 加 GPU 例外 scope；32 MiB 舍入注；resize 指针+措辞。
- **跨波 errata**：8.3 §6 L220 开场句（W4 已交付，证明体/总结表正确）→ W6 sweep 对齐证明体（spec §6.4，已多方互证）。
- **Closeout gate（T6）**：refs F-1..F-8 回写（aws-snapstart-docs/e2b-vera-blog 新立 + firecracker/kata/e2b/sandboxfusion 增补）+ 被引章节 forward/reverse 交叉核累加 + slurm-docs 页锚增补（可选）。
- 含 S2 章节（9.1/10.2）修复后 evaluator 复审该章。

**审查结论**：S1=0 / S2=2 / S3=4；强制重推导 209/209 PASS；recap 全合规无越界；防御性边界合规；事实核查无虚构。S2 修复 + closeout refs 回写后可放行 commit gate。