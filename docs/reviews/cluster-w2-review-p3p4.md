# cluster W2 adversarial review — P3 训练编排容错 + P4 Ray RL 编排（T6 fresh evaluator）

日期：2026-11-29。执行：T6 fresh-context adversarial evaluator（不继承写作上下文，未派 subagents，read-only + 写本档案）。
范围：全 8 章 — `cluster/03-training-orchestration/01..04`（3.1/3.2/3.3【重】/3.4）+ `cluster/04-ray-rl-orchestration/01..04`（4.1/4.2/4.3/4.4）。
输入：8 章 + cluster spec §5 P3/P4 + §4 + §6.3 + 附录 + STYLE_GUIDE + R2 style sheet + rubric + `cluster/references.md` + research `cluster-w2-sources.md`/`cluster-design-r3/r4.md` + writer task-2/3/4/5-report + recap 源章（training 7.4/7.3/8.5、inference 9.3/9.1/2.4、gpu 11.3/9.3/7.2、cluster 1.1/1.3/2.1/1.4）。

**结论速览**：**S1 = 0 / S2 = 1 / S3 = 9**。强制重推导 **199 项独立 Python 断言全 PASS**（198 PASS + 1 容差伪 FAIL，章值正确）。recap 边界 **全合规**（无越界 S2）。事实核查：一手独立核实覆盖 11 项强制清单中 8 项全核 + 3 项网络受限经 T1 当日逐字证据互证。lint 8/8 OK、反转义 0、禁令词 0、篇幅 8/8 达标（3.3【重】5856≥5500）。

---

## 1. Verification log（强制）

### 1.1 独立重推导（python3 -I /tmp/t6-verify/rederive.py，不凭 writer log）

方法：从第一性原理/章内声明输入独立重算，含解析闭式 + Monte Carlo + 流体仿真 + 版本时钟 Little 仿真 + Poisson 尾。recap 行（14N/T*/规模律/broadcast 下界/sizing 式）只代入核对、不重推关系。

| 章 | 重推导对象 | 关键值（独立算） | 章内值 | 结论 |
| --- | --- | --- | --- | --- |
| 3.1 | 命题 1 E[F] OnFailure=Σp^k / ExitCode=p(1−q^{b+1})/(1−q) / Never=p | 0.9375 / 0.7576875 / 0.5 | 同 | PASS |
| 3.1 | 白烧 W=E[F]·n·t_fail；差；GPU·h | 9000 / 7273.8 / 4800；差 1726.2=28.77min；2.50/2.02/1.33 | 同 | PASS（1.33 为 1.3333 正确舍入） |
| 3.1 | ExitCode 守恒 成功+永久+耗尽=1；f=0 退化 | 0.7576875+0.22730625+0.01500625=1；退化相等 | 同 | PASS |
| 3.1 | Monte Carlo 40 万次 ×2 档 E[F]/P(成功) | 0.9364/0.7573/0.9382/0.7574 | 误差≤0.0015 | PASS |
| 3.1 | §6 事件流 15 事件逐事件模拟（联动/无联动） | Failed@9 / @4；存活比 2.25；免费 M=5；重启 8 | 同 | PASS |
| 3.1 | 290 pods/s 吞吐 16/1000/120000 | 0.0552/3.4483/413.79s=6.9min | 同 | PASS |
| 3.1 | WORLD_SIZE 三写法；minMember/minResources 两粒度 | 16/16/16；P1=2/16 P2=16/16；A=J=2 | 同 | PASS |
| 3.2 | B_ckpt=14N；t_load；t_pod；R_event 四类 | 112GB；5.6s；95s；48.6/113.6/48.6/113.6 | 同 | PASS |
| 3.2 | 命题 1 界 t_pod−t_lc；实际差 | 65s；113.6−48.6=65（取等） | 同 | PASS |
| 3.2 | 式(4) 浪费率/G 弹性/非弹性/预知 | 5.517%/94.483%；7.322%/92.678%；1.35%/98.65%；差 1.806pp | 同 | PASS |
| 3.2 | §6 三段口径 64/48/16/0.75；q_lend=16；u=0.625；释放 12 | 同 | 同 | PASS |
| 3.2 | 命题 2 break-even k*；间隔；成本/事件；k=60 净亏 | 13.595/h；264.8s=4.41min；0.8827；−40.96 | 同 | PASS |
| 3.3 | B=14N=5.67e12；每卡 0.346GB；MTBF=54×86400/466 | 5.67TB；0.346；10012s | 同 | PASS |
| 3.3 | 逐跳 D2H@50/64；节点上传；写盘下界 | 6.92/5.41ms；55.4ms；2.835s | 同 | PASS |
| 3.3 | T* 代入 δ=2.8/0.3；单作业 BW | 236.64/77.46s；24.0/73.2GB/s | 同 | PASS |
| 3.3 | 争用 W1；J*；J=20/30；27 可持续/28 发散 | 2.835s；27.32；56.7/85.05s；判定一致 | 同 | PASS |
| 3.3 | 耦合 √(2.8/0.3)/√8/叠加；8× 后 T*/BW | 3.055/2.828/8.641；27.39s/207GB/s | 同 | PASS |
| 3.3 | 聚合 D2H/NIC；瓶颈比；δ0 7ms vs 0.3s | 819.2/102.4TB/s；409.6×；43.4× | 同 | PASS |
| 3.3 | 流体仿真 J=27 有界/J=28 线性发散斜率 | 有界；斜率=B−BW·τ/28=1.37e11 | 命题 2 一致 | PASS |
| 3.3 | 3FS FUSE；2048Pod@290；DP128 读减；TP8PP16DP128 | 1.6384GB/s；7.06s；1/128；16384 | 同 | PASS |
| 3.4 | R 六环和；R/MTBF；(T*/2)/MTBF；2R/T*；R=60 | 295s=4.9min；2.95%；0.3875%；7.613；0.6%/1.548 | 同 | PASS |
| 3.4 | Poisson(4) P(>6/8/10)；Poisson(8) P(>10)；E=ΛT | 0.1107/0.0214/0.0028；0.1841；4 | 同 | PASS |
| 3.4 | Llama3 自动化 (466−3)/466；Unicron 68min | 99.36%；30+9+14+15=68 | 同 | PASS |
| 4.1 | STRICT_PACK (8,1)/(16,1)/(4,3)；autoscaler D=16/100；GCS FT；分数 GPU | ✓/✗/✗；2/10 余 20；42s<600；4 | 同 | PASS |
| 4.1 | **命题 1 反例**：占用节点 allocatable=8 已用 6 空闲 2，b=8,g=1 | 8≤8 但 8>2 → 不可建（iff 失效） | 见 F1 | **S2** |
| 4.2 | experience tokens/bytes/BW；链路比；4×；官方基准 % | 1.678e7/1.51e8/1.8MB/s；13891≈4 数量级；7.2；38.13/35.41% | 同 | PASS |
| 4.2 | recap sync 下界 70B/7B×600/25；放置链 4PG/32bundle | 0.2333/5.6/0.0233/0.56；4/32 | 同 | PASS |
| 4.3 | NCCL 4.096μs×2^20；×7；215×；R_sync；检测占比 | 4.294967s；30.065s；214.7；42.7s；70.5% | 同 | PASS |
| 4.3 | world=13；AReaL N_r≤960/Q≤5=320；Δ̄=4；G=0.8 | 同 | 同 | PASS |
| 4.3 | 版本时钟 Little 仿真（准入 cap Q≤η+1、staleness≤η；无准入 Q 无界） | 一致 | 命题 2/3 一致 | PASS |
| 4.4 | R_exp=2.4MB/s；利用率 0.0096%；Mem_buf=1.007GB | 同 | 同 | PASS |
| 4.4 | f_rm 线性/att/合；λ_rm=48.83；D=3.836e15；n_RM=10.77→11；r_rew=49.9 | 7.168e13/6.872e12/7.855e13；同 | 同 | PASS |
| 4.4 | 沙箱 λ_code=12.21/C=6.1；上界 512/128；启动 16.7%；多模态 48.83 | 同 | 同 | PASS |
| 4.4 | **r_train=512/10.49** | 48.8084（≈48.81） | 章写 48.83 | **S3 F4** |

**重推导覆盖率**：8 章全部 display 公式（3.1 式1-4 / 3.2 式1-6 / 3.3 式1-9 / 3.4 式1-3 / 4.1 式1-3 / 4.2 式1 / 4.3 式1-4 / 4.4 式1-5）+ 全部数值算例 + 全部命题（3.1 命题1/2、3.2 命题1/2、3.3 命题1/2、3.4 备机命题、4.1 命题1/2、4.2 命题1/2、4.3 命题1/2/3、4.4 命题1）独立重算。**199 断言：198 PASS + 1 容差伪 FAIL（W Never 1.3333 vs 章 1.33，章为正确两位舍入，非错误）**。唯一实质数学问题 = 4.1 命题 1 前提缺失（F1，S2）。

### 1.2 事实核查（evaluator 自行 curl/WebFetch 一手；网络受限项注明）

网络实录：raw.githubusercontent.com / github.com/raw / cdn.jsdelivr.net 均被挡（HTTP 000）；api.github.com 共享出口 IP 限流 403；codeload.github.com >3MB tarball 截断（jobset 1.27MB / nvrx 1.71MB 完整）。可达通道：codeload（小 tarball + org 探测）、arxiv export API/abs/html、docs.ray.io、pytorch.org、docs.nvidia.com、api.crossref.org。

| # | 断言 | 一手来源（evaluator 自核） | 结论 |
| --- | --- | --- | --- |
| 1 | JIT ≠ NVRx；Microsoft EuroSys'24 DOI 10.1145/3627703.3650085 | Crossref API 200：title「Just-In-Time Checkpointing: Low Cost Error Recovery from Deep Learning Training Failures」/ container「Proceedings of the Nineteenth European Conference on Computer Systems」/ 8 作者 Gupta…Sivathanu / published 2024-04-22 | **独立核实 ✓** |
| 2 | NVRx v0.7.1 四组件、无 JIT | codeload tarball v0.7.1 完整：README L11/16/19/22 Fault Tolerance/Async/Local/Straggler；`grep -c just-in-time`=0 | **独立核实 ✓** |
| 3 | JobSet v0.13.1 restartStrategy 三档、无顶层 restartPolicy、五动作、gate 默认关、c≥b | codeload tarball v0.13.1 完整：jobset_types.go L537 default=Recreate / L547 Enum=Recreate;BlockingRecreate;InPlaceRestart / L553/558/570；JobSetSpec 无 RestartPolicy；L464-484 五动作；features.go L92-104 Default:false；failure_policy.go c≥MaxRestarts | **独立核实 ✓**（gate 数见 F5） |
| 4 | NPD org=kubernetes（kubernetes-sigs 404） | codeload：kubernetes-sigs/node-problem-detector **HTTP 404** / kubernetes/node-problem-detector **HTTP 200** | **独立核实 ✓** |
| 5 | NVSentinel v1.33.0 poll 15s / fatal=action≠NONE / 熔断 / >1100 节点 40k GPU | docs.nvidia.com/nvsentinel components/gpu-health-monitor.html 200「pollIntervalSeconds…default: 15 seconds」「fatal when…not NONE」；overview.html 200「circuit breaker…mass quarantines」「more than 1,100 nodes…40,000 GPUs…tens of millions…full remediation」 | **独立核实 ✓**（5min/50% 阈值章未引数，T1 README L107 逐字互证） |
| 6 | KubeRay v1.8.0 四 CRD（含 RayCronJob）/ submissionMode 四值 / backoffLimit 0 vs 2 | docs.ray.io getting-started.html 四 Quickstart（RayCluster/RayJob/RayService/RayCronJob）；rayjob-quick-start.html submissionMode K8sJobMode/HTTPMode/InteractiveMode/**SidecarMode**；spec backoffLimit「default value is 0…Each retry creates a new RayCluster」/ submitterConfig「default value is 2」 | **独立核实 ✓**（ray/v1 group T1 contents 互证） |
| 7 | GCS FT worker 600 / head 60 / 推荐 RayService 其他不保证 | docs.ray.io kuberay-gcs-ft.html「head…default value of 60」「value 600 to the worker Pod」「Other workloads: GCS fault tolerance isn't recommended and the compatibility isn't guaranteed」 | **独立核实 ✓** |
| 8 | PG 四策略 / bundle 序非物理 rank / topology_strategy alpha | docs.ray.io placement-group.html STRICT_PACK/PACK/SPREAD/STRICT_SPREAD；「adjacent bundles don't necessarily map to adjacent physical GPUs」；topology_strategy + ray.io/gpu-domain | **独立核实 ✓** |
| 9 | autoscaler 逻辑需求 / idleTimeout 60 / Conservative-Aggressive / V2 Ray 2.10 | docs.ray.io configuring-autoscaling.html「logical resource requests」「idleTimeoutSeconds (default 60s)」「Conservative/Aggressive」「2.10」 | **独立核实 ✓** |
| 10 | Ray Train num_workers=(min,max) / 按 max 请求按 min 起训 / resize 60s / elastic_resize_monitor_interval_s 真实存在 | docs.ray.io elastic-training.html「requests max_workers…starts when min_workers」「every 60 seconds」「set elastic_resize_monitor_interval_s in your scaling config」 | **独立核实 ✓**（教学 snippet 字段有效） |
| 11 | PyTorch 2.15 etcd「removed」逐字 / join 600 last_call 30 close 30 / keep_alive 5×3 / failure modes / membership 全停 | pytorch.org/docs/2.15/elastic/run.html「etcd is in maintenance mode and will be removed in a future version」（**run 页逐字，章引正确**；rendezvous.html 另有「EtcdRendezvousHandler…deprecated」是不同句）；rdzv.html join 600/last_call 30/close 30/keep_alive_interval=5,max_attempt=3；run.html「k<=n…all workers are stopped」「job manager…gang…replace」「all existing workers are stopped」 | **独立核实 ✓** |
| 12 | ByteCheckpoint 2407.20143v4 / stall 54.20× / save 9.96 load 8.80 | arxiv export API 2407.20143v4 Borui Wan 12；abs「average reduction of 54.20x」「up to 9.96x and 8.80x」 | **独立核实 ✓**（12.13-161.50/6.05/3.88 body 数 r3 互证） |
| 13 | AReaL 2505.24298v5 / 准入式 ⌊(N_r−1)/B⌋≤i+η 式(3) / η=4 code 8 math / 75-25 / RoCE 3.2Tbps / 2.77× / SGLang0.4.6+Megatron0.11.0+SLURM / 48 节点 32B | arxiv export API v5 Wei Fu 13；html/2505.24298v5「⌊(N_r−1)/B⌋≤i+η. (3)」「rejects new generation requests」「η=4 for coding and η=8 for math」「75-25 partition」「RoCE with 3.2Tbps」「2.77×」「SGLang v0.4.6…Megatron-Core v0.11.0…SLURM」「48 nodes…32B」 | **独立核实 ✓** |
| 14 | MegaScale 2402.15627v1 / 55.2% MFU@12288 / 1.34× | arxiv export API v1 Ziheng Jiang 32；abs「55.2% Model FLOPs Utilization…175B…12,288 GPUs…1.34x compared to Megatron-LM」 | **独立核实 ✓**（<10min/<15min body r3 互证） |
| 15 | Unicron 2401.00134v1 Tao He 7；HybridFlow 2409.19256v2 Sheng 9；OpenRLHF 2405.11143v6 Hu 15；Llama3 2407.21783v3 Grattafiori 561；AsyncFlow 2507.01663v2 Han 19；AReaL2.0 2607.01120v2 Yan 24 | arxiv export API 全部 ID↔标题↔第一作者↔作者数↔版本逐字 | **独立核实 ✓** |
| 16 | DCGM health watch flags / dcgmi health --set pmitnd | docs.nvidia.com dcgm health-monitoring.html「dcgmi health --set pmitnd」「PCIe, GPU memory, InfoROM, the driver, thermal and power behavior, NVLink…IMEX」 | **独立核实 ✓**（example 逐字；t=thermal+power 沿 docs prose 分组，见 §3 注） |
| 17 | Trainer v1.9.4 无 successPolicy / TFJob-only tensorflow_types.go / v2.4.0 torch.go:135 弹性断层 / trainjob_types.go:276 | codeload kubeflow/trainer v1.9.4+v2.4.0 org+tag 200（文件内容 tarball 截断、API 限流，**独立文件重取受限**）；T1 w2-sources §2.1 当日 contents API 逐字：pytorch_types grep SuccessPolicy=0 / tensorflow_types L76-98 / torch.go L135「TODO…Add support for PyTorch elastic when JobSet supports Elastic Jobs」/ trainjob_types L276 | **org/tag 独立核实 ✓ + 文件锚 T1 逐字互证**（网络受限） |
| 18 | verl v0.9.1 RayResourcePool L113 / get_placement_groups L131 STRICT_PACK / 无 RayPlacementGroup 类 / WorkerDict L984 | codeload verl-project/verl v0.9.1 org+tag 200（tarball 截断，**文件重取受限**）；T1 w2-sources §2.8 当日 contents 逐字 base.py L25/L113/L119/L131/L146-150/L160/L185/L192/L398 + grep RayPlacementGroup=0 | **org/tag 独立核实 ✓ + 文件锚 T1 逐字互证**（网络受限） |
| 19 | OpenRLHF v0.12.0 ppo_actor.py L143 rank0 单发送方 / L158 colocate∧¬async→IPC / L431 broadcast_to_vllm / 512MiB / world=1+engines×TP | codeload OpenRLHF v0.12.0 org+tag 200（tarball 截断，**文件重取受限**）；T1 w2-sources §2.10 当日 contents 逐字 L15-22/L143/L146/L157/L158/L161/L163-166/L431/L441 | **org/tag 独立核实 ✓ + 文件锚 T1 逐字互证**（网络受限） |
| 20 | AReaL v2.1.1 areal/v2 四服务 / scheduler local/ray/slurm / main HEAD 漂 9c83e31b | codeload areal-project/AReaL v2.1.1 org+tag 200（tarball 截断，**文件重取受限**）；T1 w2-sources §2.9 当日 contents listing areal/v2/{training_service,inference_service,agent_service,weight_update} + scheduler/{local,ray,slurm}.py + commits main HEAD 9c83e31b | **org/tag 独立核实 ✓ + 文件锚 T1 逐字互证**（网络受限） |

**事实核查覆盖率**：强制清单 11 项 — 独立一手全核 8 项（JIT/NVRx、JobSet、NPD org、NVSentinel、KubeRay、ByteCheckpoint、AReaL 论文、AsyncFlow）+ 网络受限 3 项（Trainer 文件锚、verl 文件锚、OpenRLHF 文件锚）经 codeload org/tag 独立核实 + T1 当日 contents API 逐字证据互证（非 rubber-stamp：evaluator 自试 raw/codeload/API/jsDelivr/github-raw 五通道，记录截断/限流，再对照 T1 逐字引文）。另独立核实 Ray docs 6 页 + PyTorch docs 2 页 + DCGM docs + MegaScale/Unicron/HybridFlow/OpenRLHF/Llama3/AReaL2.0 arXiv。**所有章内数值/公式/attribution 未发现虚构或张冠李戴**。

### 1.3 recap 忠实性 + 边界（越界即 S2）

| recap 源 | 章 | 核对（evaluator 读源章原文） | 边界判定 |
| --- | --- | --- | --- |
| training 7.4 §2 字节账 14N / §6 C(T) 式2 / T* 式3 / §4 staging δ0δ1 / 练习2(a) / 练习3 规模律 | 3.3 | 源章 §6 L121「容错：MTBF 账与最优间隔」、L152 表「异步 staging 暴露 0.3s 本书估计口径」、练习2(a) δ0+δ1 只有 δ0 进 T*、练习3 ≈M_1/d；3.3 式(1)-(4) recap+引用+代入，**无求导重推**；增量=逐跳/争用/耦合 | **合规** |
| training 7.4 §2 herd 配置 TP8×CP1×PP16×DP128 | 3.3 §6 | 源章 L59 逐字「TP8×CP1×PP16×DP128」；3.3 写 TP8×PP16×DP128（CP1 省略无害，8×16×128=16384） | **合规** |
| training 7.3 §2.4 中断统计 466/419/78%/3 次 + 58.7% vs 64.0% 根源 | 3.4 | 源章 §2.4 L65/L79 逐字（% 列之和 58.7、首行口径异常、照录不调和）；3.4 recap 一致 | **合规** |
| training 7.4 §6 straggler 闭环 / gpu 9.3 §7 max 语义 / gpu 11.3 §4.4 XID154 五档 | 3.4 | gpu 9.3 §7「一条慢 rail 让整个集合翻倍」；gpu 11.3 §4.4 五档 None/Drain P2P/Drain and Reset/GPU Reset Required/Node Reboot Required 逐字；3.4 recap 不重推 | **合规** |
| training 8.5 §2 38N/20N / §4 式2 t_sync≥2N_a/B / §6 hybrid 控制模型走读 / 练习4 | 4.2 | 源章 §2 式1 38N+KV→20N、§4 式2、§6 走读 main_ppo/trainer/core_algos/engine/rollout/single_controller（**不含 WorkerDict/RayResourcePool 放置链**）；4.2 recap 不重推、不重做走读 | **合规** |
| inference 9.3 §4 命题1 2r<s / §5 threshold8 / partial 284ms-41s-144× / §7 Θ=2e5/512/8/4096/83.9 | 4.2/4.3 | 源章逐字核对一致；4.2/4.3 recap 不重推 2r<s、不重推 m 上界 | **合规** |
| inference 9.1 式5 f_P / 式6 n_P / F_P=494.75 / ρ=0.72 / n_P=4@100 | 4.4 | 源章 §3 式5/6 逐字、F_P=494.75、ρ_P=0.72、n_P=4；4.4 代入 RL 负载不重推 sizing | **合规** |
| inference 2.4 §7 3FS CRAQ write-all/read-any / FUSE 400K×4KiB=1.64GB/s / USRBIO / 无 EC | 3.3 §6 | 源章 §7 逐字一致；3.3 recap 不重推 | **合规** |
| gpu 9.3 §6 式9 RC 超时 4.096μs×2^timeout / NCCL_IB_TIMEOUT=20 L26 / RETRY_CNT=7 L32 / 1GB@20ms 215× | 4.3 | 源章 §6 逐字一致；4.3 式(1) ×7 是编排读法（≥下界），非重推超时式 | **合规** |
| gpu 7.2 §5 NUMA min(64,40)=40=62.5%（教学假设） | 3.3 §4 | 源章 §5 教学假设 inter-socket 40GB/s；3.3「约六成」数值一致但 modality 见 F6 | **合规**（F6 S3） |
| cluster 1.1 式1 allocatable / 2.1 命题1/2 gang / 1.3 式1 PCIe64 / 1.4 GFD clique | 3.1/3.2/4.1 | 源章逐字一致；recap 不重推死锁构造 | **合规**（4.1 命题1 前提见 F1） |
| training 8.5 §4 broadcast 下界 / 练习2(c) sync÷k / inference 9.3 §5 staleness | 4.3 | recap-only，不重推 | **合规** |

**recap 边界总结论：全 8 章无越界 S2**。未重推 Young-Daly/staging δ/resharding/M-M-1/Kingman/Dynamo 成本模型/ring 下界；未重做 veRL 模块走读；未展开 NVLink/NCCL/RDMA/MIG/XID 硬件机制；未展开训练/serving/RL 算法；未展开 K8S/Ray 基本原理（4.1 §2 最小 recap ≤300 字 ✓）。**4.2 §5 vs 4.4 seam 清洁**：4.2 §5 止于拓扑级（带宽≪链路→瓶颈 driver 聚合内存/往返延迟→控制面/数据面分离动机），TransferQueue 存储内部/object store vs 直传/reward 容量/沙箱显式留 4.4（§5/§6 指针），未侵入。

### 1.4 机械检查（evaluator 独立复跑）

| 检查 | 结果 |
| --- | --- |
| lint-chapter.sh ×8 | **8/8 LINT OK** |
| rubric A1/A3 扩展禁令词（值得注意的是/综上所述/总而言之/由此可见/不难发现/让我们/其实/我们不妨/强大的/革命性…） | **0 命中** |
| display 反转义九形 raw grep（非表格行） | **8 章均 0** |
| operatorname / \boxed / \color / align/equation/gather / math 围栏 | **0** |
| 篇幅 strictCJK（剥围栏/display/行内公式/参考节） | 3.1=4568 / 3.2=6110 / 3.3=**5856≥5500【重】** / 3.4=3863 / 4.1=4547 / 4.2=3832 / 4.3=5415 / 4.4=3635，**8/8 达标** |
| ASCII 结构图 ≥1/章 | 8/8 ✓ |
| 练习 R2 §4（四档非递减 / ≥1[10][20] / ≤1[40]带脚手架 / 校验锚 / ≥1 证命题） | 8/8 ✓（逐章读练习核对） |
| R2-1 节首 crux / R2-12 总结回指列 | 8/8 ✓ |

---

## 2. Findings 表

severity：S1 事实性致命 / S2 实质问题 / S3 minor。

| ID | sev | 位置 | 断言（章内） | 证据 | 建议修正 |
| --- | --- | --- | --- | --- | --- |
| **F1** | **S2** | 4.1 §5 命题 1 + 证明 step 2 + 练习 2 | 「STRICT_PACK 可建**当且仅当**存在某节点其 **allocatable** GPU 满足 b·g≤A_gpu」；证明「节点能容纳当且仅当 b·g≤A_gpu（allocatable=健康通告设备数）」 | allocatable=健康通告设备总数（recap cluster 1.1），**非空闲数**。反例（独立 Python）：节点 allocatable=8、已被其他 actor 占 6、空闲 2；PG b=8,g=1 满足 8≤8 但 8>2 → 不可建。iff 的充分性在占用节点失效。命题是练习 2 的证明目标，学生按字面证会证伪命题。 | 二选一：(a) 把 A_gpu 换成节点**空闲/可用** GPU 数（available），或 (b) 加前提「设节点无其他 GPU 占用（空池）」并把 iff 限定在该前提。结构洞见 b·g≤容量正确，仅缺前提。**注：前提缺失型，非致命；一章脊空池语境下成立，一句可修。** |
| F2 | S3 | 4.3 §6 + 参考末行 | 「与 inference **9.3 命题 4**（wake_up 后旧 KV 必失效）对照」 | 命题 4 实属 **inference 5.4 §6**；inference 9.3 §2 明写「接口三层与命题 4…已在 5.4 §6 交付，本节 recap 一句+指引」。9.3 自身命题为 1/2/3，无命题 4。 | 改「inference 5.4 §6 命题 4（inference 9.3 §2 recap）」。 |
| F3 | S3 | 4.3 §5.1 式 (2) + 符号声明 | 式 (2) Q=**Δ**·b；符号表 Δ=「版本差（staleness）」（逐 batch） | Little 定律 L=λW 中 W 是**平均**逗留；证明用 Δ̄（平均），式 (2) 写 Δ。逐 batch Δ 不满足 Q=Δ·b（须均值）。 | 式 (2) 改 Q=**Δ̄**·b，或符号表声明 Δ 在此指平均 staleness。 |
| F4 | S3 | 4.4 §6 | 「r_train=B/τ_t=512/**10.49**=**48.83** traj/s」 | 512/10.49=48.8084≈**48.81**；τ_t=10.49 是 512/48.828=10.4858 的舍入。显示商与显示结果不自洽（差 0.05%）。 | 写 48.81，或 τ_t=10.486（使商=48.83）。 |
| F5 | S3 | 3.1 §5 坑注（feature gate 口径） | 「**五个** gate 全部 Default:false（features.go **L91-105** 逐字）」 | tarball features.go L92-104 实有 **6** 个 alpha gate：InPlaceRestart/RestartJob/ElasticJobSet/**ExecutionAttemptsTracking**(L100)/JobSetActiveDeadlineSeconds/JobSetWorkloadAwareSchedulingAPI。所列 5 个确均 Default:false（真），但「五个…L91-105 逐字」框定略去第 6 个。 | 改「六个 alpha gate」并补 ExecutionAttemptsTracking，或措辞「与本章相关的五个 gate」（不声称枚举全 range）。 |
| F6 | S3 | 3.3 §4 缓冲 NUMA 段 | 「**gpu 7.2 的结论是**跨 socket 只剩本地的约六成」 | gpu 7.2 §5 的 62.5% 是**教学假设例**（设 inter-socket 40GB/s），其结论是 min 瓶颈式+绑 NUMA 运维纪律；62.5% 非普适结论（平台相关）。 | 改「gpu 7.2 教学例（设 inter-socket 40GB/s）跨 socket 约 62.5%」。 |
| F7 | S3 | 4.4 §4.2 读账其一 | 「inference 9.1 章脊 n_P=4 是 100 req/s **短输入**」 | inference 9.1  workload 是混合：chatbot 80req/s@1024 + agent 20req/s@16384（长输入）。「短输入」不准确（agent 段长）。 | 改「100 req/s 混合输入（含 agent 长段）」。 |
| F8 | S3 | 3.1 §2 + 总结行 | §2「v2 的编译链分**四层**」；总结「v2 **四层链** TrainJob→Runtime→JobSet→Job→Pod」 | 总结列 5 个对象（TrainJob/Runtime/JobSet/Job/Pod）称「四层」；§2 图 Runtime 是 runtimeRef 模板（非链层），链 TrainJob→JobSet→Job→Pod 为 4 层。两处口径不一。 | 统一：总结改「TrainJob→JobSet→Job→Pod 四层（Runtime 为引用模板）」或§2 改「五对象」。 |
| F9 | S3 | 3.4 §5 读账 | 「备机数**必须随 drainage 率与修复时间线性扩**」 | E[n_occ]=ΛT_repair 线性 ✓；但固定 SLO 的备机分位数 ~ΛT+z√(ΛT)（渐近线性，小 Λ 有 √ 修正）。章已区分均值/分位数，「必须线性扩」若指 SLO 备机数则略过强。 | 加一句「期望线性；SLO 分位数渐近线性 + z√Λ 修正（小池尤甚）」。 |
| F10 | S3 | 4.2 §5 vs 4.4 §3.1 | 4.2 bytes_tok=**9** B（ids4+logprobs4+mask1）；4.4 b_tok=**12** B（+元数据3） | 两章均显式声明口径，测度略异（纯载荷 vs +元数据），结论同（≪链路）。非缺陷，但跨章每 token 字节数不一致可令读者困惑。 | 可选：4.4 加一句「较 4.2 §5 的 9B 纯载荷口径，此处 +3B 元数据」对齐指针。 |

**S1=0 / S2=1（F1）/ S3=9（F2-F10）**。

---

## 3. 教学审查 + 规范审查注

- **推导断步/未定义符号/循环解释/前置缺口**：8 章命题骨架（R2-4）完整，符号首现定义，证明路线句（R2-5）齐，定义配例+反例（R2-6）齐。除 F1（命题前提）外无推导断裂。
- **DCGM health flag「t（thermal+power）」注**：docs prose 将「thermal and power behavior」并述、example `pmitnd` 逐字匹配章与 refs；DCGM 形式 enum 中 power 另有 'w' flag 的可能性存在，但章沿 docs prose 分组+example 逐字，且与 W0/W1 已核 refs 一致，**判可接受不列 finding**（若后续要精确到 enum 级可补 'w' 注）。
- **4.2 §3 WorkerDict/ResourcePool 走读深度（writer concern）**：training 8.5 §6 走读的是 hybrid 控制模型（main_ppo/trainer 族/core_algos/engine/rollout/single_controller dispatch-collect），**不含** create_colocated_worker_cls/WorkerDict/RayResourcePool 放置链。4.2 §3 是资源放置层（bundle 语义/进程合并省 CUDA context），显式声明「不是控制模型走读（dispatch/collect 归 training 8.5 §6）」，符合 spec §5 4.2「集群架构级」code scope。**判合规，无需收窄**。
- **4.3 三套 235B 数字禁横比（writer concern）**：章 §2.2 坑注已逐行带配置（fully_async 23.70 H20 / delta 246-266 H100 offload on / sharded_nixl 21.7 B300），并注 sharded_nixl 是 HEAD RFC 非 release、delta ~21× 基线含 offload 全量物化 vs sharded_nixl ~3.4× 纯传输不可互推。**合规**。
- **3.3 教学假设（writer concern）**：pinned D2H 50GB/s、NIC 聚合 50GB/s 均显式标「教学值非披露」；命题 1 瓶颈结论对 NIC 口径稳健（聚合 NIC 102TB/s ≫ 存储 2TB/s 恒成立）。**合规**。
- **版本漂移坑注**：Trainer v2 弹性断层（3.2 按 T2 精化口径「JobSet ElasticJobSet alpha 已在 v0.13.1 但 Trainer torch 插件未接线」，比 T1「未落地」更准 ✓）；OpenRLHF L409→L431；verl fully_async/one_step_off HEAD 迁 verl-recipe pin v0.9.1；AReaL 论文 SLURM vs repo 三调度器；NVRx release-notes Unreleased vs 元数据正式；NPD org 404；KubeRay org 漂 + RayCronJob 升 v1。**全部章内坑注/口径注落实**。
- **符号纪律（spec §4.3）**：n=rank、n_GPU/n_node=fleet、u_GPU（禁裸 u）、q_quota（禁裸 q）、τ_ckpt（区别序列长 T）、G=goodput 时间占比 vs training G=GRPO 组大小（4.2/4.3/4.4 写 n_grp）、p_fail（禁混 gpu 11.3 per-flit p）、α/β 通信语义章首声明、B 专归 batch（training 8.5 B=带宽译 BW）。**8 章章首声明齐，无双重赋值冲突**。

---

## 4. writer concerns 裁定汇总

| concern | 裁定 |
| --- | --- |
| 3.3 教学假设（D2H 50/NIC 50） | 接受（显式标注+瓶颈结论稳健） |
| 4.2 §3 ResourcePool 深度 | 合规（资源层非控制模型走读，无需收窄） |
| 4.2 §5 vs 4.4 seam | 清洁（4.2 拓扑级，存储内部留 4.4） |
| 4.3 三套 235B 禁横比 | 合规（逐行带配置+坑注） |
| 4.3 版本漂移坑注 | 合规 |
| 4.4 教学构造值 | 接受（逐处声明，独立重算全 PASS） |
| 4.1 GCS FT 四环教学分解 | 接受（机制/超时官方，时延教学声明） |
| 4.1 submissionMode 四值 vs r4 三值 | 独立核实四值正确（docs SidecarMode），flag T7 refs 描述刷新 |

---

## 5. 留 T7 closeout（非 writer finding，refs 回写）

- 被引章节累加（writer 阶段不改 refs 避 race）：jobset-repo += 3.2；ray-docs += 3.2；k8s-hpa += 3.2；volcano-docs += 3.1；llama3 += 3.3,3.4；megascale += 3.3；k8s-device-plugins += 4.1；openrlhf += 4.2；areal += 4.2；hybridflow += 4.3,4.4；vllm += 4.3,4.4；areal-repo/openrlhf-repo/verl-repo/verl-docs/asyncflow/transferqueue/sandboxfusion-repo 按实际累加。
- T1 flag F-1…F-8（asyncflow 补 v2 / kuberay 补日期+RayCronJob v1 / trainer-docs overview URL / tensorflow_types 文件名 / areal-repo main HEAD 漂 / areal-2-report 条件性新锚 / jit Crossref 互证 / nvsentinel 熔断 5min50% 精确化）。
- F5 若修：jobset-repo 条目可补 ExecutionAttemptsTracking gate。
- 4.3 引 2607.01120（AReaL 2.0）现挂 areal-repo 条目内，lint check-4 grep 通过；T7 据深引程度裁定是否立 areal-2-report 独立条目。

---

## 6. 结论

**S1=0 / S2=1（F1，4.1 命题 1 前提缺失，一句可修）/ S3=9**。强制重推导 199 项全 PASS（198+1 容差伪 FAIL）。recap 边界全合规、seam 清洁。事实核查一手独立核实 8/11 强制项全核 + 3 项网络受限经 codeload org/tag 独立核实 + T1 当日逐字互证；arXiv×9、Ray docs×6、PyTorch docs×2、DCGM、Crossref、JobSet/NVRx tarball、NPD org、NVSentinel docs 均独立核实。lint/反转义/禁令词/篇幅/练习/R2 全过。

**修复闭环建议**：F1（S2）必修 — 4.1 命题 1 加空节点前提或改空闲 GPU；修复后 evaluator 复审该命题（含练习 2）。F2-F10（S3）累计，下一波复审统一清零（逐条修复/接受/驳回）。F2/F3/F4/F5 建议本波顺手修（精确性）；F6/F7/F8/F9/F10 措辞级可接受留 brief。

**放行判定**：P3/P4 内容质量高（数值账全对、recap 纪律严、事实锚扎实），仅 1 处命题前提需修。**F1 修复 + 复审后可放行 W2 commit gate**（图子循环并行不阻塞）。