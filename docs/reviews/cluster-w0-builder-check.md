# cluster W0 spec builder-check 档案（2026-11-29）

fresh-context builder（AI infra 平台工程师 + 教材 builder 视角，不继承写作上下文，read-only，未派 subagent）核查 `docs/superpowers/specs/2026-11-29-cluster-dimension-design.md` 可规划性，对照 gpu spec / STYLE_GUIDE / R2 / 站点代码 / lint / 兄弟维已发布章。

## 验证全过
- Parts sum 35；波次 8+8+7+6+6=35；滚动断言 {8,2}/{16,4}/{23,6}/{29,8}/{35,10} + W6 203/49 正确。
- 依赖图无环、零边违反波次序；§6.3 覆盖全 6【重】章。
- §8 与站点代码逐条吻合（refsMin 地板抛错 / references 硬读无 try-catch / 缺 Part 跳过 / live=chapterCount>0 自动翻转 / DIMENSION_ORDER 已含 cluster / FORTHCOMING.cluster 可移除 / 三处 astro 硬读 / figure-kit dim-agnostic 无 W0 registry 工作）。
- lint/STYLE_GUIDE 泛化计划与文件结构吻合。
- 预盘点指针行号全部核实准确（gpu 11.1 L22/261/306、11.2 L21、11.3 L21/45/48/295/335、10.1 L13、10.2 L134/150、9.3 L13/204、inference 8.5 L162、5.3 L405）。
- DRF/gang 死锁/sandbox 开销/scale-to-zero break-even 确为兄弟维未交付。
- inference 8.4§4/§4.3、training 8.5§4/§5/§6、gpu 11.2§9 DCGM/11.1 供电/7.2 NUMA min/2.4 CRAQ seam 准确。

## 5 项 issue（controller 全权自决修复，用户 2026-11-29 委托，无转用户堆）
1. **HIGH — 8.2 flagship 命题已交付**：training 7.4 练习 3 [30] 已给「作业级 MTBF ≈ M_1/d」+ 16384→131072 八倍缩放校验。修复：§4.2/§6.3/§5 8.2 改 recap 练习 3 规模律（关系不重推），增量 = min-of-independent-exponentials 形式证明 + 相关故障/fault domain + goodput 分解。
2. **MEDIUM-HIGH — §4.3 跨 seam 符号冲突**：(a) 裸 u 撞 inference 8.5 u=quota（u_max=0.8）/9.1 u_P/u_D=时价；(b)「ρ 专归排队」撞 gpu 10.1 ρ=收敛比。修复：u_GPU（禁裸 u）、收敛比禁 ρ 写文字/r_sub、G vs 𝒢 翻译注、p_fail（gpu 11.3 p=per-flit 非作业故障）、混场章声明扩 2.3/5.2/7.1/8.3。
3. **MEDIUM — recap 源章号误**：straggler 不在 training 7.3（grep 空），实为 training 7.4 §6（L129-131）+ gpu 9.3 §7（L194）；MFU 定义 training 4.4 §5。修复：§4.2/§5 3.4/8.1 源章号纠正。
4. **MEDIUM-LOW — 依赖图 17 边非 18**：mermaid 实数 17，原误写 18（沿 inference）。修复：§5/§8/W0 计划计数改 17，mermaid canonical。
5. **LOW-MEDIUM — 4.2/4.3/3.3 行级 recap 边界**：inference 9.3 §4 命题 1（2r<s）/§5 staleness 阈值、training 8.5 §4 式 2 broadcast 下界/练习 2(c) sync-cost÷k、training 7.4 §4 staging 两段 δ 均已交付。修复：§6.3 抽查限平台编排增量，已交付行 recap-only；W2/W4 brief 逐行枚举。

## 关闭状态
5/5 自决修复执行（spec + W0 计划同步）；无转用户堆。研究依赖项显式 sequencing（research→附录→W0）。spec 交 W0 T1 四路对抗审查（flag 本 5 项防传播，四路核 4/5 干净落地 + issue2 传播残留 7.1 裸 u → 四路 D-S2-1/A-S2-2 补修）。