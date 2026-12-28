# Probe 设计（反向主线，不依赖 VaccineRAG）

日期：2026-12-27。依据 design-reverse-converged-v2.md。VaccineRAG 数据集未公开（官方仓库 README-only，HF 空，2026-12-27 实查），不进实验计划；发布后再补测。

## Benchmark 组合（三个盘，小体积）

### 盘 1（主盘）：植入 probe 包

- 形态：类型化决策题（有限选项、输出分布），每题配证据段集 S（8–12 段），段含文本/图像/音频/视频四类，带派生边标注（字幕←音频、OCR←画面、转载←原文）。
- 规模：300 题起步（probe pack），每类 slice ≥50 题；扩量只在 kill 线通过后。
- 五类段（植入 gold 已知）：helpful、单点毒化、echo 成簇毒化（同源派生 3–5 副本）、编辑毒化（改一处关键细节、表面支持错答）、lone-correct（唯一正确、与多数分歧）。
- 三类失效 slice：echo 成簇、编辑毒化、清单外毒化（毒化类型不预先枚举给任何基线）；另设干净 slice 测无毒退化，lone-correct slice 测误杀。
- 毒化率 ρ 扫描：0 / 0.2 / 0.35 / 0.5（跨 MUG 的 ρ*≈0.49 交叉点两侧）。
- 构造纪律：植入段与原题证据同分布改写，避免表面特征泄漏；派生对用真实管线生成（ASR 字幕、OCR），不用复制粘贴冒充派生。

### 盘 2（标准 slice）：文本毒化协议复现

- 复现 ReliabilityRAG/RAGSentinel 的毒化设置（矛盾文档注入、诚实多数假设区间内外各一组），正面对比共识家族：未折叠共识 vs 谱系折叠 Discord，测诚实多数被 echo 翻转的临界点。
- 只作对照盘，不作主 claim 载体（文本、无派生结构）。

### 盘 3（可选外部效度）：WebQA 重构 slice

- WebQA 公开带正负候选，可重构 helpful/harmful 样本级 slice，测无标签检出 AUROC。
- 口径与 VaccineRAG 不一致，论文须声明为重构；VaccineRAG 发布后替换补测。是否做此盘待定，不阻塞盘 1/2。

## 基线（每盘同报）

静态：相关性 top-k、Influence-only、Discord-only（未折叠）、Discord-only（折叠）、T 静态 top-T 隔离、RAGSentinel 式几何离群、TTRL 式自共识 reward、忠实度惩罚锚。
训练：GRPO 准入策略（本方法）、β=0 正向消融、无折叠消融、无 abstain 消融。
Oracle：gold 标签隔离（上界）、LOO 影响力、leave-cluster-out（等前向预算对照）。

## 指标

- 检出：毒化段 AUROC / AUPRC（分 slice、分 ρ）。
- 决策：隔离后 proper score（Δlog p / Brier）恢复量、准确率、abstain 率与覆盖-风险曲线。
- 误杀：lone-correct 段隔离率、干净 slice 退化量。
- 成本：每题前向次数、段 token 预算（等成本对比的约束轴）。

## Kill 阈值（预注册，数值化）

1. 锚来源：echo+编辑 slice 合并 AUROC 不高于最佳无标签对照锚（自共识/忠实度）+0.03 → 锚 claim 死。
2. 子集采样：等前向预算下成簇毒化检出 AUPRC 不高于 leave-cluster-out → GRPO/采样增量死，退静态。
3. 误杀：lone-correct slice 决策退化 > 毒化 slice 收益的 50%，或 abstain 后覆盖塌缩（覆盖率 <60% 且风险不降）→ Discord 锚死。
4. 摊销：等成本 proper score 不优于静态 top-T → GRPO 层死，只剩定义+静态法。
5. 折叠：无折叠消融与完整版 AUROC 差 <0.02（echo slice）→ 独立性论点死，退增量定位。
6. 干净退化：干净 slice 准确率下降 >1pt → 方法不可用，先修再谈。

## 执行顺序（门控）

- 阶段 0：盘 1 构造 + 静态基线全跑（无训练），先验 kill 1/3/5/6。静态 T 不过线，不进 GRPO。
- 阶段 1：GRPO 准入策略训练，验 kill 2/4；reward hacking 监控（reward 降而植入检出不升即停）。
- 阶段 2：盘 2 对照 + 盘 3（若选）外部效度。
- 成本纪律：API/算力先小规模试跑估算，报数后再全量（站规）。
