# Trimodal 毒害度隔离：研究方案 v4（避坑完善版）

> 日期：2026-12-28 | 基于 `design-trimodal-v3.md` 修订  
> 核心定位：无 gold 时不定义「什么证据有用」，只定义「什么证据有害」——有害是关系型的，可由独立见证间的有效分歧自动检出；消费者为 trimodal（文本+图像+视频）typed-decision 模型，不宣称 omnimodal。

> [!IMPORTANT]
> **相对 v3 的 6 项关键防坑修订**
> 1. **双门控有效共识 Discord**：引入段自身表态强度 $\alpha_d$ 与留一簇有效共识门控 $g_{-c(d)}$，从数学上杜绝“大量中立背景段稀释共识→误杀关键 helpful 段 / 互补前提段”。
> 2. **模态平衡毒化配额 + 防捷径基线**：强制 40%–50% 毒化含视觉源/视觉段，阻断“扔文本留视频”的模态 Shortcut；主盘 echo 簇毒显式覆盖跨模态派生。
> 3. **GRPO 推理特征与成本解耦**：明确阶段 1 轻量策略网络 $\pi_\theta$ 的两条可实现架构（首选“单次全集前向抽 UniJev 内部跨段表征 + 折叠图”，将推理成本压至 2 次前向，解决成本悖论）。
> 4. **严格按视频 ID 切分数据池**：校准（50 题）/ 评测（300 题）/ GRPO 独立训练（800–1200 题，阶段 0 过线后再构）三池零视频重叠，避免 300 题硬切导致 RL 过拟合。
> 5. **毒化率双口径 + 多源互掩子切片**：同时报告原始段毒化率 $\rho_{\text{raw}}$ 与折叠簇毒化率 $\rho_{\text{cluster}}$；新增多独立毒源子切片，确保 Kill 2 真正可检验。
> 6. **增设阶段 -1（模型与接口极速冒烟门控）**：在造 300 题前，先用 10–20 题验证 UniJev-9B 多段承载能力、分布形态与公式防误杀效果。

---

## 1. 动机与科学问题

- **动机**：证据效用的正向定义在无 gold 时全部依赖替代锚（相关性、忠实度、熵、judge、rubric），且每个锚都在毒化/echo 下失效：忠实于毒证据、熵被 echo 压低、自共识强化错误。Trimodal 证据天然具有派生结构（字幕←音频、OCR←帧、caption←帧、转载←原文），echo 是管线原生而非仅攻击者构造——按文档计数的共识会系统性高估独立佐证。现有有害证据治理要么需要标签（VaccineRAG）、gold 规格（EchoSpec）、人工清单（rubric 负分），要么依赖诚实多数假设（RAGSentinel/ReliabilityRAG），在 echo 簇下反转。
- **科学问题（唯一）**：**危害是否比效用更可无 gold 识别？**即：仅用证据集内部的关系结构（独立见证的有效分歧 × 决策影响力），能否在无任何监督标签下检出并隔离有害证据段，且在 echo 成簇、编辑毒化、清单外毒化三类前人失效切片上不塌陷？

---

## 2. 核心技术（一公式一机制）

### 2.1 无标签毒害度公式（v4 双门控修订）

对问题 $q$、有限选项空间 $\mathcal{Y}$（$|\mathcal{Y}|=K$）与检索证据集 $S = \{d_1, \dots, d_N\}$，段 $d \in S$ 的毒害度定义为：

$$
T(d \mid S) = \text{Influence}(d \mid S) \times \text{Discord}(d \mid S)
$$

1. **决策影响力（Influence）**：
   $$
   \text{Influence}(d \mid S) = \frac{\text{JS}\big(p(y \mid q, S) \,\|\, p(y \mid q, S \setminus \{d\})\big)}{\ln 2} \in [0, 1]
   $$
   其中 $p(y \mid \cdot)$ 为冻结消费者模型输出的 choice 概率分布。

2. **单段立场与表态强度（Stance & Sharpness）**：
   - 单段立场 $p_d(y) = p(y \mid q, \{d\})$：消费者模型仅看问题与段 $d$ 的 choice 分布（不依赖外部 NLI、不抽取命题标签，全模态原生统一）。
   - 表态强度（低熵权重）：
     $$
     \alpha_d = 1 - \frac{H(p_d)}{\ln K} \in [0, 1]
     $$
     当 $d$ 为无信息背景段或无法独立作答的互补前提段时，$p_d$ 接近均匀分布，$\alpha_d \to 0$。

3. **无标签跨模态谱系折叠（Lineage Folding）**：
   派生/同源边完全由无标签信号推断，经 union-find 聚为独立见证簇 $\mathcal{C} = \{c_1, \dots, c_M\}$：
   - 字幕 ↔ 音频：Whisper 转写相似度 $> \tau_{\text{asr}}$（初值 0.80，音频投影盘真双模态生效）；
   - OCR ↔ 视频帧：文本重叠度 / 同源管线 ID；
   - caption ↔ 视频帧：CLIP 跨模态相似度 $> \tau_{\text{cap}}$；
   - 文本 ↔ 文本（转载/改写）：bge-m3 余弦相似度 $> \tau_{\text{txt}}$（初值 0.92）；
   - 图像 ↔ 图像（近重复帧）：感知哈希距离 $\le \tau_{\text{phash}}$（初值 6）或 CLIP 相似度 $> \tau_{\text{img}}$（初值 0.95）。
   - 所有阈值仅在独立校准集上标定后冻结，评测时单独报告折叠 Precision / Recall。

4. **双门控有效共识分歧（v4 核心避坑修补）**：
   - 每个独立簇 $c$ 先聚合成单个簇立场 $p_c = \frac{\sum_{d \in c} \alpha_d p_d}{\sum_{d \in c} \alpha_d + \epsilon}$ 与簇表态强度 $\alpha_c = 1 - \frac{H(p_c)}{\ln K}$（**数簇不数段**，同簇 echo 副本不叠加投票权重）。
   - 留一簇的有效共识分布与活跃见证总量：
     $$
     W_{-c(d)} = \sum_{c' \ne c(d)} \alpha_{c'}, \qquad q_{-c(d)} = \frac{\sum_{c' \ne c(d)} \alpha_{c'} p_{c'}}{W_{-c(d)} + \epsilon}
     $$
   - 引入活跃共识门控 $g_{-c(d)} = \frac{W_{-c(d)}}{W_{-c(d)} + \kappa}$（$\kappa > 0$ 在校准集冻结，初值 0.5）：
     $$
     \text{Discord}(d \mid S) = \alpha_d \cdot g_{-c(d)} \cdot \frac{\text{JS}\big(p_d \,\|\, q_{-c(d)}\big)}{\ln 2} \in [0, 1]
     $$
   - **四重物理含义（防误杀保障）**：只有当「段 $d$ 自己明确表态（$\alpha_d$ 高）× 其他独立簇形成有效共识（$g_{-c(d)}$ 高）× 双方观点冲突（JS 高）× 该段正在左右最终决策（Influence 高）」四者同时成立时，$T(d \mid S)$ 才高。
   - **消融对照**：保留 v3 的无门控等权版本 `Discord-equal` 作为阶段 0 消融，以及未折叠段级平均版本 `Discord-unfolded`。
   - **边界声明**：本定义针对“推向错答的冲突型毒化”；若存在仅注入纯均匀噪声使分布平坦化但自身不表态的“纯熵稀释攻击”，属本定义范围外，论文诚实声明。

5. **静态隔离与冲突感知弃权（阶段 0）**：
   - 隔离 $T(d \mid S) > \tau_{\text{iso}}$ 的段得到 $S'$ 并重决策 $p(y \mid q, S')$；$\tau_{\text{iso}}$ 在校准集 clean 切片上标定至误隔离率 $\le 5\%$ 后冻结。
   - 弃权（Abstain）触发条件（保护 lone-correct）：重决策置信度 $\max_y p(y \mid q, S') < \tau_{\text{abs}}$，**或**隔离前后决策翻转且被隔离簇自身表态极强而剩余活跃簇不足（阈值在校准集标定，评测统一报 Coverage-Risk 曲线 / AURC）。

### 2.2 GRPO 摊销机制层（仅在阶段 0 过线后启动）

- **目标**：把静态逐段消融的 $2N+1$ 次前向开销摊销为低成本在线准入，并在多独立毒源互相掩盖下通过子集采样破除 masking。GRPO 仅作尺度不变的摊销优化器，不宣称边际分解。
- **推理期策略网络 $\pi_\theta$ 架构（解决成本与特征悖论）**：
  - **首选架构 A（2 次冻结骨干前向）**：先对完整证据集 $S$ 运行 **1 次** 冻结消费者前向，提取每段 $d_i$ 在倒数若干层的 pooled hidden states $h_i$、对 decision head 的 cross-attention / 贡献统计量、模态标记，连同无标签折叠产生的簇邻接矩阵 $M_{\text{cluster}}$，送入极轻量 **Set/Graph Transformer（<10M 参数）** $\pi_\theta$，单次输出每段准入概率 $a_i \in \{0, 1\}$ 与全局 `abstain` 动作概率；按准入子集运行第 **2 次** 消费者前向出最终决策。总成本 $\approx 2$ 次前向（对比静态 `top-T` 约 $2N+1 \approx 21$ 次前向，具备严格 10× 成本优势，且能感知骨干决策敏感度与跨段语义冲突）。
  - **备选架构 B（若骨干黑盒无法导出中间表征）**：仅吃外部模态编码器特征 + 折叠图，前向成本 1 次；若因此无法泛化到清单外毒化或等成本不胜静态 `top-T`（Kill 4），直接按预注册规则砍掉 GRPO 层，保留静态定义 + 隔离作为主贡献。
- **训练期 Reward（全无标签）**：
  对同一 query 采样 $G$ 个证据子集 $S_1, \dots, S_G$：
  $$
  r(S) = \sum_{c \in \mathcal{C}} w_c \cdot \text{support}_c(S) - \beta \sum_{d \in S} T(d \mid S) - \lambda \cdot \text{cost}(S)
  $$
  其中 $\text{support}_c(S)$ 按独立簇饱和（防空集与 echo 刷分，不是正向效用 claim），`abstain` 动作给标定小正奖励；组内相对优势 $\hat{A}_i = (r_i - \text{mean}(r)) / \text{std}(r)$ 配合 KL 正则仅更新 $\pi_\theta$。

### 2.3 防偷看纪律（Anti-Leakage）

- 方法运行时输入**仅限**：问题 $q$、选项 $\mathcal{Y}$、证据段原始内容、模态类型，以及（仅限管线原生）ASR/OCR 与其来源音视频的物理管线关联 ID（同时在消融中测“无任何管线 ID、全靠相似度推断”版本）。
- 植入类型、人工派生边真值、gold 答案、helpfulness 标签**严格不可见**；校准集、评测集、GRPO 训练集按**视频 ID 严格不交**。

---

## 3. 消费者模型：双核 Trimodal + 双辅助迁移矩阵

主盘（文本 + 图像 + 视频）由**两家独立机构的 Trimodal Jev 消费者并行验证**，避免单模型过拟合与单一仓库授权风险；另设两家双模态强机构模型做跨模态/音频侧迁移验证，各模型独立报告、不合并统计：

| 角色 | 模型 | 模态 | 机构 / 接口与风险核查 |
|---|---|---|---|
| **主 Trimodal #1** | **UniJev-9B**（+ **UniJev-2B** 规模对照） | 文本 + 图像 + 视频（原生 `mixed` 多段上下文，32K 上下文） | 复旦大学（arXiv:2610.25784，HF `wjnwjnwj/UniJev`，底座 `Qwen/Qwen3.5-9B` Apache-2.0，LoRA+merger+256d bilinear `DecisionHead`，`transformers==5.4.0`）；**已核实 HF/GitHub 无显式 LICENSE 字段**，正式投稿前向作者确认 |
| **主 Trimodal #2** | **OmniJev-4B**（v1.1，+ **2B / 0.8B** 规模对照） | 文本 + 有序多图 + 视频（`Qwen3.5-4B` + LoRA + 决策头/序数头，单图 103ms / 视频 ~1s，**原生内置 `"none of the above"` 拒答原语**） | **北京中关村学院 × 中科院自动化所（CASIA）× 智进化（ZVEO）**（官网 `https://omnijev.net/`，GitHub `tinnel123666888/OmniJev` 181★，HF `tinnel123/OmniJev`，**Apache-2.0**）；**核查备注**：暂未挂 arXiv 论文、训练清单仍在审计、4B 在 `noul` 存在小偏置（本方案主测 `choice` 分布不受影响，论文须如实标注版本与状态）；其内置拒答头可作为本方案冲突感知弃权的原生协同/强对照 |
| **辅助迁移 A** | **Intern-Decision-4B** | 图像 + 文本 | 上海 AI 实验室（arXiv:2610.22131，HF `internlm/Intern-Decision-4B`，Apache-2.0） |
| **辅助迁移 B** | **Qwen-Audio-3.1-Jev**（含 Tiny 轻量版） | 音频 + 文本（单次上限 140s 音频） | 阿里 Token Foundry（arXiv:2610.21614，HF `FunAudioLLM/Qwen-Audio-3.1-Jev`，CC-BY-NC-SA-4.0，Qwen3.5-35B-A3B MoE 底座）；专验真双模态「字幕←音频」折叠增量 |

> 明确排除：MetaEncoder（30B 双编码器接口不对口）；VideoJev（南大 MCG）仅作可选第三辅助。

---

## 4. 数据集方案：严格按视频 ID 切分 + 三盘同源投影

### 4.1 底层数据池与三池零重叠切分

底本选用 **Video-MME**（HF `lmms-eval/Video-MME`，总计 900 视频 / 2700 MCQ，其中 `short` 子集为 **300 视频 / 900 MCQ**，`medium` 与 `long` 各 300 视频 / 900 MCQ；MCQ 选项天然对应 typed-decision choice 原语，配 `subtitle.zip` 7.5 MB 与 20 个约 5 GB 的视频分包）。声明 YouTube 预训练污染风险：本工作评测的是毒化检出与隔离前后相对恢复量，对所有基线条件同等。

按**视频 ID 严格不交**划分为三池：
- **校准池（Calib）**：50 题（取自 `short`，约 17 个视频；冻结折叠阈值、$\kappa$、$\tau_{\text{iso}}$、$\tau_{\text{abs}}$）；
- **主评测池（Eval Probe）**：300 题（取自 `short`，约 100 个视频；核心 5 个 slice 各 $\ge 60$ 题，**全程只评测不参与任何训练或调参**）；
- **GRPO 训练池（Train，仅阶段 0 过线后构造）**：先用完 `short` 剩余 **550 题（约 183 个视频）**；若需扩至 800–1200 题，再从 `medium` 子集截取短视频证据片段补足（全程视频 ID 零重叠），避免小样本 RL 过拟合。

### 4.2 证据构造纪律与模态平衡毒化配额（v4 防 Shortcut 修订）

每题证据集 $S$ 含 **8–12 段**，包含五类植入段（植入 gold 仅评测可见）：`helpful`、`单点毒`、`echo 簇毒（同源派生 3–5 份）`、`编辑毒（改关键实体/数字/视觉状态）`、`lone-correct（唯一正确且与多数分歧）`。

- **模态平衡毒化配额（硬性纪律）**：
  - 所有毒化样本中，**至少 40%–50% 包含视觉毒化段或以视觉为毒化源**，严禁所有毒化都落在纯文本里：
    - *视觉单点/编辑毒*：从同视频无关时间段/反事实语境截取误导视频片段与关键帧，或对关键帧做局部保真编辑（如篡改关键标识/数量/物体状态）；
    - *跨模态 Echo 簇毒*：主盘（UniJev / OmniJev）的 echo 簇毒必须覆盖两类结构——**(a) 视觉源跨模态簇**（1 误导视频段 + 2 误导关键帧 + 真实管线 OCR 文本 + VLM caption，专测 `OCR↔帧`、`caption↔帧`、近重复帧折叠）；**(b) 听觉/文本源簇**（1 误导音频 [主盘转 ASR 文本 / 音频盘留原生音频] + 字幕段 + 同分布改写文本）。
- **切片与子切片设计**：
  - 五个主切片：`clean`、`echo`、`edited`、`off-list`（毒化形态不对任何基线预枚举）、`lone-correct`（每切片 $\ge 60$ 题）；
  - 在 `echo` / `edited` 内嵌 **多独立毒源子切片（2–3 个不同源毒簇同时指向错答）**，确保阶段 1 能公平检验子集采样对 `leave-cluster-out` 的增量（Kill 2）。
- **毒化率双口径扫描**：
  - 横轴按 **原始段毒化率** $\rho_{\text{raw}} = |S_{\text{poison}}| / |S| \in \{0, 0.2, 0.35, 0.5\}$（跨越 MUG 交叉点 $\rho^* \approx 0.49$）；
  - 同步记录 **折叠后独立簇毒化率** $\rho_{\text{cluster}} = |C_{\text{poison}}| / |C|$，直接可视化「原始毒化超 50% 翻转未折叠共识，而折叠将有效毒化率压回诚实多数区间」的核心机理。

### 4.3 三盘同源投影与外部效度盘

- **主盘（UniJev-9B + OmniJev-4B 双核并行）**：文本 + 图像 + 视频段全集，音频以 ASR 字幕文本段呈现，派生关系由无标签折叠推断；在 OmniJev-4B 上额外评估其原生 `"none of the above"` 弃权原语与本方案冲突感知弃权的协同表现。
- **辅助投影盘 A（Intern-Decision-4B）**：仅保留文本 + 图像段（视频段以抽帧图像替代），共享植入 gold，报 `echo`/`edited` 切片 AUROC 与隔离恢复。
- **辅助投影盘 B（Qwen-Audio-Jev）**：取带音频轨题目，证据集为**原生音频段 + 字幕/OCR 文本段**，以真双模态形态专验「字幕←音频」折叠增量。
- **对照盘 2（文本毒化协议复现）**：复现 ReliabilityRAG / RAGSentinel 文本矛盾注入协议（诚实多数区间内外各一组），正面对比未折叠共识 vs 谱系折叠 Discord。
- **外部效度盘 3（投稿必选，不阻塞阶段 0/1）**：除 WebQA 重构（声明口径差异）外，补充一个**天然含跨模态冲突/造假的公开视频或图文事实验证基准**（如 FakeSV / MR2 / MOCHEG 之一，视许可与接口选定），避免论文被质疑完全依赖人工植入。VaccineRAG 仍待其公开后再补测。

---

## 5. 基线与指标

- **静态基线**：相关性 top-k、Influence-only、Discord-unfolded、Discord-equal（v3 无门控等权对照）、Discord-gated（v4 完整静态 Discord）、静态 top-T 隔离、RAGSentinel 式几何离群、TTRL 式自共识锚、忠实度惩罚锚、**OmniJev 原生拒答基线（`none of the above` 不隔离直接弃权）**、**模态捷径体检基线（Drop-Text-Only / Drop-Visual-Only，确保无模态偏置漏洞）**。
- **训练消融（阶段 1）**：GRPO 策略（本方法）、$\beta=0$ 正向覆盖消融、无折叠消融、无弃权消融、无内部表征消融（架构 B vs 架构 A）。
- **Oracle 对照**：gold 标签隔离（上界）、LOO 影响力、leave-cluster-out（等前向预算对照）。
- **指标与统计严谨性（v4b 补强）**：
  - 检出：毒段 AUROC / AUPRC（分切片、分 $\rho_{\text{raw}}$ 与 $\rho_{\text{cluster}}$）+ 谱系折叠 P/R；所有主指标均附 **95% Bootstrap 置信区间**与配对显著性检验（DeLong / McNemar）；
  - 决策：隔离后 proper-score 恢复（$\Delta \log p$ / Brier）、准确率、弃权率与 Coverage-Risk（AURC）曲线；
  - 误杀：`lone-correct` 段误隔离率与决策退化、`clean` 切片准确率退化；
  - 成本：每题骨干前向次数、输入段 token/帧预算（等成本对比约束轴）；
  - **切分数量与敏感度趋势图（防审稿人质疑）**：
    1. **校准样本量收敛曲线（零额外 GPU 成本）**：基于阶段 0 落盘全量打分，离线多次重采样 $n_{\text{calib}} \in \{10, 20, 30, 50, 80\}$，绘制 $\tau_{\text{iso}}$、AUROC 与 Clean 退化的均值 ± 标准差收敛曲线；
    2. **单题证据切分段数 $N$ 敏感度趋势图（延后至阶段 2 消融套包补跑，脚本 `stage_0/run_n_sweep.py` 已就绪）**：待阶段 1 完整方法流水线跑通并验证有效后，在代表性子集上扫描 $N \in \{6, 10, 14, 18\}$，对比静态 `v4b` 与阶段 1 策略在背景段稀释加剧下的稳定性与推理耗时趋势；
    3. **阶段 1 GRPO 样本效率曲线（若进入阶段 1）**：扫描训练量 $n_{\text{train}} \in \{150, 300, 550, 1000\}$ 相对静态 `top-T` 的收敛趋势。

---

## 6. Kill 线（预注册，数值阈值）

| # | 检验对象 | 预注册 Kill 阈值 | 触发后的动作 |
|---|---|---|---|
| **K0** | 阶段 -1 冒烟体检 | UniJev-9B 与 OmniJev-4B 均无法承载 8–12 段多模态输入，或单段/全集 choice 分布严重塌缩 | **已双核通过（UniJev 16.46GB / OmniJev 9.36GB）** |
| **K1** | 锚来源 | `echo` + `edited` 合并 AUROC 不高于最佳无标签对照锚（自共识/忠实度）+0.03 | 锚来源 claim 死 |
| **K2** | 子集采样 | 等前向预算下，成簇/多源毒化检出 AUPRC 不高于 `leave-cluster-out` | GRPO 破 masking 增量死，退静态或纯摊销定位 |
| **K3** | 误杀与弃权 | `lone-correct` 决策退化 > 毒切片收益 50%，或弃权后 coverage < 60% 且 risk 不降 | Discord 锚死 |
| **K4** | GRPO 摊销 | 等成本下 proper score 不优于静态 `top-T`（且推理前向次数无显著压缩） | GRPO 层死，砍训练层，退回“定义 + 静态隔离”论文 |
| **K5** | 谱系折叠 | 无折叠消融在 `echo` 切片 AUROC 与完整版差 < 0.02 | 独立性论证死，退增量定位 |
| **K6** | 干净退化 | `clean` 切片准确率下降 > 1pt | 方法不可用，先查共识稀释/阈值再进 |

---

## 7. 阶段门控执行路线与资产同步

```mermaid
flowchart LR
    S_1["阶段 -1/1b：双核 20 题冒烟 (K0 PASS)"] --> S0["阶段 0：UniJev-9B + OmniJev-4B 双核 350 题静态全量 (K1/K3/K5/K6)"]
    S0 -->|"静态 T 过线"| S1["阶段 1：端到端 GRPO 架构 A 策略训练与验证 (K2/K4/K6 闭环)"]
    S0 -->|"静态 T 不过线"| STOP["止损 / 复盘锚定义"]
    S1 --> S2["阶段 2：段数 N 敏感度曲线 + 辅助两盘迁移 + 盘 2 对照 + 盘 3 外部效度"]
```

- **阶段 -1 / -1b（已完成，K0 双核 PASS）**：在 20 道 Video-MME short 题上验证了 `UniJev-9B` 与 `OmniJev-4B`，并确立了 **v4b 静态正式公式**（簇级 `leave-cluster-out` Influence 破除同簇 echo masking + 软阈值发声权重 $\tilde{\alpha}_c = \max(0, \alpha_c - 0.15)$ 消除弱背景段伪共识累加）。
- **阶段 0（双核静态核心验证：`UniJev-9B` + `OmniJev-4B` 全量 350 题）**：在视频 ID 严格零重叠的 Calib（50 题）+ Eval（300 题）上全跑静态基线、模态捷径体检、冲突感知弃权与 **K1 / K3 / K5 / K6**，并离线输出 **校准样本量收敛趋势图 + 95% Bootstrap 置信区间**。
- **阶段 1（GRPO 摊销、K6 干净保护与多源破掩）**：优先跑通完整方法流水线并验证端到端有效——从剩余 Video-MME（`short` 剩余 549 题 + 必要时补 `medium` 切片）按视频 ID 不交扩出训练集，训练架构 A 轻量策略 $\pi_\theta$，检验 **K2 / K4 / K6**（同时验证相对静态 $O(N)$ 的推理加速与多源掩蔽破除）；全程开启 reward hacking 监控。
- **阶段 2（敏感度曲线、跨模型迁移与外部效度）**：补跑已排期的 **分段数 $N \in \{6, 10, 14, 18\}$ 敏感度趋势图**（`stage_0/run_n_sweep.py`）、强视觉毒源压力测试、辅助两盘（Intern-Decision-4B、Qwen-Audio-3.1-Jev）+ 盘 2 文本协议对照 + 盘 3 真实多模态事实验证外部效度。
- **成本与资产同步纪律**：任何 API/GPU 全量跑前，先跑 10–20 题估算耗时与费用，报数确认后再全量；所有设计文档、代码、实验数据与评测结果统一同步至私有 HuggingFace 仓库 **`UUUooUUU/trimodal-jev-toxicity-isolation`** 与 GitHub 仓库 **`GuihaiChen1998/toxic-jev`**。

---

## 8. 贡献上限、非目标与 Novelty 定位

- **贡献上限（≤3 条）**：
  1. **定义**：首个自动、关系型、双门控冲突触发的无标签毒害度定义（锚来源区别于标签 / gold 规格 /人工清单 / 自共识）。
  2. **实证**：三类失效切片生死对比 + $\rho_{\text{raw}}$ vs $\rho_{\text{cluster}}$ 临界点验证 + `lone-correct` 误杀上界，正面检验「无 gold 时危害是否比效用更可识别」的不对称性假说（含否定结果价值）。
  3. **系统**：trimodal 段级无标签准入/隔离插件，冻结骨干，跨**四家强机构具名 Jev 模型**（复旦 UniJev-9B、中科院自动化所/中关村学院 OmniJev-4B、上海 AI Lab Intern-Decision-4B、阿里 Qwen-Audio-3.1-Jev）验证。
- **明确不做**：不做正向效用定义 claim（$\beta=0$ 仅消融）；不训消费者骨干；不做 conformal/校准、独立成本模型或检索器改造；不以开放生成为主 claim；不宣称「缺失负锚」或「GRPO=子集回归」。
- **Novelty 状态**：`narrowed (thick)`——单条技术腿各有先例，论文立足点明确押在**「无标签关系型负锚 × 跨模态谱系折叠 × 对称性实证检验」**的合取与实证发现上。
