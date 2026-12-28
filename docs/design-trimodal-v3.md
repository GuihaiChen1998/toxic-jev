# Trimodal 毒害度隔离：研究方案 v3（2026-12-28）

一句话：无 gold 时不定义什么证据有用，只定义什么证据有害——有害是关系型的，可由独立见证的分歧自动检出；消费者为 trimodal（文本+图像+视频）typed-decision 模型，不宣称 omnimodal。

## 1. 动机与科学问题

正向效用定义无 gold 时全靠替代锚（相关性、忠实度、熵、judge、rubric），每个锚都在毒化/echo 下失效：忠实于毒证据、熵被 echo 压低、自共识强化错误。Trimodal 证据的派生结构（字幕←音频、OCR←帧、转载←原文）使 echo 是管线原生的，按文档计数的共识系统性高估独立佐证。已有有害证据治理或需标签（VaccineRAG）、或需 gold 规格（EchoSpec）、或靠人工清单（rubric 负分）、或假设诚实多数（RAGSentinel/ReliabilityRAG），在 echo 簇下反转。

科学问题（一个）：危害是否比效用更可无 gold 识别？仅用证据集内部关系结构（独立见证分歧 × 决策影响），能否无监督标签地检出并隔离有害段，且不在 echo 簇、编辑毒、清单外毒三类前人失效切片上崩溃？

## 2. 核心技术（一公式一机制）

T(d|S) = Influence(d) × Discord(d)

- Influence(d) = JS(p(y|S) ‖ p(y|S∖d)) / ln2，p 为消费者模型 choice 分布。
- 段立场 p_d(y)：消费者模型仅看问题+段 d 的 choice 分布（不用 NLI、不抽命题标签）。
- 谱系折叠：派生/同源边由无标签信号推断（字幕↔音频：Whisper 转写相似度>0.8；OCR↔帧：文本重叠；文本转载：bge-m3 余弦>0.92；图像近重复：感知哈希≤6 或 CLIP>0.95；caption↔帧：CLIP 相似度），union-find 成独立见证簇；阈值在校准集标定后冻结，报折叠 precision/recall。
- Discord(d) = JS(p_d ‖ q_{−c(d)}) / ln2，q 为留一簇的簇等权平均立场（数簇不数段）。未折叠对照为段等权平均，其余不变。
- 隔离：T>τ 的段隔离后重决策，τ 在 clean 切片定到误隔离率≤5% 后冻结；top1 概率低于弃权阈值则弃权（护 lone-correct）。
- 机制层（静态通过后）：证据子集组采样，奖励=簇饱和佐证覆盖 − β·ΣT − λ·cost（含弃权动作），GRPO 组相对优势摊销为冻结骨干外轻量准入/隔离策略。子集采样+折叠破 masking；GRPO 仅摊销优化器，不宣称边际分解。

防偷看：方法输入仅问题、选项、证据段内容与模态类型；植入类型、派生边真值、gold 答案、helpfulness 标签不可见；校准集与评测集按题不交。

## 3. 消费者：主辅分工

主 claim 只挂 UniJev，辅助两家只做迁移验证（回答「换个 Jev 模型还成立吗」），不合并统计、不承主结论。

- 主：UniJev-9B（复旦大学，arXiv:2610.25784；Qwen3.5+LoRA+shared decision head；权重 HF wjnwjnwj/UniJev）。风险：仓库无 license 字段、影响力尚小，用前确认授权。UniJev-2B 同协议作规模对照。显式 trimodal 的 Jev 仅此一家（awesome-jev-papers 228 篇+本项目 Jev 表+arXiv 检索三面核查，2026-12-28）。
- 辅助 A：Intern-Decision-4B（上海 AI 实验室，arXiv:2610.22131，图文两模态，Apache-2.0）。
- 辅助 B：Qwen-Audio-Jev（阿里 Token Foundry，arXiv:2610.21614，音频+文本两模态）。
- 不用：tinnel OmniJev（无组织无论文）、MetaEncoder（Meta，30B 双编码器接口不对口）；VideoJev（南大 MCG，视频+文本）为可选第三辅助，未定。

## 4. 数据集方案：三盘同源

底本 Video-MME short 子集抽 300 题（优先带字幕轨；900 视频/2700 MCQ/744 字幕轨，HF lmms-lab/Video-MME）。MCQ 选项即 choice 原语；同视频原生派生帧/音频/字幕/OCR/caption 段与派生对。YouTube 来源预训练污染风险声明：测相对量（检出、隔离恢复），对所有基线同等。

每题证据集 8–12 段，五类植入段（植入 gold 仅评测可见）：helpful、单点毒、echo 簇毒（同源派生 3–5 份）、编辑毒（改一关键实体/数字）、lone-correct（唯一正确且与多数分歧）。五切片：clean、echo、edited、off-list（毒类型不对任何基线预枚举）、lone-correct，每切片 ≥50 题；毒比 ρ 扫 0/0.2/0.35/0.5（跨 MUG 交叉点 ρ*≈0.49）。构造纪律：植入段同分布改写防表面泄漏；派生对由真实管线（ASR/OCR）生成。

三盘投影（规则预先写死，植入 gold 共享）：
- 主盘（UniJev）：文本+图像+视频段全集，音频以 ASR 字幕文本段呈现，派生关系保留。
- 图文投影盘（Intern-Decision）：只留文本+图像段，视频段以抽帧图像替代；报 echo/edited 两切片 AUROC 与隔离恢复。
- 音频投影盘（Qwen-Audio-Jev）：300 题中带音频轨者，证据集为音频段+字幕/OCR 文本段；字幕←音频派生对以真双模态形态出现，专验音频侧折叠增量。

对照盘（不变）：盘 2 复现 ReliabilityRAG/RAGSentinel 文本毒化协议作共识家族正面对比；盘 3 可选 WebQA 重构外部效度（声明口径差异，不阻塞）。VaccineRAG 数据集未公开（2026-12-27 实查），不入方案。

## 5. 基线与指标

静态：相关性 top-k、Influence-only、Discord 未折叠、Discord 折叠、静态 top-T 隔离、RAGSentinel 式几何离群、TTRL 式自共识锚、忠实度惩罚锚。训练消融：GRPO 策略、β=0 正向、去折叠、去弃权。Oracle：gold 隔离上界、LOO、leave-cluster-out（等前向预算对照）。

指标：毒段检出 AUROC/AUPRC（分切片分 ρ）；隔离后 proper-score 恢复（Δlog p/Brier）、准确率、弃权率与 coverage-risk 曲线；lone-correct 误杀率、clean 退化；成本（每题前向数、段 token 预算）。

## 6. Kill 线（预注册，数值阈值）

1. 锚来源：echo+edited 合并 AUROC 不高于最佳无标签对照锚（自共识/忠实度）+0.03 → 锚 claim 死。
2. 子集采样：等前向预算簇毒检出 AUPRC 不高于 leave-cluster-out → GRPO/采样增量死，退静态。
3. 误杀：lone-correct 退化 >毒切片收益 50%，或弃权后 coverage<60% 且 risk 不降 → Discord 锚死。
4. 摊销：等成本 proper score 不胜静态 top-T → GRPO 层死，只剩定义+静态法。
5. 折叠：去折叠消融在 echo 切片 AUROC 与完整版差 <0.02 → 独立性论证死，退增量定位。
6. 干净退化：clean 切片准确率降 >1pt → 方法不可用，先修再进。

## 7. 阶段门控

阶段 0：构造主盘 300 题 + UniJev 静态基线，查 kill 1/3/5/6；静态 T 不过不进 GRPO。阶段 1：GRPO 准入策略，查 kill 2/4，奖励黑客监控（奖励降而植入检出不升即停）。阶段 2：辅助两盘迁移 + 盘 2 对照 + 盘 3（若选）。成本纪律：API/算力先小规模试跑估算，报数后全量。

## 8. 贡献上限与非目标

贡献 ≤3：(1) 定义——首个自动、关系型、冲突触发的无标签毒害度定义（锚来源区别于标签/gold 规格/人工清单/自共识）；(2) 实证——三失效切片生死对比 + lone-correct 误杀上界，直接回答科学问题（含否定答案的价值）；(3) 系统——trimodal 段级无标签准入/隔离策略，冻结骨干插件形态，强机构具名 Jev 三家验证。

非目标：不宣称正向效用定义（β=0 仅消融）；不训骨干；不做校准/conformal、成本模型、检索器改造；不以开放生成为主 claim；不宣称「缺失负锚」或「GRPO=子集回归」（novelty 核查后已撤回）。

Novelty 状态：narrowed（thick），keyword+citation 表面限定、非穷尽；每条腿均被占，存活仅合取+不对称性实证（novelty-toxicity-{a,b,c}.md、novelty-grpo-toxicity-{a,b,c}.md）。
