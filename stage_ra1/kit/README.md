# RA1 一次性增补实验包

先读《RouteA_实验执行方案.md》。同名 PDF 方便分享。新一轮只需要一张物理推理任务表，旧结果留在 legacy 目录。旧 README 中的建议规模和 15,360 次粗估已被本轮设计替代。以 RA1 的 23,648 次上限为准。没有新实验结果混在交付包中。

## 在跑实验的机器上执行

需要 Python 3.10+，排程和复算仅使用标准库。用普通模式运行，勿用 -O 禁用断言。不要在原仓库的旧结果目录直接写入。创建独立目录并保留提交版本。

```bash
python legacy/route_a.py --out old_check
python replay.py test
cp inputs/screen.csv screened.csv
```

按方案第 3 页逐行筛查。请勿把未核实的样本标为通过。表格程序打开 ID 列时请按文本导入。若人工补查发现旧项目在其他地方实际用过某个候选，设 prior_clear=0。项目已知旧集由 Stage 0、Stage 1、Stage 2e、Batch C 及 v4 的实际清单取并集。候选来源是 stage1_train_reserve_manifest.json 的 medium_video_ids。文件名里的 reserve 不等于已拿来训练。每次运行都要使用最新真实记录做二次排除。

```bash
python schedule.py plan screened.csv jobs.jsonl
```

这个命令创建新文件，不覆盖已存在的任务。文件顺序只用于调度。可以按模型、视频分片。执行方接入仓库模型推理和媒体加载，生成 predictions.jsonl 后继续。预测文件的行顺序不限。

```bash
python schedule.py check jobs.jsonl predictions.jsonl
python replay.py jobs.jsonl predictions.jsonl analysis
```

分析目录必须还不存在。若中途崩溃，保留原日志，在新目录重试。压缩包内的 SHA256SUMS 校验发行文件，计算运行产物清单时使用其他文件名。请勿把凭证、真实视频、模型权重或机器绝对私有路径放进公开报告。

## 执行方需要接入的三个接口

1. 从现有 Video-MME 元数据按 videoID 取四选一问题及原始选项，按方案选择 qid。保存新位置到原位置的 opt_perm。正确选项索引单独保存，使用新位置。控制题使用 inputs/control28.jsonl 中的原始问题 ID 和固定排列。不得在展示或删除的求解过程中读取答案。
2. 由仓库构建干净的视觉单元和 SRT 文本，按清单的 items 原样排列。自然条件用六条真实字幕。受控条件用旧干净八槽，其中 t0 到 t2 为既有三条字幕。aT、bT 等表示相同锚句的两个独立文本位置，cF 等表示图卡。末尾 T/F/N 只在装配端选内容，绝不成为模型可见文字。a/b 使用不同的中性原始标识，不按删后顺序重排。保存字体、卡片摘要和可读性检查。
3. 对每行调用原有未标记预测，禁止静默补全。用实际媒体内容的 SHA-256、文本、选项、标签排版和模型配置计算输入指纹，禁止直接拿 job_id 代替。写下每次失败与重试。控制题是离线干预设计，不得用答案键提示模型。先跑旧开发集做接口测试；新视频正式推理前先锁定样本。所有 flags 按真实检查填写。

## JSONL 契约与复用

任务含 job_id、model、videoID、qid、seed、opt_perm、items、refs、stage、rep。每条物理记录的 refs 列出可用于哪些 [view, retained_mask]。同一条记录可映射多个视图。rep 为 0 表示主预测，为 1、2 表示独立复跑。复跑不能替换主预测。对照池 C 的三位依次是 a、b、c，主视图中的位序见方案第 4 页。每个整数最低位是第一个槽。举例，M6 的 33 保留可变池中的 t0 与 v1 及全部固定背景。M6 的 0 保留固定背景。读取具体模型输入时以 items 为准。

成功行构造示例，以下是仓库适配器的伪代码。变量均须替换为运行时真实值。

```python
copy_keys = ("job_id", "model", "videoID", "qid", "seed", "opt_perm", "items", "rep")
row = {key: job[key] for key in copy_keys}
row.update(status="ok", p=actual_probs, ms=elapsed_ms,
           input_sha256=actual_digest, truncated=was_truncated, fallback=used_fallback)
```

失败时保留相同 copy_keys 并加 status 和 reason。只有未截断、无回填的四项有效概率可以写 ok。全均匀概率会提示复核，核对原始输出后才能交付。check 校验清单和预测对齐，不读取视频，不能证明上游实际播放了指定片段。输入摘要和盲审需要执行方核实。

若实际锁定 n 个视频，令 a=min(n,12)，b=min(n,6)。自然预测数 240n+576a，其中主顺序为 240n+336a，第二顺序为 240a。控制预测 2,240，复跑 16b。逻辑子集表 4n+6a+504 份，两种规则的 per_pool.csv 行数再乘 2。时延是单次预测的真实毫秒数，复测行禁止使用之前的输出，视频解码缓存必须说明。

## 离线模块的覆盖范围

- schedule.py 生成冻结任务和去重映射，检查唯一性、字段、顺序、重试输入指纹、四项概率以及不完整记录。只有全部任务通过才会继续默认分析。
- replay.py 实现完整子集判据和三种采用相同验证条件的搜索，输出固定的两项主检验、逐池表和全部查询轨迹。主表差值是 endpoints 减 adaptive，正值为节省。可用 traces.jsonl 的前缀计算预算覆盖。有限预算内未完成的解记为 unknown。不要让重放器从其他方法、视图或种子偷看还未查询的响应。
- per_pool.csv 中的 R/D 是整数掩码，D 表示删除，反事实要取 full_mask XOR D。same 是强制同一集合的最小长度，one_set_extra 是相对最短展示多出的条数。order_bits 的第 k 个位置从零计，给出保留掩码 k 的二值响应。choice 采用重排后从零开始的索引。随机展示一条且删整组的期望见 random_block。
- mixed_required 指固定背景下，全体可变文本与全体可变视觉各自都不足以稳定保持原选择。substitute 仅限空集翻转且两个可变组都能独立稳定支持原选择。它们不推断整个问题必须依赖何种模态。
- 还需执行方在离线阶段整理其余对照、消融和出版表。可先按同一证据 ID 还原所有视图，再针对同一完整题目的四项概率，计算第 7 页的删除分数和 Shapley。对高分在前的前缀 R、D，用同一真值表评测端点和稳定有效率，额外记录取得分数所用的掩码查询。按离线全表拟合的基线不能冒充预算内查询。可见聚类所需的特征、字幕和图片请在首次调度就保存。
- 规模曲线在前 12 题 M6 中保留末尾 6−k 个变量，子问题保留掩码 i 映射回 i OR (63 XOR (2^k−1))。按原始槽 ID 比较顺序。事后评价纠错时使用同一平分规则，不能枚举哪个并列解最有利于正确答案。
- 运行报告须单列未通过、未决和无解。推理失败时不要伪造概率或从其他问句借行。若最终不能得到全表，另建记录齐全的成对共同集，原始失败记录永久保留，不称作完整确认性试验。
