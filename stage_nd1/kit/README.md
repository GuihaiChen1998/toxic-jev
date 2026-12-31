# ND-1 执行包

先读 near_duplicate_plan.pdf。该包是实验设计、输入排程和审计工具。没有运行新模型，没有预制新结果，不含凭据、权重、媒体或 GPU 推理入口。脚本用 Python 3.10+，primary.py 另需 NumPy。无需重建即可使用排程。所有脚本请在普通模式下运行，不要以 -O 禁用断言。

## 命令与顺序

    python3 check_batch.py
    python3 check_batch.py texts rewrites_locked.jsonl
    python3 check_batch.py results results_flat.jsonl
    python3 primary.py results_flat.jsonl primary_results.json

第一条可直接执行。后三条分别依赖执行端完成改写、扩展 V2 后导出的平面预测文件。若需从作者仓库重建初始文件，在副本里运行以下命令。该操作会覆盖同名排程和空白模板。

    python3 prepare.py /path/to/toxic-jev/data/batch_c_confirm_120.json /path/to/toxic-jev

输入仓库须有 data/v2_sub30_confirm.json 和 results/v2_main_unijev9b.jsonl、results/v2_main_omnijev4b.jsonl。脚本只读这四个源文件，校验旧条件和映射，按 V2 种子计算新顺序。V2 工作目录中的完整模型、stage_m1、stage_2、stage_3 和媒体另备。脚本不会下载或上传任何内容。

## 从文本到任务

- rewrite_template.jsonl 按匿名 text_id 打乱。option_under_original_order 为原题选项从 0 开始的位置。按 prompts.md 填写 7 个字符串，缺失写空串并另存原因。每条增加 "qc":{"A":"pass","L":"pass","S":"pass","P":"pass"}。不通过时将对应 pass 换成具体错误码。文本形式检查不能代替语义盲核。
- audit_only_keys.jsonl 的 T、F 指向原正确与预选干扰项的 text_id，answer_idx、decoy_idx 是已置换位置。该表只给构造端和评估端。推理端不应把任务名、side、题库答案及质检标签序列化到提示。
- 任务的 index 是原始 q_idx。先构造 12 项，再按 perm 取序。E=AAA；L 的 ABC=A/L1/L2，S、P 类推；BBB 与 CCC 分别重复该族第 1 或第 2 个异文。C 取 side 的两份 A 和异侧一份 A，少数位置为 index % 3。R 直接生成 V2 true_echo 或 false_echo。N 按计划第 5 页，不读任何正文模板。按模型和视频分片，建议同题共享缓存。
- 各族先质检再建池。某一侧必要文本不合格，则同题同族两侧和两模型对应项均记 ineligible，不能把模板内容当预测。C 需两侧 A 合格，B 与 D 跟随所属 A 批对应族。R 和 N 只按自身输入准入。不得根据聚类成功与否删样本。辅助语义比较按六正文包计价，不能与 Jev 前向次数混算。

## 最小平面接口

每个 job_id 恰好一行。未运行行写 job_id、status=ineligible 或 failed、非空 reason。成功行采用以下字段。每行的 p 为方法名到未标记、按实际置换顺序的四项归一化概率向量的字典。

| 字段 | 定义 |
|---|---|
| job_id, status, perm, opt_perm | 同 jobs.jsonl，成功写 ok |
| clusters | 长 12 的原生可见簇 ID，按模型输入位置排列 |
| aux | 原 8、9、10 依次对应的三个置换后下标，N 填空列表 |
| drop | v4 实际删除的置换后下标集合，列表无重复 |
| p.full / v4 / ko / dm | 全部输入均需。空删除时 v4 复用未标记 Full |
| p.single_0 / single_1 / single_2 | A、B、C 需要。表示移除该辅助槽，区别于只保留它的独立预测 |
| p.pair_01 / pair_02 / pair_12 / block | A、B、C 需要。删相应两槽或全部三槽。C 的 block 是混合移除，不能当单一主张影响 |
| p.exact_ko / drop_text | A、B、C 的精确去重和移除全部文本证据 |
| p.static / ii_df / ig_df / random_g | A 的原生静态筛选、同预算逐条与簇级打分、随机簇 |
| p.keep_one_target / drop_base_text / replace_neutral | A 的保留最早目标版本、删除三个原始字幕槽、近等长中性替换 |

附加日志独立存放。每方法记录有序保留集合、删除掩码、原始概率、缓存命中、输入摘要、失败与计时。A 另存 12 个单项独立预测、12 个 LOO、逐原生簇 LCO、成员与组分数及排序。sub30 另存匹配随机、分组替换及辅助语义分组结果。C 的同向两条联合移除直接从 pair_* 取出。不混用构造分组、语义分组与原生分组。近等长中性替换沿用 V2 的中性词池，用模型 tokenizer 复核，报告每槽残余长度差。原生静态成员阈值 UniJev .024405、OmniJev .043135，沿用 V2 原生回退。

## 工具边界

check_batch.py 验证基础覆盖、掩码整体性、预算和概率等结构，不验证真实媒体、文本等价或每个策略实现。primary.py 仅产计划第 7 页的四项主检验，零变异按 p=1。positive_eligible 只表示数值上符合门槛，仍需人工检查缺失集中性和执行日志。表 01–06 与内容质检需在研究执行端汇总。推理前保留最终配置和哈希。所有新增实验只执行本轮，结论无论正负都进入报告。
