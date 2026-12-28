# 实验环境配置、依赖清单与复现手册

> 最后更新：2026-12-28  
> 适用范围：阶段 -1 / -1b（双核冒烟）、阶段 0（Calib 50 + Eval 300 静态验证）及后续阶段 0b / 阶段 1。  
> 已实机验证：`UniJev-9B` 与 `OmniJev-4B` 可在**同一套 Python 3.11 + CUDA 12.4 环境**中共存运行。

---

## 1. 硬件、容器与云端算力配置

### 1.1 实测显存与吞吐基准

| 消费者模型 | 精度 | 输入形态 | 实测峰值显存 | 单题均耗时（~25 次前向） | 最低 GPU 要求 |
|---|---|---|---:|---:|---|
| **UniJev-9B**（`cora-9b`） | `bf16` | 8–12 段混合文+图+视频 | **16.46 GB** | ~14s（L40）/ ~11–12.5s（A40 + LRU + `fla-core`） | ≥24 GB（RTX 4090 / A40 / L40 / L40S） |
| **OmniJev-4B**（`v1.1`） | `bf16` | 8–12 段文+多图/视频拼接面板 | **9.36 GB** | ~16s（L40，未启 `fla-core`） | ≥16 GB（RTX 4090 / A40 / L40） |

### 1.2 推荐容器与磁盘规格（RunPod）
- **基础镜像**：`runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`（Python 3.11，CUDA 12.4）。
- **磁盘空间**：容器盘 `40 GB` + 工作卷 `/workspace` `80 GB`（实测总占用约 `35 GB`：Qwen3.5-9B 19.3 GB + Qwen3.5-4B 9 GB + 权重/代码 ~3.5 GB + 阶段 0 视频与切片 ~2.5 GB）。
- **云端选型避坑**：
  - Community 部分宿主机存在驱动/容器不兼容问题（实测曾触发 `CUDA unknown error`），推荐优先使用 **RunPod Secure Cloud**（如 `NVIDIA A40 48GB` / `NVIDIA L40 48GB`）。
  - 每次开新实例必须先跑 5 秒真机 CUDA 张量门控再装环境：
    ```bash
    python3 -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.randn(4,4,device="cuda").mean().item())'
    ```

### 1.3 实例暂停/复用规范（Pause / Resume）
- **优先暂停而非销毁**：阶段性实验跑完后使用 RunPod `podStop` 暂停实例（GPU 费用降为 `$0/hr`，仅收 `/workspace` 80 GB 卷存储费约 `$0.011/hr` ≈ `$0.26/天`），后续可直接 `podResume` 复用同一实例（如当前阶段 0 主实例 `hjy8jagrux5o3n`，Secure Cloud 1× NVIDIA A40）。
- **持久化目录 vs 容器临时层**：
  - **持久保留（`/workspace`）**：仓库代码（`/workspace/stage0_run/repo`）、`UniJev`/`OmniJev` 源码、117 个阶段 0 视频与字幕（`/workspace/stage0_run/videomme`）、HF 权重缓存（`/workspace/hf_cache`，恢复后设置 `export HF_HOME=/workspace/hf_cache` 即可免重复下载 20+ GB 模型）、以及全部 `.jsonl` 断点与结果。
  - **重启重置（容器层 `/usr`）**：`podResume` 后容器层 Python 包与 `ffmpeg` 会重置为镜像初始态，只需重跑一次 `WORKDIR=/workspace/stage0_run bash /workspace/stage0_run/repo/stage_m1/setup_runpod.sh`（约 1 分钟）即可恢复完整运行环境；若原宿主机 GPU 暂满，可通过 HF 私有仓 `cache/stage0_videomme_117.tar` + `checkpoints/` 在任意新 pod 上 3 分钟内无损接续。

---

## 2. 系统工具与锁定 Python 依赖

### 2.1 系统级二进制依赖
```bash
apt-get update -qq && apt-get install -y -qq ffmpeg git unzip
```
（`ffmpeg` / `ffprobe` 用于视频抽帧、切短视频段以及 `OmniJev` 的 `mso.video.video_state` 拼接图生成。）

### 2.2 Python 锁定版本（见根目录 `requirements.txt`）

| 库名 | 锁定版本 | 作用与版本约束说明 |
|---|---|---|
| `torch` / `torchvision` | `2.6.0` / `0.21.0` | 与 `UniJev` 官方训练/评测环境一致，支持 CUDA 12.4 |
| `transformers` | `5.4.0` | **关键锁定**：`Qwen3.5` 多模态底座与 `UniJev` 编译器依赖 `5.4.0` |
| `peft` | `0.18.1` | 加载 `UniJev` 与 `OmniJev` 的 rank-32 LoRA 权重 |
| `accelerate` / `safetensors` / `tokenizers` | `1.15.0` / `0.8.0` / `0.22.2` | 模型权重高效加载与分词 |
| `huggingface-hub` / `hf_transfer` | `1.7.1` / latest | 高速拉取模型与同步私有 HF 仓库（配合 `HF_HUB_ENABLE_HF_TRANSFER=1`） |
| `av` / `Pillow` / `numpy` | `16.1.0` / `12.3.0` / `2.2.6` | 视频/图像解码与数值计算 |
| `pyarrow` / `pandas` / `remotezip` | latest | 读取 Video-MME parquet 与按需 ZIP64 HTTP Range 精准提取视频 |
| `fla-core` / `flash-linear-attention` / `einops` | `--no-deps` | 激活 `Qwen3.5` 的 Triton `chunk_gated_delta_rule` 与 `FusedRMSNormGated` 线性注意力快速核（需加 `--no-deps` 防改写 `torch`/`transformers`） |

> 注：
> 1. 基础镜像自带的 `torchaudio 2.4.1` 会在升级 `torch==2.6.0` 时报一次 pip 依赖提示，本阶段（Trimodal）不使用 `torchaudio`，可安全忽略；进入阶段 2 音频盘（`Qwen-Audio-3.1-Jev`）时再同步升级 `torchaudio==2.6.0`。
> 2. **不要安装 `causal-conv1d` 预编译 wheel**：实测 `v1.5.2 / v1.6.0 / v1.7.0` 预编译包均与 `torch==2.6.0+cu124` 存在 C++11 ABI 冲突（`undefined symbol ... basic_string`）。在 `transformers==5.4.0`（`modeling_qwen3_5.py`）中，`chunk_gated_delta_rule`（由 `fla-core` 提供）与 `causal_conv1d_fn` 是**独立分支调度**的，因此只装 `fla-core` 即可无冲突激活线性注意力 Triton 加速，而短因果卷积安全回退至 PyTorch 实现。

---

## 3. 外部代码库、模型权重与私有缓存清单

### 3.1 外部依赖仓库
- `https://github.com/wjnwjnwj/UniJev`（复旦大学，`arXiv:2610.25784`）
- `https://github.com/tinnel123666888/OmniJev`（北京中关村学院 × 中科院自动化所 × 智进化，`https://omnijev.net/`，Apache-2.0）

### 3.2 公开模型与数据集仓库（均非门控）

| 资产 | HuggingFace Repo ID | 版本/文件 | 体积 | 许可 |
|---|---|---|---|---|
| 底座 9B | `Qwen/Qwen3.5-9B` | `main` | ~19.3 GB | Apache-2.0 |
| 底座 4B | `Qwen/Qwen3.5-4B` | `main` | ~9.0 GB | Apache-2.0 |
| 主 Trimodal #1 | `wjnwjnwj/UniJev` | `cora-9b/`（+ `cora-2b/`） | ~2.5 GB | 无显式 LICENSE（学术评测前向作者确认） |
| 主 Trimodal #2 | `tinnel123/OmniJev` | `--revision v1.1` | ~0.9 GB | Apache-2.0 |
| 辅助迁移 A | `internlm/Intern-Decision-4B` | `main` | ~8.5 GB | Apache-2.0 |
| 辅助迁移 B | `FunAudioLLM/Qwen-Audio-3.1-Jev` | `main` | MoE 35B-A3B | CC-BY-NC-SA-4.0 |
| 底层数据集 | `lmms-eval/Video-MME` | `videomme/test-*.parquet` + `subtitle.zip` + `videos_chunked_01..20.zip` | 完整 ~100 GB（阶段 0 仅需 1.23 GB） | 研究使用 |

### 3.3 本项目自有双端仓库（数据缓存 + 断点 + 权重 + 结果）
- **GitHub 代码与轻结果主仓**：`https://github.com/GuihaiChen1998/toxic-jev`
- **HuggingFace 私有大文件/断点/模型仓**：`https://huggingface.co/UUUooUUU/trimodal-jev-toxicity-isolation`
  - `cache/stage0_videomme_117.tar`（1.23 GB）：已预打包全部 117 个阶段 0 视频 + 字幕，新开任何 pod 可通过 `--from_hf_cache` 秒恢复，免去扫 20 个原始分包；
  - `checkpoints/`：阶段 0 实时自动备份的 `stage0_*_calib.jsonl` / `stage0_*_eval.jsonl` 断点（以及阶段 1 训好的轻量策略权重）；
  - `results/`、`data/`、`docs/`、`stage_m1/`、`stage_0/`：与 GitHub 保持同步。

---

## 4. 关键工程兼容性补丁与性能优化（已集成至代码）

1. **`OmniJev-4B` 在 `transformers==5.4.0` 下的缓存兼容补丁**（见 `stage_m1/run_smoke_omnijev.py` 中的 `patch_omnijev_expand_cache()`）：
   - 原版 `OmniJev/mso/branch.py:58` 遍历 `cache.layers`，但在 `transformers==5.4.0` 中 `Qwen3_5DynamicCache` 直接在 `cache` 属性上存列表张量。
   - 补丁自动检测 `hasattr(cache, "layers")`，否则沿 batch 维（`dim >= 2` 且 `shape[0] == 1`）递归复制缓存属性，**完整保留 `OmniJev` 的精确序无关 `ask_branch` 推理路径**。
2. **内存媒体解码 LRU 缓存 + OpenMP 线程限制 + `fla-core` 三级优化实测（A40 48GB，300 题 Eval 全量统计）**：
   - **原始基线**（无缓存、无 `fla-core`）：均值 **`47.45s/题`**（中位 `47.86s`），GPU 利用率 15%–28%，宿主机 load average > 47。
   - **一级优化（+64-entry LRU 媒体解码缓存 + `OMP_NUM_THREADS=4`）**（见 `stage_0/run_stage0.py` 中的 `install_media_decode_cache()`）：数值 100% 比特一致，均值降至 **`24.79s/题`**（中位 `19.33s`，提速 **2.5×**），GPU 利用率升至 64%–90%。
   - **二级优化（+`fla-core` Triton 线性注意力核）**：安装 `pip install --no-deps fla-core flash-linear-attention` + `einops`，启用 `chunk_gated_delta_rule` 与 `FusedRMSNormGated`，均值再腰斩至 **`12.20s/题`**（中位 `12.24s`，累计提速 **3.9×**）；按此速率在 A40 上跑完整 350 题阶段 0 仅需 **~71 分钟（约 `$0.70`）**。
3. **`UniJev` 编译器重复引用防篡改**：
   - `UniJev` 编译器会就地将 `image_url` 改为 `image`；构造多副本视觉 echo 时，必须在传入前对每个 `content_item` 做 `copy.deepcopy`。
4. **标准库 `test` 模块冲突规避**：
   - 加载 `UniJev/test/eval.py` 必须使用 `importlib.util.spec_from_file_location`，禁止 `from test.eval import ...`。

---

## 5. 一键复现与断点续跑标准流程

```bash
# 1. 拉取项目并安装锁定依赖
git clone https://github.com/GuihaiChen1998/toxic-jev.git /workspace/stage0_run/repo
WORKDIR=/workspace/stage0_run bash /workspace/stage0_run/repo/stage_m1/setup_runpod.sh
export HF_HOME=/workspace/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

# 2. 快速恢复阶段 0 的 117 个视频 + 字幕（二选一）
# 方式 A（推荐，从私有 HF 缓存 10 秒恢复，需 HF_TOKEN）：
python3 /workspace/stage0_run/repo/stage_0/fetch_stage0_videos.py \
  --chunk_map /workspace/stage0_run/repo/data/stage0_video_chunk_map.json \
  --out_dir /workspace/stage0_run/videomme \
  --from_hf_cache UUUooUUU/trimodal-jev-toxicity-isolation
# 方式 B（无 HF_TOKEN 时直接按需 HTTP Range 提取 1.2 GB）：
python3 /workspace/stage0_run/repo/stage_0/fetch_stage0_videos.py \
  --chunk_map /workspace/stage0_run/repo/data/stage0_video_chunk_map.json \
  --out_dir /workspace/stage0_run/videomme --workers 4

# 3. 本地单测（验证 v4b 数学核心）
python3 /workspace/stage0_run/repo/stage_m1/test_toxicity.py

# 4. 运行阶段 0（支持中断后直接重跑自动断点续跑）
python3 /workspace/stage0_run/repo/stage_0/run_stage0.py \
  --consumer unijev9b \
  --workdir /workspace/stage0_run \
  --calib_json /workspace/stage0_run/repo/data/stage0_calib_50.json \
  --eval_json /workspace/stage0_run/repo/data/stage0_eval_300.json \
  --video_dir /workspace/stage0_run/videomme/videos \
  --subtitle_dir /workspace/stage0_run/videomme/subtitles

# 5. 离线统计（95% Bootstrap 置信区间 + 校准量收敛曲线 + 双口径 rho 扫描 + Kill 线）
python3 /workspace/stage0_run/repo/stage_0/analyze_stage0.py \
  --calib_jsonl /workspace/stage0_run/stage0_unijev9b_calib.jsonl \
  --eval_jsonl /workspace/stage0_run/stage0_unijev9b_eval.jsonl \
  --out_json /workspace/stage0_run/stage0_unijev9b_analysis.json
```
