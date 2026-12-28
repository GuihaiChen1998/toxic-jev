#!/usr/bin/env bash
set -euo pipefail

# Reproducible RunPod setup for Stage -1 UniJev-9B smoke test
# Target: 1x 48GB/80GB NVIDIA GPU (e.g. RTX A6000 / A40 / L40S / A100)

WORKDIR="${WORKDIR:-/workspace/trimodal_smoke}"
mkdir -p "$WORKDIR"
cd "$WORKDIR"

apt-get update -qq && apt-get install -y -qq ffmpeg git unzip > /dev/null

pip install -q --upgrade pip
pip install -q \
  torch==2.6.0 torchvision==0.21.0 \
  transformers==5.4.0 peft==0.18.1 accelerate==1.15.0 \
  numpy==2.2.6 Pillow==12.3.0 av==16.1.0 \
  huggingface-hub==1.7.1 safetensors==0.8.0 tokenizers==0.22.2 \
  pyarrow pandas hf_transfer remotezip einops
# Qwen3.5 Triton linear-attention fast path (chunk_gated_delta_rule + FusedRMSNormGated)
# Use --no-deps to prevent overwriting pinned torch==2.6.0 / transformers==5.4.0.
# Note: prebuilt causal-conv1d wheels have C++11 ABI mismatch with torch==2.6.0+cu124,
# and transformers==5.4.0 dispatches fla-core independently of causal-conv1d.
pip install -q --no-deps fla-core flash-linear-attention

if [ ! -d "$WORKDIR/UniJev" ]; then
  git clone --depth 1 https://github.com/wjnwjnwj/UniJev.git "$WORKDIR/UniJev"
fi
if [ ! -d "$WORKDIR/OmniJev" ]; then
  git clone --depth 1 https://github.com/tinnel123666888/OmniJev.git "$WORKDIR/OmniJev"
fi

echo "Setup complete in $WORKDIR"
