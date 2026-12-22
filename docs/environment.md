# 環境

2026-12-22 時点。変更したら更新する。

## マシン

| 項目 | 値 |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER × 1 (16 GB, compute capability 8.9 / Ada) |
| NVIDIA ドライバ | 580.196.07 (CUDA 13.0 まで対応) |
| CPU | AMD Ryzen 7 5700X (8 コア / 16 スレッド) |
| メモリ | 46 GiB (+ swap 2 GiB) |
| OS | Ubuntu 26.04 LTS (kernel 6.8.0-111) |
| ディスク | `/workspace` と `/dpl` は同一ボリューム (7.3 TB, 空き約 4.1 TB)。`/` は空き約 538 GB |
| システム CUDA toolkit | 12.4 (`/usr/local/cuda`; `nvcc` は PATH 外) |
| ツール | tmux 3.6, git 2.53, gcc 15.2, cmake 4.2.3, ffmpeg 8.0.1 |

研究専用マシンなので、CPU と GPU は自由に使ってよい。

注意: システムの nvcc 12.4 は gcc 15 をホストコンパイラとしてサポートしていない。自前の CUDA 拡張をビルドする
必要が出たら、pip の CUDA 13 toolchain を使うか、古い gcc を入れて対処する。

## Python 環境

- **Python 3.12.13** (pyenv で導入済み、`.python-version` で固定) + venv (`.venv/`)
  - 理由: PyTorch をはじめ主要ライブラリのサポートが安定している。Cool-chic (torch>=2.11) もこの上で動く。
- **PyTorch 2.14.1+cu130 / torchvision 0.29.1+cu130** (cuDNN 9.24, Triton 3.8)
  - ドライバの上限 CUDA 13.0 に合わせて cu130 ビルドを固定した (`requirements/torch-cu130.txt`)。
  - PyPI 既定の torch 2.16.0 は CUDA 13.2 ランタイムに依存し、公開から5日 (2026-12-17 公開) で、
    対応する torchvision もまだ出ていないため見送った。
  - 動作確認: fp32 matmul 21.8 TFLOP/s (TF32 無効)、cuDNN conv の順伝播・逆伝播、`torch.compile`、
    torchvision ops。
- 主な依存: wandb 0.32.0, numpy 2.5.5, scipy 1.18.1, omegaconf 2.4.0, pytorch-msssim 1.0.0,
  pandas 3.1.2, matplotlib 3.11.2, huggingface_hub 2.8.0 (全量は `requirements/lock.txt`)
- 構築: `scripts/setup/create_env.sh` (lock から完全に再現: `--locked`)
- 有効化: `source scripts/activate.sh` (venv + `.env` + `OVF_*` / `WANDB_*` 変数)

## 認証

| サービス | 状態 |
|---|---|
| wandb | `~/.netrc` でログイン済み (user `mayuyuto0714`, 既定 entity `mayuyuto0714-waseda-university`) |
| Hugging Face | `.env` の `HF_TOKEN` (gitignore 済み、パーミッション 600、fine-grained トークン) |

## 参照実装の実行環境

| 実装 | 依存 | 方針 |
|---|---|---|
| Cool-chic 5.0.1 | torch>=2.11, einops, fvcore, ConfigArgParse, constriction==0.4.2, pytest-order | 本 venv と両立する。使うときに追加依存を入れる |
| C3 | JAX 0.4.24 + TensorFlow 2.17 + numpy 1.25 (作者は Python 3.10 で検証) | 動かす場合は別 venv (`.venv-c3`, pyenv 3.10.20) |
