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
| Cool-chic 5.0.1 | torch>=2.11, einops, fvcore, ConfigArgParse, constriction==0.4.2, pytest-order | 本 venv と両立する。追加依存は extra `coolchic` として導入済み (`pip install -e ".[dev,coolchic]"`) |
| C3 | JAX 0.4.24 + TensorFlow 2.17 + numpy 1.25 (作者は Python 3.10 で検証) | 動かす場合は別 venv (`.venv-c3`, pyenv 3.10.20) |

## ベンチマーク: Cool-chic 5.0.1 (2026-12-22)

**サニティチェック** (`python -m test.sanity_check`、ログ `logs/20261222-105311_P00-coolchic-sanity.log`): 7 ケースすべて合格
(RGB、`--tune=wasserstein`、YUV420/444 の 8/10 bit、5 フレーム動画)。エンコーダの推定値と実際の復号結果の差は PSNR が 0.01 dB 以内、
レートが +2–3%。警告は `torch.jit.script` の非推奨 (FutureWarning) のみ。将来 torch を上げると Cool-chic が壊れる可能性があるので、
torch の固定を外すときは要確認。

**速度** (`scripts/bench/coolchic_speed.sh`、HOP デコーダ、λ = 0.001、`n_itr=2000`、1プロセス、ログ `logs/20261222-105904_P00-coolchic-bench.log`):

| 画像 | 画素数 | 1 iteration (定常) | 1k iteration | 2k iteration の総時間 | 内訳: warm-up / 量子化 / RDOQ / 復号 | GPU メモリ最大 |
|---|---|---|---|---|---|---|
| Kodak `kodim01` | 0.39 MP | 14.3 ms | 14 s | 86 s | 11.9 / 8.0 / 10.3 / 1.9 s | 0.64 GB |
| CLIC `gian-reto-tarnutzer-45212` | 2.81 MP | 94 ms | 94 s | 424 s | 52.4 / 28.8 / 56.1 / 8.8 s | 4.54 GB |

- 学習の速度は画素数にほぼ比例し、**1k iteration あたり約 35 s/MP**。
- `n_itr` は warm-up を含む総数 (2000 なら warm-up 350 + 本学習 1150 + hard-round 500)。intra プリセットは 2000 以上が必要。
- 2k iteration でも公開 RD 点 (`results/v5.0`、取得時の `n_itr` は不明) にかなり近い:
  kodim01 は 32.31 dB / 0.827 bpp (公開値 32.35 dB / 0.772 bpp)、CLIC 画像は 33.74 dB / 0.479 bpp (公開値 33.88 dB / 0.453 bpp)。

## 同時実行と CUDA MPS (2026-12-22)

Cool-chic 5.0.1 (HOP、Kodak 768×512、λ=1e-3) の学習部分の速度。1 プロセスあたりの ms/iteration で示す。

| 実行方法 | 1 プロセスあたり | 1 ジョブあたりの実効値 |
|---|---|---|
| 1 プロセス (P00) | 14.5 ms/it | 14.5 ms/it |
| 4 プロセス、MPS なし | 86 ms/it | 21.5 ms/it (遅くなる) |
| 4 プロセス、MPS あり | 60 ms/it | 15 ms/it |

- 学習は Cool-chic 側で `torch.compile(mode="reduce-overhead")` と TF32 が有効になっている。1 プロセスで GPU の処理量は頭打ちになる。
- MPS なしで同時に走らせると、GPU の時分割のせいで合計の処理量が落ちる。
- MPS ありなら学習部分は 1 プロセスと同等になる。量子化・RDOQ・ビットストリーム化 (CPU 側、1 ジョブ約 30 s) が重なる分だけ得をするので、バッチは MPS + 4 並列で回す。
- MPS の起動: `nvidia-cuda-mps-control -d`。停止: `echo quit | nvidia-cuda-mps-control`。
  起動後に始めた CUDA プロセスは自動で MPS 経由になる。再起動後は手動で起動し直す必要がある。
- 実行中のバッチ (`scripts/coolchic/encode_batch.py`) を止めるときは、tmux のウィンドウで Ctrl-C を押すか、ドライバの python プロセスに SIGTERM を送る。
  ドライバが子の cc_encode.py をすべて止める。
