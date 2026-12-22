# E0000: 環境・ワークフローのスモークテスト

| 項目 | 内容 |
|---|---|
| ID | E0000 |
| 日付 | 2026-12-22 |
| フェーズ | P00 |
| 状態 | done |
| wandb | [group E0000](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0000) |
| コード | commit `1f63aed` (branch `phase/P00-setup`, dirty なし) |
| 設定 | `configs/smoke.yaml` |
| コマンド | `scripts/tmux/run.sh E0000-smoke python scripts/smoke_test.py` |
| 出力 | `outputs/E0000/kodak/kodim01/` |

## 目的・仮説

研究用の実験基盤が端から端まで動くことを確かめる。研究上の仮説はない。

- GPU 上の PyTorch (2.14.1+cu130) で、画像1枚に対する最適化ループが回る
- `/dpl` の評価画像を `overfitted.data` から読める
- PSNR と MS-SSIM が計算できる
- `start_run` で wandb run (group `E0000`) と `outputs/E0000/...` が作られ、run から実験記録とコードの commit をたどれる
- tmux ランチャでジョブが起動し、`logs/` にログが残る

## 方法・設定

Kodak `kodim01` (768×512) に、おもちゃのデコーダを 2000 step 過学習させる。デコーダは学習可能な 1/4 解像度の潜在
(8ch) を bilinear で拡大し、1×1 conv → 3×3 conv → 3×3 conv (hidden 16、GELU) で RGB を出す。損失は MSE、
Adam (lr 0.01)。量子化もエントロピー符号化もしないので、レートは測らない (数値に研究上の意味はない)。

## 結果

2026-12-22 10:50 実行。run: [E0000/kodak/kodim01](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/runs/d6ljmje2)、
ログ: `logs/20261222-105010_E0000-smoke.log`

| 項目 | 値 |
|---|---|
| PSNR (RGB, 8 bit に丸めた再構成) | 32.64 dB |
| MS-SSIM | 0.993 |
| パラメータ数 (潜在 + synthesis) | 199,507 |
| 2000 step の時間 | 4.79 s (418 it/s) |
| GPU メモリ最大 | 169 MB |

確認できたこと:

- GPU 上の最適化ループ、`/dpl` の画像読み込み、PSNR / MS-SSIM の計算が動いた
- `outputs/E0000/kodak/kodim01/` に `config.yaml`、`meta.json`、`summary.json`、`recon.png` ができた
- `meta.json` に commit `1f63aed`、branch、`dirty: false`、argv、記録のパス、wandb run の URL が残った
- wandb の run に group `E0000`、notes (記録のパス)、config `_meta` が付いた
- tmux ランチャが session `ovf` にウィンドウを作り、ログの最後に `EXIT 0` が残った

## 考察

基盤は意図どおり動いている。気づいた点:

- W&B の UI は `forge.coreweave.com/wandb/...` で配信されていた。ドキュメントのリンクをこれに合わせた。
- 768×512 画像の小さな conv デコーダが 418 it/s で回り、メモリは 169 MB しか使わなかった。1画像の最適化は GPU を
  ほとんど使い切らないので、本番の実験では複数の画像や λ を並列に流す価値がある。

## 次のアクション

- P01: Cool-chic 5.0.1 を Kodak で再現し、公開されている RD 点と符号化時間をこの GPU で確かめる
