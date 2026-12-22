# E0000: 環境・ワークフローのスモークテスト

| 項目 | 内容 |
|---|---|
| ID | E0000 |
| 日付 | 2026-12-22 |
| フェーズ | P00 |
| 状態 | running |
| wandb | [group E0000](https://wandb.ai/mayuyuto0714-waseda-university/overfitted/groups/E0000) |
| コード | commit `-` (branch `phase/P00-setup`) |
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

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
