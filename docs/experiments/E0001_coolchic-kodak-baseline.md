# E0001: Cool-chic 5.0.1 ベースライン (Kodak 24枚 × 5λ, HOP, 10k itr)

| 項目 | 内容 |
|---|---|
| ID | E0001 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0001](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0001) |
| コード | commit `ff1707e` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/coolchic/E0001_kodak-baseline.yaml`](../../configs/coolchic/E0001_kodak-baseline.yaml) |
| コマンド | `scripts/tmux/run.sh E0001-baseline python scripts/coolchic/encode_batch.py configs/coolchic/E0001_kodak-baseline.yaml` |
| 出力 | `outputs/E0001/kodak/<stem>/lmbda-<λ>/` (cc_encode の workdir 一式 + `encode.log`, `train_curve.csv`)、一覧は `outputs/E0001/results.csv` |

## 目的・仮説

P01 の Dynamic Dictionary (DD) 余地調査 (E0003) と符号量の分析 (E0002) の土台になる、
Cool-chic 5.0.1 の学習済み状態 (`0000-frame_encoder.pt`) とビットストリームを作る。同時に次を確かめる。

1. 公式の結果 (`third_party/Cool-Chic/results/v5.0/image-kodak.tsv`) をどこまで再現できるか。
   n_itr=10k (公式ドキュメントの既定値) で、同じ λ の画像ごとの点と比べる。
   公式結果の n_itr は公開されていない。差が大きければ、学習量が足りないか設定が違うことになり、P01 の結論の前提が変わる。
2. 4 本並列にしたときの実効スループット。P00 では単独実行で kodim01 が 14.3 ms/it だった。
   これを、より大きな実験 (CLIC、DD 込みの共同最適化) の計算見積もりに使う。

期待: 公式の点に近い RD (BD-rate の差は数 % 以内)。デコード後の PSNR は、エンコーダ推定値と一致する。
レートは、実符号化の分だけ 0.3% ほど上振れする (P00 で確認済み)。

## 方法・設定

- コード: Cool-chic `a6fe38a` (v5.0.1+)、PyTorch 2.14.1+cu130、RTX 4070 Ti SUPER。
- データ: Kodak 24 枚 (768×512, RGB 4:4:4)。
  - 開発用 6 枚を先に回す: kodim01 (扉・レンガ)、03 (帽子、平坦)、08 (建物の窓、規則的)、13 (川と山、複雑)、19 (灯台と柵、規則的)、23 (オウム、平坦)。
  - 残りの 18 枚は E0003 で設定を固定した後の評価に使う。
- 設定: `cfg/dec/intra/hop.cfg` (HOP、1943 MAC/pixel)、`--tune=mse`、`--n_itr=10000`、`--start_lr=1e-2` (既定値)。
  λ ∈ {0.02, 0.004, 0.001, 4e-4, 1e-4} (公式 TSV と同じ 5 点)。
- 実行: [`scripts/coolchic/encode_batch.py`](../../scripts/coolchic/encode_batch.py)。
  - 1 GPU で 4 本並列に走らせ、1 ジョブあたり OMP 4 スレッド。
  - 各ジョブの学習曲線と最終値は wandb の run `E0001/kodak/<stem>/lmbda-<λ>` に送る。
- 指標:
  - デコード後の PSNR (RGB、8bit 量子化後) と rate (ビットストリーム全体の bytes ×8 / 画素数)。
  - エンコーダ側の推定値 (latent / NN の内訳つき)。
  - データセット平均は Cool-chic 流 (MSE を画像間で平均してから PSNR に変換、rate は総ビット / 総画素) と画像ごとの平均 (C3 流) の両方を出す。
  - BD-rate は pchip を使う ([`src/overfitted/metrics/bdrate.py`](../../src/overfitted/metrics/bdrate.py))。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
