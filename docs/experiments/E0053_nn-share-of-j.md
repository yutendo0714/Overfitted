# E0053: NN のビットと量子化の費用が J に占める割合 (E0001 の HOP、λ 5 点)

| 項目 | 内容 |
|---|---|
| ID | E0053 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | planned |
| wandb | [group E0053](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0053) |
| コード | commit `-` (branch `phase/P01-dd-headroom`) |
| 設定 | なし (引数のみ) |
| コマンド | `scripts/tmux/run.sh E0053-nn-share env CUDA_VISIBLE_DEVICES= python scripts/coolchic/nn_share.py E0053 'outputs/E0001/kodak/*/lmbda-*'` |
| 出力 | `outputs/E0053/` |

## 目的・仮説

P02 (低レートでのネットワークのビット) の動機と上限を、再現できる形で固める。

- 「NN がただなら」の上限: 送るネットワークのビットが J に占める割合を、λ ごと・モジュールごと (ARM・IFCE・合成器・アップサンプリング) に出す。
  - これまでの値 (E0044 の追加、P01 のまとめの下書き) は、その場の集計だった。ここで、符号そのもののビット (`true_nn_bits`) で数え直す。
- 量子化の費用: 学習の終わりの full precision のモデルと、量子化 + RDOQ の後のモデルの、J の差 (NN のレートを除く)。
  - 仮説 H-Q1: 量子化の費用は NN のレートよりずっと小さい (kodim23・λ=2e-2 の下見で、J の 0.8% 対 32%)。
  - そうなら、MIRC 型の量子化を意識した学習 (重みにノイズを足す) は、それだけではほとんど得をしない。効くのは、送るビットを減らすこと (レートの項を学習に入れること) になる。

## 方法・設定

- 対象: E0001 (HOP、1 万回) の終わった状態すべて (Kodak、λ 1e-4・4e-4・1e-3・4e-3・2e-2)。
- J = MSE + λ (潜在のビット + NN のビット) / 画素数 (Cool-chic の loss の 1/1000)。
  - MSE と潜在のレートは、量子化 + RDOQ の後の値 (encode.log の RDOQ の最後の行 = results_encoder.tsv)。
  - NN のビットは、frame_encoder.pt の整数・刻み・exp-Golomb の次数から数えた符号長 (`nn_rate.true_nn_bits`)。
- 量子化の費用 = (量子化 + RDOQ の後の MSE + λ·潜在) − (学習の最後のフェーズの終わりの MSE + λ·潜在)。encode.log の「Results at the end of the phase」の最後の表を、full precision の値とする。
- 解析: [`scripts/coolchic/nn_share.py`](../../scripts/coolchic/nn_share.py)。GPU は使わない。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
