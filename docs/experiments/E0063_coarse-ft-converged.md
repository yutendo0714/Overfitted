# E0063: 粗い刻み + STE の fine-tune は 10 万回学習した状態でも効くか (E0040 の HOP、λ=1e-3、復号側)

| 項目 | 内容 |
|---|---|
| ID | E0063 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0063](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0063) |
| コード | commit `bee078e` (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/after.sh E0060-qat-ft-b -- E0063-coarse-ft-100k python scripts/coolchic/requant_layer.py E0063 --name hop-100k --runs outputs/E0040/kodak --variant hop --images kodim23 kodim03 kodim01 kodim08 kodim13 kodim19 --lmbdas 0.001 --format layer --shifts 0 1 --ft-itr 300` |
| 出力 | `outputs/E0063/` |

## 目的・仮説

P01 の比較の多くは 1 万回の状態だが、公式の Cool-chic は 10 万回学習する (E0040)。学習後の手段 (層ごとの刻み、粗い刻み + STE の fine-tune) の利得は、よく学習した状態でも残るか。
- 10 万回では潜在のレートが減り (λ=1e-3 で J −2.8%)、NN の構成は同じなので、NN の割合はむしろ大きくなる。利得は残るか、少し大きくなるはず。
- 一方で、よく学習したネットワークは丸めに弱いかもしれない (重みがより細かく合わせ込まれている)。

仮説:
- H-CC1: E0040 の 10 万回の HOP (λ=1e-3、開発用 6 枚) に、層ごとの刻み + 段数 0・+1 + fine-tune をかけると、元のビットストリームより、復号側の J が下がる。利得は、1 万回の状態での同じ手順の利得 (E0061 の λ=1e-3) の 7 割以上。

## 方法・設定

- 状態: E0040 の hop (開発用 6 枚、λ=1e-3、10 万回)。保存された full precision のネットワークから。
- スクリプト: [`requant_layer.py`](../../scripts/coolchic/requant_layer.py) (E0061 と同じ: `--format layer --shifts 0 1 --ft-itr 300`)。
- 基準: 同じ状態の元のビットストリーム (Cool-chic の量子化)。1 万回での比較対象は E0061 の layer の λ=1e-3。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
