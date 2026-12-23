# E0068: NN のレートの手段は 10 万回の学習でも効くか (λ=2e-2、kodim23・kodim03: hop・own-l1-64・qat-s1-l1-16 と、その上の粗い刻み + fine-tune)

| 項目 | 内容 |
|---|---|
| ID | E0068 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0068](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0068) |
| コード | commit `5e816f1` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/coolchic/E0068_nn-rate-converged.yaml`](../../configs/coolchic/E0068_nn-rate-converged.yaml) |
| コマンド | `scripts/tmux/run.sh E0068-encode python scripts/coolchic/encode_batch.py configs/coolchic/E0068_nn-rate-converged.yaml`、終わったら `requant_layer.py E0068 --name <variant> --runs outputs/E0068/kodak --variant <variant> --images kodim23 kodim03 --lmbdas 0.02 --format layer --shifts 0 1 --ft-itr 300` を 3 つの状態に (E0061・E0062 と同じ設定) |
| 出力 | `outputs/E0068/` |

## 目的・仮説

E0063・E0067 で、10 万回学習した状態では、学習後の手段 (粗い刻み + STE の fine-tune) の利得が 1 万回の 63% に縮むことがわかった (λ=1e-3)。大きい隠れ層が丸めに弱くなるためである。
P02 の評価を公式と同じ 10 万回で行うなら、学習側の手段 (L1・QAT) がどれだけ残るかが、手段の選び方を左右する。NN のビットが J の 22% を占める λ=2e-2 で確かめる。

- 学習側の手段は、学習の中でネットワークを粗い表現に合わせるので、10 万回でも残るはず。むしろ、長い学習で L1・ノイズに合わせ込む余裕が増え、利得が大きくなるかもしれない。
- 一方で、10 万回では潜在と ARM の当てはまりが良くなり、HOP 自身の J が下がる。NN のビットの割合が変わらなければ利得の比も変わらないが、学習側の手段の代償 (歪みの増加) が、よく学習した状態では相対的に大きくなるかもしれない。

1 万回での値 (E0057 の表、HOP の 2 本の平均に対する %、復号側、λ=2e-2):

| 状態 | kodim23 | kodim03 | 平均 |
|---|---|---|---|
| own-l1-64 | −2.72 | −8.43 | −5.58 |
| qat-s1-l1-16 | −1.10 | −6.75 | −3.93 |

仮説:
- H-CV1 (学習側の手段は残る): 10 万回の own-l1-64 と qat-s1-l1-16 は、10 万回の hop より J が低く、その差 (2 枚の平均) は 1 万回の差の 7 割以上。
- H-CV2 (学習後の手段は縮む): 10 万回の hop に粗い刻み + fine-tune (E0061 の設定) をかけた利得は、1 万回の利得 (E0061 の layer、同じ 2 枚、λ=2e-2) の 4〜8 割。E0063 (λ=1e-3) の 0.63 と同じ程度。
- H-CV3 (組み合わせ): 10 万回でも、学習側の手段 + 粗い刻み + fine-tune が最良で、10 万回の hop より 2 枚の平均で 3% 以上低い。

## 方法・設定

- 状態: kodim23・kodim03 (開発用 6 枚のうち NN の割合が最も大きい 2 枚)、λ=2e-2、10 万回 (n_itr=100000、E0040 と同じ)。
  - hop: Cool-chic そのまま。
  - own-l1-64: E0051 と同じ (自分の ARM に L1、c=64、正確な NN のレート)。
  - qat-s1-l1-16: E0054 と同じ (刻み 1 段粗いノイズの QAT + ARM と合成器に L1、c=16、正確な NN のレート)。
- それぞれに、[`requant_layer.py`](../../scripts/coolchic/requant_layer.py) で層ごとの刻み + 段数 0・+1 + 300 回の fine-tune (E0061・E0062 と同じ設定、`--select` は既定の joint、RDOQ 1 周)。
- 基準: 10 万回の hop の復号の J。1 万回の値は E0057 (状態の単独と + 層)、E0061 (hop + 粗い刻み)、E0062 (own-l1-64 + 粗い刻み) から。
- 2 枚しかないので、平均の比は粗い目安である。画像ごとの値も見る。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
