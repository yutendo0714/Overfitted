# E0069: 自分の ARM の L1 (c=64) は λ によらず効くか: 開発用 6 枚 × λ 4 点 (4e-3〜1e-4)、単独と粗い刻み + fine-tune の上乗せ (復号側、BD-rate)

| 項目 | 内容 |
|---|---|
| ID | E0069 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0069](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0069) |
| コード | commit `927028b` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/coolchic/E0069_arm-l1-lambda.yaml`](../../configs/coolchic/E0069_arm-l1-lambda.yaml) |
| コマンド | `scripts/tmux/run.sh E0069-encode python scripts/coolchic/encode_batch.py configs/coolchic/E0069_arm-l1-lambda.yaml`、終わったら `requant_layer.py E0069 --name own-l1-64 --runs outputs/E0069/kodak --variant own-l1-64 --images (開発用 6 枚) --lmbdas 0.004 0.001 0.0004 0.0001 --format layer --shifts 0 1 --ft-itr 300` (E0061 と同じ設定) |
| 出力 | `outputs/E0069/` |

## 目的・仮説

学習側の最良の手段は、自分の ARM に L1 (c=64、正確な NN のレート) である (E0051: λ=2e-2 の開発用 6 枚で HOP より −2.69%、6/6)。合成器の L1 は効かない (E0052)。
P02 の Kodak 24 枚・λ 5 点の評価の前に、この手段が他の λ でも損をしないか、どれだけ効くかを開発用 6 枚で確かめる。

- L1 の項 λ·c/画素数·Σ|p| はレートの項と同じ単位なので、同じ c で λ に自動で合うはず (E0050: 差分 ARM + L1 は λ=4e-3・1e-3 で疎さをレートに合わせた)。
- 利得は、J に占める ARM のビットの割合 (E0053: λ=1e-4〜2e-2 で 1.1・1.9・2.7・5.0・12.2%) に比例すると見込む。λ=2e-2 の比 (2.69 / 12.2 = 0.22) をそのまま使うと、4e-3 −1.1%、1e-3 −0.6%、4e-4 −0.4%、1e-4 −0.24%。
- 高いレート (λ 小) では ARM の当てはまりが潜在のレートに強く効くので、L1 の損 (潜在のレートの増加) が相対的に大きくなるかもしれない。

仮説:
- H-LL1: own-l1-64 は、4 つの λ のどれでも、6 枚の平均で HOP (E0001) より J が低い。BD-rate (λ 5 点、2e-2 は E0051) は −1.0% 以下。
- H-LL2: 利得 / (J に占める ARM・IFCE の割合) は、λ によらずほぼ一定 (0.1〜0.4)。
- H-LL3: own-l1-64 + 粗い刻み + fine-tune は、HOP + 粗い刻み + fine-tune (E0061 の layer) より、どの λ でも 6 枚の平均で J が低い。BD-rate (HOP の元のビットストリームに対して) で 0.5 pt 以上良い。
- 注意: HOP の基準は 1 本 (E0001) だけで、λ=2e-2 では HOP 2 本の差が画像ごとに ±0.5〜1.5% ある (Cool-chic には seed がない)。高いレートでは差は小さいと見込むが、測っていない。6 枚の平均と BD-rate で判定する。

## 方法・設定

- 状態: 開発用 6 枚 (kodim23・03・01・08・13・19)、λ=4e-3・1e-3・4e-4・1e-4、1 万回。変種は E0051 の own-l1-64 と同じ (`delta_arm: {path: null, l1_bits: 64}`、`delta_codec: {exact_rate: true}`)。2 並列、λ の大きい順。
- その後、各状態に [`requant_layer.py`](../../scripts/coolchic/requant_layer.py) (E0061 と同じ: 層ごとの刻み、段数 0・+1、300 回の fine-tune)。
- 比べる値 (復号側):
  - own-l1-64 単独: E0001 の HOP に対する J の差と BD-rate。
  - own-l1-64 + 後処理: E0001 の HOP の元のビットストリームに対する J の差と BD-rate。HOP + 後処理 (E0061 の layer) と並べる。
  - λ=2e-2 の値は E0051 (own-l1-64) と E0062 (own-l1-64 + 後処理)。
- 費用: 24 本 × 約 20 分 (GPU は E0001 の残り・E0068 と共有) / 2 並列 ≈ 4 時間。後処理は 1 状態 8 分ほど。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
