# E0036: 疎な DD 用の共有ヘッド: 門を通る記号だけで学習する (固定潜在)

| 項目 | 内容 |
|---|---|
| ID | E0036 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0036](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0036) |
| コード | commit `b51a965` (branch `phase/P01-dd-headroom`)。universal_head.py の `train_gate`、sparse_dd.py の名前つきヘッド |
| 設定 | [`E0036_gated-head.yaml`](../../configs/dd/E0036_gated-head.yaml)、[`-after`](../../configs/dd/E0036_gated-head-after.yaml)、評価 [`E0036_gated-eval.yaml`](../../configs/dd/E0036_gated-eval.yaml) |
| コマンド | `universal_head.py` を 2 つの設定 × seed 0・1・2 (`device=cuda`、tmux の `E0036-37-gpu`、E0023-large のあと)、そのあと `sparse_dd.py configs/dd/E0036_gated-eval.yaml` (tmux の `E0036-eval`、CPU) |
| 出力 | `outputs/E0036/gated-s<seed>/heads/`、`outputs/E0036/gated-after-s<seed>/heads/`、`outputs/E0036/eval/rows.csv` |

## 目的・仮説

E0034・E0035 の疎な DD では、門 (log2 b > −3 かつ template がすべて 0 でない) を通る記号だけで探索と共有ヘッドを動かす。
ところが共有ヘッドは、すべての記号で学習したものを使っている。
学習の損失の大半は、門を通らない記号 (ARM が自信を持っていて、DD がほとんど何も足さない記号) から来る。
ヘッドの容量と学習の重みが、使われない記号に割かれている。

門を通る記号だけで学習すれば、ヘッドは使われる場面に特化できる。
さらに、同じ計算量で大きいヘッドを使える。
fc8 のヘッドは 1 記号あたり約 240 MAC (1 画素あたり約 330)、fc32 は約 960 MAC (1 画素あたり約 1,280) である。
記号の 38% だけで動かすなら、fc32 でも 1 画素あたり約 490 MAC で、全位置の fc8 (約 330) とあまり変わらない。

仮説:
- H-GT1 (特化): 門をつけて評価したとき、門を通る記号だけで学習したヘッド (gated) は、すべての記号で学習したヘッド (dense、E0026) より多く節約する。
  - 基準: Kodak 6 枚と大きい 4 枚の両方で、seed 3 本の平均の差が、dense の節約の 10% 以上。
  - 対立: dense のヘッドは、入力の b から「この記号では DD を使わない」ことをすでに学んでいて、そのために使う容量は小さい。そうなら差は出ない。
- H-GT2 (データ量と特化の切り分け): 対照の gated-after は、dense と同じ抽選 (1 状態 131072 記号) のうち、門を通るものだけで学習する。
  - gated は、門を通る記号を 1 状態あたり最大 131072 個使うので、gated-after より学習データが多い (スモークでは約 4 倍)。
  - fc8 は 18 枚でほぼ飽和している (E0028) ので、fc8 では gated ≈ gated-after と予想する。差が出るなら、それは特化の効果である。
  - fc32 はデータ量に制約されている (E0028) ので、gated > gated-after と予想する。
- 記述:
  - 門をつけたときの fc32 と fc8 の差。fc32 の門つきは、計算量で全位置の fc8 と同じくらいになる。
  - gated のヘッドを全位置で使ったとき (Kodak 6 枚、universal_head.py の評価)、門を通らない記号でどれだけ損をするか。

## 方法・設定

- 参照: s8-tmpl (因果の 4 近傍を key にした探索、半径 8、k=8)、フィードバックなし。疎なデコーダと同じ計算になる (E0035 の方法を参照)。
- ヘッド: mixr-fc8 と mixr-fc32 (E0026 と同じ仕様)。学習の設定も E0026 と同じ (Adam、3000 step、lr 0.01、batch 524288、値は cres、T=4)。
- 学習データ: E0026 と同じ Kodak 18 枚の状態 (λ=1e-3)。
  - dense (E0026、seed 0・1・2): 1 状態あたり 131072 記号を無作為に選ぶ。
  - gated: 門を通る記号から、1 状態あたり 131072 記号 (足りない状態はすべて)。
  - gated-after: dense と同じ seed の抽選のうち、門を通る記号だけ。dense が見た門の中の記号と同じものになる。
- 門: `train_gate: {log2b: -3, skip_flat: true}` (dd_patch の `gate_log2b: -3`、`skip_flat: true` と同じ規則)。
- 評価: `sparse_dd.py` で、12 の評価用状態 (Kodak 開発用 6 枚、E0013 の大きい 6 枚、λ=1e-3) の記号ごとの節約を数える。
  - 主な値は、門 (template が 0 でない、かつ b > −3) の中での節約の合計を、主潜在の ARM のビット数で割ったもの [%]。dense の行の `saved_pct × gain_kept` に当たる。
  - b > −3.5・−2.5 の門でも数える。
  - seed 3 本の平均と標準偏差で比べる (E0032 の規則)。
- スモーク (学習 2 状態、5 step): 門を通る記号は 2 状態で 173,324 個 (gated)、43,300 個 (gated-after)。
- 費用: 学習は GPU で、ヘッド 1 本 1 分前後 (E0026 の GPU での実測)。評価は CPU で約 1 時間。
  - はじめ CPU で学習を始めたが、他のジョブと重なって fc8 1 本に 25 分かかったので止め (02:05)、GPU に回した。
  - E0026 の dense のヘッドは、seed 0 が GPU、seed 1・2 が CPU で学習したもの。seed の違いと同じく扱う。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
