# E0049: 低レートでの NN の大きさ: ARM と合成器を小さくすると、λ=2e-2 でどれだけ得をし、どの部品が効くか

| 項目 | 内容 |
|---|---|
| ID | E0049 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0049](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0049) |
| コード | commit `2811643` (branch `phase/P01-dd-headroom`)。Cool-chic のオプションだけで、コードの変更なし |
| 設定 | [`configs/coolchic/E0049_nn-size-low-rate.yaml`](../../configs/coolchic/E0049_nn-size-low-rate.yaml) |
| コマンド | `python scripts/coolchic/encode_batch.py configs/coolchic/E0049_nn-size-low-rate.yaml` (tmux の `E0049-nn-size`)。集計は `python scripts/arm/encode_table.py --exp E0049 --hop E0001 E0049:hop E0045:hop` |
| 出力 | `outputs/E0049/kodak/<画像>/<変種>/rep0/lmbda-0.02/`、`outputs/E0049/results.csv` |

## 目的・仮説

λ=2e-2 では、NN のパラメータのビットが全レートの約半分 (47%、E0001 の Kodak 平均) を占める。HOP の内訳 (kodim23) は、ARM の重み 924 個と IFCE 162 個で約 0.019 bpp、合成器 735 個で約 0.014 bpp。
E0045 のパラメトリックな対照では、HOP の合成器のまま ARM だけを lop の大きさ (ARM 180 個、IFCE 54 個) にすると、kodim01・kodim23 の平均で J が −3.6% (kodim23 −7.1%) だった。
共有 ARM (送らない) は +0.8% で、小さい ARM を送るほうがずっと良い。

Cool-chic の構成 (LOP・MOP・HOP・VHOP) は計算量で選ぶもので、レートでは選ばない。
低レートで NN を小さくするとどれだけ得をし、それが ARM と合成器のどちらから来るのかを、開発用 6 枚で測る。
これは、NN のビットを減らすほかの方法 (E0048 の差分 ARM など) が越えるべき基準にもなる。

- H-NS1: ARM を lop の大きさにすると (arm-lop)、6 枚の平均で J が HOP (2〜3 本の平均) より 1.5% より大きく下がる。
- H-NS2: 合成器を小さくしても (syn-lop)、ARM ほどは効かない。合成器は歪みに直接効くので、ビットの節約を歪みの増加が打ち消す。平均の ΔJ は arm-lop より 1 pt 以上小さい (0 に近いか正)。
- H-NS3: ARM をさらに小さくすると (arm-xs、124 個)、潜在の多い画像では負けるが、平らな画像 (kodim23・kodim03) では arm-lop よりさらに下がる。最良の大きさは画像による。
- 記述: 全体を lop にしたとき (lop) と、部品ごとの効果の和との比較。HOP の揺れ (同じ設定の 2〜3 本)。

## 方法・設定

- 画像: Kodak 開発用 6 枚 (kodim23・03・01・08・13・19 の順に符号化)、λ=2e-2。結果を見て λ=4e-3 に広げる。
- 符号化: Cool-chic 5.0.1、10k itr、E0001 と同じ設定。変種は、Cool-chic のオプションで部品の大きさだけを変える。
  - arm-lop: ARM 6,2 と IFCE の出力 2 (ARM・IFCE 234 個。HOP は 1,086 個)。合成器は HOP。E0045 の hop-armlop と同じ設定 (kodim01・kodim23 は 2 本目)。
  - arm-xs: ARM 4,1 (隠れ層 1 つ) と IFCE の出力 2 (124 個)。
  - syn-lop: 合成器だけ lop (`8-1-linear-relu,3-1-linear-none,3-3-residual-none`)。ARM は HOP。
  - lop: Cool-chic の lop 構成そのまま (ARM と合成器の両方)。
  - hop: 素の HOP をもう一度 (E0001 とあわせて 2 本、kodim01・kodim23 は E0045 とあわせて 3 本)。
- 比較: エンコーダ側の J = MSE + λ·レート (NN のビット込み、`scripts/arm/encode_table.py`)。HOP の全標本の J の平均との差 (dJ_hop)。
  - ARM・IFCE と合成器・アップサンプリングのビット、潜在のビット、PSNR に分けて見る。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
