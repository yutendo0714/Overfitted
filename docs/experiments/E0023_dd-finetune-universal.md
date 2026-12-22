# E0023: 共有ヘッド (E0022、デコーダに固定) を fine-tune の DD に入れる: 共適応・量子化・RDOQ のあとも費用ゼロの利得は残るか

| 項目 | 内容 |
|---|---|
| ID | E0023 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | queued |
| wandb | [group E0023](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0023) |
| コード | commit `d80b414` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/coolchic/E0023_dd-finetune-universal-kodak.yaml`](../../configs/coolchic/E0023_dd-finetune-universal-kodak.yaml)、大きい画像は `-div2k.yaml`・`-clic.yaml` |
| コマンド | `python scripts/coolchic/finetune_batch.py configs/coolchic/E0023_dd-finetune-universal-kodak.yaml` (tmux の `E0023-kodak`、E0010-finetune のあと) |
| 出力 | `outputs/E0023/results.csv` |

## 目的・仮説

E0022 では、他の画像 (Kodak 18 枚) で学習した共有ヘッド (s32 mixr-fc32) を、デコーダに固定する部品として評価した。
固定潜在の結果は次のとおりで、費用ゼロでも効いた。

- Kodak 開発用 6 枚: 主潜在のビットを平均 −0.38%。画像ごとに選んだ最良の正味 (−0.19%) の約 2 倍。
- 大きい自己相似の 4 枚: bias だけ画像ごとに合わせて、画像ごとに学習した最良の正味の 79%。

ここでは、このヘッドを fine-tune の DD (`dd_patch` の cfg `head`) に入れる。
潜在・ARM・合成の共適応、ネットワークの量子化、RDOQ のあとの RD コストで、利得が残るかを見る。
これまでの fine-tune の DD (E0006・E0017・E0020) は、α・幅を画像ごとに学習していた (3〜30 個)。共有ヘッドは何も送らない。

- 基準は E0006 の j0p (同じ開始状態、同じ手順で DD なし)。指標は float の dJ の差 [pt of J]。
- H-UF1: s32-univ − j0p が 12 組 (開発用 6 枚 × λ 1e-3・4e-3) の平均で −0.15 pt 以下 (費用ゼロ)。
  さらに 12 組中 9 組以上で、E0017 の s32-shared の正味 (3 個 = 30 bit を払う。平均 −0.108 pt) より良い。
  - 固定潜在の −0.38% は、λ=1e-3 で約 −0.17 pt に当たる。
  - これまでの fine-tune では、共適応で固定潜在より大きい利得が出ている (E0003 → E0006)。
- H-UF2 (参照の情報の対照): s32-univ − rand8-univ が平均 −0.10 pt 以下。
  rand8-univ は、ランダム参照で学習した共有ヘッド (固定潜在で +0.03%) を使う。
- 記述:
  - bias を合わせる効果。s32-univ-bias の正味 (4 個 = 40 bit) − s32-univ。
  - λ による違い。ヘッドは λ=1e-3 の潜在だけで学習した。λ=4e-3 はその外への転移になる。
  - DD で学習した潜在を ARM だけで符号化したときの悪化 (dJ_arm)。
- 大きい画像 (E0013 の状態 6 枚、λ=1e-3、E0013 の j0p が基準) は、E0013 のキューのあとに回す (tmux の `E0023-large`)。変種は s32-univ と s32-univ-bias。

## 方法・設定

- 開始状態: E0001 の Kodak 開発用 6 枚 (kodim01・03・08・13・19・23)、λ 1e-3・4e-3。E0006 と同じ。
- 手順: E0006 と同じ。hardround 2000 itr、lr 3e-4 (cosine)、全モジュールを学習し、そのあと量子化と RDOQ。
- DD:
  - 候補は、ヘッドの学習時と同じにする。s32 (coarse+tmpl、r=32、k=8)、値は cres、重みは exp(−d/4)。
    これまでの fine-tune (raw、T=1、幅 0.5 b) とは違う。
  - 主潜在の格子だけに使う (`grids: main`)。ヘッドは主潜在で学習したためである。
  - ヘッドの入力 (特徴量 10 個と候補 16 個) は勾配を止める。出力 (α、幅、ARM の成分の μ・b の補正) を通して、潜在・ARM に勾配が流れる。
- 変種:
  - s32-univ: `outputs/E0022/universal/heads/s32_mixr-fc32.pt` を固定して使う。送るものはない。
  - s32-univ-bias: 同じヘッドの出力の bias 4 個を、画像ごとに学習する (param_scale 20)。4 個を送る。
  - rand8-univ (対照): ランダム参照 8 個と、それで学習した共有ヘッド (`rand8_mixr-fc32.pt`)。
- 実装確認 (kodim08、λ=1e-3、hardround 60 itr、bias あり): 量子化・RDOQ まで通り、dJ −0.58%。bias は α の logit が +0.33 動いた。
  - `dd_patch` のヘッドの計算は、固定潜在の解析 (`learned_gate.Gate.bits`) と記号ごとに一致することをテストで確かめた。
- コード: `src/overfitted/coolchic/dd_patch.py` (cfg `head`、`head_adapt`、`grids: main`)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
