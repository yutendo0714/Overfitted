# E0018: 大きい自己相似画像での固定潜在の DD 余地: 探索半径 (32→128) と候補数 (8→32) を広げると増えるか

| 項目 | 内容 |
|---|---|
| ID | E0018 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0018](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0018) |
| コード | commit `c9e7ad6` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/dd/E0018_sweep-large.yaml`](../../configs/dd/E0018_sweep-large.yaml) (大きい画像、k=8)、[`configs/dd/E0018_sweep-k32-kodak.yaml`](../../configs/dd/E0018_sweep-k32-kodak.yaml) (Kodak のみ、k=32) |
| コマンド | `python scripts/dd/headroom.py configs/dd/E0018_sweep-k32-kodak.yaml; python scripts/dd/headroom.py configs/dd/E0018_sweep-large.yaml` (tmux の `E0018-sweep`。大きい画像は E0013 の符号化が終わった分から。再実行すると終わった状態は飛ばす) |
| 出力 | `outputs/E0018/{sweep-large,k32-kodak}/rows.csv.gz` |

## 目的・仮説

E0003 (Kodak) では、固定潜在での DD の余地は小さかった。主潜在で約 −0.07%、kodim08 でも λ=1e-3 で −0.21%。
探索は半径 r=32 (潜在の画素単位)、候補 k=8 に固定していた。
E0013 の大きい画像 (2.3〜2.8 Mpx) では、繰り返しが r=32 より遠くにあるかもしれない。
たとえば DIV2K 0892 の天井の模様、0845 のビルの窓の周期は、y0 で数十〜百画素になりうる。
本実験では、E0013 の符号化済みの状態で、学習なしに次を測る。fine-tune (E0013) の結果を読むための材料にする。

- H-R1: 大きい画像では、探索半径を広げる (32 → 64 → 128) と DD の余地が増える。Kodak (kodim08) ではほとんど増えない。
- H-R2: 候補を増やす (k 8 → 32) と余地が増える (Kodak 2 枚で確かめる)。
- 対立仮説: r と k を広げても増えない。遠くの候補は key が一致しても値が当たらない (r を広げるとランダム参照に近づく)。
- 対照:
  - rand8 (r=32 と r=128)。
  - ARM の平均の位置に幅の違う Laplace を混ぜるだけの arm_tail (γ = 0.5, 2.0)。E0015 の self の固定潜在版。
- 画像間の比較: E0009 の d8 の高い 4 枚 (DIV2K 0828・0892・0845、CLIC vita-vilcina-3055) と低い 2 枚 (DIV2K 0829、CLIC casey-fyfe-999)。
  DD の余地が d8 の順に並ぶかを見る。

## 方法・設定

- 入力: E0013 の符号化済み状態 (λ=1e-3、10k itr、hop) と、参照として E0001 の kodim08・kodim01 (λ=1e-3)。
- 規則 (key は coarse+tmpl):
  - 大きい画像と Kodak 2 枚: win2、rand8-r32、rand8-r128、s32-k8、s64-k8、s128-k8。
  - Kodak 2 枚だけ: s32-k8、s32-k32、s128-k8、s128-k32、rand32-r32。
    k=32 は 2.8 Mpx の画像で約 5 GB が要り、共有の GPU では最初の試行がメモリ不足で止まった (16:14、run は削除)。
- 値は raw・cres。重みは exp(−d/T) (T = 1, 4)、成分の幅は γ b (γ = 0.25, 0.5)。α ∈ {0.01, 0.03, 0.1, 0.2, 0.3}。
- ARM は float の推定。レートは Cool-chic の推定式。
- 集計は E0003 と同じ (`scripts/dd/summarize_headroom.py`)。格子ごとに最良の (規則, 値, 重み, 幅, α) を選んだ値と、全格子で 1 つにそろえた値を出す。
- GPU は E0010・E0013 と共有するので、メモリの上限を 4 GB にする (`max_gb`)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
