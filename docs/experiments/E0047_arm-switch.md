# E0047: ARM を途中で共有 ARM に切り替える: 普通に学習したあとで共有 ARM に固定し、潜在と合成を合わせ直せば、ARM のビットを消せるか

| 項目 | 内容 |
|---|---|
| ID | E0047 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0047](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0047) |
| コード | commit `7269505` (branch `phase/P01-dd-headroom`)。`src/overfitted/coolchic/shared_arm_patch.py` (切り替えのモード) |
| 設定 | [`configs/coolchic/E0047_arm-switch.yaml`](../../configs/coolchic/E0047_arm-switch.yaml) |
| コマンド | `python scripts/coolchic/encode_batch.py configs/coolchic/E0047_arm-switch.yaml` (tmux の `E0047-arm-switch`)。集計は `python scripts/arm/encode_table.py --exp E0047 --lmbda 0.02` |
| 出力 | `outputs/E0047/kodak/<画像>/<変種>/rep0/lmbda-<λ>/`、`outputs/E0047/results.csv` |

## 目的・仮説

E0045 では、ARM を最初から固定して符号化した。kodim01 の λ=2e-2 の結果は次のとおり。
- その画像自身の最終の ARM (E0001) を固定しても、J は HOP と同じ (−0.2%) にとどまる。
  E0001 から ARM のビットだけを引いた J (−6.6%) には遠い。潜在のビットは +19% だった。
- 共有 ARM では +2.9% で、HOP に負けた。
- E0001 の潜在と合成は、自分の ARM を固定した問題でも実行可能な解である。それでも最初からの最適化はそこに届かない。
  負けの原因は ARM そのものではなく、最適化の経路にある。
  - ARM が潜在と一緒に動くと、学習の初めは分布が広く、潜在が育ちやすい。最終の ARM は 0 に鋭く尖っていて、最初から固定すると潜在が育ちにくい、と考えられる。

デコーダが見るのは、最後の潜在と固定の ARM だけである。符号器は途中まで普通に ARM を学習してよい。
そこで、段 0 (8,100 回) を普通に学習したあとで ARM を切り替えて固定する。そのあと追加の 3,000 回で、潜在と合成を合わせ直す。

- H-SW1 (経路): 同じ run で学習した ARM を切り替えの時点で固定し、送らない (switch-keep、oracle)。
  この J は、「HOP から ARM のビットを引いた J」に近い (kodim01 で −6.6%、kodim23 で約 −18%。差が 1.5 pt 以内)。
- H-SW2 (共有 ARM): 共有 ARM に切り替えると (switch-shared)、J は HOP (E0001 と、回数をそろえた hop-13k の両方) より小さい。
  2 枚とも、−1.5% より大きく下がる。
- H-SW3 (対照、2 回目): 共有 ARM は、移植 (kodim02 の ARM) とランダム (初期化のまま) より良い。
- 揺れ: 最初からの符号化どうしの J の差は 0.3〜3.4% (E0033、λ=1e-3)。E0045 の hop (2 本目) で、λ=2e-2 での揺れも見る。

## 方法・設定

- 画像: kodim01・kodim23、λ=2e-2 (E0045 と同じ)。結果を見て、λ・画像を広げる。
- 符号化: Cool-chic 5.0.1、HOP、10k itr (warm-up 1,400 回、段 0 が 8,100 回、段 1 (hard rounding) が 500 回)。
- 切り替え (`shared_arm_patch.enable(path, switch=...)`):
  - warm-up と段 0 では、ARM は Cool-chic のもので、普通に学習する (初期化も Cool-chic のまま)。
  - 段 0 が終わったら、ARM・IFCE を固定の ARM に入れかえ、requires_grad を False にする。
  - 追加の段: 3,000 回。lr は 3e-3 から cosine で下げる。soft rounding の温度と雑音は、段 0 の終わりの値 (0.08、0.15) に固定する。
  - そのあと段 1 (500 回)。量子化と RDOQ からは ARM を外す (E0045 と同じ)。全体は 13,400 回。
- 変種 (1 回目):
  - switch-keep (oracle): 切り替えの時点の、その run 自身の ARM を、最も細かい刻みにそろえて固定する。送らない。
  - switch-shared: E0044 の共有 ARM (hop)。追加の段の lr は 3e-3。
  - switch-shared-lr01: 同じで、lr 1e-2 (段 0 の最初の lr)。
    - 試走 (kodim23、n_itr 3000、追加 300 回、lr 3e-3) では、切り替えた直後に潜在のビットが +86% 跳ね (0.0345 → 0.0643 bpp)、300 回ではまったく戻らなかった。
  - hop-13k (回数の対照): 素の HOP を 13k itr (段 0 が 11,100 回) で。ARM は送る。
- 2 回目 (共有 ARM に見込みがあれば): switch-kodim02 (移植: kodim02 の E0001 の ARM)、switch-init (ランダム: Cool-chic の初期化 seed 0)。
- 比較: エンコーダ側の J = MSE + λ·レート (`scripts/arm/encode_table.py`)。
  - E0001 の HOP との差、および E0001 から ARM・IFCE のビットを引いた J (実在しない参照) との差を出す。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
