# E0008: H-M: softround での DD の評価のずれ (連続値 vs 整数) を直すと、潜在の適応で DD が効くか

| 項目 | 内容 |
|---|---|
| ID | E0008 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | done |
| wandb | [group E0008](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0008) |
| コード | commit `428e352` (branch `phase/P01-dd-headroom`) |
| 設定 | `configs/coolchic/E0008_dd-hard-softround.yaml` |
| コマンド | `scripts/tmux/run.sh E0008-finetune python scripts/coolchic/finetune_batch.py configs/coolchic/E0008_dd-hard-softround.yaml` |
| 出力 | `outputs/E0008/` |

## 目的・仮説

観察 (E0006 の最初の試行と手順走査):
- 学習可能な DD の混合率 α (y0) は、softround では 0.05 → 0.62 と大きくなった。hardround (STE) では 0.05 → 0.037 と小さくなった。
- from-scratch の DD 学習 (softround が大半) は、ベースラインより RD が悪かった (+0.3〜+0.7%、単発)。

仮説 H-M: softround 中の潜在は、丸め前の連続値にノイズを足した値である。この値では、隣どうしの整数の違いがぼやけ、「隣の値をコピーする」辞書成分が実際より当たって見える。そのため、softround で学習すると α が過大になり、潜在も復号器が見る整数の記号に合わない方向へ動く。

確かめること:
- H-M1: 辞書の部分だけを straight-through の丸め値で評価すると (`hard: true`)、softround 中も α が過大にならない。
- H-M2: そのうえで潜在を softround で動かせると (hardround のみの E0006 より大きく動く)、DD の利得は E0006 (float 段階で −0.07 pt 程度) より大きくなる。
- 対照: 同じ手順の DD なし (j0p、2 seed) と、従来どおり連続値で評価する DD (w2-soft)。w2-soft が j0p より悪く、w2-hard が j0p より良ければ、ずれが原因だったことになる。

## 方法・設定

- 開始状態: E0001 (Kodak dev 6 枚、λ=1e-3、10k itr)。
- 追加学習 (`scripts/coolchic/finetune.py`):
  - softround を 1500 itr。温度 0.08、ノイズ 0.15 で固定 (本学習の終点の値)。lr 1e-3 の cosine。相の中で最良だった状態を残す。
  - その後、hardround を 300 itr (lr 1e-4)。
  - 全モジュールを学習する。最後に NN を量子化する。
- 条件:

| 名前 | DD | 辞書が見る値 |
|---|---|---|
| j0p (seed 0, 1) | なし | - |
| w2-soft | 局所窓 r=2、学習可能 α・gate・γ (param_scale 10) | Cool-chic の連続値 (従来) |
| w2-hard | 同上 | straight-through の丸め値 |
| s32-hard | 非局所検索 r=32、coarse+tmpl、top-8 | straight-through の丸め値 |

- 主指標: float の NN での J の変化 (dJf) の、j0p (2 seed 平均) との差。NN 量子化後の値 (dJ) も併記する。

## 結果

全 30 本 (6 枚 × 5 本)、λ=1e-3。wandb は [group E0008](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0008)。
集計は `python scripts/coolchic/summarize_finetune.py outputs/E0008/results.csv`。

この手順 (softround 1500 + hardround 300) では、DD なしの j0p 自体が収束済みの状態を悪くした。
float の dJf は kodim03 +1.21%、kodim08 +1.05%、kodim19 +1.00%、kodim23 +0.98%、kodim13 +0.38%、kodim01 −0.16%。
j0p の 2 seed の差も 1 本あたり sd 0.059 pt と、E0006 (hardround のみ、0.003 pt) の 20 倍になった。

variant − j0p (float の dJf、pt):

| 画像 | w2-soft | w2-hard | s32-hard |
|---|---|---|---|
| kodim01 | −0.056 | +0.021 | −0.074 |
| kodim03 | −0.147 | −0.179 | −0.103 |
| kodim08 | −0.221 | −0.236 | −0.364 |
| kodim13 | −0.081 | −0.121 | −0.109 |
| kodim19 | −0.257 | −0.070 | −0.104 |
| kodim23 | −0.024 | +0.051 | −0.010 |
| 平均 (勝ち) | −0.131 (6/6) | −0.089 (4/6) | −0.127 (6/6) |

- 同じ潜在を ARM だけで符号化すると、j0p より w2-soft +0.030、w2-hard +0.065、s32-hard +0.255 pt 悪い。
  s32-hard では潜在が辞書に合わせて大きく動き、ARM にとっては不利な配置になった。
- NN 量子化後 (seed の sd 0.17 pt): w2-soft −0.169 (6/6)、w2-hard −0.043 (3/6)、s32-hard −0.012 (2/6)。
- 学習した y0 の α (b=1): w2-soft 0.155、w2-hard 0.178、s32-hard 0.193。γ は 0.35・0.39・0.65。

## 考察

- H-M1 は支持されない。辞書を整数で評価しても (hard)、softround 中の α は小さくならなかった (0.155 → 0.178)。
  動機になった「softround で α が 0.62 まで大きくなる」現象は、この手順と設定 (param_scale 10、softround の温度・ノイズは本学習の終点の値) では再現しなかった。
- H-M2 も支持されない。
  - w2-hard の利得 (−0.089) は w2-soft (−0.131) より小さく、E0006 の w2 (hardround のみ、λ=1e-3 で −0.085) と同程度。
  - s32-hard (−0.127) も E0006 の s32 (λ=1e-3 で −0.177) より小さい。
  - softround で潜在を大きく動かしても、DD の利得は増えない。
- この手順そのものが収束済みの状態を約 1% 悪くするので、fine-tune には E0006 の hardround だけの手順を使う。
  最初から学習する場合 (E0004) に softround 中の辞書の扱いがどう効くかは、別に確かめる必要が残る。
- s32-hard で ARM だけの符号化が +0.26 pt 悪くなったことから、softround では潜在が辞書に合わせて動く余地が大きい。
  ただしその動きは、DD のレートで見ても j0p に対する利得を増やしていない。

## 次のアクション

- fine-tune の比較はすべて E0006 の手順 (hardround 2000 itr) で行う (E0010・E0012・E0013・E0015・E0017)。
- 最初から DD 込みで学習する E0004 を組み直すときは、softround の区間での辞書の扱い (soft / hard) を条件に入れる。
