# E0008: H-M: softround での DD の評価のずれ (連続値 vs 整数) を直すと、潜在の適応で DD が効くか

| 項目 | 内容 |
|---|---|
| ID | E0008 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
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

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
