# E0012: DD の効果は fine-tune を長くすると伸びるか (潜在の再編成の余地): kodim08・kodim01、hardround 6k / 12k itr

| 項目 | 内容 |
|---|---|
| ID | E0012 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0012](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0012) |
| コード | commit `50c47c0` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/coolchic/E0012_dd-finetune-length.yaml`](../../configs/coolchic/E0012_dd-finetune-length.yaml) |
| コマンド | `scripts/tmux/run.sh E0012-finetune python scripts/coolchic/finetune_batch.py configs/coolchic/E0012_dd-finetune-length.yaml` |
| 出力 | `outputs/E0012/`、一覧は `outputs/E0012/results.csv` |

## 目的・仮説

E0006 では、DD をレートに入れて 2000 itr fine-tune すると、j0p より RD コストが下がった。
効果は float の dJf で kodim08 −0.39 pt (s32)、kodim01 −0.08 pt。
この効果は、潜在 (と ARM など) が辞書に合わせて動いた結果である。
同じ潜在を ARM だけで符号化すると j0p 比 +0.01〜+0.06 pt で、潜在が辞書向きに変わったことを示している。
では、もっと長く学習すれば潜在はさらに辞書向きに再編成され、効果は伸びるのか。

この問いは、最初から DD 込みで学習する E0004 の価値を決める。
最初からの学習は実行ごとのばらつきが大きく、小さな効果を測るには繰り返しが多く要って高くつく。
同じ開始状態からの対比較なら、ぶれは 0.005 pt と小さいので、学習の長さへの依存を安く測れる。

- H-L1: 効果は長さとともに伸びる。たとえば kodim08 で −0.39 (2k) → −0.6 (6k) → −0.8 pt (12k)。
  潜在の再編成がまだ途中ということで、最初からの共同学習 (E0004) でさらに大きくなる見込みがある。
- H-L2 (対立): 効果は 2k でほぼ頭打ち。辞書が使える構造は fine-tune の初期に取り尽くされる。
  この場合、最初からの学習でも大きな上積みは期待しにくく、E0004 の優先度は下げる。
- 判定: kodim08 で、12k の効果が 2k の 1.5 倍以上 (−0.58 pt 以下) なら H-L1 を支持する。

## 方法・設定

- 開始状態: E0001 の kodim08、kodim01 (λ=1e-3)。
  kodim08 は E0006 で最も効果が大きかった画像。kodim01 は効果の小さい画像。
- 手順: E0006 と同じで、反復回数だけを変える (n_hard 6000 / 12000)。
  - hardround のみ、lr 3e-4 の cosine、全モジュール。
  - 最後に quantize_model + rdoq_model。
  - 2000 itr の点は E0006 の結果を使う。
- 条件: 長さごとに j0p (DD なし) と s32-learn (E0006 と同じ DD 設定) の対を作る。
  - j0p-6k / s32-6k
  - j0p-12k / s32-12k
- 指標: 長さごとの s32 − j0p の dJf (float、主) と dJ (量子化後)、ARM だけで符号化した場合の値、学習された α。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
