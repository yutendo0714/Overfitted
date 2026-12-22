# E0015: DD fine-tune の対照: ランダム参照 (rand8) と辞書なしの 2 スケール混合 (self) で、利得の出どころを分ける

| 項目 | 内容 |
|---|---|
| ID | E0015 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0015](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0015) |
| コード | commit `cdefdc2` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/coolchic/E0015_dd-finetune-controls.yaml`](../../configs/coolchic/E0015_dd-finetune-controls.yaml) |
| コマンド | `scripts/tmux/run.sh E0015-finetune python scripts/coolchic/finetune_batch.py configs/coolchic/E0015_dd-finetune-controls.yaml` |
| 出力 | `outputs/E0015/`、一覧は `outputs/E0015/results.csv` |

## 目的・仮説

E0006 では、DD をレートに入れた fine-tune が j0p (同じ fine-tune を ARM だけで行う対照) より良くなった。
λ=1e-3 の float の dJf で、s32 (非局所の検索) は −0.08〜−0.39 pt、w2 (局所の窓) は −0.04〜−0.16 pt。
一方、固定潜在の上限は小さかった (E0003・E0014、潜在ビットの約 −0.1%)。
E0006 の DD の変種は、辞書のほかに 30 個の学習パラメータ (格子ごとの α、ゲートの傾き、γ) も持つ。
したがって、j0p に勝ったことだけでは、利得が辞書の「中身」(似た場所の値) から来ているとは言えない。
本実験では、辞書の仕組みを残したまま中身を壊した 2 つの対照で、利得の出どころを分ける。

- rand8-learn (ランダム参照の対照): s32 と同じ混合で、候補を r=32 の因果領域から無作為に 8 個選ぶ (固定の種、重みは一様)。
  検索 (似た文脈を探すこと) の寄与を消す。
- self-learn (パラメトリックな対照): 辞書を使わず、ARM の平均の位置に幅 γb の Laplace をもう 1 個置く。
  P = (1−α) L(μ, b) + α L(μ, γb)。α・ゲート・γ の学習パラメータは DD と同じ 30 個。
  「分布の形を少し変えられる」こと自体の寄与を測る。

仮説と判定 (事前に固定。float の dJf の差、6 枚):
- H-C1 (検索が利得を生む): s32 − rand8 の平均が −0.05 pt 以下で、6 枚中 5 枚以上で負なら支持する。
- H-C2 (局所の窓の利得は近傍の値による): w2 − self の平均が −0.02 pt 以下で、6 枚中 5 枚以上で負なら支持する。
  w2 − self が −0.02 pt より大きければ、w2 の利得は混合の形 (パラメトリックな効果) で説明できると判断する。
- 補助: self − j0p、rand8 − j0p そのものも報告する。
  rand8 が j0p より良ければ、近傍の値の分布 (局所の周辺分布) にも情報があることになる。
- 雑音: j0p の 2 つの種の差から、1 本あたりの sd は約 0.004 pt (float)。2 変種の差の sd は 0.006 pt 程度で、閾値はその 3 倍以上に置いた。

## 方法・設定

- 開始状態・手順は E0006 と同一: E0001 の λ=1e-3 の状態から、hardround (STE) 2000 itr、lr 3e-4 の cosine、全モジュール、quantize_model + rdoq_model。
- 画像: 開発用 6 枚 (kodim01, 03, 08, 13, 19, 23)、λ=1e-3。
- 比べる相手 (j0p、w2-learn、s32-learn) は E0006 の結果を使う。開始状態が同じなので対になる。
  集計は `python scripts/coolchic/summarize_finetune.py outputs/E0006/results.csv outputs/E0015/results.csv`。
- rand8 は、候補の位置を種から決める (復号側も同じ乱数で再現できる)。検索と同じく torch.compile を使わない。self は compile する。
- 試運転 (kodim23、30 itr): 両方とも動作した。
  開始直後の DD のレートは、self では ARM とほぼ同じ (−0.016%)。rand8 では α=0.05 のままだと +1.7% 悪い (学習で α が下がるはず)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
