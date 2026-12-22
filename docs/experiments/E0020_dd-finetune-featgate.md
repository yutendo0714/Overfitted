# E0020: fine-tune の DD に特徴量の門を入れる: 固定潜在で見えた門の余地は共適応のあとも残るか

| 項目 | 内容 |
|---|---|
| ID | E0020 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running (Kodak: 23:20 開始、commit `07bb696`。23:53 に 4/36 でいったん止め、E0030 の符号化のあとに `E0020-kodak2` で再開する。済んだジョブは飛ばす。大きい画像はその後) |
| wandb | [group E0020](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0020) |
| コード | commit `8d0f209` 以降 (branch `phase/P01-dd-headroom`)。dd_patch の `gate_features` |
| 設定 | [`configs/coolchic/E0020_dd-finetune-featgate-kodak.yaml`](../../configs/coolchic/E0020_dd-finetune-featgate-kodak.yaml)、同 `-div2k.yaml`・`-clic.yaml` |
| コマンド | `python scripts/coolchic/finetune_batch.py configs/coolchic/E0020_dd-finetune-featgate-<kodak/div2k/clic>.yaml` (tmux の `E0020-kodak`、`E0020-large`。`scripts/tmux/after.sh` で E0010 の後に起動) |
| 出力 | `outputs/E0020/results.csv`、`outputs/E0020/<set>/<stem>/<variant>/seed0/<lmbda>/` |

## 目的・仮説

E0019 (固定潜在) では、デコーダ側の特徴量で辞書の重み α と幅を変える学習した門が、α 1 つより DD の利得を大きく増やした。

- 大きい画像の s32 で、主潜在のビットに対する正味の変化 (10 bit/パラメータ込み):

| 画像 | α 1 つ | 線形の門 | MLP の門 |
|---|---|---|---|
| 0828 | −0.83% | −1.69% | −1.97% |
| 0845 | −0.52% | −1.16% | −1.31% |

  ランダム参照と辞書なしの門はほとんど増やさない。
- 改善の 6 割ほどは ARM 側の特徴量 (log2 b、μ の小数部、格子の段) で出る。これは fine-tune 用の DD の門 (α と log2 b の傾き) がすでに持っている。
  残りは、key の距離と候補の統計 (広がり、一致度など) から来る。
  門を全部の特徴量にしたとき (lin-all) の、ARM 側だけの門 (lin-arm) からの上乗せ (コストなし):

| 画像 | 上乗せ |
|---|---|
| 0828 | −0.35% |
| 0845 | −0.18% |
| vita | −0.19% |
| 0892 | −0.05% |
| kodim08 | −0.15% |
| Kodak 開発用 6 枚の平均 | −0.06% |

本実験では、この上乗せ分が、fine-tune で潜在と ARM が共適応したあとも残るかを確かめる。
E0017 の共有の門 (α、傾き、γ の 3 個) に、候補の特徴量の線形の係数を足す (dd_patch の `gate_features`)。

- H-FG1 (大きい画像): d8 の高い 4 枚 (0828、0892、0845、vita) で、s32-shared-feat − s32-shared が float の J で平均 −0.05 pt 以下、かつ 3/4 枚以上で負。
  パラメータのコスト (19 個 対 3 個、10 bit/個) を差し引いた値で判定する。
  固定潜在での期待は約 −0.09 pt (−0.19% × J に占める潜在レートの割合 約 0.45)。設定の違い (raw、T=1) を見込んで閾値を半分にした。
- H-FG2 (Kodak 開発用 12 状態): s32-shared-feat − s32-shared が、コスト込みで平均 −0.02 pt 以下。
  期待値は小さい。固定潜在では上乗せ約 −0.03 pt に対し、追加の 160 bit のコストが 0.03〜0.08 pt で、正味ほぼ 0 と予想する。
- H-FG3 (Kodak): key の距離だけを足した s32-shared-dist (5 個) が、コスト込みで s32-shared より改善する (平均が負、8/12 以上で負)。
- 対立仮説: 共適応のあとでは、門の上乗せは消える。fine-tune では潜在が辞書に合わせて動き、どこで辞書を信じるかを潜在の側で表せてしまう。

## 方法・設定

- プロトコルは E0006 / E0013 と同じ: 収束した状態から hardround (STE) 2000 itr、lr 3e-4 cosine、全モジュール、そのあと量子化と RDOQ。
- 状態:
  - Kodak 開発用 6 枚 × λ {1e-3, 4e-3} (E0001)。参照は E0006 の j0p。
  - 大きい画像 6 枚、λ=1e-3 (E0013)。参照は E0013 の j0p と s32-learn。
- 変種 (DD はすべて s32: coarse+tmpl 検索、r=32、k=8、raw、exp(−d/1)、γ0 0.5、param_scale 20、`shared: true`):
  - s32-shared: E0017 と同じ。3 パラメータ。Kodak では対の比較のために走らせ直す。
  - s32-shared-dist: log_dist (最上位の候補の key の距離) の係数を α と幅に足す。5 パラメータ。Kodak のみ。
  - s32-shared-feat: frac_mu、mean_off、spread、agree、same、top_off、log_dist、level の 8 個の係数を α と幅に足す。19 パラメータ。
- 特徴量の定義は E0019 と共通 (`overfitted.dd.learned_gate.gate_features`)。勾配は特徴量には流さず、係数だけを学習する。係数は 0 から始める。
- 指標:
  - 主: float の dJf (変種 − j0p、pt)。パラメータのコスト 100·λ·(10 bit × 個数)/npix/J を足した正味でも見る。
  - 副: 量子化後の dJ、学習された係数 (`dd_params.json`)。
- GPU:
  - Kodak は 2 並列で、E0010 の後に走らせる。
  - 大きい画像は 1 並列で、Kodak の後に E0013 の fine-tune と並べて走らせる。
- 事前の試行 (kodim08 λ=1e-3、hardround 60 itr): 学習から量子化、RDOQ、`dd_params.json` まで動いた。
  係数は 60 itr で動き始めた (spread −0.20、agree +0.27 など)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
