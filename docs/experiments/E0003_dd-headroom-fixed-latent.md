# E0003: 固定潜在・追加学習なしの Dynamic Dictionary 余地調査 (B0–B6, Gate A)

| 項目 | 内容 |
|---|---|
| ID | E0003 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0003](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0003) |
| コード | commit `-` (branch `-`) |
| 設定 | [`configs/dd/E0003_sweep-v1.yaml`](../../configs/dd/E0003_sweep-v1.yaml) |
| コマンド | `scripts/tmux/run.sh E0003-sweep-v1 python scripts/dd/headroom.py configs/dd/E0003_sweep-v1.yaml`、集計は `python scripts/dd/summarize_headroom.py outputs/E0003/sweep-v1/rows.csv.gz` |
| 出力 | `outputs/E0003/sweep-v1/rows.csv.gz` (状態 × 格子 × 設定ごとの理想ビット、α ごとの列) |

## 目的・仮説

提案書 §12.3 (Phase 1) の余地調査。Q1 と Gate A に答える。

- Q1: 学習済み Cool-chic 5.0.1 の潜在 (固定) に、復号済み記号から予測できる未利用の冗長性があるか。
- やり方: 潜在・ARM・合成は固定のまま、確率モデルだけを P = (1−α) P_ARM + α P_dict に替えて理想レートを比べる。
  画質は変わらないので、同じ品質での符号量比較になる。
- Gate A (仮案): 主潜在の平均削減が約 1–2% 以上あり、候補の選び方がランダム参照より有用であること。

仮説 (事前の見込み):
- H1: 近傍ウィンドウの候補 (B1/B2) は、ARM の文脈 (14 近傍 + IFCE) と情報が重なるため効果は小さい。
- H2: 粗い階層や因果的テンプレートで離れた位置を探す候補 (B4) は、自己相似の強い画像で効く。
  kodim08 の窓や kodim19 の柵がそうした画像にあたる。
- H3: ARM の平均を差し引いた残差 (B5/B6) は、Raw より汎用的に効く。
- 対立仮説: ARM は画像ごとに過学習されていて較正も良い。だから学習なしでは余地がほとんどない (提案書 §3.3)。

P00 の kodim01 (λ=1e-3、2k itr) での予備試行では、最良でも主潜在 −0.09% (全潜在 −0.13%) だった。
本実験で画像・λ を広げて確かめる。

## 方法・設定

- 入力: E0001 の開発用 6 枚 (kodim01, 03, 08, 13, 19, 23) × 5 λ = 30 状態。
  - 状態の抽出は [`src/overfitted/coolchic/state.py`](../../src/overfitted/coolchic/state.py)。
  - float ARM で results_encoder.tsv の `latent_bpp` を再現できることを確認済み。
- 因果性: 実際の復号順 (粗い格子 → 細かい格子、格子内はウェーブフロント順 step = x + 10y) で、先に復号される位置だけを候補にする。
  Cool-chic の符号化順と照合するテストがある ([`tests/test_dd_causal.py`](../../tests/test_dd_causal.py))。
- スイープ ([`src/overfitted/dd/headroom.py`](../../src/overfitted/dd/headroom.py))。

  | 区分 | 規則 | 提案書の ID |
  |---|---|---|
  | 候補: 近傍ウィンドウ | 半径 1, 2, 4, 8 | B1 (一様)、B2 (距離の重み) |
  | 候補: ランダムな因果的候補 | 半径 8 / 32 の中から 8 個 | B3 |
  | 候補: 検索 | Key (粗い階層 / 4 近傍テンプレート / 両方 / ARM の (μ, log b)) で、半径 16 / 32 の中の上位 8 個 | B4 と拡張 |
  | 値 | raw (y_q)、中心化残差 μ_p + (y_q − μ_q)、正規化残差 μ_p + b_p (y_q − μ_q)/b_q | raw / B5 / B6 |
  | 重み | 一様、exp(−d/T) (T = 1, 4) | |
  | 成分の幅 | γ b_p (γ = 0.25, 0.5, 1, 2) または固定 s (0.05, 0.3) | |
  | α | 0.01, 0.03, 0.1, 0.2, 0.3, 0.5 | |
  | 対照 (記憶なし) | ARM の裾を太らせる混合、ARM のスケールを全体に s 倍、一様分布との混合 | |

- 集計: 主潜在 (hyperlatent を除く) と全潜在のそれぞれで、B0 比のレート変化を状態ごとに出し、その平均を取る。
  α は全格子で共通の値と、格子ごとに符号器が選んで送る値 (1 格子 3 bit を加算) の二通り。
- ハイパーパラメータはこの 30 状態 (開発用) で選び、残り 18 枚で確認する。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
