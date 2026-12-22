# E0021: Gate B: 同じ参照情報を読むパラメトリックな対照と比べて、辞書の混合 (復号済みの値に確率を置く) に構造上の価値があるか

| 項目 | 内容 |
|---|---|
| ID | E0021 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0021](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0021) |
| コード | commit `c0bc3ac` (branch `phase/P01-dd-headroom`)。`src/overfitted/dd/learned_gate.py` の `ParamHead`、`candidate_inputs` |
| 設定 | [`configs/dd/E0021_dictionary-structure.yaml`](../../configs/dd/E0021_dictionary-structure.yaml) |
| コマンド | `python scripts/dd/learned_gate.py configs/dd/E0021_dictionary-structure.yaml` (tmux の `E0021-structure`) |
| 出力 | `outputs/E0021/structure/rows.csv` (状態ごとに `parts/`) |

## 目的・仮説

提案書の Gate B (§12.10) と Q2 に答える。問いは、同じ参照情報を読むパラメトリックな対照と比べて、辞書の構造 (復号済みの値を中心とする混合成分) に価値があるかである。

E0019 では、候補の統計 (広がり、一致度、key の距離など) を特徴量にした門が、辞書の混合の α と幅を記号ごとに変えて大きく効いた。
しかし、その情報は混合成分でなくても使える。たとえば、候補の値を入力にして ARM の Laplace の μ と b を補正するモデルでもよい。
これはつまり、ARM の文脈に非局所の参照を足すのと同じ働きになる。
固定潜在で、同じ入力・同じ大きさのモデルを、出力の形だけ変えて比べる。

- 入力 (全モデル共通):
  - E0019 の特徴量 10 個。
  - s32 の 8 個の候補について、(c_k − μ)/b (±8 で打ち切り、/4) と重み w_k。計 26 個。
- 出力の形:
  - mix: 辞書の混合。(1 − α) L(μ, b) + α Σ w_k L(c_k, g b)。MLP が α と g を出す。
  - param1: 1 成分の Laplace。L(μ + b d, b e^s)。MLP が d と s を出す。ARM の出力の補正にあたる。
  - param2: 中心も自由な 2 成分の Laplace 混合。MLP が 2 つの (d, s) と混合比を出す。
    2 つ目の山の位置を MLP が回帰しなければならない (辞書は復号済みの値に山を置く)。
- H-B1: 大きい自己相似の画像 (0828、0845、vita、0892) で、同じ大きさの mix が param1・param2 より主潜在のビットを平均 0.2% 以上減らす (コストなし)。
  理由は、完全な繰り返しでは、復号済みの値にそのまま山を置く方が、値を回帰するより正確だから。
- 対立仮説 H-B0: param が mix と同等以上。参照の情報は、混合成分としてでなく、確率モデルの文脈として使える。
  その場合、提案書の Q2 の答えは「直接参照は必須ではない」になる。
  次の一手は、ARM の入力に参照を足すこと (H-Ctx) になる。
- 対照: param1-arm8 (候補なし、ARM 側の特徴量 3 個だけ)。容量だけで ARM の出力が改善する分を測る。
- 事前の試行 (kodim08、300 step): mix より param の方が良かった。
  - 隠れ 8: mix −0.75%、param1 −0.86%、param2 −0.93%。
  - 隠れ 32 (コストなし): mix −0.86%、param1 −0.96%、param2 −1.15%。
  - param1-arm8 は −0.06%。
  - 仮説は試行の前に立てたものだが、試行の結果を見てから記録した。判定は全 12 状態で行う。

## 方法・設定

- 状態は E0019 と同じ 12 個 (Kodak 開発用 6 枚、E0013 の大きい 6 枚、λ=1e-3)。主潜在の全記号。
- 候補: s32 (coarse+tmpl 検索、r=32、k=8)。値は cres、重みは exp(−d/4)。混合の幅の初期値 0.25 b。
- モデル:
  - mix-f8: E0019 の mlp8 と同じ。特徴量のみ、106 パラメータ。
  - mix-fc8、param1-fc8、param2-fc8: 候補も入力、隠れ 8。234〜261 パラメータ。
  - param1-arm8: 50 パラメータ。
  - mix-fc32、param1-fc32、param2-fc32: 隠れ 32。930〜1029 パラメータ。コストを数えない。
- 学習は E0019 と同じ: Adam lr 0.02 cosine、1000 step、2^20 記号のミニバッチ。画像ごとに学習し、同じ画像で評価する。
- 指標: 主潜在のビットの ARM のみからの変化 [%]。コストなし (構造の比較) と正味 (10 bit/パラメータ)。

### 追記 (18:55、最初の 3 状態を見たあと): mixr を追加

mix は α と幅しか出さず、ARM の成分を動かせない。一方、param2 は 1 つ目の成分で ARM を補正しながら 2 つ目の山を足せる。
これでは、出力の自由度の差と構造の差が混ざる。
そこで、ARM の成分も補正する辞書の混合 mixr を足す。式は (1 − α) L(μ + b d, b e^s) + α Σ w_k L(c_k, g b)。
mixr と param2 の違いは、2 つ目の質量を復号済みの値に置くか、回帰した中心に置くかだけになる。

- 変種: mixr-f8 (特徴量のみ)、mixr-fc8、mixr-fc32 (コストなし)。
- 設定: [`configs/dd/E0021_dictionary-structure-mixr.yaml`](../../configs/dd/E0021_dictionary-structure-mixr.yaml)。出力は `outputs/E0021/structure-mixr/`。
- H-B1 の判定は mixr と param2 の比較で行う (同じ隠れ層の大きさ、コストなし)。mix と param の比較も報告する。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
