# E0037: 疎な DD のフィードバック: 探索した位置だけから数えた当たりの率を共有ヘッドの入力にする (固定潜在)

| 項目 | 内容 |
|---|---|
| ID | E0037 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | queued (E0023-large のあと、GPU) |
| wandb | [group E0037](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0037) |
| コード | commit `ee5bde9` (branch `phase/P01-dd-headroom`)。learned_gate の `sparse_keep`・`feedback_features(keep)`・`collect(feedback_gate)`、dd_patch の門つきフィードバック |
| 設定 | [`E0037_sparse-feedback.yaml`](../../configs/dd/E0037_sparse-feedback.yaml)、評価 [`E0037_sparse-feedback-eval.yaml`](../../configs/dd/E0037_sparse-feedback-eval.yaml) |
| コマンド | `universal_head.py configs/dd/E0037_sparse-feedback.yaml seed=<s> name=sparse-fb-s<s>` (s = 0・1・2、tmux の `E0037-sparse-fb`)、そのあと `sparse_dd.py configs/dd/E0037_sparse-feedback-eval.yaml` |
| 出力 | `outputs/E0037/sparse-fb-s<seed>/heads/`、`outputs/E0037/eval/rows.csv` |

## 目的・仮説

E0026 の因果的なフィードバック (近くの復号済みの記号での、辞書の最上位の候補と ARM の当たりの率) は、共有ヘッドの利得を小さいが一貫して伸ばす。
seed 0・1 では、fc8 で Kodak −0.09 pt、大きい 4 枚 −0.16 pt (主潜在の ARM のビットに対する %) で、ヘッドの利得の約 1/4 にあたる。

ところが疎な DD では、門を通らない位置では探索をしない。
そのため、辞書の当たりの率 (hit_local、rescue_local、fa_local) を、全位置から数えることはできない。
E0035・E0036 では、このためにフィードバックなしのヘッドを使っている。
ARM の当たりの率 (arm_hit_local、armwrong_n) は探索を使わないので、全位置で数えられる。

そこで、辞書の当たりの率を、門を通った位置 (疎なデコーダが探索した位置) だけで数える。
`feedback_features` では、候補のある位置 (`has`) に門のマスクを掛けるだけで済む。
数える位置が減るので、局所の率の推定は粗くなる。
ただし門を通る位置は、辞書が当たるかどうかが大事な位置なので、情報の大半は残るかもしれない。
ヘッドは E0036 と同じく、門を通る記号だけで学習する。

仮説:
- H-FB1: 門をつけて評価したとき、門つきフィードバックのヘッド (fbg) は、フィードバックなしで門の中だけで学習したヘッド (E0036 の gated) より多く節約する。
  - 基準: Kodak 6 枚と大きい 4 枚の両方で、seed 3 本の平均の差が、全位置のフィードバックの効果 (E0026 の densefb − dense を門の中で測ったもの) の半分以上。
  - 対立: 門の中の位置だけでは局所の率が粗すぎて、ARM の当たりの率 (全位置で数えられる) の分しか残らない。
- 記述:
  - fbg と densefb (全位置のフィードバック。疎なデコーダでは計算できない参照) の差。門で失う情報の量。
  - fc32 と fc8 の差。

## 方法・設定

- 参照: s8-tmpl-fbg。s8-tmpl (因果の 4 近傍を key にした探索、半径 8、k=8) に、E0026 のフィードバック 5 個 (半径 8) を足す。
  辞書の当たりの率は、門 `{log2b: -3, skip_flat: true}` を通る位置だけで数える (`feedback_gate`)。
- 学習: E0036 の gated と同じ。門を通る記号から 1 状態あたり 131072 記号、Kodak 18 枚の状態 (λ=1e-3)。mixr-fc8 と mixr-fc32、seed 0・1・2。GPU で学習する。
- 評価: `sparse_dd.py` で、12 の評価用状態 (Kodak 開発用 6 枚、E0013 の大きい 6 枚) について、門 (template が 0 でない、かつ b > −3) の中での節約を数える。
  比べるヘッドは次の 4 種類で、どれも seed 3 本ある。
  - fbg (本実験)。
  - gated (E0036、フィードバックなし、門の中で学習)。
  - dense (E0026、フィードバックなし、全位置で学習)。
  - densefb (E0026、全位置のフィードバック、全位置で学習)。
- dd_patch でも同じ計算ができるようにした (ヘッドの `feedback_gate` が DD の門と一致するときだけ使える)。記号ごとの値が固定潜在の解析と一致することは、テストで確かめた。
- スモーク (学習 2 状態、5 step、CPU): 入力 31 個 (特徴量 10、フィードバック 5、候補 16) で通った。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
