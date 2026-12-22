# E0026: 因果的なフィードバック (近くで辞書・ARM がどれだけ当たったか) を共有ヘッドの入力に足すと、送らずに画像・領域へ適応できるか (固定潜在)

| 項目 | 内容 |
|---|---|
| ID | E0026 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0026](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0026) |
| コード | commit `93b05af` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/dd/E0026_causal-feedback.yaml`](../../configs/dd/E0026_causal-feedback.yaml) |
| コマンド | `python scripts/dd/universal_head.py configs/dd/E0026_causal-feedback.yaml` (tmux の `E0026-feedback`) |
| 出力 | `outputs/E0026/feedback/rows.csv` |

## 目的・仮説

共有ヘッド (E0022) は、画像ごとに学習したヘッドの利得の一部しか取れない (0828: 共有 −1.71%、画像ごと −3.74%)。
解読 (E0022 追記) では、0828 でも共有ヘッドの α は小さいままだった。
画像ごとのヘッドは「この画像では辞書がよく当たる」ことを学ぶ。共有ヘッドの入力 (記号ごとの特徴量) には、その手がかりがない。

その手がかりは、復号済みの記号から因果的に数えられる。近くで、辞書の先頭の候補や ARM の最頻値が実際に当たったかどうかである。
これはデコーダでも計算できるので、送るものはない。適応的な算術符号や、CALIC の誤差フィードバック、PAQ の混合と同じ考え方である。

特徴量は 5 個。窓は、上の R 行の ±R 列と、同じ行の左 R 個 (R=8)。累積和で 1 記号 O(1)。

| 特徴量 | 意味 |
|---|---|
| hit_local | 先頭の候補の丸めた値が当たった割合 |
| arm_hit_local | round(μ) が当たった割合 |
| rescue_local | ARM が外れた記号のうち、先頭の候補が当たった割合 |
| fa_local | ARM が当たった記号のうち、先頭の候補が外れた割合 |
| armwrong_n | ARM が外れた記号の数 (log1p/4) |

- H-FB1: s8-tmpl の共有 mixr-fc8 にフィードバックを足すと、足さない場合より良くなる。
  基準は、大きい自己相似の 4 枚の平均で 0.2% 以上、Kodak 開発用 6 枚の平均で 0.05% 以上。
- H-FB2 (対照): 辞書なしで ARM のフィードバック (arm_hit_local、armwrong_n) だけを読む共有ヘッド (self-fb の param1-arm32) は、Kodak で 0.1% 未満しか効かない。
  効くとすれば、それは ARM の局所的な較正のずれであって、辞書の効果ではない。
- 記述: 窓の大きさ (R=8 と 16)、容量 (fc8 と fc32)、画像ごとのヘッド (E0021) との差がどれだけ縮むか。

## 方法・設定

- E0024・E0025 と同じ手順 (Kodak の他の 18 枚で共有ヘッドを学習し、12 状態で評価)。
- 候補は s8-tmpl (r=8、key は近傍 4 値、k=8)。E0024 で、費用 (Cool-chic の 0.4 倍) と利得の釣り合いがよかった構成である。
- 参照:
  - s8-tmpl: フィードバックなし (対照。E0024・E0025 と同じ設定で学習し直す)。
  - s8-tmpl-fb: 5 個を足す (R=8)。
  - s8-tmpl-fb16: 窓を R=16 にする。
  - self-fb: 辞書なし。ARM の 2 個だけを足す。
- ヘッド: mixr-fc8、mixr-fc32 (s8-tmpl と s8-tmpl-fb)、param1-arm32 (self-fb)。共有で費用なし。+bias も出す。
- 実装: `src/overfitted/dd/learned_gate.py` の `causal_box_sum`・`feedback_features`、`collect(feedback=...)`。
  - 窓の和は総当たりと一致することを確かめた。
  - 特徴量が因果的であること (ある記号を変えても、それより前の位置の特徴量は変わらない) をテストで確かめた。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
