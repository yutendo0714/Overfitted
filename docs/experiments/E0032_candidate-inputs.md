# E0032: 候補ごとの入力を足す: 候補自身の ARM の幅と空間距離 (固定潜在)

| 項目 | 内容 |
|---|---|
| ID | E0032 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0032](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0032) |
| コード | commit `-` (branch `-`) |
| 設定 | [`configs/dd/E0032_candidate-inputs.yaml`](../../configs/dd/E0032_candidate-inputs.yaml) |
| コマンド | `python scripts/dd/universal_head.py configs/dd/E0032_candidate-inputs.yaml` (tmux の `E0032-cand`) |
| 出力 | `outputs/E0032/cand-inputs/rows.csv` |

## 目的・仮説

共有ヘッドが各候補について読んでいるのは、ARM からのずれ (c_k − μ)/b と、key の距離から作った重み w_k だけである。
次の 2 つは読んでいない。

- 候補の空間的な距離。E0025 では、遠くの完全一致より近くのだいたいの一致が効いた。近さは候補の信頼度の手がかりになるはずだが、s8-tmpl の key の距離には入っていない。
- 候補自身の位置での ARM の幅 b_k。候補の残差 y_k − μ_k が、その位置の ARM にとって意外だったのか (b_k が小さいのに外れた)、ただのゆらぎだったのか (b_k が大きい) がわかる。
  意外な残差は、ARM が取りこぼした構造なので、似た位置でも繰り返しやすいと考えられる。

どちらもデコーダで計算できるので、送るものはない。入力は候補ごとに 1 つずつ増える (K=8 なら 8 個ずつ)。

- H-CX1: 両方を足すと (fc32-bsd)、足さない fc32 より、Kodak 開発用 6 枚で 0.03 pt 以上、大きい 4 枚で 0.1 pt 以上よくなる (費用なし)。
- H-CX2: 効くのは主に空間的な距離のほうである (大きい 4 枚で、fc32-sd の改善 > fc32-b の改善)。
- 注意: E0028 で、fc32 は学習データの量で抑えられているとわかった。入力を増やすとパラメータも増え (fc32 で +256 個ずつ)、18 枚では当てはめすぎるかもしれない。
  そのため、データに余裕のある fc8 でも比べる (fc8-bsd)。

## 方法・設定

- 手順は E0026 と同じ: 参照は s8-tmpl-fb、学習は Kodak の他の 18 枚、評価は 12 状態、送る適応なし。
- 入力 (`learned_gate.candidate_inputs` の extra):
  - b: log2(b_k / b) を ±4 で切って 4 で割る。
  - sd: log1p(候補の位置までの距離) を 4 で割る。
  - 候補がないところは 0。
- ヘッド: mixr-fc32 (対照)、-b、-sd、-bsd、mixr-fc8 (対照)、mixr-fc8-bsd。
- 実装: `collect(cand_extra=True)` が `Symbols.cb`・`csd` を作る。テストで、window の規則のオフセットから計算した値と一致することを確かめた。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
