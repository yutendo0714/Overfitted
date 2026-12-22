# E0017: DD のパラメータを全格子で共有 (3 個) しても fine-tune の利得は残るか: パラメータの費用を差し引いた正味の利得

| 項目 | 内容 |
|---|---|
| ID | E0017 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0017](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0017) |
| コード | commit `61e5cde` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/coolchic/E0017_dd-finetune-shared.yaml`](../../configs/coolchic/E0017_dd-finetune-shared.yaml) |
| コマンド | `scripts/tmux/run.sh E0017-finetune python scripts/coolchic/finetune_batch.py configs/coolchic/E0017_dd-finetune-shared.yaml` |
| 出力 | `outputs/E0017/`、一覧は `outputs/E0017/results.csv` |

## 目的・仮説

E0006 の DD の変種は、格子ごとに α の logit・ゲートの傾き・log γ の 3 個、10 格子で計 30 個の学習パラメータを持つ。
その符号量は数えていなかった。1 個 10 bit (計 300 bit) で送るとして、状態ごとに J への影響を計算すると次のようになる。

| | λ=1e-3 | λ=4e-3 |
|---|---|---|
| 費用 (pt of J) | 0.04 (kodim13)〜0.19 (kodim03・23) | 0.07 (kodim13)〜0.41 (kodim03・23) |
| s32 の利得 (E0006、float) | −0.08〜−0.39 | −0.08〜−0.26 |

- 費用は「λ × 300 bit / 画素数 / J」なので、レートの低い画像 (J が小さい) ほど重い。
- 300 bit を差し引くと、s32 の正味の利得は 12 状態の平均でほぼ 0 になる。kodim03・kodim23 の λ=4e-3 では +0.25 pt と損になる。
- 3 個を全格子で共有すれば、費用は 1/10 (0.004〜0.04 pt) になる。

- H-P1: 格子ごとの自由度は利得にほとんど効いていない。共有 3 個の s32 (s32-shared) でも、s32-learn の利得の 8 割以上が残る。
  - 判定: 12 状態の float の dJf で、(s32-shared − j0p) の平均が (s32-learn − j0p) の平均の 0.8 倍以上 (同じかより負) なら支持する。
- 対立仮説: 格子ごとの α・γ (E0006 で学習した値は格子ごとに 0.09〜0.27、0.3〜2.8 と幅がある) が必要で、共有すると利得の多くが消える。
  その場合、DD の正味の利得は、パラメータの送り方 (精度、格子のまとめ方) まで含めて設計し直す必要がある。

## 方法・設定

- 開始状態・手順は E0006 と同一: E0001 の状態から、hardround (STE) 2000 itr、lr 3e-4 の cosine、全モジュール、quantize_model + rdoq_model。
- 画像・λ: 開発用 6 枚 × λ {1e-3, 4e-3} (E0006 と同じ 12 状態)。
- 条件: s32-shared のみ。s32-learn に `shared: true` を足したもの。
  比べる相手 (j0p、s32-learn) は E0006 の結果を使う。開始状態が同じなので対になる。
- 正味の利得は、パラメータ 1 個 10 bit として、s32-learn は 300 bit、s32-shared は 30 bit を足して計算する。
- 集計: `python scripts/coolchic/summarize_finetune.py outputs/E0006/results.csv outputs/E0017/results.csv`。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
