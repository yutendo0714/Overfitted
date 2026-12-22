# E0025: 完全一致のハッシュ探索 (近傍の値が同じ過去の位置、費用は半径によらず O(k)) で、共有ヘッドの利得は保てるか (固定潜在)

| 項目 | 内容 |
|---|---|
| ID | E0025 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0025](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0025) |
| コード | commit `b106a61` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/dd/E0025_hash-search.yaml`](../../configs/dd/E0025_hash-search.yaml) |
| コマンド | `python scripts/dd/universal_head.py configs/dd/E0025_hash-search.yaml` (tmux の `E0025-hash`) |
| 出力 | `outputs/E0025/hash-search/rows.csv` |

## 目的・仮説

E0024 で、探索の key の要は近傍 4 値 (左・上・左上・右上、tmpl) だとわかった。
窓の中を L2 距離で探す s8-tmpl は、探索 768 MAC/画素 (Cool-chic のデコーダの 0.4 倍) で、s32 の利得の 83〜88% を保った。
ただ、大きい自己相似の画像では、遠くまで探すことに価値があった (0845: s8 −0.50%、s32 −1.13%)。

近傍の値は整数なので、「近傍の値が完全に同じ過去の位置」はハッシュ連鎖で探せる (LZ77 と同じ)。
1 記号あたりの費用は、ハッシュの計算と連鎖の k 個の読み出しだけで、O(k) になる。距離によらず、因果的な過去の全体から探せる。
完全一致は L2 の近さより厳しいが、量子化された潜在では、模様が繰り返す場所の近傍は一致しやすいはずである。

- H-H1: hash4 (近傍 4 値の完全一致、最近の k=8 個) の共有 mixr-fc8 が、s8-tmpl と同等以上 (Kodak 開発用 6 枚で差 ≤ 0.05%) になる。
  さらに大きい自己相似の 4 枚では、s8-tmpl より良い (遠くの一致を拾えるため)。
- 記述: 近傍の数 (2 / 4 / 6) による違い。2 値は一致が多すぎて手がかりが弱く、6 値は一致が少なすぎると予想する。

## 方法・設定

- E0024 と同じ手順 (Kodak の他の 18 枚で共有ヘッドを学習し、12 状態で評価)。
- 規則:
  - s8-tmpl: E0024 と同じ。対照として、同じ実行の中で学習し直す。
  - hash2 / hash4 / hash6: 近傍 2 値 (左・上)、4 値 (+左上・右上)、6 値 (+左 2・上 2) が完全に一致する、raster 順で最近の 8 個。
    距離の制限はない。範囲外の近傍は 0 とする。
  - 重みと特徴量の距離は log2(1 + 空間距離)。重みは exp(−距離/4)。
- 実装: `src/overfitted/dd/headroom.py` の `hash_candidates`。template ごとの id を作って (template id, raster 順) で並べ替え、各位置の直前の同じ id を最大 k 個とる。
  総当たりとの一致はテスト (`tests/test_hash_candidates.py`) で確かめた。
- ヘッド: single と mixr-fc8 (共有、費用なし)。+bias も出す。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
