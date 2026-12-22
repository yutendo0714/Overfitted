# E0002: Cool-chic の符号量内訳と ARM の当てはまりの分析 (ボトムアップ)

| 項目 | 内容 |
|---|---|
| ID | E0002 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0002](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0002) |
| コード | commit `-` (branch `-`) |
| 設定 | [`configs/coolchic/E0002_rate-anatomy.yaml`](../../configs/coolchic/E0002_rate-anatomy.yaml) |
| コマンド | `python scripts/coolchic/rate_anatomy.py configs/coolchic/E0002_rate-anatomy.yaml` |
| 出力 | `outputs/E0002/kodak-all/{grids,states}.csv` |

## 目的・仮説

ボトムアップの出発点として、Cool-chic 5.0.1 がどこにビットを使い、その確率モデルがどれだけ当たっているかを測る。
DD (E0003) の結果を解釈する土台にするとともに、DD 以外も含めた次の仮説の材料にする。

問い:
1. ビットストリームの内訳: ヘッダ、ネットワーク (モジュール別)、潜在 (格子別)。λ によってどう変わるか。
2. 推定 (float ARM)、固定小数点 ARM の推定、実際に range coder が出したバイト数は、それぞれどれだけ違うか。
3. ビットはどの記号に集中しているか。たとえば「2 bit 超の記号」の割合と、それが全体に占めるシェア。
4. ARM の当てはまり。
   - 全体のスケール補正 (b → s b) で減る量。裾を太らせる混合で減る量。
   - (μ の小数部, log b) で条件付けた経験ヒストグラムとの差。同じデータに当てはめるので楽観的な指標になる。
   - これらが大きければ、ARM の分布族や較正に改善の余地がある。小さければ、ARM は手元の情報を使い切っている。

P00 の kodim01 (2k itr) での予備観察: 潜在ビットの 92% が最も細かい格子 y0 にある。y0 では記号の 11% (2 bit 超) が全ビットの 56% を占める。
経験ヒストグラムは ARM より 0.5% 悪い。

## 方法・設定

- 入力: E0001 の全状態 (Kodak 24 枚 × 5 λ)。開発用の 6 枚がそろった時点で一度回し、全体がそろったら回し直す。
- 解析: [`scripts/coolchic/rate_anatomy.py`](../../scripts/coolchic/rate_anatomy.py)。
  - 状態の抽出は [`src/overfitted/coolchic/state.py`](../../src/overfitted/coolchic/state.py)。
  - 固定小数点 ARM の μ・スケールは、ビットストリームの NN を復号して格子ごとに一括で計算する。
    復号時のウェーブフロントと同じ文脈になるので、値はビットストリームと一致する。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
