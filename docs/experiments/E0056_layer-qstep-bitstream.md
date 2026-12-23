# E0056: 層ごとの刻みを復号できるビットストリームで (E0001 の状態から量子化し直す)

| 項目 | 内容 |
|---|---|
| ID | E0056 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0056](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0056) |
| コード | commit `61f5264` (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/run.sh E0056-layer-bitstream python scripts/coolchic/requant_layer.py E0056 --name kodak --runs outputs/E0001/kodak --images kodim23 kodim03 kodim01 kodim08 kodim13 kodim19 --lmbdas 0.02 0.004 0.001 0.0004 0.0001` |
| 出力 | `outputs/E0056/` |

## 目的・仮説

E0055 (推定のビット) で見えた「層ごとの刻み」の利得が、復号できる実際のビットストリームでも出るかを確かめる。

- 形式 ([`layer_quant.py`](../../src/overfitted/coolchic/layer_quant.py)):
  - ヘッダは Cool-chic のまま (モジュールごとの基準の刻みと次数)。
  - NN のビット列 (exp-Golomb の 1 本の列) の先頭に上書きの表を置く: 分けるモジュール (ARM・IFCE・合成器) × 重み/バイアスごとに「上書きがあるか」、あれば層ごとに「上書きか」と、刻みの比 (log2) と次数の差。どれも order-0 の符号付き exp-Golomb。
  - デコーダは表を先頭から読み、層ごとの刻みと次数でパラメータを読む。ARM・IFCE の整数演算には、モジュールで最も細かい刻みにそろえた整数と、その刻みを渡す (刻みが 2 のべきなので正確)。単体テストで、Cool-chic の経路 (モジュール全体を最も細かい刻みにしたとき) と固定小数点の値が一致することを確かめた。
- エンコーダ: Cool-chic のモジュールの探索 → 層ごとの刻みの座標降下 (±4 段、2 周、完全な forward の J) → その刻みでの RDOQ。表のビットは実際の符号長で J に入れる。

仮説:
- H-LB1: 復号側の J (PSNR は復号した画像、レートはファイルの全バイト) が、E0001 の同じ状態のビットストリーム (Cool-chic の形式) より、λ=2e-2 の開発用 6 枚の平均で −1% 以上下がる。E0055 の推定 (layer+rdoq) とほぼ同じ値になる。
- H-LB2: 利得は λ とともに縮むが、どの λ でも損をしない (6 枚 × 5 点のすべてで dJ ≤ +0.1%)。エンコーダの探索が J で判定するので、損は RDOQ の順序の揺れ程度のはず。
- BD-rate (λ 5 点、6 枚) も出す。

## 方法・設定

- 状態: E0001 (HOP、1 万回) の開発用 6 枚 × λ 5 点。保存された full precision のネットワークから量子化し直す (学習はしない)。
- スクリプト: [`scripts/coolchic/requant_layer.py`](../../scripts/coolchic/requant_layer.py)。状態ごとに、層ごとの量子化 → ビットストリーム → 復号 → cc_encode.py と同じ式で J (PSNR、全バイトのレート)。
- 基準: 同じ状態の E0001 のビットストリームの復号の結果 (results_decoder.tsv)。
- RDOQ の順序はシード 0。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
