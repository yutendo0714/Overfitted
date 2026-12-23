# E0061: 粗い刻み + STE の fine-tune を復号できるビットストリームで: 層ごとの形式と Cool-chic の形式、λ 5 点の BD-rate

| 項目 | 内容 |
|---|---|
| ID | E0061 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0061](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0061) |
| コード | commit `bf3789c` (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/run.sh E0061-layer-a python scripts/coolchic/requant_layer.py E0061 --runs outputs/E0001/kodak --images kodim23 kodim03 kodim01 kodim08 kodim13 kodim19 --shifts 0 1 --ft-itr 300 --name layer-a --format layer --lmbdas 0.02 0.004 0.0001`。同じく layer-b (`--lmbdas 0.001 0.0004`)、module-a・module-b (`--format module`) |
| 出力 | `outputs/E0061/` |

## 目的・仮説

E0060 (エンコーダ側の J、λ=2e-2) では、学習後に刻みを 1 段粗くし、丸めた値で短く fine-tune (STE) してから RDOQ をかけると、層ごとの刻み (E0056) の利得がほぼ倍になった (途中の 4 枚: kodim23 −4.6%、kodim03 −5.4%、kodim08 −0.8%、kodim13 −1.2%)。これを、復号できるビットストリームで、λ 5 点にわたって確かめる。形式は 2 つ:
- layer: layer_quant の形式 (層ごとの刻み + 表)。E0056 の上に、粗い刻みと fine-tune を足したもの。
- module: Cool-chic の形式そのまま (モジュール × 重み/バイアスごとの刻み)。Cool-chic 自身の書き出しとデコーダを使う。デコーダを変えない、エンコーダだけの改善になる。

エンコーダは、刻みをずらす段数 0 と +1 の両方を試し (それぞれ fine-tune + RDOQ)、エンコーダ側の J が小さいほうを書き出す。λ が小さい (レートが高い) と NN の割合が小さいので、+1 が選ばれにくいはず。

仮説:
- H-CB1: layer の形式で、復号側の J が λ=2e-2 の 6 枚の平均で −2.5% 以下 (E0056 は −1.23%)。
- H-CB2: module の形式 (Cool-chic の形式のまま) でも、λ=2e-2 で −1.5% 以下。どの状態でも損をしない (dJ ≤ +0.1%): 段数 0 も試すので。
- H-CB3: BD-rate (λ 5 点、6 枚をまとめた曲線): layer で −1.0% 以下 (E0056 は −0.55%)。
- 記述: λ ごとに選ばれる段数。復号の J とエンコーダの推定の差 (0.1 pt 以内のはず)。

## 方法・設定

- 状態: E0001 (HOP、1 万回) の開発用 6 枚 × λ 5 点。保存された full precision のネットワークから始める。
- スクリプト: [`scripts/coolchic/requant_layer.py`](../../scripts/coolchic/requant_layer.py) に引数を足した (`--format`、`--shifts`、`--ft-itr`、`--lr`、`--rdoq-passes`)。手順は [`layer_quant.quantize`](../../src/overfitted/coolchic/layer_quant.py):
  1. Cool-chic のモジュールの探索。layer の形式では、そのあと層ごとの刻みの座標降下 (E0056 と同じ、±4 段、2 周)。
  2. 段数ごとに (0 と +1): すべての刻みをその段数だけ粗くし、full precision のネットワークから fine-tune (`layer_quant.finetune`: STE、300 回、Adam、lr 1e-4 から cosine で 1e-6、25 回ごとに丸めた値の J で最良を残す、training mode、潜在は hardround で固定)。丸めて、RDOQ を 1 周 (シード 0)。
  3. エンコーダ側の J が小さい段数を選び、ビットストリームを書く。復号して、cc_encode.py と同じ式で J (復号画像の PSNR、ファイルの全バイト)。
- 基準: 同じ状態の E0001 のビットストリーム (Cool-chic の形式) の復号の結果。E0056 (layer、段数 0、fine-tune なし) との差も見る。
- BD-rate: `layer_summary.py` と同じ計算 (pchip、画像ごとと 6 枚をまとめた曲線)。
- 4 並列 (形式 × λ の組)。GPU は他のジョブと共有する。
- 試運転 (kodim23、λ=2e-2): layer の形式で復号 −4.45% (推定 −4.57%、+1 段を選択、表 300 bit)、module の形式で復号 −3.22% (推定 −3.32%、+1 段を選択、Cool-chic 自身の書き出しとデコーダ)。量子化し直しは GPU を共有して 240〜425 秒、書き出しと復号は 4 秒ずつ。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
