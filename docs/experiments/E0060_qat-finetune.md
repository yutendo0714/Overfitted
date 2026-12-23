# E0060: 学習後に刻みを粗くし、量子化を意識した短い fine-tune (STE) で取り戻す: 層ごと・モジュールごとの刻みで、+0・+1・+2 段

| 項目 | 内容 |
|---|---|
| ID | E0060 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0060](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0060) |
| コード | commit `2c96674` (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/run.sh E0060-qat-ft-a python scripts/coolchic/qat_finetune.py E0060 --name kodak-a --runs outputs/E0001/kodak --layer-plans outputs/E0056/kodak --images kodim23 kodim03 kodim01 --lmbdas 0.02 --variants layer+0 layer+0+ft layer+1 layer+1+ft layer+2+ft module+0+ft module+1 module+1+ft module+1+ft-fp` と、`-b` (`--name kodak-b --images kodim08 kodim13 kodim19`) |
| 出力 | `outputs/E0060/` |

## 目的・仮説

背景:
- NN のビットの 8 割は exp-Golomb の精度の項で、刻みを 1 段粗くすると 1 個あたり約 1 bit 減る (E0053。kodim23、λ=2e-2 で J の約 4.5%)。
- それでも学習後の探索が粗い刻みを選ばないのは、full precision で学習したネットワークを単純に丸めると、歪みと潜在のレートがそれ以上に増えるからである。
- RDOQ は丸めの損を整数ごとの貪欲な調整で取り戻す (kodim23、λ=2e-2 で −2.2%、その大半は歪み)。もっと強く取り戻せれば、刻みを粗くできるはず。
- E0054 (学習の全期間にノイズを足す QAT) は、L1 に届かなかった。ここでは学習の後に、選んだ刻みそのものに合わせて短く fine-tune する (丸めた値で forward し、勾配はそのまま通す STE)。潜在は固定する。

予備 (kodim23、λ=2e-2、E0001 の状態、scratch のスクリプト。lr 1e-4 一定、500 回、最良を残す):
- E0056 の層ごとの刻みを全体で 1 段粗くすると、fine-tune なしでは RDOQ の前の J が +8.9% (NN のビット 11,836 → 10,014、PSNR 30.60 → 30.14 dB)。
- fine-tune すると RDOQ の前で −1.46%、RDOQ の後で −4.72%。E0056 (層ごとの刻み + RDOQ) の −2.76% のほぼ倍。
- 刻みを変えずに fine-tune すると −2.96% で、E0056 との差は −0.2 pt だけ。効いているのは「粗い刻みに合わせ直すこと」で、学習を足したことではない。
- 落とし穴: Cool-chic の eval mode は復号画像を 8 bit に丸めるので、合成器に勾配が流れない。fine-tune の forward は training mode で行う (潜在は hardround のまま)。最初の版はこれで潜在のレート (ARM) しか取り戻せなかった。
- 学習は lr 1e-4 一定では不安定で、最良は 50〜150 回目だった。本番は cosine で下げる。

予備 2 (同じ状態、本番のスクリプト、cosine の lr、300 回、RDOQ の後の dJ):
- layer+0 −2.75% (E0056 を再現)、layer+1+ft −4.56%、layer+2+ft −0.22%、module+1+ft −3.31%、module+1+ft-fp −1.36%。
- Cool-chic の形式のままの module+1+ft が、層ごとの刻み (layer+0) より良い。STE なしの対照は 2 pt 悪い。
- cosine にすると最良は 175〜275 回目になり、学習が安定した。

仮説:
- H-QF1: 層ごとの刻みを 1 段粗くして fine-tune + RDOQ (layer+1+ft) は、層ごとの刻み + RDOQ (layer+0、E0056 と同じ) より、λ=2e-2 の開発用 6 枚の平均で 1 pt 以上 J が低い。
- H-QF2: 利得には STE が要る。full precision のまま同じ回数 fine-tune してから丸める対照 (module+1+ft-fp) は、fine-tune なし (module+1) と同程度に悪い。
- H-QF3: Cool-chic の形式のまま (モジュールの刻みを 1 段粗く、表なし) でも効く。module+1+ft + RDOQ が、保存された状態 (saved) より 1.5% 以上低い。ビットストリームを変えない、エンコーダだけの改善になる。
- H-QF4 (記述): +2 段は +1 段より良いか。どこまで粗くできるか。
- 対照: 刻みを変えずに fine-tune (layer+0+ft): 学習を足しただけの効果。

## 方法・設定

- 状態: E0001 (HOP、1 万回) の開発用 6 枚 (kodim23・03・01・08・13・19)。まず λ=2e-2。保存された full precision のネットワークから始める。
- スクリプト: [`scripts/coolchic/qat_finetune.py`](../../scripts/coolchic/qat_finetune.py)。変種 `<刻み>+<段>[+<ft>]`:
  - 刻み: module = 保存された状態のモジュールの刻み (Cool-chic の形式、表なし)。layer = E0056 の層ごとの刻み (layer_quant の形式、表のビットを含む)。
  - 段: すべての群を、その段数だけ粗くする (Cool-chic の取りうる刻みの中で)。
  - ft: Adam で NN のパラメータだけを fine-tune。forward は丸めた値 (STE)。損失 = 歪み + λ · 潜在のレート (hardround の潜在、勾配なし)。300 回、lr 1e-4 から cosine で 1e-6 へ。25 回ごとに丸めた値の J を測り、最良のパラメータを残す。training mode で行う。
  - ft-fp (対照): 同じ fine-tune を full precision のまま (丸めずに forward)。最良の選び方は同じ (丸めた J)。
  - そのあと丸め (次数は最も安いもの)、RDOQ 1 周 (シード 0)、エンコーダ側の J (NN は exp-Golomb の正確な符号長。E0056 で復号との差は平均 0.013 pt)。
- 基準: saved (保存された状態)。layer+0 は E0056 の値を再現する (予備で確認)。
- 本番の変種 (λ=2e-2、6 枚): layer+0、layer+0+ft、layer+1、layer+1+ft、layer+2+ft、module+0+ft、module+1、module+1+ft、module+1+ft-fp。2 並列 (画像で分ける)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
