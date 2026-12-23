# E0058: RDOQ を 2〜3 周かける: モジュールの刻みと層ごとの刻みの両方で、周回の利得を層ごとの利得と分ける

| 項目 | 内容 |
|---|---|
| ID | E0058 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0058](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0058) |
| コード | commit `77574b0` (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/run.sh E0058-rdoq-passes-a python scripts/coolchic/rdoq_passes.py E0058 --name kodak-a --runs outputs/E0001/kodak --images kodim23 kodim03 kodim01 kodim08 kodim13 kodim19 --lmbdas 0.02 0.004 0.0001` と、`-b` (`--name kodak-b --lmbdas 0.001 0.0004`) |
| 出力 | `outputs/E0058/` |

## 目的・仮説

背景:
- Cool-chic の RDOQ は、量子化した NN のパラメータを乱数の順に 1 周だけ見て、J が下がる間 ±1〜15 段ずつ動かす。あるパラメータの最良の値は、他のパラメータが動くと変わる。それでも 1 周しかしないので、取り残しがあるはず。
- 予備の確認 (kodim23、λ=2e-2、層ごとの刻みのあと): 2 周目で J がさらに −0.19%、3 周目で −0.06%。
- これは層ごとの刻みとは別の、Cool-chic の形式のままでも効く改善のはず。P02 の後処理に入れる前に、6 枚 × λ 5 点で大きさを測り、層ごとの利得と分ける。

仮説:
- H-RP1: 2 周目で J がさらに下がる。λ=2e-2 の 6 枚の平均で、モジュールの刻みでも層ごとの刻みでも −0.1% 以上。3 周目の追加は 2 周目の半分以下 (収束に向かう)。
- H-RP2: 周回の利得は、層ごとの刻みとほぼ独立に足し合わさる。(layer の 3 周 − 1 周) と (module の 3 周 − 1 周) の差が 0.05 pt 以内。
- H-RP3: 周回の利得は NN の割合とともに、λ が小さくなると縮む。
- 対照: 同じ出発点から別の順序 (シード 100) で 1 周した値。2 周目の利得が順序の揺れ (シード 0 と 100 の差) より大きいことを確かめる。

## 方法・設定

- 状態: E0001 (HOP、1 万回) の開発用 6 枚 (kodim23・03・01・08・13・19) × λ 5 点 (1e-4・4e-4・1e-3・4e-3・2e-2) = 30 状態。保存された full precision のネットワークから量子化し直す (学習はしない)。
- スクリプト: [`scripts/coolchic/rdoq_passes.py`](../../scripts/coolchic/rdoq_passes.py)。状態ごとに:
  - module: Cool-chic のモジュールの探索 (Cool-chic の形式。表なし)。その上に RDOQ を 3 周 (シード 0・1・2)、周ごとに J を測る。
  - layer: 層ごとの刻み ([`layer_quant.search`](../../src/overfitted/coolchic/layer_quant.py)、±4 段、2 周、表のビットを含む)。その上に RDOQ を 3 周。
  - 対照: module と layer のそれぞれで、RDOQ の前の状態に戻し、シード 100 で 1 周。
- J はエンコーダ側の値 (潜在は hardround、NN は exp-Golomb の正確な符号長)。E0056 で、復号の J との差は平均 0.013 pt だった。基準は保存された状態 (saved)。
- 2 並列 (λ で分ける: a = 2e-2・4e-3・1e-4、b = 1e-3・4e-4)。GPU は他のジョブと共有する。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
