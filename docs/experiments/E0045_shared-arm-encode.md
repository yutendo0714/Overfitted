# E0045: 共有 ARM を固定して符号化する: 潜在と合成が共有 ARM に合わせられれば、ARM・IFCE のビット (低レートで全体の 2〜3 割) を消せるか

| 項目 | 内容 |
|---|---|
| ID | E0045 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0045](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0045) |
| コード | commit `979649b` 以降 (branch `phase/P01-dd-headroom`)。`src/overfitted/coolchic/shared_arm_patch.py` |
| 設定 | [`configs/coolchic/E0045_shared-arm-encode.yaml`](../../configs/coolchic/E0045_shared-arm-encode.yaml) |
| コマンド | `python scripts/coolchic/encode_batch.py configs/coolchic/E0045_shared-arm-encode.yaml` (tmux の `E0045-shared-arm`) |
| 出力 | `outputs/E0045/kodak/<画像>/hop-sharedarm/rep0/lmbda-<λ>/`、`outputs/E0045/results.csv` |

## 目的・仮説

E0044 (固定潜在) では、画像をまたいで学習した共有 ARM は、画像ごとの ARM よりずっと悪かった。
- 例: kodim01 で、潜在のビットが λ=1e-3 で +24%、λ=2e-2 で +58%。全レートでは、ARM・IFCE のパラメータを送らない分を引いても +20%。
- ただし固定潜在では、潜在は自分の ARM と一緒に学習されている。同じ構造をその画像の潜在だけで学び直しても、λ=1e-3 で +3.4%、λ=2e-2 で +9.0% にとどまった (scratch)。
  潜在と ARM の共適応が強く、固定潜在の比較は共有 ARM に大きく不利である。

普通の learned image compression では、エントロピーモデルは画像をまたいで共有する。Cool-chic では、潜在と合成は画像ごとに最適化される。
そこで、ARM を共有にして固定し、潜在と合成のほうを ARM に合わせられるかを、符号化のループで確かめる。

- H-SE1: λ=2e-2 では、共有 ARM で最初から符号化した J (エンコーダ側、ARM・IFCE のビットなし) が、E0001 の HOP の J より小さい (2 枚とも)。
  - ARM・IFCE のパラメータは、λ=2e-2 で全レートの 21% (kodim01)・30% (kodim23) を占める。
  - 潜在の増え方が固定潜在 (+58%) より大きく縮めば、勝てる。
- 判定の目安: 最初からの符号化どうしの J の差は 0.3〜1.8% ゆれる (E0033)。1.5% より大きい差だけを読む。

## 方法・設定

- 画像: kodim01・kodim23 (E0044 で ARM のビットの割合が大きい 2 枚)、λ=2e-2。結果を見て、λ=4e-3・1e-3 と残りの開発用 4 枚に広げる。
- 符号化: Cool-chic 5.0.1、HOP、10k itr、E0001 と同じ設定。
  - 残差の Cool-chic の ARM・IFCE を E0044 の共有 ARM (hop。HOP の ARM と同じ構造、Kodak 18 枚 + コーパス 64 枚の λ=1e-3 の潜在で学習) で置き換える。
  - 学習中は固定し (requires_grad False。warm-up の候補ごとにも入れ直す)、NN のレートに数えない。
  - 量子化の段では、ARM のレートが 0 なので、最も細かい量子化の刻みが選ばれる。
  - ビットストリームには ARM も入るので、復号側のファイルサイズには ARM のビットが含まれる。比較はエンコーダ側 (results_encoder.tsv) で行う。
- 比較: E0001 の HOP の J (エンコーダ側、ARM・IFCE のビット込み)。
  - あわせて、E0001 から ARM・IFCE のビットだけを引いた J も見る (「画像ごとの ARM がただで送れたら」の参考値。実在しない上限)。
- 実装の確認: 共有 ARM を Cool-chic の ARM・IFCE に入れると、Cool-chic の計算するビットが共有 ARM 自身のビットと一致する (`tests/test_shared_arm_patch.py`)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
