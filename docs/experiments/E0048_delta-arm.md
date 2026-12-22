# E0048: ARM を共有 ARM からの差分として送る: 共有 ARM から学習を始め、差分だけを送れば、ARM のビットを減らしつつ画像ごとの合わせ込みを残せるか

| 項目 | 内容 |
|---|---|
| ID | E0048 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0048](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0048) |
| コード | commit `-` (branch `phase/P01-dd-headroom`)。`src/overfitted/coolchic/delta_arm_patch.py` |
| 設定 | [`configs/coolchic/E0048_delta-arm.yaml`](../../configs/coolchic/E0048_delta-arm.yaml) |
| コマンド | `python scripts/coolchic/encode_batch.py configs/coolchic/E0048_delta-arm.yaml` (tmux の `E0048-delta-arm`)。集計は `python scripts/arm/encode_table.py --exp E0048 --lmbda 0.02` |
| 出力 | `outputs/E0048/kodak/<画像>/<変種>/rep0/lmbda-<λ>/` (ビットストリームなし)、`outputs/E0048/results.csv` |

## 目的・仮説

低レートでは、ARM・IFCE のパラメータのビットが全レートの 2〜3 割を占める (λ=2e-2、E0044)。これを共有 ARM で消そうとしたが、次のとおりうまくいかなかった。
- 固定潜在 (E0044): 共有 ARM は潜在のビットが +20〜90%。小さいアダプタ (10〜104 個) ではほとんど縮まず、全パラメータの fine-tune でやっと +3〜13% (E0046)。
- 最初から固定して符号化 (E0045): λ=2e-2 で HOP と互角か負け (kodim01 +2.9%、kodim23 −0.7%)。
- 途中で共有 ARM に切り替え (E0047、途中): 自分の ARM を固定すれば ARM のビットを消した分だけ得をするが、共有 ARM に切り替えると潜在のビットが +59% のまま戻らない。

画像ごとの ARM の合わせ込みには、ARM 全体の自由度が要る。ただし、その合わせ込みを共有 ARM からの差分として送れば、ビットは安くなるかもしれない。
- Cool-chic は ARM の重みを exp-Golomb で送る。値が 0 に近いほど安い。
- 共有 ARM から学習を始めれば、画像ごとの ARM は共有 ARM の近くにとどまる (SOAP の weight decay も、差分を 0 に引く)。
- 量子化の刻みの探索と RDOQ は、レートと歪みの釣り合いで差分を丸める。小さい差分は 0 になる。

- H-DA1: 差分で送ると (delta-shared)、λ=2e-2 の J が HOP (E0001 と E0045 の hop の平均) より小さい。2 枚とも、1.5% より大きく下がる。
- H-DA2: 効くのは送り方 (差分) で、始め方ではない。共有 ARM から始めて普通に送ると (init-shared)、J は HOP と同じくらい (±1.5% 以内) で、delta-shared より大きい。
- 記述: ARM・IFCE のビット (HOP の 0.0165・0.0188 bpp に対して)、潜在のビット、PSNR。

## 方法・設定

- 画像: kodim01・kodim23、λ=2e-2 (E0045・E0047 と同じ)。結果を見て、λ=4e-3・1e-3 と残りの開発用 4 枚に広げる。
- 符号化: Cool-chic 5.0.1、HOP、10k itr (E0001 と同じ)。ビットストリームは書かない (`--nobitstream`)。
  - 固定小数点の復号器は、送った刻みの格子に重みが乗っていることを前提にする。共有の重み + 差分はそうならないので、エンコーダ側の値で比べる。
- 差分の ARM (`delta_arm_patch.enable(path)`):
  - ARM と IFCE の線形層 (ArmLinear) を「重み + 共有の重み (固定のバッファ)」で計算させ、パラメータ (= 差分) を 0 から始める。warm-up の候補ごとにも入れ直す。
  - 共有 ARM は E0044 の hop (λ=1e-3、82 状態で学習)。最も細かい刻み (2^-8、2^-16) で量子化して持つ。
  - 学習・量子化の刻みの探索・RDOQ・NN のレート (exp-Golomb)・保存は、Cool-chic のまま差分に対して働く。
- 変種:
  - delta-shared: 上のとおり。
  - init-shared (始め方の対照): パラメータを共有 ARM の値から始め、普通に (絶対値で) 送る。
- 比較: E0001 の HOP、E0045 の hop (2 本目)。エンコーダ側の J (`scripts/arm/encode_table.py`)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
