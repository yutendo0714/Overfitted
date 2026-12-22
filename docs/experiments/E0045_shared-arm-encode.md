# E0045: 共有 ARM を固定して符号化する: 潜在と合成が共有 ARM に合わせられれば、ARM・IFCE のビット (低レートで全体の 2〜3 割) を消せるか

| 項目 | 内容 |
|---|---|
| ID | E0045 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0045](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0045) |
| コード | commit `4a1a94b` (branch `phase/P01-dd-headroom`)。`src/overfitted/coolchic/shared_arm_patch.py`、`scripts/arm/export_arm.py` |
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
- H-SE2: 共有 ARM は、移植 (1 枚の ARM) とランダムの ARM より J が小さく、oracle (自分の ARM) との差は ARM のビットの分より小さい。
- 判定の目安: 最初からの符号化どうしの J の差は 0.3〜1.8% ゆれる (E0033)。1.5% より大きい差だけを読む。

## 方法・設定

- 画像: kodim01・kodim23 (E0044 で ARM のビットの割合が大きい 2 枚)、λ=2e-2。結果を見て、λ=4e-3・1e-3 と残りの開発用 4 枚に広げる。
- 符号化: Cool-chic 5.0.1、HOP、10k itr、E0001 と同じ設定。
  - 残差の Cool-chic の ARM・IFCE を E0044 の共有 ARM (hop。HOP の ARM と同じ構造、Kodak 18 枚 + コーパス 64 枚の λ=1e-3 の潜在で学習) で置き換える。
  - 学習中は固定し (requires_grad False。warm-up の候補ごとにも入れ直す)、NN のレートに数えない。
  - 共有 ARM の重みは、読み込むときに Cool-chic の表で最も細かい刻み (重み 2^-8、バイアス 2^-16) で一度だけ量子化する。
    復号側が持つ ARM と、学習に使う ARM がビット単位で同じになる。
  - 学習のあとの量子化 (quantize_model) と RDOQ (rdoq_model) からは、ARM・IFCE を外す (modules_to_send から一時的に除く)。
    終わったあとに、ARM・IFCE が共有の重みとビット単位で等しいことを確かめる。違えば止める。
    - 最初の試走では外していなかった。そのため、レート 0 の ARM を RDOQ が自由に動かし (共有の重みから最大 0.24)、画像ごとの ARM になっていた。この試走は捨てた。
  - ビットストリームには ARM も入るので、復号側のファイルサイズには ARM のビットが含まれる。比較はエンコーダ側 (results_encoder.tsv) で行う。
- 対照 (どれも同じように固定し、レートに数えない。ARM は `scripts/arm/export_arm.py` で書き出す):
  - hop-ownarm (oracle): その画像が E0001 (同じ λ) で最後に持っていた ARM・IFCE。
    「復号側がこの画像に合う ARM をすでに知っている」場合で、共有 ARM の上限の目安になる。
  - hop-kodim02arm (移植): kodim02 の E0001 (同じ λ) の ARM。学習済みだが 1 枚だけの ARM。
    共有 ARM がこれより良ければ、多くの画像で学習した効果がある。
  - hop-initarm (ランダム): Cool-chic 自身の初期化 (seed 0) のまま、学習していない ARM。
    ARM のビットを消しただけでどこまで行くか (潜在と合成だけで合わせる) を測る。
  - 書き出し: `python scripts/arm/export_arm.py own outputs/E0001/kodak/<画像>/lmbda-0.02 outputs/E0045/arms/own-<画像>-lmbda-0.02.pt` (kodim01・kodim23・kodim02)、
    `python scripts/arm/export_arm.py init outputs/E0001/kodak/kodim01/lmbda-0.02 outputs/E0045/arms/init-s0.pt --seed 0`。
- パラメトリックな対照 (8 本のあとに回す): ARM を小さくして、画像ごとに送る。合成は HOP のまま。
  - hop-armmop: Cool-chic の mop の ARM (空間の文脈 10、IFCE の出力 4、幅 14)。
  - hop-armlop: lop の ARM (文脈 6、IFCE の出力 2、幅 8。ARM・IFCE のパラメータは HOP の約 1/5)。
  - 「ARM のビットを減らすだけなら、小さい ARM を送れば足りる」のか、共有 ARM でしか取れない分があるのかを分ける。
- 揺れの見積り: 素の HOP をもう一度符号化する (hop。E0001 とあわせて 2 本)。E0033 では、λ=1e-3 で 2 本の J の差が 0.3〜3.4% あった。
- 比較: E0001 の HOP の J (エンコーダ側、ARM・IFCE のビット込み)。
  - あわせて、E0001 から ARM・IFCE のビットだけを引いた J も見る (「画像ごとの ARM がただで送れたら」の参考値。実在しない上限)。
- 実装の確認: 共有 ARM を Cool-chic の ARM・IFCE に入れると、Cool-chic の計算するビットが共有 ARM 自身のビットと一致する (`tests/test_shared_arm_patch.py`)。

## 結果

### 途中経過 (08:35、kodim01 の 4 本)

エンコーダ側、λ=2e-2、J = MSE + λ·レート (`python scripts/arm/encode_table.py --exp E0045 --lmbda 0.02`)。
dJ は E0001 の HOP との差。dJ_free は、E0001 から ARM・IFCE のビットを引いた J (実在しない参照) との差。

| 変種 (最初から固定) | PSNR | 潜在 bpp | NN bpp | 全 bpp | dJ | dJ_free |
|---|---|---|---|---|---|---|
| E0001 の HOP | 24.62 | 0.0618 | 0.0319 (うち ARM・IFCE 0.0165) | 0.0937 | 0 | +6.6% |
| hop-ownarm (自分の ARM) | 24.53 | 0.0737 | 0.0157 | 0.0893 | −0.2% | +6.4% |
| hop-sharedarm (共有 ARM) | 24.88 | 0.0960 | 0.0153 | 0.1113 | +2.9% | +9.7% |
| hop-kodim02arm (移植) | 24.19 | 0.1990 | 0.0160 | 0.2150 | +52.4% | +62.4% |
| hop-initarm (ランダム) | 22.92 | 0.2032 | 0.0147 | 0.2180 | +77.8% | +89.5% |

- 自分の最終の ARM でも、最初から固定すると、ARM のビットを消した分 (6.6%) を潜在のビットの増加 (+19%) と PSNR の低下 (−0.1 dB) で失う。
  学習の途中の損失 (雑音つき) は、8,100 回の時点で E0001 の 4.729 に対し、自分の ARM 5.041、共有 ARM 5.217 だった。
- 1 枚の ARM (kodim02) やランダムの ARM では、潜在がほとんど育たない (+52〜78%)。共有 ARM はそれらよりはるかに良い。

文脈がすべて 0 のときに各 ARM が出すスケール (grid 0〜9) と、grid 0 で記号 0・1 にかかるビット:

| ARM | スケール (grid 0 / 1 / 2 / 3〜9) | 記号 0 | 記号 1 |
|---|---|---|---|
| kodim01 の E0001 | 0.054 / 0.099 / 0.121 / 0.096 | 0.0002 bit | 15.0 bit |
| kodim23 の E0001 | 0.036 / 0.050 / 0.051 / 0.114 | 0.0000 | 16.0 |
| kodim02 の E0001 | 0.033 / 0.046 / 0.062 / 0.078 | 0.0000 | 16.0 |
| 共有 (E0044 hop) | 0.082 / 0.093 / 0.097 / 0.117 | 0.0031 | 9.9 |
| Cool-chic の初期化 | 0.018 (すべて) | 0.0000 | 16.0 |

- どの ARM も、文脈 0 では非常に鋭い (記号 1 が 10〜16 bit、確率の下限 2^-16 に張りつく)。
  潜在は 0 から始まるので、ARM を固定すると、最初の非 0 の潜在を作るのが高くつく (文脈の立ち上がりの問題)。
- Cool-chic の初期化も同じくらい鋭い。それでも普通の学習で潜在が育つのは、ARM が潜在に合わせてすぐ広がるからだと考えられる。
- 共有 ARM は最も鈍く (多くの画像の平均)、そのぶん固定しても潜在が育つ。
- この読みから、途中まで ARM を学習してから切り替える E0047 を立てた。

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
