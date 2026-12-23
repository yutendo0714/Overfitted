# E0054: NN の量子化を意識した学習: 重みに刻みのノイズを足し、粗い刻みに耐えるネットワークにする (λ=2e-2、開発用 6 枚)

| 項目 | 内容 |
|---|---|
| ID | E0054 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0054](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0054) |
| コード | commit `02941e4` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/coolchic/E0054_nn-qat.yaml`](../../configs/coolchic/E0054_nn-qat.yaml) |
| コマンド | `scripts/tmux/run.sh E0054-nn-qat env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/coolchic/encode_batch.py configs/coolchic/E0054_nn-qat.yaml` |
| 出力 | `outputs/E0054/` |

## 目的・仮説

背景 (E0053・E0016):
- Cool-chic は、ネットワークを full precision で学習し、量子化の刻みを学習の後に探す (モジュール × 重み/バイアスごとに、RD で選ぶ)。そのあと RDOQ をかける。
- 選ばれた刻みでの量子化の費用は小さい (λ=2e-2 で J の 0.55%)。しかし、NN のビットの 8 割は exp-Golomb の精度の項 (1 個あたり k + 1 bit、ゼロにもかかる) である。
  - k は、刻み q × 2^k が 2^-1〜2^-3 にとどまるように選ばれる。刻みを 1 段粗くするごとに、1 個あたり約 1 bit 減る。Kodak の 1 枚で約 1,900 bit、λ=2e-2 の kodim23 で J の約 4.5% にあたる。
  - 学習の後の探索がそれを選ばないのは、full precision で学習したネットワークが、粗い刻みで崩れる (歪みと潜在のレートがそれ以上に増える) からである。
- L1 (E0048・E0051・E0052) が減らすのは、大きさの項と、ゼロにしたパラメータの分だけである。精度の項を全体で減らすには、刻みを粗くするしかない。
- MIRC (arXiv 2609.04274) は、量子化の近似 (soft-rounding + ノイズ) と重みのレートを学習に入れ、「end-to-end 最適化なし」で +13% (CLIC 10 枚) と報告した。ただし、構造も同時に変えていて、効果は切り分けられていない。

仮説:
- H-QA1: 学習中に、重みに刻みのノイズ U(−q/2, q/2) を足すと (q = HOP の刻みの中央値 × 2^shift)、粗い刻みに耐えるネットワークになる。学習の後の探索がより粗い刻みを選び、NN のビットが減る。歪みと潜在の増加はそれより小さく、λ=2e-2 の J が HOP より下がる (6 枚の平均)。
  - 対立: ノイズで当てはまりが悪くなり (正則化が強すぎる)、NN のビットの減少を打ち消す。あるいは、探索が粗い刻みを選ばない。
- H-QA2: QAT の利得は精度の項から来る。HOP より、選ばれた刻みが粗く (log2 q が大きく)、exp-Golomb の次数 k の和がそれに見合って小さい。L1 (大きさの項とゼロ) とは減り方が違う。
- H-QA3: QAT と L1 は補い合う。shift 1 に L1 (ARM と合成器、c=16) を足すと、どちらか単独 (qat-s1、E0052 の all-l1-16) より J が小さい。
- shift の走査 (0・1・2) は記述として見る。shift 0 は HOP と同じ刻みでの頑健化で、探索が自分でもっと粗い刻みを選ぶかを見る。

## 方法・設定

- 画像: 開発用 6 枚 (kodim23・03・01・08・13・19、E0049 の順)。λ=2e-2 のみ。学習 1 万回 (E0001 と同じ)。ビットストリームを書き、復号側で比べる。
- 入口: `cc_encode_delta.py` (E0051 と同じ。NN のレートは符号そのものの長さ)。そこに `--qat` を足した。
- QAT の実装: [`nn_qat_patch.py`](../../src/overfitted/coolchic/nn_qat_patch.py)。
  - 学習の forward (勾配あり) のたびに、ARM・IFCE の線形層 (ArmLinear) と、学習する合成器の層 (SynthesisConv2d、固定の出力変換は除く) の重みとバイアスに、U(−q/2, q/2) を足す。評価 (test()、刻みの探索) では足さない。
  - q は、E0016 の HOP の刻みの中央値 (λ ごと、log λ で補間し 2 のべきに丸める) × 2^shift。λ=2e-2・shift 1 では、ARM の重み 2^-5・バイアス 2^-4、IFCE の重み 2^-4・バイアス 2^-3、合成器の重み・バイアス 2^-6。アップサンプリング (60 個) には足さない。
  - 学習後の刻みの探索、RDOQ、ビットストリームは変えない。
  - delta_arm_patch・syn_l1_patch の forward (L1、共有 ARM からの差分) を同じ計算で引き継ぐ。単体テスト ([`tests/test_nn_qat_patch.py`](../../tests/test_nn_qat_patch.py)) で、勾配なしでは素の出力と一致すること、ノイズが ±q/2 に収まること、どの順でパッチを入れても L1 の勾配が正しいこと、CUDA graph でコンパイルしても呼ぶたびに新しいノイズになることを確かめた。
- variant (6 枚 × 4 = 24 ジョブ、2 並列):
  - qat-s1: shift 1 (HOP の刻みの 2 倍)。
  - qat-s0: shift 0 (HOP の刻み)。
  - qat-s2: shift 2 (4 倍)。
  - qat-s1-l1-16: shift 1 + L1 (自分の ARM と合成器、c=16。E0052 の all-l1-16 と同じ L1)。
- 比較:
  - 基準は HOP: E0001 と E0049 の hop の平均 (復号側)。`variant_table.py --side dec --runs E0054=... E0051=... E0052=... E0049=... E0001=... --base E0001: E0049:hop`。
  - 同じ入口で QAT なし: E0051 の hop-exact。L1 単独: E0052 の all-l1-16。
  - 選ばれた刻みと次数: `scripts/arm/delta_stats.py` と frame_encoder.pt の nn_q_step・nn_expgol_cnt (H-QA2)。
- 雑音: λ=2e-2 の 1 枚の HOP の繰り返しで SD 約 0.6%、6 枚の平均で ±0.45% 程度。1 % 以上の差を目安にする。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
