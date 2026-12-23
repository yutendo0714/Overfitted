# E0051: 復号できる差分 ARM: 差分 + L1 の利得を実際のビットストリームで確かめる (正確な NN のレートで量子化を選ぶ)

| 項目 | 内容 |
|---|---|
| ID | E0051 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | queued (E0048 のあと) |
| wandb | [group E0051](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0051) |
| コード | commit `50b508e` (branch `phase/P01-dd-headroom`)。`src/overfitted/coolchic/delta_codec.py`、`scripts/coolchic/cc_encode_delta.py`、`scripts/coolchic/cc_decode_delta.py` |
| 設定 | [`configs/coolchic/E0051_delta-arm-bitstream.yaml`](../../configs/coolchic/E0051_delta-arm-bitstream.yaml) |
| コマンド | `python scripts/coolchic/encode_batch.py configs/coolchic/E0051_delta-arm-bitstream.yaml` (tmux の `E0051-delta-bitstream`、E0048 のあと) |
| 出力 | `outputs/E0051/kodak/<画像>/<variant>/rep0/lmbda-0.02/`、`outputs/E0051/results.csv` |

## 目的・仮説

E0048 では、共有 ARM からの差分に L1 を掛けて送ると、kodim23 (λ=2e-2) で HOP より J が −4.8% だった。ただし、これはエンコーダ側の値で、実際には復号できない。
- Cool-chic のデコーダは、ARM を整数のまま動かす (送った整数 n と q-step から固定小数点の重みを作る)。共有の重み s に q·round(d/q) を足した重みは、送る q の格子に乗っていない。
- NN のビットは、ビットストリームと同じ数え方で数えた (`overfitted.coolchic.nn_rate`、E0001 とビット単位で一致)。
  しかし、q-step と exp-Golomb の次数を選ぶ探索は、0 をただと数える Cool-chic の推定式のままだった。9 割が 0 の差分では、推定は ARM のビットの 1/3 しかない。

そこで、差分を復号できる形で送る (`src/overfitted/coolchic/delta_codec.py`)。
- 量子化: 全体の重み s + d を、送る q の格子で量子化する (n = round((s + d)/q))。送るのは n − round(s/q) である。
  - デコーダは、自分が持つ共有 ARM から round(s/q) を計算して足す (q はヘッダにある)。
  - 復号される重みは q·n で、Cool-chic が自分の ARM を量子化したときと同じ形になる。整数の ARM はそのまま動く。
  - エンコーダの中でも、量子化の探索・RDOQ・ビットストリームの書き出しは、送る整数 n − round(s/q) を見る。
- レート: 量子化の探索、RDOQ、結果の NN のレートを、ビットストリームと同じ符号長で数える (0 も k+1 ビット)。
- 単体テスト (`tests/test_delta_codec.py`) で次を確かめた。
  - 量子化のあとの重みが q·round((s + d)/q) になる。
  - ビットストリームの NN のビット数が、送る整数の正確な符号長と一致する。
  - 復号すると整数の ARM 全体が戻る。

仮説:
- H-BS1: 復号できる差分 + L1 (c=64) は、復号側で HOP より J が小さい。
  - 復号側とは、ビットストリームのバイト数と復号画像の PSNR のことである。
  - 判定: 開発用 6 枚の平均で −3% 以下。
  - 基準は HOP の複数の標本の平均 (E0001、E0049、kodim01・23 は E0045 も)。
- H-BS2: 差分 + L1 は、ARM を小さくする場合 (HOP に lop の ARM、E0049 の arm-lop、同じ 6 枚) と同じか、それより良い。
  6 枚の平均の差が ±1% 以内なら同等とする。
- H-BS3 (推定式の影響): HOP に正確なレートだけを入れても (hop-exact)、J は HOP と変わらない (±0.5%)。
  密な HOP では、推定式のずれは NN のビットの 1% 程度で、全レートでは λ=2e-2 でも 0.5% 未満のはず。
- H-BS4 (共有の事前知識は要るか): 同じ c=64 で、差分 + L1 は、自分の ARM に L1 を掛けた場合 (own-l1-64) より良い。6 枚の平均の差で判定 (±1% 以内なら同等)。
  - 対照 own-l1-16・own-l1-64: 共有 ARM なしで、自分の ARM に L1 を掛ける。共有 ARM がないので、普通の `cc_decode.py` で復号できる。
  - E0048 の kodim23 では、c=16 で自分の ARM −2.4%、差分 +3.4% だった。ARM のビットは同じくらい (0.013 bpp) だが、差分では潜在のビットが 14% 多く、PSNR が 0.08 dB 低い。共有 ARM の近くに縛ると、潜在が合わせにくいらしい (E0045 で共有 ARM を固定したときと同じ向き)。
  - 差分が勝ったのは c=64 (−4.8%、ARM 0.0047 bpp) で、自分の ARM の c=64 は、L1 が積み上がる最初の版でしか試していない (そのときは崩れた)。c をそろえないと、共有の事前知識の寄与と L1 の強さの寄与を分けられない。
  - L1 なしの差分は HOP より +3.0% だった (E0048 の delta-shared)。効いているのは、NN のレートを学習に入れること自体である。

## 方法・設定

- 画像: Kodak 開発用 6 枚 (E0049 と同じ順)、λ=2e-2。どれも最初から符号化する (10k itr、HOP の構成、E0001 と同じ)。
- 変種:
  - dl1-64: E0044 の共有 ARM (Kodak の他の 18 枚と学習用コーパス 64 枚、λ=1e-3 で学習。テスト画像は入っていない) からの差分。L1 は c=64、復号できる形、正確なレート。
  - hop-exact: HOP に、正確なレートだけを入れる。
  - own-l1-16・own-l1-64: 自分の ARM に L1 (c=16・64)、正確なレート。own-l1-64 は、E0048 の kodim23 の結果を見て、開始前に足した。
- 比べる値: 復号側の J = MSE + λ·bpp (results_decoder.tsv)。`variant_table.py --side dec` で、HOP の標本の平均に対する ΔJ [%] を画像ごとに出す。
- 確認:
  - エンコーダが自分の書いたビットストリームを復号できること (results_decoder.tsv ができる)。
  - 別のプロセスの `cc_decode_delta.py` が、同じ画像を復号すること。
  - 共有 ARM なしの `cc_decode.py` で復号すると壊れること (本当に差分で送っている確認)。
- 費用: 24 本。1 本あたり約 13 分 (GPU を他のジョブと共有)、2 並列で約 2.5〜3 時間。E0048 が終わってから始める。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
