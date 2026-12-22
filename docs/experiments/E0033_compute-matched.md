# E0033: 計算量を合わせた対照: DD (+約 1,150 MAC/px) と、同じだけ Cool-chic 自身を大きくした場合 (VHOP、大きい ARM) を、最初からの符号化で比べる

| 項目 | 内容 |
|---|---|
| ID | E0033 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | queued (E0030 の符号化 3 本のあと) |
| wandb | [group E0033](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0033) |
| コード | commit `0f16932` (branch `phase/P01-dd-headroom`)。encode_batch の variants が dec_cfg・extra_args を持てるようにした。hop-dd-sparse は commit `43a6a2a` で追加 (開始前) |
| 設定 | [`configs/coolchic/E0033_compute-matched.yaml`](../../configs/coolchic/E0033_compute-matched.yaml) |
| コマンド | `python scripts/coolchic/encode_batch.py configs/coolchic/E0033_compute-matched.yaml n_workers=3` (tmux の `E0033-compute`) |
| 出力 | `outputs/E0033/kodak/<画像>/<variant>/rep0/lmbda-0.001/`、`outputs/E0033/results.csv` |

## 目的・仮説

これまでの DD の利得は、DD を足さない Cool-chic (HOP) との比較だった。
DD はデコーダに計算を足す。s8-tmpl の探索 約 770 と共有 mixr-fc8 約 330 に、フィードバックを合わせて、約 +1,150 MAC/画素 (HOP の 1943 の +60%) になる (E0024 の見積もり)。
同じだけの計算を Cool-chic 自身を大きくすることに使ったら、どれだけ得られるか。これが、DD に必要な計算量を合わせた対照である (CLAUDE.md の「パラメトリックな対照」)。

- Cool-chic 5.0 の論文には、構成 (LOP / MOP / HOP / VHOP = 0.5 / 1 / 2 / 3 kMAC/px) ごとの BD-rate が図にしかなく、数値では比べられない。
- 論文のアブレーションでは、IFCE (ARM に同じ位置の別の特徴量を足す線形層) を外すと、BD-rate が +3.8% 悪くなる (CLIC20)。そのときの計算量の差は 36 MAC/px しかない。エントロピーモデルの改良は、安い計算で数 % 効くことがある。
- DD の利得は、Kodak (λ=1e-3、fine-tune) で J の −0.24 pt、レートにして約 −0.45% だった (E0023)。

仮説:
- H-K1: 計算量あたりでは、Cool-chic 自身を大きくするほうが DD より効く。
  - Kodak 開発用 6 枚、λ=1e-3 で、VHOP (+約 1,000 MAC/px) の J の改善は、DD (+約 1,150 MAC/px) の改善より大きい。
  - 改善は、どちらも HOP の 2 本 (E0001 と本実験の hop) の平均に対して測る。
  - これが成り立てば、DD は Kodak では計算量に見合わない。P02 では、DD を (a) 大きい自己相似の画像に限るか、(b) 大幅に軽くするか、(c) VHOP の上に足しても効くか (相補的か) を問うことになる。
- H-K2: VHOP の改善の大半 (50% 以上) は、ARM を大きくすることで得られる。HOP に VHOP の ARM (空間の文脈 20、幅 26) を入れた hop-arm20 で確かめる (+771 MAC/px、スモークで実測)。
- H-K4 (開始前に追加): 疎な DD (hop-dd-sparse) は、1,000 MAC/px あたりの改善で、全位置の DD (hop-dd) の 2 倍以上になる。
  - 疎な DD は、log2 b > −3 かつ template がすべて 0 でない位置だけで探索とヘッドを動かす (E0034)。Kodak では記号の 38% で、追加の計算は約 +440 MAC/px。
  - ヘッドは、その位置だけで学習し、フィードバックも探索した位置だけで数えたもの (E0037、seed 0、fc8)。
    固定潜在では、全位置の fb の fc8 (hop-dd のヘッド) の利得の 93% を出した (Kodak、seed 3 本の平均で −0.381 対 −0.411%)。
- H-K3: 最初から DD を入れて符号化しても (hop-dd)、fine-tune と同じくらいの改善 (J の −0.2 pt 前後) が出る。
  E0006 以前の「最初から学習すると悪くなる」(2k itr、単発) は、画像ごとに学習する混合の DD だった。共有ヘッドでは違うかもしれない。

## 方法・設定

- 画像: Kodak 開発用 6 枚 (kodim01、03、08、13、19、23)、λ=1e-3。どれも最初から符号化する (Cool-chic 5.0.1、10k itr、E0001 と同じ)。
- 構成 (variants):
  - hop: E0001 と同じ HOP をもう 1 本。最初からの符号化の、実行ごとのばらつきを測る。Cool-chic には seed がない。
  - vhop: `cfg/dec/intra/vhop.cfg` (ARM 20,2、合成 64。約 3 kMAC/px)。
  - hop-arm20: HOP の ARM だけを VHOP の大きさにする (`--arm_residue=20,2/stabiliser`)。スモークで 2714 MAC/px (ARM 1949)。
  - hop-dd: HOP + DD (E0026 の s8-tmpl-fb + 共有 mixr-fc8。Kodak の他の 18 枚で学習した、送るもののないヘッド)。
    デコーダの計算量は、fvcore が数える 1943 に DD の約 1,150 を足して約 3,100 MAC/px とする。
  - hop-dd-sparse: HOP + 疎な DD (門 `gate_log2b: -3`、`skip_flat: true`、E0037 の門つきフィードバックの fc8)。
    デコーダの計算量は、1943 に約 440 (DD の約 1,150 × 選ばれる記号の割合 0.38) を足して約 2,400 MAC/px とする。選ばれる割合は符号化のあとの潜在で測り直す。
- 比べる値: エンコーダ側の J (results_encoder.tsv の PSNR とレート)。
  - DD のレートはビットストリームに入っていないので、どの構成もエンコーダ側の値で比べる。
  - HOP では、エンコーダ側のレートは実際のビットストリームより平均 0.65% 小さい (E0001、ヘッダと符号化の余分)。この差は構成によらず、ほぼ同じと考える。
  - J は MSE + λ·レート。
- 判定:
  - 改善量は、6 枚の平均の ΔJ [%]。基準は HOP の 2 本の平均。
  - 1,000 MAC/px あたりの改善量で、DD と vhop・hop-arm20 を比べる。
  - ばらつきは hop と E0001 の差 (画像ごと) で見る。
- 費用:
  - DD の符号化は torch.compile が切れるので遅い (スモークで 2000 itr に約 25 分。10k itr で約 65 分と見込む)。
  - 合計で約 21 ワーカー時間かかる (hop-dd-sparse の 6 本を足した)。3 並列で約 7 時間。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
