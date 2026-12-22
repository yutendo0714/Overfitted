# E0040: 学習 10 万回 (公式と同じ) の基準線で確かめる: HOP・VHOP の符号化と、そこからの DD の fine-tune

| 項目 | 内容 |
|---|---|
| ID | E0040 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | planned |
| wandb | [group E0040](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0040) |
| コード | commit `-` (branch `-`) |
| 設定 | [`E0040_encode-100k.yaml`](../../configs/coolchic/E0040_encode-100k.yaml)、[`E0040_finetune-100k.yaml`](../../configs/coolchic/E0040_finetune-100k.yaml) |
| コマンド | `encode_batch.py configs/coolchic/E0040_encode-100k.yaml 'variants=[{name: hop}]'` (tmux の `E0040-hop100k`) → `finetune_batch.py configs/coolchic/E0040_finetune-100k.yaml` (`E0040-finetune`)。`'variants=[{name: vhop, dec_cfg: cfg/dec/intra/vhop.cfg}]'` で `E0040-vhop100k` |
| 出力 | `outputs/E0040/` |

## 目的・仮説

E0001 の基準線 (HOP、学習 1 万回 = Cool-chic のドキュメントの既定値) は、公式の Cool-chic 5.0 の結果 (`third_party/Cool-Chic/results/v5.0/image-kodak.tsv`) より悪い。
- J は、λ=1e-3 の 24 枚の平均で +2.9% (1.1〜7.7%)。開発用 6 枚では +3.9%。
- 5 λ がそろった 7 枚の BD-rate は +4.8% (データセット曲線、`compare_published.py`)。画像ごとには +2.2〜+12.1%。
- 差の大半はレートである (λ=1e-3 で +4.3%、PSNR は −0.05 dB)。低レートの平らな画像ほど差が大きい (kodim03 +8.7%、kodim23 +12.1%)。

Cool-chic 5.0 の論文 (arXiv 2605.02726) の Table I では、学習は計 10 万回である (warm-up 2,800 + 主段階 96,700 + hardround 500、学習率は cosine で 1e-2 → 1e-5)。
1 万回で VVC に対して −6.5% (CLIC20) という記述もあるので、公式の表は 10 万回の結果と考えられる。
手元の `PresetIntra` も、`--n_itr` から同じ内訳を作る (1 万回では warm-up 1,400 + 主段階 8,100 + hardround 500)。

これは P01 の結論の前提にかかわる。
- DD の利得 (fine-tune で Kodak −0.2〜−0.24 pt、大きい画像で −0.5 pt 前後) は、この差 (約 3〜5%) より一桁小さい。
  よく学習した基準線では、ARM と潜在の当てはまりが良くなり、DD の利得が縮むかもしれない。
  逆に、残る冗長性が非局所的なものなら、利得は変わらないかもしれない。
- E0033 (計算量を合わせた対照、1 万回) の最初の結果では、kodim01・03 で VHOP と hop-arm20 の J が HOP より 0.5〜2% 悪い。
  学習が足りないと、パラメータの多いデコーダほど不利になる。このため、1 万回の比較は ARM を大きくする側に不利な可能性がある。
- 同じ HOP の 1 万回の符号化を 2 回行うと、J が 0.3〜1.1% ずれる (E0033 の hop と E0001)。最初からの符号化どうしの比較は雑音が大きい。

そこで、公式と同じ 10 万回で、開発用 6 枚 (λ=1e-3) を符号化し直す。そのうえで、次の 3 つを確かめる。

仮説:
- H-I1 (基準線の再現): HOP を 10 万回で学習すると、公式の J との差が、6 枚の平均で ±1% 以内になる。
  - 対立: 版の違いや実行ごとの運など、学習回数以外の要因が残り、差は 1% を超える。
- H-I2 (DD の利得が残るか): 10 万回の状態から E0006 の手順で fine-tune すると、DD の利得 (float の J の j0p との差) は、1 万回の状態での値 (E0035) の 70% 以上残る。
  - ヘッドは E0035 と同じで、1 万回の状態 (E0001) で学習したもの。fb8 (全位置、フィードバックあり)、fbg8・fbg32 (疎、門つきフィードバック) で見る。
  - 基準は、6 枚の平均の比。画像ごとの比も見る。
  - 対立: よく学習した ARM と潜在が、DD の拾っていた冗長性を吸収する。あるいは、1 万回の状態で学習したヘッドが、10 万回の状態に転移しない。
- H-I3 (収束したときの計算量の比較): 10 万回では、VHOP (約 3 kMAC/px) の J が HOP より小さい (6 枚の平均の差が負)。1 万回の E0033 とは逆になる。
  - 記述: 1,000 MAC/px あたりの ΔJ を、VHOP と DD (fb8 約 +1,150、fbg8 約 +440) で比べる。DD の値は、10 万回の状態からの fine-tune で測る。

## 方法・設定

- 符号化 (`encode_batch.py`)
  - Kodak 開発用 6 枚 (kodim01、03、08、13、19、23)、λ=1e-3。
  - `--n_itr=100000`。それ以外は E0001 と同じ (`cfg/dec/intra/hop.cfg`、`--tune=mse`、`--start_lr=1e-2`)。
  - 先に hop の 6 本を回し、そのあと vhop (`cfg/dec/intra/vhop.cfg`) の 6 本を回す。
  - 1 本あたり、GPU を共有して約 2〜2.5 時間の見込み (1 万回の E0033 で約 750 秒)。
- fine-tune (`finetune_batch.py`、E0006 の手順)
  - 10 万回の hop の状態から、hardround 2000 回、lr 3e-4、全モジュール。
  - 変種:
    - j0p (DD なし、seed 0・1)
    - fb8 (E0026 の s8-tmpl-fb の共有 mixr-fc8、全位置)
    - fbg8・fbg32 (E0037 の seed 0 の、門の中で学習したヘッド、門 `gate_log2b: -3`、`skip_flat: true`)
  - どのヘッドも E0035 と同じファイルである。1 万回の状態での値 (E0035 と E0006 の j0p) と、画像ごとに比べる。
- 比べる値: エンコーダ側の J (MSE + λ·レート) と、`summarize_finetune.py` の float の dJf (j0p との差、pt)。
  公式との比較は、復号したビットストリームのレートと PSNR で行う (`compare_published.py` と同じ)。
- 実行の順: E0035 の追加が GPU を空けたら hop を 2 並列で始める。hop が終わったら fine-tune を回す。E0033 が終わったら vhop を回す。
  それまで待っていた古い流れ (E0020-kodak2、E0010-retry、E0020-large、E0001-rest) は、E0040 のあとに回す。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
