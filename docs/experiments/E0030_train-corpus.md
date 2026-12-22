# E0030: 共有ヘッドの学習用の画像 64 枚 (DIV2K・CLIC の train、768×512) を Cool-chic で符号化する

| 項目 | 内容 |
|---|---|
| ID | E0030 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0030](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0030) |
| コード | commit `db86405` (branch `phase/P01-dd-headroom`)。符号化は `cfca7bd` から変わらず、クレームファイルだけ足した |
| 設定 | [`configs/coolchic/E0030_encode-train-corpus.yaml`](../../configs/coolchic/E0030_encode-train-corpus.yaml) |
| コマンド | `python scripts/coolchic/encode_batch.py configs/coolchic/E0030_encode-train-corpus.yaml n_workers=<n>` を 3 本。tmux の `E0030-encode-a` (n_workers=1、23:48 開始)、`E0030-encode-b` (n_workers=2、23:53 開始)、`E0030-encode-c` (n_workers=2、E0023-large のあと)。3 本は同じジョブ一覧を分け合う (作業ディレクトリのクレームファイルで、ほかのドライバが走らせているジョブを飛ばす) |
| 出力 | `outputs/E0030/ovf-train-768/<画像>/lmbda-0.001/` |

## 目的・仮説

E0028 で、共有ヘッドは学習データの量で抑えられているとわかった。
fc32 の Kodak 開発用 6 枚での利得は、学習画像 9 枚で −0.28%、18 枚で −0.44% で、まだ伸びている。
一方、学習画像の大きさ (Kodak か 2K か) はほとんど効かなかった。

そこで、Kodak の大きさの学習用の画像を 64 枚作り、Cool-chic の状態 (λ=1e-3) を用意する。
これは次の実験 (E0031、学習画像 18 → 82 枚での伸び方と、fc64 の容量) の材料で、この実験自体には仮説はない。
確かめるのは、次の 2 点である。
- 符号化が E0001 と同じように終わること。
- 状態の要約 (bpp、PSNR、主潜在のビット) が Kodak と同じ範囲にあること。

## 方法・設定

- 画像: `ovf-train-768` (64 枚、`scripts/data/make_train_corpus.py`、seed 0。[docs/datasets.md](../datasets.md))。
  - DIV2K train (0001–0800) と CLIC pro train から 32 枚ずつ無作為に選ぶ。
  - それぞれ半分は全体を 768×512 に縮小し、半分は元の解像度のまま 768×512 を切り出す。
  - 縮小は Kodak のような場面全体、切り出しは 2K 画像の画素の細かさを持つ。E0028 では大きさは効かなかったので、両方を混ぜる。
- 符号化は E0001 と同じ (Cool-chic 5.0.1、hop、10000 回、λ=1e-3)。
- 夜間の fine-tune と GPU のメモリを分け合うので、ドライバ 3 本 (1 並列、2 並列、2 並列) で回す。
  3 本は同じジョブ一覧を分け合い、ほかのドライバが走らせている画像は飛ばす (作業ディレクトリのクレームファイル)。
  1 枚に約 20 分かかる (ほかのジョブと GPU を分け合うため)。E0031 を早く始めるため、E0020-kodak をいったん止めて、2 本目に GPU を回した。
- 符号化の順は、E0031 で入れ子の部分集合に使う順にする (設定の `images`)。
  層別の無作為な順 (seed 0) で、16 枚ごとに div2k・clic × 縮小・切り出しの 4 種が 4 枚ずつ入る。先頭の部分集合から先にそろう。
- 評価には使わない (学習用だけ)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
