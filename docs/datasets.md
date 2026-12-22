# データセット

置き場は `/dpl` (`OVF_DATA_ROOT`)。コードからは `overfitted.data.list_images("<名前>")` で参照する
(期待枚数と一致しなければエラーにする)。新しく取得したデータセットも `/dpl/<name>/` に置き、ここに追記する。

## 評価用 (`overfitted.data.IMAGE_SETS` に登録済み)

2026-12-22 に全画像を開いて確認した。すべて 8 bit RGB の PNG。

| 名前 | パス | 枚数 | 解像度 | 平均画素数 | 位置づけ |
|---|---|---|---|---|---|
| `kodak` | `/dpl/kodak` | 24 | 768×512 (縦長は 512×768) | 0.39 MP | 主ベンチマーク (Cool-chic と C3 の共通評価) |
| `clic2020-pro-valid` | `/dpl/clic/professional/valid` | 41 | 512×384 – 2048×1370 | 2.23 MP | 主ベンチマーク (Cool-chic と C3 の共通評価) |
| `clic2020-pro-test` | `/dpl/clic/professional/test` | 250 | 1024×1280 – 2048×2048 | 2.72 MP | 補助 |
| `clic2020-mobile-valid` | `/dpl/clic/mobile/valid` | 61 | 996×756 – 1520×2048 | 2.63 MP | 補助 |
| `div2k-valid` | `/dpl/div2k` の 0801–0900 | 100 | 幅 2040 | 2.84 MP | 補助・開発用 |
| `mlscid` | `/dpl/mlscid/test` | 100 | 512×512 | 0.26 MP | スクリーンコンテンツ (各画像に自然画像のパッチを貼ったもの)。研究対象 (自然画像) の外なので使わない (E0007 は中止) |

### MLSCID の出典と自己相似度

- 出典: [SFU-Multimedia-Lab/MLSCIC](https://github.com/SFU-Multimedia-Lab/MLSCIC) の `MLSCID-test.tar.gz` (2026-12-21 取得、sha256 は `/dpl/mlscid/SOURCE.sha256`)。
  論文: R. Zamanshoar Heris, I. V. Bajic, "Multi-Task Learning for Screen Content Image Coding", arXiv:2302.02014 (2023)。
  README は研究利用時の引用を求めている。リポジトリにライセンスファイルは無い。
- 自己相似度: 平坦でない 8×8 ブロックのうち、完全一致するブロックが先行するラスタ位置にある割合。
  Kodak は 24 枚すべて 0。MLSCID は中央値 0.22 (p10 0、p90 0.63)。

## `/dpl` にあるが未登録のもの

| パス | 内容 | 想定用途 |
|---|---|---|
| `clic/professional/train` (585), `clic/mobile/train` (1048), `clic/mobile/test` (178) | CLIC 2020 | メタ学習・初期値学習などの学習データ候補 |
| `div2k` 0001–0800 | DIV2K train | 同上 |
| `tecnick` | 1200×1200、40 画像 × 9 バリアント (`B01C00` など) | 論文でよく使われる Tecnick サブセットとの対応は未確認。使う前に確認する |
| `uvg_png/UVG` | 7 シーケンス × 96 フレーム (1920×1080 PNG) | 動画に広げる場合 |
| `imagenet-1k`, `open-images-v6`, `coco`, `ffhq`, `celebahq` | 大規模データ | 事前学習・メタ学習の候補 |

## 未取得

- **JVET CTC テストシーケンス**: Cool-chic が "jvet A/B (YUV420)" として評価に使っている
- **JPEG-AI test set**

必要になったら取得して、ここに追記する。

## 先行研究の RD データ (比較用 anchor)

- Cool-chic: `third_party/Cool-Chic/results/v*/image-{kodak,clic20-pro-valid,jvet}.tsv`
  (画像 × λ ごとに `lmbda, seq_name, n_pixels, loss, psnr_db, rate_bpp`; v1.0 から v5.0 まで)
- C3: `third_party/c3_neural_compression/baselines/{kodak,clic2020,uvg}.py` (C3 と各種 baseline の RD 値と MAC/pixel)
