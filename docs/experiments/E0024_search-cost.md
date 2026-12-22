# E0024: 候補探索の計算量と利得: 探索半径と key を縮めても、共有ヘッドの利得は残るか (固定潜在)

| 項目 | 内容 |
|---|---|
| ID | E0024 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0024](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0024) |
| コード | commit `a38bf74` (branch `phase/P01-dd-headroom`) |
| 設定 | [`configs/dd/E0024_search-cost.yaml`](../../configs/dd/E0024_search-cost.yaml) |
| コマンド | `python scripts/dd/universal_head.py configs/dd/E0024_search-cost.yaml` (tmux の `E0024-search-cost`) |
| 出力 | `outputs/E0024/search-cost/rows.csv` |

## 目的・仮説

Cool-chic の売りは、デコーダの軽さである。Kodak では 1943 MAC/画素で、そのうち ARM が約 1200。
これまでの DD の候補探索 s32 は、すべての因果的なずれ (r=32 で 2112 個) で key (先に復号される格子 + 近傍 4 値、y0 で 13 次元) の距離を計算する。
これは 1 記号あたり約 26,000 MAC 相当、1 画素あたり約 35,000 で、デコーダ全体の 18 倍に当たる。
共有ヘッド (mixr-fc8、約 250 MAC/記号) よりも、探索の方がずっと重い。
探索を軽くしたときに利得がどれだけ残るかが、OIC として成り立つかを決める。

探索の費用は「ずれの数 (2r² + 2r) × key の次元」に比例する。Kodak の格子で見積もった 1 画素あたりの MAC 相当は次のとおり。

| 規則 | ずれの数 | key | MAC/画素 | Cool-chic 比 |
|---|---|---|---|---|
| s32 | 2112 | coarse+tmpl | 35,000 | 18 倍 |
| s32-coarse | 2112 | coarse | 24,000 | 12 倍 |
| s32-tmpl | 2112 | tmpl (4) | 11,000 | 5.7 倍 |
| s16 | 544 | coarse+tmpl | 9,100 | 4.7 倍 |
| s8 | 144 | coarse+tmpl | 2,400 | 1.25 倍 |
| s8-tmpl | 144 | tmpl | 770 | 0.40 倍 |
| s4 | 40 | coarse+tmpl | 680 | 0.35 倍 |

- H-C1: s8 (s32 の 1/14 の費用) の共有 mixr-fc8 が、s32 の利得の 70% 以上を保つ。Kodak 開発用 6 枚の平均と、大きい自己相似の 4 枚の平均の両方で見る。
  E0018 では、半径を 32 から 128 に広げても利得はほとんど増えなかった。一致の多くは近くにあると考える。
- H-C2: s8-tmpl (Cool-chic の 0.4 倍) が、s32 の利得の 50% 以上を保つ。
- 記述: 費用に対する利得の曲線。key の成分 (coarse と tmpl) の寄与。

## 方法・設定

- E0022 と同じ手順で、探索の規則ごとに共有ヘッドを学習する。
  - 学習: Kodak の開発用以外の 18 枚、λ=1e-3、各 2^17 記号、3000 step。
  - 評価: E0022 と同じ 12 状態 (Kodak 開発用 6 枚、大きい 6 枚)。
- 規則: s4・s8・s16・s32 (key coarse+tmpl)、s32-tmpl、s32-coarse、s8-tmpl。いずれも k=8、値は cres、重み exp(−d/4)。
- ヘッド: single (α と幅の 2 個) と mixr-fc8 (候補 + 特徴量、隠れ 8)。どちらも共有 (費用なし)。bias を合わせた値 (+bias) も出す。
- s32 の mixr-fc8 は E0022 と同じ設定なので、E0022 の値と一致するはず (再現の確認)。
- 費用は、上の見積もり (ずれの数 × key の次元、主潜在の記号で平均) を使う。top-k の選択と候補の読み出しは数えていない。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
