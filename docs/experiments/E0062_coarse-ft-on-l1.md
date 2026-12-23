# E0062: 粗い刻み + STE の fine-tune は L1 (自分の ARM、c=64) の状態に上乗せできるか (λ=2e-2、復号側)

| 項目 | 内容 |
|---|---|
| ID | E0062 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0062](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0062) |
| コード | commit `bee078e` (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/after.sh E0060-qat-ft-a -- E0062-coarse-ft-l1 python scripts/coolchic/requant_layer.py E0062 --name own-l1-64 --runs outputs/E0051/kodak --variant own-l1-64 --images kodim23 kodim03 kodim01 kodim08 kodim13 kodim19 --lmbdas 0.02 --format layer --shifts 0 1 --ft-itr 300` |
| 出力 | `outputs/E0062/` |

## 目的・仮説

学習側の最良の手段 (自分の ARM に L1、c=64: 復号側 6 枚で HOP より −2.69%、E0051) と、学習後の手段 (粗い刻み + STE の fine-tune、E0060・E0061) は足し合わさるか。P02 の主な組み合わせの候補である。
- L1 は ARM の重みを 0 に寄せ (大きさの項と、0 にした分の精度の項を減らす)、粗い刻みは残った重みの精度の項を減らす。減らすものが違うので、足し合わさるはず。
- 一方で、小さい ARM と層ごとの刻みは ARM の冗長さを取り合った (E0057)。L1 の状態でも、ARM の分の利得は縮むかもしれない。

仮説:
- H-CL1: own-l1-64 の状態に、層ごとの刻み + 段数 0・+1 + fine-tune をかけると、元の own-l1-64 のビットストリームより、復号側の J が 6 枚の平均で −1.0% 以下になる。
- H-CL2: HOP の 2 本の平均に対する合計 (own-l1-64 −2.69% + 上の利得) が、HOP に後処理だけをかけた値 (E0061 の λ=2e-2) より良い。
- 記述: ARM と合成器のビットの内訳で、どこが減るか (E0057 と同じ見方)。

## 方法・設定

- 状態: E0051 の own-l1-64 (開発用 6 枚、λ=2e-2、1 万回)。保存された full precision のネットワークから。
- スクリプト: [`requant_layer.py`](../../scripts/coolchic/requant_layer.py) (E0061 と同じ: `--format layer --shifts 0 1 --ft-itr 300`)。fine-tune の損失に L1 は入れない (RDOQ が正確なビットで判定する)。
- 基準: 同じ状態の元のビットストリーム (E0051、Cool-chic の形式の量子化)。HOP に対しては E0051 の表と同じ基準 (E0001 と E0049:hop の平均)。

### 追加 (17:10 に予約): 他の学習側の状態にも

- 小さい ARM (E0049 の arm-lop) と、QAT + L1 (E0054 の qat-s1-l1-16) の状態にも、同じ設定 (`--format layer --shifts 0 1 --ft-itr 300`、最良の点は全体で選ぶ) で重ねる。
- E0057 で、層ごとの刻み (段数 0、fine-tune なし) の利得は、arm-lop で −0.40%、qat-s1-l1-16 で −0.80%、HOP で −0.97〜−1.23% だった。粗い刻み + fine-tune でも同じように縮むかを見る。
- コマンド: `scripts/tmux/after.sh E0062-coarse-ft-l1 -- E0062-arm-lop python scripts/coolchic/requant_layer.py E0062 --name arm-lop --runs outputs/E0049/kodak --variant arm-lop --images (開発用 6 枚) --lmbdas 0.02 --format layer --shifts 0 1 --ft-itr 300`。qat-s1-l1-16 も同じく (`--runs outputs/E0054/kodak --variant qat-s1-l1-16`)。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
