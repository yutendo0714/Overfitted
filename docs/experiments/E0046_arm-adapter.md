# E0046: 共有 ARM に画像ごとの小さいアダプタを足す: 固定潜在で、どのパラメータいくつで差が縮むか

| 項目 | 内容 |
|---|---|
| ID | E0046 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0046](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0046) |
| コード | commit `4970a9d` (branch `phase/P01-dd-headroom`)。`scripts/arm/arm_adapter.py` |
| 設定 | [`configs/arm/E0046_arm-adapter.yaml`](../../configs/arm/E0046_arm-adapter.yaml) |
| コマンド | `python scripts/arm/arm_adapter.py configs/arm/E0046_arm-adapter.yaml` (tmux の `E0046-arm-adapter`) |
| 出力 | `outputs/E0046/fixed-latent/rows.csv` |

## 目的・仮説

E0044 では、画像をまたいで学習した共有 ARM は、固定した潜在の上で、画像ごとの ARM に大きく負けた。
- 潜在のビットは、kodim01 で +20〜58%。
- 共有 ARM を全パラメータ fine-tune しても (画像の記号で、ただで)、λ=2e-2 で +12.4% まで縮むだけである。
- grid の one-hot や幅を足しても、ほとんど縮まない。

画像ごとの違いが、少ないパラメータで表せるかを確かめる。表せるなら、「共有 ARM + 画像ごとの小さいアダプタ」は、ARM・IFCE のパラメータ (1,086 個、λ=2e-2 で全レートの 2〜3 割) を送るより安い。

- H-AD1 (振幅): Cool-chic の合成の最初の層は線形で、潜在の倍率を吸収できる。そのため、画像ごとの潜在の振幅は自由に決まり、ARM はその振幅を覚えている。
  grid ごとの振幅 (10 個) で、共有 ARM と自分の ARM の差の大半が縮む。
- H-AD2: grid ごとのスケール・平均のオフセット (10〜30 個) でも、同じように縮む。
- H-AD3 (対立仮説): 差は文脈の使い方 (どの近傍がどれだけ効くか) にある。出力層 (84 個) や全パラメータの fine-tune でしか縮まない。
- 判定: アダプタを 1 パラメータ 8 bit で数えた全レートの差 (d_total_pct) が、共有 ARM のまま (アダプタなし) より小さく、かつ 0 より小さいか。

試走 (kodim01、λ=2e-2、300 step) では、潜在のビットの差は次のとおり:
- 共有 ARM のまま +57.6%、grid ごとの振幅 +47.8%、振幅 + スケール +46.4%、出力層 +34.6%。
- 振幅は差の 1 割しか縮めず、H-AD3 寄りである。全状態で確かめる。

## 方法・設定

- 共有 ARM: E0044 の hop (HOP の ARM・IFCE と同じ構造、E0031 の 82 状態の λ=1e-3 の潜在で学習)。固定する。
- テスト: E0001 の Kodak 開発用 6 枚 (kodim01・03・08・13・19・23) × 5 つの λ の、30 状態。潜在は固定 (E0044 と同じ)。
- アダプタ (画像の記号で学習。in-sample。E0044 の finetune と同じ扱い):
  - gain: grid ごとの振幅 a_g (10 個)。同じ grid の空間の文脈を e^a_g で割って ARM に入れ、mu と scale に e^a_g を掛ける。IFCE の入力 (粗い grid) はそのまま。
  - scale: grid ごとの対数スケールのオフセット (10 個)。mu: grid ごとの平均のオフセット (10 個)。
  - bias: ARM と IFCE のバイアスすべて (62 個)。head: 出力層と stabiliser (84 個)。full: 全パラメータ (1,086 個)。組み合わせは + でつなぐ。
  - 学習: Adam、1,000 step、lr 1e-2 (full は 2,000 step、lr 3e-3)、バッチ 65,536 記号、cosine。
- 指標: 潜在のビットの差 (自分の ARM 比、d_latent_pct)。
  - 全レートの差 d_total_pct = (ビット + アダプタの数 × 8 − 自分の ARM のビット − ARM・IFCE のパラメータのビット) / 全レート。
  - アダプタをただとした d_total_free_pct も出す。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
