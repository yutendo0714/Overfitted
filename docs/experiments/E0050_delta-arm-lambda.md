# E0050: 差分 ARM + L1 は λ に自動で合わせられるか: 高いレートで、小さい ARM は容量が足りず、差分 + L1 は画像ごとに合わせ込めるか

| 項目 | 内容 |
|---|---|
| ID | E0050 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0050](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0050) |
| コード | commit `8ffad2e` (branch `phase/P01-dd-headroom`)。`src/overfitted/coolchic/delta_arm_patch.py` (E0048 の L1 を直したもの) |
| 設定 | [`configs/coolchic/E0050_delta-arm-lambda.yaml`](../../configs/coolchic/E0050_delta-arm-lambda.yaml) |
| コマンド | `python scripts/coolchic/encode_batch.py configs/coolchic/E0050_delta-arm-lambda.yaml` (tmux の `E0050-delta-lambda`)。集計は `python scripts/arm/encode_table.py --exp E0050 --lmbda <λ> --hop E0001 E0050:hop --true-nn` |
| 出力 | `outputs/E0050/kodak/<画像>/<変種>/rep0/lmbda-<λ>/` (ビットストリームなし) |

## 目的・仮説

E0048 (λ=2e-2、kodim23) では、共有 ARM からの差分を L1 (c=64) で疎にして送ると、HOP より J が −4.8% だった。
同じ画像で、HOP の合成器のまま ARM を lop の大きさにすると −5.0% (2 本の平均、−6.8% と −3.1%)。λ=2e-2 では、二つは区別できない。

二つの方法は、レートが上がったときの振る舞いが違うはずである。
- 小さい ARM は容量が固定である。高いレートでは潜在の記号が多く、ARM の容量が効くので、HOP に負けるはず。
- 差分 + L1 の罰則 λ·c/画素数·Σ|δ| は、潜在のレートの項 λ·(潜在のビット)/画素数 と同じ単位で、c は「|δ| の 1 あたりのビット」である。
  レートが上がると、ARM を画像に合わせて得られる潜在のビットが増えるので、同じ c のままで差分が自然に増えるはず。ARM の大きさをレートごとに選ばなくてよい。

- H-DL1: λ=1e-3 では、小さい ARM (arm-lop) は HOP より J が大きい (4 枚の平均で +0.5% より大きい)。
- H-DL2: 差分 + L1 (delta-l1-64) は、λ=4e-3・1e-3 のどちらでも、HOP と arm-lop の良いほうと同じか良い (4 枚の平均の差が +0.5% 以内)。
- H-DL3: 差分の 0 でない割合は、λ が大きい (低レート) ほど小さい (λ=2e-2 の kodim23 で 20%、1e-3 では増える)。
- 記述: ARM・IFCE のビット、潜在のビット、PSNR を λ ごとに。HOP の揺れ (E0001 と本実験の hop)。

## 方法・設定

- 画像: kodim23・kodim01・kodim03・kodim13 (平らな画像 2 枚、細かい画像 2 枚)。λ=4e-3・1e-3 (4e-3 の 4 枚を先に)。λ=2e-2 は E0048・E0049 の値を使う。
- 符号化: Cool-chic 5.0.1、HOP、10k itr、ビットストリームなし (`--nobitstream`)。
- 変種:
  - delta-l1-64: E0048 と同じ (共有 ARM は E0044 の hop、c=64)。直した L1 (autograd 関数、commit `714d8d3`) を使う。
  - arm-lop: HOP の合成器のまま、ARM 6,2・IFCE 2 (E0045・E0049 と同じ)。
  - hop: 素の HOP をもう一度 (E0001 とあわせて 2 本)。
- 比較: エンコーダ側の J。NN のビットはビットストリームの数え方 (`--true-nn`)。HOP 2 本の平均との差。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
