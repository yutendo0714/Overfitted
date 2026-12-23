# E0066: fine-tune の最良の点を群ごとに選ぶ (エントロピーモデルは潜在のレート、合成器は歪みで): 追加の計算なしで J が下がるか

| 項目 | 内容 |
|---|---|
| ID | E0066 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0066](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0066) |
| コード | commit `3453dff` (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/run.sh E0066-group-select-a python scripts/coolchic/qat_finetune.py E0066 --name kodak-a --runs outputs/E0001/kodak --layer-plans outputs/E0056/kodak --images kodim23 kodim03 kodim01 --lmbdas 0.02 --variants layer+1+ft layer+1+ftg module+1+ftg` と、`-b` (`--name kodak-b --images kodim08 kodim13 kodim19`) |
| 出力 | `outputs/E0066/` |

## 目的・仮説

E0060 の fine-tune は、25 回ごとに丸めた値の J (歪み + λ · 潜在のレート) を測り、全体で最良の点のパラメータを残す。

E0064 で確かめたこと (kodim23、λ=2e-2):
- 潜在を固定しているので、J は 2 つの群に分かれる。
  - エントロピーモデル (ARM・IFCE) は潜在のレートだけに効く。
  - 合成器 (合成・アップサンプリング) は歪みだけに効く。
- 最良の点が同じなら、群の項は完全に一致する。合成器を +1 段ずらした項は、全体を +1 段ずらした変種と、群を混ぜた変種で同じ値 (51.511) だった。どちらも 275 回目。
- 一方で、群ごとの最良の回は違う。エントロピーモデルを +1 段にした項は、75 回目で止めると 275 回目より 0.28 pt 低かった。

したがって、群ごとに最良の点を選べば (ARM・IFCE は潜在のレートが最小の回、合成・アップサンプリングは歪みが最小の回)、2 つを組み合わせた J は、全体で選んだ J 以下になることが保証される (潜在を固定した J について)。追加の計算は要らない。

仮説:
- H-GS1: 群ごとに選ぶと (layer+1+ftg)、全体で選ぶ (layer+1+ft) より、RDOQ の後の J が λ=2e-2 の 6 枚の平均で 0.1 pt 以上下がり、5/6 以上で下がる。
- H-GS2 (記述): 2 つの群の最良の回は違う。エントロピーモデルの最良の回のほうが早い。
- H-GS3: Cool-chic の形式 (module+1+ftg) でも、module+1+ft (E0060、−1.95%) より 0.1 pt 以上下がる。

## 方法・設定

- 状態: E0001 (HOP、1 万回) の開発用 6 枚、λ=2e-2。
- スクリプト: [`qat_finetune.py`](../../scripts/coolchic/qat_finetune.py) の ftg。学習は ft と同じ (300 回、Adam、lr 1e-4 から cosine で 1/100、STE、潜在は固定)。
  - 25 回ごとの評価で、歪みと λ · 潜在のレートを別々に記録する。
  - ARM・IFCE のパラメータは潜在のレートが最小の回のもの、合成・アップサンプリングのパラメータは歪みが最小の回のものを残す。
  - 全体で選んだときの値 (joint_best) も記録する。
- 変種: layer+1+ft (基準。E0060 の再現も兼ねる)、layer+1+ftg、module+1+ftg (基準は E0060 の module+1+ft)。
- そのあとは E0060 と同じ (丸め、RDOQ 1 周、エンコーダ側の J)。基準は保存された状態。2 並列。
## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
