# E0066: fine-tune の最良の点を群ごとに選ぶ (エントロピーモデルは潜在のレート、合成器は歪みで): 追加の計算なしで J が下がるか

| 項目 | 内容 |
|---|---|
| ID | E0066 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | done |
| wandb | [group E0066](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0066) |
| コード | commit `3453dff` (本番)、`366abeb` (表の作り直し: 最後の wandb の表で best_itr の型が混ざって落ちたので、状態ごとの結果から表だけを作り直した) (branch `phase/P01-dd-headroom`) |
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

評価: Kodak の開発用 6 枚、λ=2e-2、エンコーダ側の J、保存された状態に対する %。wandb: 本番 [kodak-a](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/runs/f51fmimu)・[kodak-b](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/runs/coytvk7n)、表の作り直し [kodak-a](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/runs/5xzhri6s)・[kodak-b](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/runs/d84cn3a8)。

| 画像 | layer+1+ft (E0060) | layer+1+ft (今回) | layer+1+ftg | 最良の回 (ftg: 群 E / 群 S、全体) | module+1+ft (E0060) | module+1+ftg | 最良の回 (module) |
|---|---|---|---|---|---|---|---|
| kodim01 | −0.961 | −0.983 | −1.115 | E250 / S100、100 | −1.155 | −1.183 | E300 / S25、300 |
| kodim03 | −5.416 | −5.416 | −5.489 | E200 / S300、150 | −3.765 | −3.895 | E100 / S25、300 |
| kodim23 | −4.556 | −4.556 | −4.835 | E75 / S275、275 | −3.308 | −3.376 | E100 / S175、175 |
| kodim08 | −0.817 | −0.821 | −0.870 | E125 / S75、75 | −0.523 | −0.507 | E50 / S25、25 |
| kodim13 | −1.218 | −1.211 | −1.209 | E225 / S225、225 | −0.862 | −0.867 | E75 / S225、225 |
| kodim19 | −2.380 | −2.374 | −2.374 | E75 / S75、75 | −2.058 | −2.097 | E275 / S125、150 |
| 平均 | −2.558 | **−2.560** | **−2.649** | | **−1.945** | **−1.988** | |

- RDOQ の前の dJ (layer+1): 全体で選ぶ −0.970%、群ごと −1.302% (−0.33 pt)。RDOQ の後では差が −0.09 pt に縮む。
- 2 つの群の最良の回が同じだった kodim13・kodim19 では、ftg は ft と同じ値 (差 0.006 pt 以内)。
- layer+1+ft は E0060 の値を画像ごとに 0.02 pt 以内で再現した。

## 考察

- H-GS1 (0.1 pt 以上、5/6 以上): わずかに届かない。平均 −0.09 pt。最良の回が群で違った 4 枚ではすべて下がり (−0.05〜−0.28 pt)、同じだった 2 枚は変わらない。悪くなる状態はない。
- H-GS2 (エントロピーモデルの最良の回のほうが早い): 否定。早い画像 (kodim23 は E75・S275) も遅い画像 (kodim01 は E250・S100) もある。回の順序に決まった傾向はない。最良の回のばらつきは、fine-tune の J の揺れ (25 回ごとに数 % 上下する) の表れと見る。
- H-GS3 (Cool-chic の形式で 0.1 pt 以上): 否定。−0.04 pt (5/6 で下がる)。
- RDOQ の前の差 (−0.33 pt) の大半は、RDOQ が整数ごとの調整で埋める。最良の点の選び方を良くしても、RDOQ の後には少ししか残らない。
- 計算を足さず、悪くもならないので、手順には入れる (`layer_quant.finetune(select="group")`、`requant_layer.py --select group`)。

## 次のアクション

- 復号できるビットストリームでの最終的な手順に、群ごとの最良の点と RDOQ の 2〜3 周 (E0058) を入れる。
- fine-tune の J の揺れ自体を減らす (学習率を下げて回数を増やす、評価の間隔を短くする) 余地はある。ただし RDOQ の後に残る利得は小さいと見込むので、優先度は低い。
