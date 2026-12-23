# E0065: 粗い刻みの fine-tune で潜在も学習する (STE、softround の勾配): 残る潜在のレートの損を取り戻せるか

| 項目 | 内容 |
|---|---|
| ID | E0065 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | done |
| wandb | [group E0065](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0065) |
| コード | commit `1fd4bec` (lr 1e-4・1e-3)、`3453dff` (lr 1e-5: f65a7d6 の作業ツリーで始め、直後に同じ内容をコミット) (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/run.sh E0065-smoke-lr4 python scripts/coolchic/qat_finetune.py E0065 --name smoke-lr1e-4 --runs outputs/E0001/kodak --layer-plans outputs/E0056/kodak --images kodim23 --lmbdas 0.02 --variants layer+1+ft-lat layer+0+ft-lat --lr-lat 1e-4`。同じく lr 1e-3、lr 1e-5 (layer+1+ft-lat だけ) |
| 出力 | `outputs/E0065/` |

## 目的・仮説

E0060 で、学習後に刻みを 1 段粗くして STE で fine-tune すると、層ごとの刻みの利得がほぼ倍になった (λ=2e-2、6 枚、layer+1+ft −2.56%)。その fine-tune では潜在を固定していた (Cool-chic の最後の段階と同じ hardround)。残った損の内訳は次のとおり (保存された状態の J に対する pt)。
- 潜在のレート +1.06 pt: ARM・IFCE が粗くなり、確率の予測が悪くなった分。
- 歪み +0.39 pt。
- NN のレートの得は −4.00 pt。

潜在も一緒に学習すれば、粗くなった ARM の予測に合わせて潜在が動き、潜在のレートの損をさらに取り戻せるかもしれない。
- 潜在は forward で丸め、backward は softround の勾配を通す (Cool-chic の "ste")。
- 一方で、Cool-chic 5.0.1 の最後の段階は潜在を固定している (hardround、勾配なし)。潜在の STE の学習は効かない、あるいは不安定なのかもしれない。そこで、刻みを変えない対照 (layer+0+ft-lat) も置き、潜在の学習そのものの効果を分ける。

仮説:
- H-LF1: 潜在も学習すると (layer+1+ft-lat)、layer+1+ft より J が下がる (λ=2e-2、開発用 6 枚の平均で 0.3 pt 以上)。下がる分の大半は潜在のレートの項である。
- H-LF2 (対照): 刻みを変えずに潜在も学習する (layer+0+ft-lat) と、layer+0+ft との差は H-LF1 の差より小さい。潜在の学習が効くのは、粗くなった ARM に合わせ直すときである。
  - 対立: layer+0+ft-lat でも同じくらい下がるなら、Cool-chic の最後の状態は潜在について最適ではなく、それ自体が別の発見になる。
- 記述: 潜在の学習率と softround の温度の感度 (試運転で選ぶ)。

## 方法・設定

- 状態: E0001 (HOP、1 万回) の開発用 6 枚、λ=2e-2。保存された full precision のネットワークと潜在から始める。
- スクリプト: [`qat_finetune.py`](../../scripts/coolchic/qat_finetune.py) に ft-lat を足した。
  - ft と同じ (NN は丸めた値で forward、STE、Adam、300 回、lr 1e-4 から cosine で 1/100 へ、25 回ごとに丸めた J で最良を残す) に加えて、潜在も Adam で学習する。
  - 潜在の学習率は --lr-lat (同じ cosine)、softround の温度は --t-lat。
  - 最良の点の潜在を残す。変種ごとに、NN と潜在を保存された値に戻してから始める。
  - 潜在の刻みは 1/16 (encoder_gains = 16)。lr 1e-4 の Adam は 300 回で最大 0.03 (刻みの約半分) しか動かさない。lr 1e-3 なら数刻み動かせる。
- 変種: layer+1+ft (基準、E0060 と同じ)、layer+1+ft-lat、layer+0+ft-lat (対照)、layer+0+ft (対照の基準)。
- 試運転: kodim23 (λ=2e-2) で --lr-lat 1e-4 と 1e-3 (温度 0.3)。良いほうで本番。
## 結果

試運転だけで閉じた (kodim23、λ=2e-2、E0001 の状態、softround の温度 0.3)。エンコーダ側の J (×1000)。基準の layer+1+ft・layer+0+ft は E0060 と E0064 の確かめ (同じ状態、同じ手順) の値。wandb: [lr 1e-4](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/runs/qe1t9t82)、[lr 1e-3](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/runs/rkjdvuct)、[lr 1e-5](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/runs/v4ffp9zm)。

| 変種 | 潜在の lr | fine-tune の中の J (NN を除く): 始め → 最良 (回) | RDOQ の後の J | 保存された状態との差 |
|---|---|---|---|---|
| layer+1+ft (潜在は固定) | — | 1.795 → 1.560 (275) | 2.0324 | −4.56% |
| layer+1+ft-lat | 1e-5 | 1.795 → 1.561 (75) | 2.0375 | −4.32% |
| layer+1+ft-lat | 1e-4 | 1.795 → 1.739 (25) | 2.1342 | +0.23% |
| layer+1+ft-lat | 1e-3 | 1.795 → 1.795 (0) | 2.0697 | −2.81% |
| layer+0+ft (潜在は固定) | — | 1.507 → 1.477 (25) | 2.0682 | −2.88% |
| layer+0+ft-lat | 1e-4 | 1.507 → 1.507 (0) | 2.0707 | −2.76% |
| layer+0+ft-lat | 1e-3 | 1.507 → 1.507 (0) | 2.0701 | −2.79% |

- 潜在を学習すると、丸めた J は学習の初めから悪くなる。layer+0+ft-lat (lr 1e-4) の J は 1.507 → 1.558 (25 回目) → 1.827 (300 回目) と上がり続けた。lr 1e-3 では 2 倍近くになる (2.84〜3.29)。
- lr 1e-5 でようやく潜在を固定した場合に近づくが、それでも少し悪い (RDOQ の後で +0.24 pt)。
- 最良の点が 0 回目のとき (学習前のパラメータに戻る) でも、RDOQ の後の J が layer+1+ft より悪いのは、NN の fine-tune の分も捨てるからである。

## 考察

- H-LF1 (潜在も学習すると 0.3 pt 以上下がる): 否定。どの学習率でも、潜在を固定した fine-tune より悪いか同じ。
- H-LF2 (対照): 刻みを変えなくても (layer+0+ft-lat)、潜在の学習は丸めた J を悪くする。「Cool-chic の最後の状態は潜在について最適ではない」という対立仮説も否定。Cool-chic 5.0.1 の最後の段階が潜在を固定している (hardround、勾配なし) のは理にかなっている。
- 理由の見立て:
  - Adam はパラメータごとに勾配を正規化するので、勾配の小さい潜在も毎回ほぼ lr ずつ動く。
  - 潜在の刻みは 1/16 なので、lr 1e-4 の 25 回で最大 0.04 刻み動く。丸めの境目から 0.04 刻み以内の潜在 (一様なら約 8%、4 万個ほど) が、softround の勾配 (丸めた値の勾配の偏った近似) の向きに一斉に反転する。
  - 反転は不連続な変化で、STE の勾配はそれを予測しない。
- 残る潜在のレートの損 (+1.06 pt) を取り戻すには、勾配でなく実際の J で潜在を 1 個ずつ動かす方法 (潜在の RDOQ) が要る。潜在は 50 万個あるので、近傍だけを測る工夫が要る。今は優先しない。

## 次のアクション

- 潜在は固定のまま進める。fine-tune の改善は、最良の点の選び方 (E0066) と、群ごとの段数 (E0064) で行う。
- 潜在の RDOQ (実際の J で境目の近くの潜在だけを動かす) は、後の候補として残す。
