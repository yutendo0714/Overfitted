# E0065: 粗い刻みの fine-tune で潜在も学習する (STE、softround の勾配): 残る潜在のレートの損を取り戻せるか

| 項目 | 内容 |
|---|---|
| ID | E0065 |
| 日付 | 2026-12-23 |
| フェーズ | P01 |
| 状態 | planned |
| wandb | [group E0065](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0065) |
| コード | commit `-` (branch `phase/P01-dd-headroom`) |
| 設定 | コマンドの引数 (下記) |
| コマンド | `scripts/tmux/run.sh -` |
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

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
