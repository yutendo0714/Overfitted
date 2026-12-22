# E0006: J2 vs J0+: 収束済み Cool-chic を DD レートあり/なしで fine-tune する対比較

| 項目 | 内容 |
|---|---|
| ID | E0006 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0006](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0006) |
| コード | commit `-` (branch `-`) |
| 設定 | `configs/coolchic/E0006_dd-finetune.yaml` |
| コマンド | `scripts/tmux/run.sh E0006-finetune python scripts/coolchic/finetune_batch.py configs/coolchic/E0006_dd-finetune.yaml` (状態が揃っていない分は後で同じコマンドを再実行) |
| 出力 | `outputs/E0006/` |

## 目的・仮説

提案書 §12.6 の J 系列のうち、J0+ (同じ追加最適化予算の基準) と J2/J3 (DD をレート項に入れて再最適化) の対比較。

背景:
- 固定潜在での DD の余地は小さい (E0003 の予備結果で −0.1% 程度)。学習した補正器も別ブロックには汎化しない (E0005)。潜在は ARM に合わせて作られているので、固定潜在の解析は新しいエントロピーモデル要素に構造的に不利な可能性がある。
- 一方、DD をレートに入れて最初から学習すると (2k itr の単発、kodim01 λ=1e-3)、RD コストは +0.3〜+0.7% 悪化した。ただし Cool-chic には seed が無く、単発の差は実行ごとのぶれと区別できない。
- 学習可能な α/γ/gate (H-D) では、y0 の α が 0.05 → 0.36 に増えた。ARM の scale b が大きい所ほど α が大きくなり (傾き +1.55)、γ=0.42 の鋭い成分になった。それでも RD は改善しなかった (+0.49%)。

この実験では同じ収束済み状態 (E0001, 10k itr) から全条件を始めるので、条件間の差は from-scratch よりずっと小さいぶれで測れる。j0p を 2 seed 回して、対比較のぶれ幅も測る。

仮説:
- H-F1: 潜在を DD に合わせて動かせれば (J2/J3)、DD の理想レートで J0+ より RD コストが下がる。
- H-F2: 非局所検索 (s32) は ARM の文脈 (9×9 内の 14 近傍) に無い情報を持ち込むので、局所窓 (w2) より効く。
- H-F3 (対立仮説): DD を入れても J0+ と差がない。この場合、OIC の ARM は DD の情報 (局所・非局所) をすでに吸収しているか、潜在の再配置で得る分を歪みで払っている。

## 方法・設定

- 開始状態: E0001 (Kodak dev 6 枚 × λ {0.004, 0.001}、10k itr、hop) の `0000-frame_encoder.pt`。NN 量子化前の full-precision パラメータに戻してから始める。
- fine-tune (`scripts/coolchic/finetune.py`):
  - softround を 1500 itr (温度 0.12→0.08、ノイズ 0.15、lr 1e-3 の cosine)。
  - hardround を 500 itr (lr 1e-4)。
  - 全モジュールを学習する (J3 相当)。
  - その後、Cool-chic と同じ quantize_model と rdoq_model をかける。RDOQ も DD 込みのレートで行う。
- 条件:

| 名前 | レートモデル | 備考 |
|---|---|---|
| j0p (seed 0, 1) | ARM のみ | J0+。2 seed の差が対比較のぶれ |
| w2-learn | ARM + 局所窓 DD (r=2、12 近傍、raw、exp T=1) | α0=0.05、γ0=0.5。格子ごとに α・gate (log2 b への傾き)・γ を学習 |
| s32-learn | ARM + 非局所検索 DD (r=32、coarse+tmpl key、top-8、200 step ごとに再検索) | 同上。torch.compile なし |

  - DD パラメータは param_scale=10 (実効 lr 1e-2 相当) にしている。
- 評価:
  - 開始時 (量子化済み J0) の ARM レートでの J = MSE + λR を基準にする。
  - 終了時 (量子化済み) の J を比べる。DD 条件は DD の理想レート、j0p は ARM レート。
  - DD 条件については、同じ潜在を ARM だけで符号化した場合のレート (dJ_arm) も記録する。
  - 指標は画像 × λ ごとの対の差 (dJ の差) と、その中央値・平均。
- DD パラメータ自身の符号量 (格子あたり浮動小数 3 個) は数えていない。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
