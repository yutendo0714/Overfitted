# E0006: J2 vs J0+: 収束済み Cool-chic を DD レートあり/なしで fine-tune する対比較

| 項目 | 内容 |
|---|---|
| ID | E0006 |
| 日付 | 2026-12-22 |
| フェーズ | P01 |
| 状態 | running |
| wandb | [group E0006](https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0006) |
| コード | commit `388ded0` (branch `phase/P01-dd-headroom`)。起動は 12:51 で、作業ツリーはこのコミットと同じコード (meta.json には 76b8c02 + dirty と記録される) |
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
- fine-tune (`scripts/coolchic/finetune.py`): hardround (STE) のみを 2000 itr (lr 3e-4 の cosine)。
  - 全モジュールを学習する (J3 相当)。
  - その後、Cool-chic と同じ quantize_model と rdoq_model をかける。RDOQ も DD 込みのレートで行う。
  - 手順は下の「手順の決め方」の走査で決めた。
- 条件:

| 名前 | レートモデル | 備考 |
|---|---|---|
| j0p (seed 0, 1) | ARM のみ | J0+。2 seed の差が対比較のぶれ |
| w2-learn | ARM + 局所窓 DD (r=2、12 近傍、raw、exp T=1) | α0=0.05、γ0=0.5。格子ごとに α・gate (log2 b への傾き)・γ を学習 |
| s32-learn | ARM + 非局所検索 DD (r=32、coarse+tmpl key、top-8、200 step ごとに再検索) | 同上。torch.compile なし |

  - DD パラメータは param_scale=20 (実効 lr 6e-3 相当) にしている。
- 評価:
  - 開始時 (量子化済み J0) の ARM レートでの J = MSE + λR を基準にする。
  - 終了時 (量子化済み) の J を比べる。DD 条件は DD の理想レート、j0p は ARM レート。
  - DD 条件については、同じ潜在を ARM だけで符号化した場合のレート (dJ_arm) も記録する。
  - 指標は画像 × λ ごとの対の差 (dJ の差) と、その中央値・平均。
- DD パラメータ自身の符号量は数えていない。中身は格子あたり α の logit・傾き・log γ の 3 個で、10 格子で計 30 個。
  - 見積もり: 1 個 10 bit で符号化すると 300 bit。kodim08 (λ=1e-3、約 0.9 bpp) では総ビットの 0.08%、J にして約 0.05 pt。
  - 効果が 0.1 pt 前後の画像では、この費用で利得の半分ほどが消える。結果の解釈では、この差し引きを併記する。

### 手順の決め方 (kodim01 λ=1e-3、j0p、単発)

| 手順 | 終了時の dJ (量子化後、J0 比) | 備考 |
|---|---|---|
| softround 1500 (lr 1e-3、T 0.12→0.08) + hardround 500 | (softround 相が捨てられた。下の注記) | 最初の試行 |
| softround 3000 (lr 2e-3、T 0.16→0.08) + hardround 500 | 途中で中止 | hardround 評価の loss が 1.35 → 1.42 に跳ね、戻らない |
| softround 1500 (lr 3e-4、T 0.08 固定) + hardround 300 | +0.409% | |
| softround 1500 (lr 1e-3、T 0.08 固定) + hardround 300 | −0.066% | RD 曲線上を高画質側へ移動 (32.41 dB / 0.810 bpp) |
| hardround 2000 (lr 1e-4) | −0.143% | |
| hardround 2000 (lr 3e-4) | **−0.186%** | 採用 |

わかったこと:
- 収束済みのモデルに softround で熱を加えると、hardround で評価した loss がいったん大きく悪化する。
  - 温度を本学習の終点 (0.08) より高くすると、悪化が止まらない。
  - 新しく作る optimizer は統計を持たないので、最初の一歩が大きく、潜在の丸めの反転を起こしやすい。
- softround と hardround では DD の学習が逆向きに進んだ。
  - 最初の試行の softround 相では、y0 の α が 0.05 → 0.62 に上がった。
  - 続く hardround 相では 0.05 → 0.037 に下がった。
  - softround のノイズ入り連続値の上で測った「DD の得」は、復号器が見る整数の記号の上では成り立っていない疑いがある (学習時と評価時のずれ)。
  - from-scratch の DD 学習 (2k itr の smoke) が悪化した理由の候補でもある。
- そこで E0006 は、学習の目的と評価が一致する hardround のみの fine-tune で比べる。

### 注記: 最初の試行 (commit `332ad92`) は無効

最初の試行は softround 1500 itr (lr 1e-3)、hardround 500 itr だった。
- Cool-chic の train() は、相の終わりにその相で最良だった状態 (hardround で評価) を読み戻す。
- 収束済みの開始状態に softround で熱を加えると、hardround の loss はいったん上がる。1500 itr の間に開始時の値まで戻らなかった。
- その結果、相の終わりに開始状態が読み戻され、softround 相が丸ごと捨てられていた。比較は実質「hardround 500 itr のみ」になっていた。
- このとき w2-learn の y0 の α は、捨てられる前の softround 相の中で 0.05 → 0.62 まで上がっていた。

完了済みだった 2 run (j0p の kodim01 λ=0.004、2 seed: dJ −0.188% と −0.233%) は、wandb と出力を削除した。

## 結果

<!-- 表・図と代表 run へのリンク。数値には評価条件 (データセット、RGB/YUV、平均の取り方) を添える。 -->

## 考察

<!-- 仮説は支持されたか。意外だった点。 -->

## 次のアクション

-
