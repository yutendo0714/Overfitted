# P01: Dynamic Dictionary の余地調査 (固定潜在・追加学習なし)

| 項目 | 内容 |
|---|---|
| 期間 | 2026-12-22 – |
| ブランチ / タグ | `phase/P01-dd-headroom` / `P01-dd-headroom` (終了時) |
| 状態 | 進行中 |

## 目的

提案書 ([proposals/2026-12-22_dynamic_dictionary_proposal.txt](../proposals/2026-12-22_dynamic_dictionary_proposal.txt)) の
Phase 0 (再現) と Phase 1 (固定潜在・学習なしの余地調査) を行い、**Q1 と Gate A** に答える。

- Q1: 学習済み Cool-chic 5.0.1 の潜在に、復号済みの記号から予測できる未利用の冗長性があるか。
- Gate A (提案書 §12.10 の仮案): 固定潜在で、近傍辞書の理想レートが ARM のみより減るか。
  主潜在の平均削減が約 1–2% 以上あるか。候補の選び方はランダム参照より有用か。

これと並行して、ベースラインのボトムアップ分析を行い、DD 以外も含めた次の仮説の材料を集める。
分析するのは、どこにビットが使われているか、ARM の分布は当たっているか、の二点である。

## 実験

| ID | 内容 | 役割 |
|---|---|---|
| [E0001](../experiments/E0001_coolchic-kodak-baseline.md) | Cool-chic 5.0.1 で Kodak 24 枚 × 5 λ を符号化 (HOP、10k itr) | 基準線、学習済み状態 |
| [E0002](../experiments/E0002_coolchic-rate-anatomy.md) | 符号量の内訳と ARM の当てはまり | ボトムアップ |
| [E0003](../experiments/E0003_dd-headroom-fixed-latent.md) | 固定潜在・学習なしの DD 余地調査 (B0–B6 + 対照 + oracle) | トップダウン、Gate A (不合格: 主潜在で約 −0.07%) |
| [E0004](../experiments/E0004_dd-joint-pilot.md) | DD を入れて最初から学習する小試験 | Q3。未実施 (E0012 の結果で組み替える) |
| [E0005](../experiments/E0005_learned-probe-fixed-latent.md) | 固定潜在に学習した補正器を当てる上限 | Q1 の強い形。予備のみ (別ブロックに移る改善なし) |
| [E0006](../experiments/E0006_dd-finetune.md) | 収束済みの状態から DD 込みで fine-tune (j0p との対) | Q3 の入口。w2・s32 とも全状態で j0p に勝つ (float で −0.04〜−0.39 pt) |
| [E0007](../experiments/E0007_dd-screen-content.md) | 画面コンテンツ | 中止 (自然画像に限る方針) |
| [E0008](../experiments/E0008_dd-hard-softround.md) | 辞書側を整数で評価する (H-M) | soft と hard の比較 |
| [E0009](../experiments/E0009_image-selfsim.md) | 画素領域の自己相似度 (g16・l16・d8) | 層別の指標づくり |
| [E0010](../experiments/E0010_dd-finetune-kodak24.md) | E0006 の手順を Kodak 24 枚に広げ、d8 との相関を見る | H-S3 |
| [E0011](../experiments/E0011_nlm-postfilter-headroom.md) | 復号画像への NLM 後処理 | ボトムアップ。非局所の余地なし、局所の雑音除去の余地あり |
| [E0012](../experiments/E0012_dd-finetune-length.md) | fine-tune を 6k・12k itr に延ばす | 共適応が伸びるか (H-L1) |
| [E0013](../experiments/E0013_dd-highselfsim-large.md) | 自己相似度が極端な大きい画像 (CLIC2020・DIV2K) | H-S5 不支持。画像ごとの混合の DD は高い 4 枚でも中央値 −0.51 pt (kodim08 の 1.3 倍) |
| [E0014](../experiments/E0014_dd-gated-headroom.md) | 復号側の特徴で α に門をかける | H-G。不支持 (上限でも +0.02 pt) |
| [E0015](../experiments/E0015_dd-finetune-controls.md) | fine-tune の対照 (ランダム参照、辞書なしの 2 スケール混合) | E0006 の利得の出どころ |
| [E0016](../experiments/E0016_nn-code-redundancy.md) | NN の重みの符号の冗長性 (exp-Golomb と適応符号) | ボトムアップ。適応符号でも NN のビットの 2〜4% しか縮まない |
| [E0017](../experiments/E0017_dd-finetune-shared.md) | DD のパラメータを全格子で共有 (3 個) | 利得の 0.75 を残し、正味 −0.108 pt (12/12) |
| [E0018](../experiments/E0018_dd-headroom-large.md) | 大きい画像での固定潜在の余地、探索半径、利得の分解 | 余地は画像次第 (0828 −0.88%、0892 −0.10%)。差は誤警報の量 |
| [E0019](../experiments/E0019_learned-gate.md) | 固定潜在で、画像ごとに門を学習する | H-LG1 支持。連続的な特徴量の門は辞書に固有の利得を倍以上にする |
| [E0020](../experiments/E0020_dd-finetune-featgate.md) | fine-tune の DD に特徴量の門を入れる | H-FG。Kodak 4/36 で止め、E0033 のあとに再開 |
| [E0021](../experiments/E0021_dictionary-structure.md) | Gate B: 辞書の混合とパラメトリックな対照 (同じ入力) | Q2: 構造に価値はない (mixr ≈ param2)。価値は参照の情報 |
| [E0022](../experiments/E0022_universal-head.md) | 画像をまたいで共有するヘッド (他の画像で学習、デコーダに固定) | 転移する。Kodak で費用ゼロ −0.38% (画像ごとの最良の正味の約 2 倍)、大きい画像で画像ごとの 79% |
| [E0023](../experiments/E0023_dd-finetune-universal.md) | 共有ヘッドを fine-tune の DD に入れる | Kodak は送るものなしで −0.21 pt (12/12)、大きい 6 枚 −0.47 pt (6/6)。固定潜在からの予測の 1.1 倍 |
| [E0024](../experiments/E0024_search-cost.md) | 候補探索の計算量と利得 (半径、key) | s8-tmpl で Cool-chic の 0.4 倍の費用、s32 の 83〜88% |
| [E0025](../experiments/E0025_hash-search.md) | 完全一致のハッシュ探索 | 不支持。s8-tmpl の約半分。近くのだいたいの一致が効く |
| [E0026](../experiments/E0026_causal-feedback.md) | 因果的なフィードバック (近くの当たりの率) | 小さいが一貫して効く。seed 3 本で fc8 は Kodak −0.085、大きい 4 枚 −0.152 pt (35/36) |
| [E0027](../experiments/E0027_head-adaptation.md) | 共有ヘッドを画像ごとに合わせて送る (bias・全 bias・最後の層・全部) | 元が取れるのは大きい自己相似の画像だけ。Kodak では 0.01 pt |
| [E0028](../experiments/E0028_head-data.md) | 共有ヘッドの学習データの量と種類 | 枚数で伸びが抑えられている (fc32: 9 枚 −0.28% → 18 枚 −0.44%)。大きさは効かない |
| [E0029](../experiments/E0029_image-codes.md) | 画像ごとのコード (auto-decoder) | 効かない。Kodak での画像ごとの利得は、ほぼ全部が当てはめ (半分で学習・半分で測ると +1.41%) |
| [E0030](../experiments/E0030_train-corpus.md) | 共有ヘッドの学習用の画像 64 枚 (DIV2K・CLIC の train) を符号化 | 完了。bpp・PSNR は Kodak と同じ範囲 |
| [E0031](../experiments/E0031_corpus-head.md) | 学習画像 18 → 82 枚での共有ヘッドの伸び (seed 3 本) | 大きいヘッドと bsd が使えるようになる。fc32-bsd は Kodak −0.516%、大きい 4 枚 −1.237% (18 枚の最良より 0.08〜0.1 pt 良い)。fc64 は fc32 と同じ |
| [E0032](../experiments/E0032_candidate-inputs.md) | 候補ごとの入力 (候補自身の幅、空間距離) | 空間距離が大きい画像で −0.10 pt (3 seed)。共有ヘッドの seed の揺れは Kodak 0.01〜0.02 pt |
| [E0033](../experiments/E0033_compute-matched.md) | 計算量を合わせた対照 (VHOP、大きい ARM、HOP + DD を最初から符号化) | 済: 1 万回ではどれも HOP に勝てない (DD +0.24〜0.44% は雑音の範囲、VHOP +0.99%、大きい ARM +1.41%)。容量を足す比較は収束した状態で (E0040) |
| [E0034](../experiments/E0034_sparse-dd.md) | 疎な DD: 探索とヘッドを、ARM の幅 b が大きい記号などに限る (固定潜在) | 成り立つ。log2 b > −3 かつ平らでない位置で、Kodak は記号の 38% で利得の 92% (DD の費用 約 +1,150 → 約 +420 MAC/px) |
| [E0035](../experiments/E0035_sparse-dd-finetune.md) | 疎な DD を fine-tune のループで確かめる (無作為に半分を選ぶ対照つき) | ループでも全位置の利得の 90% が残る (記号の 38%)。無作為に半分は 45%。門の中で学習した門つきフィードバックの fbg8 は全位置の fb8 の 96%、fbg32 は 101% |
| [E0036](../experiments/E0036_gated-head.md) | 門を通る記号だけで共有ヘッドを学習する (固定潜在、seed 3 本) | 門の中の節約が 8〜15% 増える。fc32 はデータ量で伸び、記号の 38% で全位置の fc32 と同じ利得 |
| [E0037](../experiments/E0037_sparse-feedback.md) | 疎な DD のフィードバック (探索した位置だけから数える) | 効く (fc8 で Kodak −0.061、大きい 4 枚 −0.110 pt)。fbg fc32 は記号の 38% で全位置の最良のヘッドの 97〜99% |
| [E0038](../experiments/E0038_sparse-corpus.md) | 疎な DD のヘッドを学習画像 82 枚で (総量をそろえた対照つき、seed 3 本) | 済: 多様さは効かず (総量をそろえると 18 枚 > 82 枚)、量と bsd が効く。門の中で学習した n82 の fc32-bsd が kodak6 −0.476%、fc8-bsd が計算量あたり最良 |
| [E0039](../experiments/E0039_sparse-radius.md) | 疎な DD の計算量の前線 (探索の半径 2〜8 × ヘッドの幅 fc4〜fc32、seed 3 本) | 済: 半径を広げるほうがヘッドを広げるより得。半径 4 は半径 8 の 73%。前線は r2〜r4 fc4 (95〜152 MAC/画素、−0.17〜−0.25%) → r6 fc8 (312、−0.35%) → r8 fc8 (434、−0.38%) |
| [E0040](../experiments/E0040_converged-baseline.md) | 学習 10 万回 (公式と同じ) の基準線: HOP・VHOP の符号化と、そこからの DD の fine-tune | 待ち。E0001 (1 万回) は公式より BD-rate +4.8% |
| [E0041](../experiments/E0041_corpus-strata.md) | どんな自然画像で疎な DD が効くか (学習用コーパス 64 枚、縮小と切り出し、自己相似度) | 中央値 −0.22%。DIV2K 由来は Kodak 並み、CLIC の写真は小さい。画素領域の自己相似度は平らさと交絡。低レートの平らな画像では損をするので、画像ごとの入り・切りが要る |
| [E0042](../experiments/E0042_shared-postfilter.md) | 共有の後処理フィルタ (画像をまたいで学習した小さな CNN、送るものなし、潜在は固定) | 効かない (±0.002 dB)。画像ごとなら +0.05〜0.10 dB で、残る誤差は画像固有。共有の部品が効くのは、画像ごとのモデルにない情報を足すとき |
| [E0043](../experiments/E0043_lambda-transfer.md) | λ への転移 (λ=1e-3 で学習した共有ヘッドを 1e-4〜2e-2 で。同じ λ で学習した対照と、学習の λ × テストの λ の行列) | 済: 低い λ へはただで転移、高い λ へは損。82 枚の疎な fc32-bsd が全 λ で最良 (−0.52〜−0.21%)。λ 混ぜの学習は低レート側には不要 |
| [E0044](../experiments/E0044_shared-arm.md) | 共有 ARM (画像をまたいで学習した ARM・IFCE、送らない) で、ネットワークのビット (λ=2e-2 で全レートの 47%) を減らせるか (固定潜在、ボトムアップ) | 済: 固定潜在では共有 ARM はどの λ でも負け (全レート +20〜26%)。容量でも λ でもなく、潜在と ARM の共適応が原因 |
| [E0045](../experiments/E0045_shared-arm-encode.md) | 共有 ARM を固定して符号化する (潜在と合成を共有 ARM に合わせる、λ=2e-2 から。対照: 自分の ARM、1 枚の ARM の移植、初期化のままの ARM、小さい ARM を送る) | 済: 共有 ARM の固定は HOP と互角 (+0.8%)。パラメトリックな対照の小さい ARM が最良 (lop で平均 −3.6%、kodim23 −7.1%)。低レートでは ARM の大きさをレートで選ぶべき |
| [E0046](../experiments/E0046_arm-adapter.md) | 共有 ARM に画像ごとの小さいアダプタ (grid ごとの振幅・スケール、バイアス、出力層) を足すと、固定潜在で差がどこまで縮むか | 済: 小さいアダプタでは差は縮まない (振幅・スケールで 4〜18%、出力層で 2〜4 割、全パラメータで 7 割)。画像ごとの違いは文脈の使い方にあり、ARM 全体に散らばる |
| [E0047](../experiments/E0047_arm-switch.md) | ARM を途中で切り替える: 段 0 は普通に学習し、そのあと共有 ARM に固定して潜在と合成を合わせ直す (対照: 同じ run の ARM を固定する oracle、回数をそろえた HOP) | 済: oracle (途中で自分の ARM を固定、送らない) は −11% で上限に届く。共有 ARM への切り替えは +8%。回数を 1.3 倍にするだけで −2% |
| [E0048](../experiments/E0048_delta-arm.md) | ARM を共有 ARM からの差分として送る (差分に L1 のレートの近似を掛ける。対照: 共有 ARM から始めて普通に送る、自分の ARM に L1) | 実行中 |
| [E0049](../experiments/E0049_nn-size-low-rate.md) | 低レートでの NN の大きさ (λ=2e-2、開発用 6 枚): ARM だけ・合成器だけ・全体を小さくする、HOP の繰り返し | 実行中 |
| [E0050](../experiments/E0050_delta-arm-lambda.md) | 差分 ARM + L1 は λ に自動で合わせられるか (λ=4e-3・1e-3、4 枚。対照: HOP、小さい ARM) | 実行中 |
| [E0051](../experiments/E0051_delta-arm-bitstream.md) | 差分 ARM を復号できる形で送る (共有 ARM との差を、送る q の格子の整数で)。実際のビットストリームで HOP・小さい ARM と比べる (λ=2e-2、開発用 6 枚) | 待ち (E0048 のあと) |

Gate A が不合格になった後も、fine-tune (E0006) では小さいが確かな利得が出た。
そこで本フェーズの中で、利得の出どころ (E0015)、画像による違い (E0009・E0010・E0013)、共適応の伸び (E0012) まで調べている。
さらに、固定潜在での利得を記号の種類に分け (E0018)、記号ごとに辞書を信じる度合いを学ぶ門 (E0019・E0020)、辞書の構造の価値 (E0021、Gate B) に進んだ。
Gate B の答えは「構造ではなく情報」だった。そこで、ヘッドの費用を消すために、画像をまたいで共有するヘッド (E0022) に進んだ。
共有ヘッドは転移し、fine-tune のあとも固定潜在での利得の約 1.1 倍が残った (E0023)。
その後は、共有ヘッドを伸ばす方向 (学習データの量 E0028・E0031、入力 E0026・E0032、画像ごとの適応 E0027・E0029) と、計算量の対照 (E0024 の探索の費用、E0033) を調べている。
計算量の面では、DD を ARM の幅 b が大きい記号に限っても利得の大半が残ることがわかった (E0034)。
これを符号化のループで確かめ (E0035)、疎な使い方に合わせてヘッドを学習し直した (E0036・E0037)。門の中だけで学習し、フィードバックも探索した位置だけから数えると、固定潜在では全位置の DD とほぼ同じ利得を 3〜4 割の計算で出せる。

## 設計上の決めごと

- **因果性の基準は、実際の復号順に置く。**
  - Cool-chic 5.0.1 は粗い格子から細かい格子へ復号する (格子 index の大きい方から 0 へ)。
  - 格子の中はウェーブフロント順で、step(y, x) = x + 10y になる (`bitstream/component/latent.py`)。
  - 位置 q を位置 p の候補にできるのは step(q) < step(p) のときだけ。幅 9 以下の格子はラスタ順。
  - 粗い格子はすべて復号済みなので、検索の Key に使ってよい。
- **基準のレートは Cool-chic の推定式に合わせる。** −log2 max(P, 2^-16) の Laplace 区間確率を使う。
  - float ARM の B0 は、results_encoder.tsv の `latent_bpp` と一致させる。
  - 固定小数点 ARM (ビットストリームと同じ μ・スケール) でも同じ比較をして、結論が変わらないことを確かめる。
- **ハイパーパラメータは開発用 6 枚 (E0001 の先頭 6 枚) で選んで固定し、残り 18 枚で評価する。**
  - 正解記号を見て選ぶ設定は oracle として上限の分析にだけ使い、実用値としては報告しない。
  - 符号器が選んでビットストリームで送れるもの (格子ごとの α など) は、送る費用を足したうえで実用値として扱ってよい。
- **対照を必ず置く。**
  - ランダムな因果的候補 (B3)。
  - ARM 自身の分布を太らせるだけの混合 (記憶を使わない)。DD の効果が、ARM の裾やスケールの較正のずれを直しているだけではないかを切り分ける。

## 結論・次フェーズへの引き継ぎ

(フェーズ終了時に書く)
