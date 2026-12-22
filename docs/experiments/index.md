# 実験一覧

新しい実験は `python scripts/new_experiment.py <slug> --title "..." --phase PNN` で追加する
(この表の末尾にも行が自動で足される)。状態は planned / running / done / aborted のいずれか。
結論はここには一行だけ書き、詳細は各記録に書く。

| ID | 日付 | フェーズ | タイトル | 状態 | 結論 |
|---|---|---|---|---|---|
| [E0000](E0000_smoke-test.md) | 2026-12-22 | P00 | 環境・ワークフローのスモークテスト | done | 基盤 (GPU 学習・データ・指標・wandb・tmux・ログ) が端から端まで動いた |
| [E0001](E0001_coolchic-kodak-baseline.md) | 2026-12-22 | P01 | Cool-chic 5.0.1 ベースライン (Kodak 24枚 × 5λ, HOP, 10k itr) | running | - |
| [E0002](E0002_coolchic-rate-anatomy.md) | 2026-12-22 | P01 | Cool-chic の符号量内訳と ARM の当てはまりの分析 (ボトムアップ) | running | ARM は μ・b に関して較正済み (スケール補正 ≤ 0.2%、裾・経験分布は悪化): 余地は非局所などの新しい文脈のみ |
| [E0003](E0003_dd-headroom-fixed-latent.md) | 2026-12-22 | P01 | 固定潜在・追加学習なしの Dynamic Dictionary 余地調査 (B0–B6, Gate A) | done | Gate A 不合格: 主潜在の最良 −0.07% (検索、α=0.03)。ランダム +0.02%、近傍の窓 ≈0。kodim08 が最大 (−0.2%) |
| [E0004](E0004_dd-joint-pilot.md) | 2026-12-22 | P01 | DD を潜在のレートに入れた共同 RD 最適化の小試験 (窓辞書 3 種 vs 対照) | planned | - |
| [E0005](E0005_learned-probe-fixed-latent.md) | 2026-12-22 | P01 | 固定潜在の予測可能性の上限: 学習した補正器 (同一記号 / 別ブロック) | planned | - |
| [E0006](E0006_dd-finetune.md) | 2026-12-22 | P01 | J2 vs J0+: 収束済み Cool-chic を DD レートあり/なしで fine-tune する対比較 | done | float で w2 −0.094、s32 −0.166 pt (12/12 で j0p に勝つ)。ただし 30 個のパラメータを 300 bit で送ると s32 の正味はほぼ 0 (E0017 で共有を検証) |
| [E0007](E0007_dd-screen-content.md) | 2026-12-22 | P01 | スクリーンコンテンツ (MLSCID) での DD: 自己相似性が高い画像で効くか | aborted | 対象を自然画像に限定したため中止 (実行前) |
| [E0008](E0008_dd-hard-softround.md) | 2026-12-22 | P01 | H-M: softround での DD の評価のずれ (連続値 vs 整数) を直すと、潜在の適応で DD が効くか | done | H-M は支持されない。辞書を整数で評価しても α も利得も変わらない (w2: hard −0.089、soft −0.131 pt)。この手順は j0p 自体を約 1% 悪くする |
| [E0009](E0009_image-selfsim.md) | 2026-12-22 | P01 | 自然画像の非局所自己相似度 (画素領域の因果的最良一致: 全体 g16・細部 d8) による層別の基準づくり | done | 細部の自己相似度 d8 と全体の g16 は別物 (ρ 0.35)。Kodak は d8 の中央値が他と同程度で幅が狭い。CLIC・DIV2K には Kodak を大きく超える画像がある |
| [E0010](E0010_dd-finetune-kodak24.md) | 2026-12-22 | P01 | H-S3: DD の効果は細部の自己相似度 (E0009 d8) と相関するか — E0006 の手順を Kodak 残り 18 枚 (λ=1e-3) に広げる | running | - |
| [E0011](E0011_nlm-postfilter-headroom.md) | 2026-12-22 | P01 | H-N の学習なし上限: Cool-chic の復号画像に非局所平均 (NLM) をかけて PSNR がどれだけ上がるか | done | 非局所の余地なし (最良は常に最小の窓)。ただし近傍の雑音除去でレート換算 平均 0.5% (平坦な画像で 1〜2%) の誤差が残る (要確認: 学習不足か) |
| [E0012](E0012_dd-finetune-length.md) | 2026-12-22 | P01 | DD の効果は fine-tune を長くすると伸びるか (潜在の再編成の余地): kodim08・kodim01、hardround 6k / 12k itr | done | H-L1 は支持されない。DD の効果は 2k・6k・12k で同じ (kodim08 −0.39、kodim01 −0.08 pt)。DD のパラメータも 2k で収束。E0004 は保留 |
| [E0013](E0013_dd-highselfsim-large.md) | 2026-12-22 | P01 | 細部の自己相似度が極端に高い/低い大きい自然画像 (CLIC2020 pro valid・DIV2K valid) で DD の fine-tune 対: 効果は Kodak の最良を超えるか | running | - |
| [E0014](E0014_dd-gated-headroom.md) | 2026-12-22 | P01 | H-G: 候補の一致度・key 距離で α に門をかけた DD 混合の余地 (固定潜在、学習なし) | done | 門は効かない。辞書はどの区間でも弱い第二の候補 (多数派の当たり ≤ 26%、最良 α ≤ 0.19)。上限でも +0.02 pt |
| [E0015](E0015_dd-finetune-controls.md) | 2026-12-22 | P01 | DD fine-tune の対照: ランダム参照 (rand8) と辞書なしの 2 スケール混合 (self) で、利得の出どころを分ける | done | 検索は効く (s32 − rand8 = −0.118 pt、6/6)。局所窓の利得は混合の形で説明できる (w2 − self = −0.016)。辞書なしの 2 スケール混合だけで −0.069 pt |
| [E0016](E0016_nn-code-redundancy.md) | 2026-12-22 | P01 | ネットワークのパラメータの符号化の冗長度: exp-Golomb とエントロピー・適応符号の差 (ボトムアップ) | done | 符号を替えても NN のビットは 2〜4% (ファイルの 0.1〜1.9%) しか減らない。NN のビットは重みの精度 (合成で 8〜12 bit/個) から来る |
| [E0017](E0017_dd-finetune-shared.md) | 2026-12-22 | P01 | DD のパラメータを全格子で共有 (3 個) しても fine-tune の利得は残るか: パラメータの費用を差し引いた正味の利得 | done | 共有 3 個で利得の 75% が残る (基準 0.8 にわずかに届かず)。費用込みの正味は共有 −0.108 pt (12/12) 対 格子ごと −0.004 pt (8/12) |
| [E0018](E0018_dd-headroom-large.md) | 2026-12-22 | P01 | 大きい自己相似画像での固定潜在の DD 余地: 探索半径 (32→128) と候補数 (8→32) を広げると増えるか | running | - |
| [E0019](E0019_learned-gate.md) | 2026-12-22 | P01 | 固定潜在での学習した門: 辞書がいつ当たるかをデコーダ側の特徴量から学べるか | planned | - |
| [E0020](E0020_dd-finetune-featgate.md) | 2026-12-22 | P01 | fine-tune の DD に特徴量の門を入れる: 固定潜在で見えた門の余地は共適応のあとも残るか | planned | - |
| [E0021](E0021_dictionary-structure.md) | 2026-12-22 | P01 | Gate B: 同じ参照情報を読むパラメトリックな対照と比べて、辞書の混合 (復号済みの値に確率を置く) に構造上の価値があるか | planned | - |
