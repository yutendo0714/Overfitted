# 研究提案

| ファイル | 内容 |
|---|---|
| [2026-12-22_dynamic_dictionary_proposal.txt](2026-12-22_dynamic_dictionary_proposal.txt) | Dynamic Dictionary for Overfitted Image Compression (ユーザー作成、2026-12-22)。原文のまま保存 |

## Dynamic Dictionary 提案の要点 (索引用。正確な内容は原文を参照)

| 原文の節 | 内容 | このプロジェクトでの対応 |
|---|---|---|
| §2 | 3DGS (FCGS) での DD の設計と結果 (E069、E083–E089) | 背景。OIC にそのまま移るとは限らない |
| §3 | 3DGS と OIC の共通点・相違点 (ARM がすでに画像に適応、潜在と辞書を共同最適化できる、モデル伝送と復号計算量) | 仮説づくりの前提 |
| §4 | ベースモデル Cool-chic 5.0.1 と、DD を足す位置 | E0001 |
| §5 提案 A | 復号済み記号を中心とする混合分布 P_mix = (1−α) P_ARM + α Σ w_k L_bin(t; v_k, γb) | E0003 (B1–B3) |
| §6 提案 B | 粗い階層を Key、同じ階層の復号済み記号を Value にする検索 | E0003 (B4) |
| §7 提案 C | Residual DD (中心化残差 / 正規化残差) | E0003 (B5, B6) |
| §8 提案 D | 候補の事後確率・パッチ単位の逐次更新 | 後のフェーズ |
| §9 提案 E | 辞書と潜在の共同 RD 最適化 | 後のフェーズ (Q3、Gate D) |
| §10 | 伝送コスト、復号計算量、決定性・因果性 | 全実験で守る制約 |
| §12 | 実験設計 (Phase 0–5)、記録する指標、Gate A–D | P01 = Phase 0 + Phase 1 |
