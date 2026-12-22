# P00: 環境構築と研究準備

| 項目 | 内容 |
|---|---|
| 期間 | 2026-12-22 |
| ブランチ / タグ | `phase/P00-setup` / `P00-setup` |
| 状態 | 完了 |

## 目的

研究を始める前に、研究対象・評価方法・先行研究についての認識を揃え、実験基盤 (環境、データ、記録の仕組み) を整える。

## やったこと

- **プロジェクト構成**: `src/overfitted` (data / models / coding / training / metrics / utils)、`scripts`、`configs`、`docs`、
  `results`、`third_party` に分けた → [conventions.md §7](../conventions.md#7-ディレクトリ構成)
- **Python 環境**: pyenv の Python 3.12.13 + venv。PyTorch 2.14.1+cu130 をドライバ (CUDA 13.0) に合わせて固定した
  → [environment.md](../environment.md)
- **データ**: `/dpl` を棚卸しした。Kodak と CLIC2020 pro valid ほか評価用セットはそろっていて、追加ダウンロードは不要だった
  → [datasets.md](../datasets.md)
- **記録の仕組み**: 実験ID (E####) と wandb group の対応、`start_run` による出所情報 (git commit、argv、記録のパス) の保存、
  tmux ランチャ、実験記録のテンプレートと採番スクリプト → [conventions.md](../conventions.md)
- **指標**: PSNR、MS-SSIM、BD-rate / BD-PSNR (pchip と VCEG-M33 cubic) を実装し、テストを書いた
- **参照実装**: Cool-chic 5.0.1 (Orange, PyTorch) と C3 (DeepMind, JAX) を `third_party/` に取得し、commit を記録した
  → [third_party/README.md](../../third_party/README.md)。Cool-chic は本 venv で動き、同梱のサニティチェックに合格した
- **速度計測**: この GPU で Cool-chic 5.0.1 (HOP) は 1k iteration あたり約 35 s/MP → [environment.md](../environment.md#ベンチマーク-cool-chic-501-2026-12-22)
- **文献サーベイ** → [literature/survey_2026-12.md](../literature/survey_2026-12.md)、研究概要 → [overview.md](../overview.md)
- **動作確認**: [E0000](../experiments/E0000_smoke-test.md) で、GPU 学習、データ読み込み、指標、wandb、tmux、ログが端から端まで動くことを確かめた

## 結論・次フェーズへの引き継ぎ

- 実験基盤は使える状態になった。
- 先行研究の到達点は Cool-chic 5.0.1 (VTM 28.3 比 CLIC20 −11.6%、Kodak −3.9%、約 2 kMAC/px)。
  評価の平均の取り方とレートの数え方は Cool-chic 式に揃える方針 ([overview.md §4](../overview.md#4-評価プロトコル-このプロジェクトでの方針案))。
- 計算資源の制約が大きい: 既定の 100k iteration で CLIC を丸ごと回すと約 19 日かかる。日々の実験は Kodak + 短いスケジュールが基本になる。
- 研究テーマはまだ決めていない。候補は [overview.md §6](../overview.md#6-研究の方向性の候補) (私見は「A: 符号化の高速化」+「B: ネットワーク重みのレート」)。
- 次フェーズ (P01) の案: Cool-chic 5.0.1 の基準線を作る。Kodak での再現、同時実行での throughput、VTM anchor の作成、評価スクリプトの整備。
