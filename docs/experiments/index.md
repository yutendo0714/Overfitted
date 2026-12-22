# 実験一覧

新しい実験は `python scripts/new_experiment.py <slug> --title "..." --phase PNN` で追加する
(この表の末尾にも行が自動で足される)。状態は planned / running / done / aborted のいずれか。
結論はここには一行だけ書き、詳細は各記録に書く。

| ID | 日付 | フェーズ | タイトル | 状態 | 結論 |
|---|---|---|---|---|---|
| [E0000](E0000_smoke-test.md) | 2026-12-22 | P00 | 環境・ワークフローのスモークテスト | done | 基盤 (GPU 学習・データ・指標・wandb・tmux・ログ) が端から端まで動いた |
