# Overfitted

Overfitted Image Compression の研究コード。画像1枚ごとに小さなデコーダと潜在表現を最適化 (過学習) し、
その量子化パラメータ自体をビットストリームとして送るニューラル画像圧縮を扱う。

- 研究の背景・評価プロトコル・論点: [docs/overview.md](docs/overview.md)
- 運用ルール (実験ID、wandb、tmux、git、ドキュメント、ディレクトリ構成): [docs/conventions.md](docs/conventions.md)
- ドキュメント索引: [docs/README.md](docs/README.md) / 実験一覧: [docs/experiments/index.md](docs/experiments/index.md)

## セットアップ

```bash
scripts/setup/create_env.sh --locked   # .venv を requirements/lock.txt どおりに作る (Python 3.12.13 / pyenv)
cp .env.example .env                   # HF_TOKEN などを記入 (gitignore 済み)
scripts/setup/fetch_third_party.sh     # 参照実装 (Cool-chic, C3) を記録済みの commit で取得
source scripts/activate.sh             # venv + .env + パス変数
```

詳細は [docs/environment.md](docs/environment.md)、データは [docs/datasets.md](docs/datasets.md) を参照。

## よく使うコマンド

```bash
python -m pytest -q                                                    # テスト
python scripts/new_experiment.py <slug> --title "..." --phase P01      # 実験IDの採番と記録の作成
scripts/tmux/run.sh E0000-smoke python scripts/smoke_test.py           # tmux (session ovf) でジョブを起動
tmux attach -t ovf                                                     # 実行中のジョブを見る
```
