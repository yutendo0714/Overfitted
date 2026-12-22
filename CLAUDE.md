# CLAUDE.md

Overfitted Image Compression (画像ごとに過学習させるニューラル画像圧縮) の研究プロジェクト。
詳しいルールは [docs/conventions.md](docs/conventions.md)、研究の背景は [docs/overview.md](docs/overview.md)。

## 守ること

- `/workspace` の下では、このプロジェクト (`/workspace/Overfitted`) 以外を参照しない (一覧表示・読み込み・流用をしない)。
  それ以外のマシン上の場所、Web、GitHub、Hugging Face、arXiv、データセット配布サイトなどは研究のために使ってよい。
- 秘密情報 (`.env` の HF_TOKEN など) をコミットしたり、ドキュメントやログに書いたりしない。
- データ、`outputs/`、`logs/`、`wandb/`、チェックポイント、`third_party/` の中身はコミットしない。

## 研究の進め方

- 主軸は Dynamic Dictionary の OIC への適用 (トップダウン)。Cool-chic の挙動の分析から仮説を作るボトムアップも並走させる ([docs/overview.md](docs/overview.md) §6)。
- 対象は自然画像 (Kodak、CLIC2020 など、Cool-chic や一般的な learned image compression が評価に使う画像)。画面コンテンツなどは使わない。DD が効く条件の切り分けも自然画像の中で行う (自己相似度での層別、画像サイズなど)。
- 理論上だめそうな手法でも、実際には効くことがある。可能性を早くに捨てず、仮説を幅広く立てて、適切な実験で一つずつ検証する。
- 効いた・効かなかったで終わらせず、理由まで分解して次の仮説につなげる。対照実験 (ランダム参照、パラメトリックな対照、oracle の上限) を必ず置く。

## 環境

- `source scripts/activate.sh`: venv (Python 3.12.13 / pyenv)、`.env`、`OVF_*` 変数をまとめて設定する
- PyTorch 2.14.1+cu130 を固定している (ドライバの上限が CUDA 13.0 のため)。torch を PyPI から入れ直さないこと。
  パッケージを足したら `pyproject.toml` に書き、`pip freeze --exclude-editable > requirements/lock.txt` を更新する。
- データは `/dpl` にある。`overfitted.data.list_images("kodak")` などで参照する。新しいデータは `/dpl/<name>/` に置き、`docs/datasets.md` に追記する。
- GPU は RTX 4070 Ti SUPER (16 GB) が1枚。研究専用マシンなので自由に使ってよい。

## 実験の回し方

1. `python scripts/new_experiment.py <slug> --title "..." --phase PNN` で ID (E####) を採番し、記録を作る。実行前に目的と設定を書く。
2. コードをコミットしてから走らせる。長いジョブは `scripts/tmux/run.sh <ID-name> <command...>` で起動する (session `ovf`、ログは `logs/`)。
3. スクリプトの中では `overfitted.utils.runs.start_run(exp_id, name, cfg, job_type=...)` を使う。wandb project `overfitted` に、group = 実験ID で記録される。
4. 終わったら実験記録 (結果・考察・wandb リンク)、`docs/experiments/index.md`、その日の `docs/journal/YYYY-MM-DD.md` を更新する。

## Git

- 作業ブランチは `phase/PNN-<slug>`。フェーズの終わりに `docs/phases/PNN_*.md` を書き、`main` に `--no-ff` でマージしてタグ `PNN-<slug>` を打つ。
- コミットメッセージは `<type>: <要約>` (type: feat / fix / exp / docs / refactor / chore / data)。

## チェック

- `python -m pytest -q`、`ruff check src scripts tests`、`ruff format src scripts tests`
