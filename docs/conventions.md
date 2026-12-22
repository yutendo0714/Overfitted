# 運用ルール

実験・記録・コード管理の決まりごと。迷ったらここに従い、ルールを変えたらここを更新する。

## 1. 研究の単位

| 単位 | ID | 中身 | 記録 |
|---|---|---|---|
| フェーズ | `P00`, `P01`, … | 1つの大きな問い (例:「Cool-chic 5.0 を再現できるか」) に答えるまとまり | `docs/phases/PNN_<slug>.md` |
| 実験 | `E0001`, `E0002`, … | 1つの仮説・比較。複数の wandb run を含む | `docs/experiments/E####_<slug>.md` |
| run | wandb run | 1回の実行 (例: 1画像 × 1 λ の符号化) | wandb + `outputs/E####/<name>/` |

`E0000` は環境・ワークフロー検証用に予約している。

## 2. 実験の流れ

1. **記録を先に作る**: `python scripts/new_experiment.py <slug> --title "..." --phase PNN`
   → ID を採番し、テンプレートから記録を作り、[実験一覧](experiments/index.md) に行を足す。
   目的・仮説・設定を走らせる前に書く。
2. **コードをコミットしてから走らせる**。wandb に commit hash が残るので再現できる
   (未コミットの変更があれば `_meta.git.dirty=true` が記録される)。
3. **設定**は `configs/*.yaml` + CLI 上書き (`key=value`)。`_base_:` で継承できる。
4. **tmux で起動**: `scripts/tmux/run.sh E0001-kodak python scripts/<script>.py <overrides>`
5. スクリプトの中では `overfitted.utils.runs.start_run(exp_id, name, cfg, job_type=...)` を呼ぶ。
   wandb run (group = 実験ID) と `outputs/<ID>/<name>/` (`config.yaml`, `meta.json`, `summary.json`) ができる。
6. **終わったら記録を書く**: 結果 (表・図・代表 run へのリンク)、考察、次のアクション。
   [実験一覧](experiments/index.md) の状態と一行の結論を更新する。
7. 小さな最終数値 (画像 × λ ごとの RD 点など) は `results/` に TSV/CSV でコミットする。

## 3. wandb

| 項目 | 値 |
|---|---|
| entity | `mayuyuto0714-waseda-university` (ログイン中のアカウントの既定 entity) |
| project | `overfitted` |
| group | 実験ID (`E0001`) |
| run name | `E0001/<dataset>/<image>/<setting>` |
| job_type | `encode` / `eval` / `analysis` / `smoke` |
| tags | 実験ID + フェーズ・データセットなど |
| notes | 実験記録のパス (`docs/experiments/E0001_<slug>.md`) |
| config `_meta` | git commit / branch / dirty、argv、host、開始時刻、出力先 |

- 実験のグループ URL: `https://forge.coreweave.com/wandb/mayuyuto0714-waseda-university/overfitted/groups/E0001`
- W&B の UI は `forge.coreweave.com/wandb/...` で配信されている (wandb.ai ではない)。各 run の正確な URL は
  `outputs/<ID>/<name>/meta.json` の `wandb.url` に残る。
- 学習曲線など run ごとの情報は wandb を、実験をまたぐ比較と結論は Markdown の記録を正とする。
- オフラインで走らせるとき: `WANDB_MODE=offline`。後で `wandb sync outputs/wandb/offline-run-*` で送る。

## 4. プロセス管理 (tmux)

- セッション `ovf` の中で、ジョブ1つにつきウィンドウを1つ使う (ウィンドウ名 = `E0001-<短い説明>`)。
- `scripts/tmux/run.sh <name> <command...>` が venv と `.env` を読み込み、出力を
  `logs/<YYYYmmdd-HHMMSS>_<name>.log` に書く。終了時刻と終了コードもログの最後に残る。
- 様子を見る: `tmux attach -t ovf` (抜けるときは `C-b d`)、`tmux list-windows -t ovf`、`tail -f logs/<file>`
- 確認が済んだウィンドウは閉じる: `tmux kill-window -t ovf:<name>`
- GPU は1枚 (16 GB)。overfitted codec のモデルは小さいので複数ジョブを同時に流せるが、投入前に
  `nvidia-smi` で空きを見る。

## 5. ドキュメント

| 種類 | 場所 | 書くタイミング |
|---|---|---|
| 作業ログ | `docs/journal/YYYY-MM-DD.md` | 作業した日ごと: やったこと、わかったこと、詰まったこと、次にやること |
| 実験記録 | `docs/experiments/E####_<slug>.md` | 実験の前 (目的・設定) と後 (結果・考察) |
| フェーズまとめ | `docs/phases/PNN_<slug>.md` | フェーズの開始時 (目的・終了条件) と終了時 (結論・引き継ぎ) |
| 論文ノート | `docs/literature/` | 論文を読んだとき |
| 研究概要 | `docs/overview.md` | 方針や理解が変わったとき |

- 結論には根拠へのリンク (実験ID、wandb group/run) を付ける。
- 数値には評価条件を必ず添える: データセット、色空間 (RGB / YUV420)、平均の取り方、比較対象 (anchor) とそのバージョン。

## 6. Git

- `main` はフェーズ単位のマージだけを受ける。作業はブランチ `phase/PNN-<slug>` で行う。
- コミットは意味のある区切りごと。メッセージは `<type>: <要約>`
  (type: `feat` / `fix` / `exp` / `docs` / `refactor` / `chore` / `data`)。
- コミットしないもの: データ、`outputs/`、`logs/`、`wandb/`、チェックポイント、`.env` (秘密情報)、`third_party/` の中身。
- **フェーズの締め**:
  1. `docs/phases/PNN_<slug>.md` に結論と引き継ぎを書き、実験一覧と作業ログを整える
  2. `git switch main && git merge --no-ff phase/PNN-<slug>` → `git tag PNN-<slug>`
  3. そのフェーズのログを `logs/PNN/` にまとめる
- `git log --first-parent main` で、フェーズの区切りが一覧できる。

## 7. ディレクトリ構成

```
Overfitted/
├── CLAUDE.md              # エージェント向けの要点 (このファイルの要約)
├── README.md
├── pyproject.toml         # パッケージ定義、ruff / pytest 設定
├── .python-version        # pyenv: 3.12.13
├── requirements/          # torch-cu130.txt (CUDA 版 torch の固定) / lock.txt (pip freeze)
├── configs/               # 実験設定 YAML
├── src/overfitted/        # 研究コード本体
│   ├── data/              #   評価画像セット (/dpl) と画像 I/O
│   ├── models/            #   デコーダ側: latent grid, upsampling, synthesis, ARM
│   ├── coding/            #   量子化、エントロピー符号化、ビットストリーム
│   ├── training/          #   エンコーダ側: 画像ごとの最適化ループ
│   ├── metrics/           #   PSNR, MS-SSIM, BD-rate
│   └── utils/             #   run 管理 (wandb + 出所情報), git, seed
├── scripts/               # 実行エントリポイント
│   ├── activate.sh        #   source して使う: venv + .env + パス変数
│   ├── setup/             #   環境構築、外部リポジトリ取得
│   ├── bench/             #   速度計測 (Cool-chic など)
│   ├── tmux/run.sh        #   tmux ランチャ
│   ├── new_experiment.py  #   実験記録の作成と ID 採番
│   └── smoke_test.py      #   環境検証 (E0000)
├── tests/
├── notebooks/             # 分析用 (出力はクリアしてからコミット)
├── results/               # 小さな最終結果 (RD 点 TSV/CSV) — コミットする
├── docs/                  # → docs/README.md
├── third_party/           # 参照実装 (gitignore; README に取得元と commit を記録)
├── outputs/               # 実行出力 (gitignore)
└── logs/                  # tmux 実行ログ (gitignore)
```
