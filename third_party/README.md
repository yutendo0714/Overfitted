# third_party

参照実装の置き場。中身は gitignore しており、取得元と commit をここに記録する。
`scripts/setup/fetch_third_party.sh` で、下表の commit のとおりに取り直せる。

| ディレクトリ | 取得元 | commit (取得日 2026-12-22) | ライセンス | 枠組み |
|---|---|---|---|---|
| `Cool-Chic/` | https://github.com/Orange-OpenSource/Cool-Chic | `a6fe38a414dd098b39c41636bd6e423626402f7e` (v5.0.1, 2026-07-17) | BSD-3-Clause | PyTorch (torch>=2.11) |
| `c3_neural_compression/` | https://github.com/google-deepmind/c3_neural_compression | `e63e7519641db3d431cff623127fb2dcb825069f` (2025-09-18) | Apache-2.0 | JAX 0.4.24 / Haiku |

- Cool-chic: `results/v*/` に各バージョンの画像 × λ ごとの RD 点 (kodak, clic20-pro-valid, jvet) が入っている。
- C3: `baselines/` に C3 と比較対象の RD 値と MAC/pixel が入っている。

コードを流用・改変する場合は、ライセンス表記を残し、どこから取ったかをコミットメッセージと docs に書く。
