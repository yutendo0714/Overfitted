# results

実験の小さな最終結果 (RD 点など) を置く場所で、ここはコミットする。大きなファイル (画像、ビットストリーム、
チェックポイント) は `outputs/` に置く (コミットしない)。

- パス: `results/<実験ID>/<dataset>.tsv`
- 形式: 1行 = 1画像 × 1動作点。最低限の列は `image, lmbda, rate_bpp, psnr_db`
  (Cool-chic の `results/` と同じ考え方)。必要に応じて `ms_ssim, n_pixels, enc_time_s, mac_per_pixel` などを足す。
- 色空間 (RGB / YUV420) や PSNR の平均の取り方などの評価条件は、対応する実験記録に書く。
