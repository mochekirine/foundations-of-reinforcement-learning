# Foundations of Reinforcement Learning — Lecture Deck & Visual Error Heatmaps Demo

**Students:** Chekirine Mohamed Cherif · Chouireb Akram Abdelkrim

This repository contains one complete project exported as a single unit:

- `presentation/` — *Foundations of Reinforcement Learning* university lecture deck (HTML, 11 slides):
  learning through interaction, the Markov property and MDPs, returns and discounting,
  value baselines and exploration, Monte Carlo vs TD, SARSA/Expected SARSA/Q-learning,
  Deep Q-Networks, continuous control, actor–critic methods, and model-based planning.
- `code/` — *Theme 1 Demo: Visual Error Heatmaps (PSNR vs SSIM vs LPIPS)* notebook (`.ipynb` + extracted `.py`):
  takes a clean photo, applies three distortions (1-pixel shift, mild Gaussian blur, heavy JPEG),
  and computes scalar scores (MSE, PSNR, SSIM, LPIPS) together with 2D spatial error heatmaps for each metric.
- `report/` — code/presentation report written in LaTeX (`.tex` source + compiled `.pdf`), with references.

## How to run the demo

Open `code/Visual_Error_Heatmaps_PSNR_SSIM_LPIPS.ipynb` in Google Colab (T4 GPU recommended;
CPU also works in a few seconds) and run all cells. By default it uses the sample
`skimage.data.astronaut()` image; set `USE_CUSTOM_UPLOAD = True` in cell 6 to test your own photo live.

## Note on pairing

The lecture deck (theory of reinforcement learning) and the heatmap demo notebook
(image-quality metrics) are included together exactly as provided for this project submission.
