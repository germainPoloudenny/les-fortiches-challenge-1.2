# Challenge 1.2 · Fill the Gaps

How many scan lines can we skip while preserving image detail? We simulated partial scans of complete scanning ion conductance microscopy (SICM) images. The reconstruction uses the observed lines. The hidden pixels let us measure the error.

This work builds on **FillGaps**, shared by Arnaud Demortière, and uses the masking and evaluation tools from the [challenge kit](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/1f534a229ef7a149782220b2094428c85e434ff6/1.%20Data%20Analysis%20%26%20Reconstruction/1.2_Fill%20the%20Gaps%3A%20Probabilistic%20Microscopy%20Inpainting%20and%20Scan%20Prediction).

## Inspect the results

Open [Demo.ipynb](Demo.ipynb) to see the tables and plots without downloading the images. The notebook reads the supplied CSV files in [results/temporal](results/temporal/) and [results/surface](results/surface/).

The automatic line selection policy (`auto`) starts each day with a complete frame. On subsequent frames it starts with 26 evenly spaced lines, samples additional lines in batches and estimates when to stop. We smooth each measured line with a Gaussian kernel (σ = 1 pixel) and use shape-preserving cubic interpolation (PCHIP) to fill the gaps. Measured pixels retain their original values. With the same measured lines, smoothed PCHIP raised mean PSNR on hidden pixels from 42.79 to 43.56 dB and minimum PSNR from 40.01 to 40.55 dB. The 90% prediction intervals narrowed by about 6%, with little change in coverage.

| Measure | Local SICM simulation |
|---|---:|
| Lines read across 391 frames, including full scans | 31,054 / 78,200 (39.71%) |
| Frames with peak signal-to-noise ratio (PSNR) ≥ 40 dB on hidden pixels | 382 / 382 |
| Frames reaching 40 dB with fewer than 80 of 200 lines | 265 / 382 |

The [frame records](results/temporal/frames.csv) include seven initial scans and two full scans triggered by repeated rows. These nine frames count towards cost but have no hidden pixels to score. Both acquisition groups were used during development. Testing on new dates and measuring time on a microscope remain necessary.

## Open the interactive viewer

Download [Images.zip from Zenodo](https://zenodo.org/records/24306933) and keep it compressed in the repository root. From that directory, use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python run.py --archive Images.zip
```

The app opens a local page where you can compare sampled lines, reconstructions and errors. In the viewer, click **Compare reconstructions** and select a frame to inspect linear interpolation and smoothed PCHIP side by side on the same measured lines. Add `--no-browser` to generate `results/Fill-the-Gaps.html` and open it manually. The generated page contains image data and stays local.

## Reproduce the experiments

Run these commands from the same directory. Use fresh output directories for each experiment. The second SICM command reads the maps from the first, so keep the same `temporal` path for both.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests app/test_viewer.py
python src/benchmark_guided.py Images.zip temporal
python src/matched.py Images.zip temporal
python src/materials.py data surface --fetch
```

**SICM.** The benchmark checks the automatic scan requests, line counts, reconstruction hashes and PSNR against `auto.csv`. The `folds` group holds out one of four acquisition days at a time. The `june_test` group uses corrections from those four days on three later days. The notebook explains the two other sampling policies, `guided` and `watch`, and the [equal-budget comparison](results/temporal/matched.csv).

**Single images.** The last command downloads missing files into `data/` and checks their SHA-256 hashes against the [data manifest](src/data.json). Seven masks remove lines or short pixel runs from each crop. For scanning transmission electron microscopy (STEM), the analysis checks how the reconstruction preserves Bragg peaks. For atomic force microscopy (AFM), it examines surface heights, gradients, roughness and spatial frequencies.

The scripts save new CSV tables and NPZ maps under `temporal/` and `surface/`. The notebook continues to read the supplied tables in `results/` unless you change the input paths.
