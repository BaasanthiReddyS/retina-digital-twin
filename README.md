# OCT digital twin for diabetic macular edema

From a longitudinal OCT volume to a 3D, animated forecast of how a treated eye with diabetic macular edema (DME) changes over a year.

![Ground truth, twin forecast and counterfactual untreated eye over 52 weeks](assets/progression_3d.gif)

*One held-out test eye. Left: the real scans. Middle: the twin's forecast from the baseline scan and the real injection dates. Right: the same eye with no injections (a model extrapolation, see [Limitations](#limitations)). Blue is segmented fluid. This eye was chosen as the test eye that changed most, so it is not a typical one. Video: [progression_3d.mp4](assets/progression_3d.mp4).*

> Research prototype. Not a medical device and not for clinical decisions.

## Pipeline

| Phase | Script | What it does | Main outputs |
|---|---|---|---|
| 0 | `scripts/phase0_audit.py` | Indexes every B-scan and joins the clinical and biomarker labels | `manifest_images.csv`, `manifest_volumes.csv` |
| 1 | `scripts/phase1_segmentation.py` | ResNet-34 U-Net trained on Duke DME, self-trained on OLIVES; segments 8 boundaries and fluid | `seg_model.pt`, `seg/*.npz` |
| 2 | `scripts/phase2_biomarkers.py` | Thickness maps, ETDRS features, fluid volumes, mixed-effects trends, phenotypes | `features_volumes.csv`, `feature_maps.npz`, `findings.json` |
| 3 | `scripts/phase3_train.py` | PCA latent state + neural ODE with a pharmacodynamic (indirect response) drug term | `twin_model.pt` |
| 3b | `scripts/phase3b_evaluate.py` | Nested patient-level cross-validation, ablations, image metrics | `publication_eval/` |
| 4 | `scripts/phase4_simulate.py` | Simulates dosing schedules for one eye and renders 3D layers, B-scans, video and meshes | `twin_outputs/` |

Shared code is in `octtwin/`.

```
scan volume -> segmentation -> thickness maps -> latent state z(t)
                                                   |  dz/dt = f(z, drug effect from injection dates)
                                                   v
                              predicted maps -> surfaces, fluid, B-scans -> 3D animation
```

## Setup

```bash
git clone https://github.com/BaasanthiReddyS/retina-digital-twin.git && cd retina-digital-twin
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Data (not included)

| Data | Where | Terms |
|---|---|---|
| OLIVES images and labels | [Zenodo 7105232](https://zenodo.org/records/7105232) (about 34 GB) | CC BY 4.0 |
| `OCT-DME.xlsx` (TREX-DME visit workbook) | place it in your labels folder. It was with the label files used by this project | same source as your labels |
| Duke DME segmentation set (Chiu et al. 2015) | downloaded automatically by Phase 1, or pass `--duke` | research and education only, no redistribution ([terms](https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm)) |

```
data/OLIVES/TREX_DME/TREX DME/{Monthly,TREX,GILA}/<study id>/V<n>/{OD,OS}/*.tif
data/labels/  Biomarker_Clinical_Data_Images.csv  Clinical_Data_Images.xlsx  OCT-DME.xlsx
```

Without `OCT-DME.xlsx`, visit weeks are only approximations and every visit is assumed to include an injection.

## Run

```bash
IO="--olives data/OLIVES --labels data/labels --work outputs"
python scripts/phase0_audit.py        $IO
python scripts/phase1_segmentation.py $IO          # GPU: about 8 min training + 95 min inference on a Tesla T4
python scripts/phase2_biomarkers.py   $IO
python scripts/phase3_train.py        $IO
python scripts/phase3b_evaluate.py    $IO          # slow: nested cross-validation
python scripts/phase4_simulate.py     $IO
```

Simulate a new volume (49 Spectralis B-scans): `python scripts/phase4_simulate.py $IO --scan-dir path/to/volume`.

`weights/twin_model.pt` is the trained dynamics model. Copy it into `outputs/` to skip Phase 3. The segmentation weights are about 98 MB and are not in the repository; Phase 1 recreates them.

Check the installation without any real data (CPU, fake images, meaningless numbers): `bash tools/smoke_test.sh`.

## Results

### Segmentation

Dice on two held-out Duke subjects: NFL 0.89, GCL+IPL 0.92, INL 0.82, OPL 0.81, ONL+IS 0.91, ISE+OS 0.91, RPE 0.88, fluid 0.59. Two subjects is a very small validation set.

Against OLIVES clinical labels: central subfield thickness (CST) r = 0.985, mean absolute error 14.4 µm, bias +12.6 µm (930 volumes). Intraretinal fluid AUROC 0.92 (only 3 of 112 labelled scans are negative), subretinal fluid AUROC 0.64.

![Segmentation on OLIVES](assets/segmentation_olives.png)

### Long-range forecast from the baseline scan

Nested cross-validation, 56 eyes / 47 patients. CST error in µm, 95% CI.

| Method | CST error | R² of CST change |
|---|---|---|
| Ridge regression | **59.1** [49.2, 68.9] | **0.50** |
| Neural ODE twin | 63.3 [50.9, 74.4] | 0.44 |
| Cohort mean change | 88.0 [72.6, 107.4] | -0.07 |
| Baseline carried forward | 142.6 [117.1, 172.1] | n/a |

**The twin does not beat ridge regression** (Holm-adjusted p = 0.08). It clearly beats the cohort mean and carrying the baseline forward. On the single held-out split (13 eyes): twin 74.2, ridge 65.5, cohort mean 93.7, carried forward 165.7.

![Error by horizon](assets/long_horizon_error.png)

### Next visit

| Method | CST error (µm) | SSIM | PSNR | LPIPS |
|---|---|---|---|---|
| Copy last visit | **24.3** | 0.394 | 18.08 | **0.275** |
| Twin | 34.2 | 0.388 | 17.71 | 0.283 |
| Twin blended with last scan | 24.6 | **0.395** | **18.12** | 0.277 |

Over one visit interval, copying the last scan is as good as or better than the model.

### After two follow-up visits

Blending the forecast with the newest scan gave CST error 50.3 µm, against 55.8 for the plain restarted twin and 56.5 for the last scan carried forward. The difference from the last scan is not significant, and on the demo eye the blend was much worse (136.7 vs 40.9).

### Demo eye

![Real and predicted B-scans at weeks 4, 26 and 50](assets/real_vs_twin_bscans.png)

![Predicted B-scans](assets/predicted_bscans.gif)

![Scenario curves](assets/scenario_curves.png)

On this eye the model removes fluid faster than really happened.

### Population trends

![Thickness change](assets/thickness_change_heatmap.png)

Swelling and fluid fall mostly in the first weeks of treatment, led by the inner nuclear layer. Aggregate tables are in [`results/`](results).

## Limitations

- **Treatment response, not natural history.** All eyes come from treatment trials. There are no untreated eyes, so the "untreated" curve is flat by construction and cannot be checked.
- **Alternative dosing is unvalidated.** An ablation that ignores dose timing does about as well (60.7 vs 63.3 µm), so the learned drug half-life (about 7.7 weeks) is not a pharmacological measurement.
- **Injections are assumed, not recorded.** The code marks an injection at every workbook visit, following the trial protocol for years 1 and 2.
- **Small, single-centre data.** 56 treated eyes, one scanner family.
- Hyperparameters were chosen on development folds that nested cross-validation later reuses, so those numbers are slightly optimistic.
- Layer boundaries on OLIVES have no manual ground truth.
- Predicted B-scans are warped versions of the baseline scan, not newly generated anatomy.

## Reproducibility

These scripts were converted from Kaggle notebooks.

| Checked | Result |
|---|---|
| Phase 2 statistics from the original feature table | same trajectory statistics to floating-point precision |
| Phase 3 held-out test on the original features | same numbers (twin 74.18, ridge 65.55 µm) |
| Phase 3 development cross-validation | differs by a few µm (twin 63.0 vs 59.3, ridge 60.4 vs 61.1). Fold assignment appears to depend on library versions |
| All six phases on synthetic data (`tools/smoke_test.sh`, CPU) | run to completion |
| Phases 0, 1, 3b, 4 on real OLIVES images | **not re-run** after conversion |

Differences from the notebooks:

- Kaggle paths are replaced by command-line arguments.
- The Phase 1 augmentation seed no longer depends on the clock.
- The visit-schedule step and study-eye filter in Phase 2 were restored; the archived notebook predated them.
- The archived Phase 4 notebook was truncated. Sections 5 to 9 of `phase4_simulate.py` were **reconstructed** from the library and the saved outputs, so they may not reproduce the original figures exactly.

## References

- Prabhushankar et al. [OLIVES Dataset](https://arxiv.org/abs/2209.11195). NeurIPS Datasets and Benchmarks, 2022.
- Chiu et al. [Kernel regression based segmentation of OCT images with DME](https://doi.org/10.1364/BOE.6.001172). Biomed. Opt. Express, 2015.
- TREX-DME trial, [NCT01934556](https://clinicaltrials.gov/study/NCT01934556).
- Feng et al. [Generative forecasting of longitudinal 3D-OCT under anti-VEGF therapy](https://doi.org/10.3390/diagnostics16203382). Diagnostics, 2026.

A longer background report is in [`docs/`](docs).

## License

Code: MIT. OLIVES-derived images in `assets/`: CC BY 4.0, credit Prabhushankar et al.
