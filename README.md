# Adverse-conditions Robustness Suite (ARS)

This repository holds the Adverse-conditions Robustness Suite (ARS), the benchmark described in the accompanying manuscript. ARS is based on the 281 validation clips of a source-scene split of the HWID12 dataset. Five degradation conditions (fog, rain, low light, motion blur and camera shake) at three severity levels give 4,215 perturbed instances, and each instance is generated from a seed derived from a deterministic SHA-256 hash. The repository also holds the scripts of the analyses and the stored predictions on which the tables and figures of the manuscript rest.

The reference implementation of the perturbations is the transform module `code/ars_transforms.py`. With the split lists, the seed derivation and the released fog maps, this module lets any group recreate the benchmark without access to the authors’ hardware. The integer seeds and the rain, low-light, motion-blur and shake versions are reproduced byte for byte on the CPU with the pinned library versions. Because the fog transmission maps are not reproduced in this way, they are released with their SHA-256 values. Classifier outputs on a GPU are reproducible only within numerical tolerance.

## Repository contents

| Folder | What it holds |
|---|---|
| `code/` | `ars_transforms.py`, the reference implementation of the perturbations with the severity table and the SHA-256 seed procedure, and `geo_control.py`, the geometric control |
| `splits/` | Clip lists of the validation partition (`val.txt`) and the calibration part (`cal1a.txt`) |
| `overlap/` | `test_overlap_list.csv`, the list of the first-version test clips, each marked by whether it was in the training data of the model used to initialize the first-version classifier (membership reconstructed by replaying the split procedure used to train that model) |
| `fog_maps/` | Fog transmission maps of the validation and calibration clips (`fog_maps_eval_0000.npz` to `fog_maps_eval_0025.npz`) with their SHA-256 values (`manifest.json`) |
| `analysis/` | Scripts of the analyses and figures reported in the manuscript (`analyze.py`, `ars_metrics.py`, `calibration.py`, `common.py`, `platform_record.py`, `ars_figures.py`, `g_match.py` and `make_figures.py`) |
| `predictions/` | Stored per-instance predictions, one file per classifier, seed and clip set (for example `hvt_seed1_val.npz`) |
| `figures/` | Vector PDF versions of Figs. 2 to 4 of the manuscript (`fig2_accuracy_per_cell.pdf`, `fig3_ece_vs_accuracy.pdf` and `fig4_reliability.pdf`) |

## Checking the files

The SHA-256 value and the size in bytes of every file in these folders are listed in `MANIFEST.csv`. Run either command below from the repository root. It reports each file as OK or FAILED.

Linux or macOS:

```sh
tail -n +2 MANIFEST.csv | awk -F, '{print $2"  "$1}' | shasum -a 256 -c -
```

Windows PowerShell:

```powershell
Import-Csv MANIFEST.csv | ForEach-Object { if ((Get-FileHash $_.repository_path -Algorithm SHA256).Hash -eq $_.sha256) { "OK      $($_.repository_path)" } else { "FAILED  $($_.repository_path)" } }
```

Git for Windows converts line endings at checkout by default, and this changes the bytes of the text files. To keep the published bytes, clone with `git clone -c core.autocrlf=false`.

## Dataset

HWID12 is publicly available at https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset. Its video files are not redistributed here, and readers should obtain them from the Kaggle page. HWID12 was proposed for highway incident detection from traffic surveillance videos in:

L. Kezebou, V. Oludare, K. Panetta, J. Intrilligator, and S. S. Agaian, “Highway accident detection and classification from live traffic surveillance cameras: A comprehensive dataset and video action recognition benchmarking,” in Proc. SPIE 12100, Multimodal Image Exploitation and Learning 2022, 2022, Art. no. 121000M. doi: 10.1117/12.2618943

## License

MIT (see LICENSE).
