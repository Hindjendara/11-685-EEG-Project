# 11-685-Decoding Images from EEG: Category Classification and Caption Retrieval

Course project for **Introduction to Deep Learning (CMU 11-685)** by **Hind Jendara** and **Sophie Wang**.

We ask how much a single 0.5-second, 122-electrode EEG recording, taken while a person looks at a photograph,
reveals about that photograph. We study two tasks on 13 subjects of the
[ds005589](https://openneuro.org/datasets/ds005589/versions/1.0.1) dataset. Models are trained on recording
sessions 1–3, validated on session 4 and tested on session 5, so every result measures generalisation to a new
recording day.

- **Task 1:** classify the object category of the viewed image (20 classes, chance 5%).
- **Task 2A:** measure how well CLIP retrieves an image's caption from the image itself. This is the ceiling for Task 2B.
- **Task 2B:** map EEG into CLIP's text-embedding space and retrieve the caption of the viewed image from 4,046 candidates.

## Main results (test session)

**Task 1: category accuracy**

| Model | Parameters | Test accuracy |
|---|---|---|
| Fully connected baseline | 15.6M | 9.73% |
| CNN–Transformer, shared head | 135k | 9.37% |
| CNN–Transformer, per-subject heads | 151k | 7.65% |
| ... without weight decay | 151k | 7.79% |
| ... with augmentation | 151k | 7.29% |

The CNN–Transformer matches the baseline (McNemar p = 0.52) with over 100× fewer parameters. Per-subject heads
are significantly worse.

**Task 2A: CLIP ViT-B/32, image → caption:** the top-1 caption has the correct category for 96.7% of images,
and is the exact caption for 27.7%.

**Task 2B: EEG → caption** (class-aware MAP; chance is measured by shuffling the EEG embeddings)

| Configuration | Class-aware MAP | Chance | Gap [95% CI] |
|---|---|---|---|
| Frozen CLIP text encoder (baseline) | 0.095 | 0.079 | 0.016 [0.012, 0.020] |
| LoRA-adapted text encoder | 0.133 | 0.102 | 0.032 [0.025, 0.039] |
| Without contrastive loss | 0.074 | 0.067 | 0.008 [0.005, 0.010] |

All 11 configurations beat chance at the category level. Exact-caption retrieval stays at chance. Fine-tuning
the text encoder doubles the gap, but it does so mainly by collapsing each class's captions onto nearly one point
(within-class cosine similarity 0.985). The report explains this in detail.

## Repository layout

```
eeg_notebook.ipynb   all code: data loading, Task 1 (FC + CNN-Transformer), Task 2A, Task 2B
report/              final report (LaTeX, NeurIPS 2019 style)
  main.tex, references.bib, neurips_2019.sty
  make_figures.py    regenerates the report figures and extra statistics from the saved outputs
  figures/           figures used in the report
  data/              training curves parsed from the notebook logs
fc_results/          Task 1 FC baseline: test predictions, confusion matrix, per-subject accuracy
cnn_results/         Task 1 CNN-Transformer variants (subject, shared, no_wd, aug): same files
task2a_outputs/      Task 2A: cached CLIP embeddings, per-query and per-class metrics, plots
task2b_outputs/      Task 2B: one folder per experiment (config, training history, test/val metrics,
                     per-query / per-class / per-subject results, plots) plus all_results.csv
```

**Not included** because of GitHub's size limits: model checkpoints (`*.pth`, 484 MB), the Task 2B embedding
files (`*.npz`, 702 MB) and a local copy of CLIP (577 MB). Running the notebook regenerates all of them. CLIP
(`openai/clip-vit-base-patch32`) is downloaded from Hugging Face.

## How to run

1. **Data.** Get the course-provided `11785-gp-eeg.zip` (a subset of OpenNeuro ds005589). Unzip it next to the
   notebook and rename the `11785-gp-eeg` folder to `eeg_data`, so that `./eeg_data/ds005589` and
   `./eeg_data/captions.txt` exist. On Colab, put the zip in the root of your Google Drive and set
   `COLAB = True` in the notebook.
2. **Install.**
   ```
   pip install torch transformers bert-score huggingface_hub wandb==0.23.1 pillow torchsummary scikit-learn pandas matplotlib tqdm
   ```
3. **Log in.** The notebook asks for a Hugging Face token and a Weights & Biases login.
4. **Run the notebook top to bottom** on a GPU. The sections are: Task 1 FC baseline, Task 1 CNN–Transformer,
   Task 2A, and Task 2B (all 11 experiments run in one cell). Results are written to the folders listed above.
5. **Figures (optional).** `python report/make_figures.py` rebuilds the report figures. It needs the full
   outputs, including the `.npz` files, so run the notebook first.

To build the report, run `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main` in `report/`, or
upload `main.tex`, `references.bib`, `neurips_2019.sty` and `figures/` to Overleaf.

## Team

| Member | Contributions |
|---|---|
| Hind Jendara | Task 2A; Task 2B (jointly); report; presentation slides |
| Sophie Wang | Task 1; Task 2B (jointly); merged the notebooks and ran the experiments |
| Both | Reviewed and discussed results; edited the report; recorded the video |

The report was drafted with an AI assistant (Claude). Its role, how we verified its output and the errors we
corrected are described in the report's *AI use disclosure* section.

## Data citation

Xue et al., *A multi-subject and multi-session EEG dataset for modelling human visual object recognition*,
OpenNeuro ds005589 v1.0.1, doi:[10.18112/openneuro.ds005589.v1.0.1](https://doi.org/10.18112/openneuro.ds005589.v1.0.1).

## License

MIT (see `LICENSE`).
