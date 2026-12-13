# DSCI 552 — Final Project: Transfer Learning for Image Classification

**Olivia Liau** — @oliauusc — USC ID: 2625431606

Seven-class scene classifier (buildings, desert, forest, glacier, mountain, sea, street) built on
frozen ImageNet-pretrained backbones — **ResNet50**, **ResNet101** (stand-in for the handout's
"ResNet100"; no framework ships a ResNet100), **EfficientNetB0**, and **VGG16** — each paired with a
small trainable head (ReLU + batch normalization + 20% dropout + L2, softmax output) trained with
Adam and categorical cross-entropy under validation-based early stopping, per the assignment.

## Environment setup

Requires Python ≥ 3.10 (tested on 3.12, Apple Silicon / TensorFlow CPU).

```bash
python -m venv .venv && source .venv/bin/activate   # or: uv venv --python 3.12 .venv
python -m pip install -r requirements.txt
```

## Data

The Intel Image Classification dataset (16,034 training / 3,400 test JPEGs, 7 classes) is **not**
kept in version control. Place it at:

```
data/
├── seg_train/<class>/*.jpg     # buildings, desert, forest, glacier, mountain, sea, street
└── seg_test/<class>/*.jpg
```

e.g. download Kaggle's "Intel Image Classification" dataset (`puneet6060/intel-image-classification`)
and copy its `seg_train/` and `seg_test/` folders into `data/`. The notebook verifies the exact
expected counts (16,034 / 3,400) on startup.

## Run the notebook

From the repository root:

```bash
cd notebook
jupyter nbconvert --to notebook --execute --inplace Liau_Olivia_Final_Project.ipynb \
    --ExecutePreprocessor.timeout=10800
jupyter lab Liau_Olivia_Final_Project.ipynb      # or: jupyter notebook Liau_Olivia_Final_Project.ipynb
```

Or open the notebook in Jupyter and use **Kernel → Restart Kernel and Run All Cells**.

- The notebook must run from the `notebook/` directory — it reads the data via the relative path
  `../data` and runs to completion in a fresh kernel.
- **Memory:** the pipeline is RAM-lean (~2 GB peak, fits a 16 GB laptop): decoded images live on
  disk as NumPy memmaps, augmentation runs on the fly, and features are extracted in small
  batches with only one backbone resident at a time. First run decodes the corpus and extracts
  features for the four frozen backbones (~1–2 h on CPU; the extraction batch size auto-scales
  ×4 when a GPU is present, so the same notebook also runs well in Colab). Extracted features
  (`notebook/features/`) and best head weights (`notebook/checkpoints/`) are cached and
  git-ignored; later runs load the caches. Figures are written to `notebook/figures/`.

## Results

`notebook/Liau_Olivia_Final_Project.ipynb` is organized by handout part — 1(a) data, 1(b)i
validation split & labels, 1(b)ii resizing, 1(c)i transfer learning (frozen backbones), 1(c)ii
training-only augmentation, 1(c)iii head/optimizer/loss, 1(c)iv training & early stopping with
error-vs-epoch curves, 1(c)v precision/recall/AUC/F1 and model comparison.
`notebook/results_by_split.csv` holds the metrics table for all models and splits.
