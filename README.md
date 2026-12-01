# Multispectral-Classification
Multispectral Land Cover Classification of Wageningen using Sentinel-2 Images

## How to run

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python -m landcover.train --model rf_smote --mode region --indices
```

## Workflow

1. **Data loading and exploration.** Sentinel-2 scenes (12 bands, 18 May 2017) and S2GLC
   land cover labels are loaded for Arnhem, Renkum and Wageningen. Wageningen has no labels,
   so it is used only for the final prediction.
2. **Feature engineering.** The 12 bands are extended with NDVI, NDWI and NDBI, computed
   per scene before flattening each image into a pixel table.
3. **Class imbalance handling.** Class weighting (Random Forest) and a combined
   undersampling + SMOTE pipeline are compared.
4. **Validation.** Three schemes were tried: train on Arnhem / validate on Renkum
   (region), random stratified split, and random 5-fold CV.
5. **Modelling.** KNN (with scaling, optionally PCA) and Random Forest are compared on
   identical features and data.
6. **Evaluation.** Macro IoU (Jaccard), per-class IoU and a normalised confusion matrix.
   Predicted maps are compared with the ground truth visually.

## Results

Metric: macro IoU. Region validation (train Arnhem, validate Renkum) is the main
number, because it is the only scheme that tests generalisation to an unseen area,
which is what predicting Wageningen requires.

| Model | Imbalance handling | Features | Macro IoU (region) |
|---|---|---|---|
| Random Forest | class_weight="balanced" | 12 bands + 3 indices | 0.4768 |
| Random Forest | undersample + SMOTE | 12 bands + 3 indices | 0.4868 |
| KNN | ... | ... | ... |

## What helped and what did not

**Helped (slightly):**
- **SMOTE with undersampling** raised macro IoU from 0.477 to 0.487. The gain comes
  almost entirely from the rarest classes: Natural material surfaces (0.18 -> 0.28)
  and Peatbogs (0.04 -> 0.07). Other classes were flat or slightly worse
  (e.g. Marshes 0.30 -> 0.28). The difference is small and comes from a single run,
  so it may be within random variation.

**Did not help:**
- **Spectral indices (NDVI, NDWI, NDBI).** Random 5-fold CV gave 0.555 with 12 bands
  and 0.544 with the indices added, so no improvement. The indices are functions of
  bands the model already has, so they add little new information.
- **Peatbogs, Marshes and Moors/Heathland** stay weak (IoU about 0.07, 0.28 and 0.33).
  They likely overlap spectrally with Herbaceous vegetation, and resampling cannot
  fix that.

## Validation: why random k-fold is not used for model selection

Random k-fold and random splits scored much higher (about 0.54-0.61) than region
validation (about 0.47-0.49), with a very small spread across folds (±0.003).
Neighbouring pixels are nearly identical, so random splits put near-duplicates in
both training and validation (spatial autocorrelation leakage). These scores are
therefore optimistic and do not reflect performance on a new area. Region validation
is used for all model comparisons.

## Final prediction

The chosen model is trained on Arnhem + Renkum and used to predict Wageningen
(`outputs/wageningen_map_<model>.png`).


