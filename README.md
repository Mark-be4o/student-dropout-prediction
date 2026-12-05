# Student Dropout Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing-F7931E?logo=scikit-learn&logoColor=white)

Multi-class classification of student academic outcomes (**Dropout**, **Enrolled**, **Graduate**) with a Keras neural network, built on a leakage-safe preprocessing pipeline and class-weighted training.

## Highlights

- Full workflow in one notebook: data overview, EDA, preprocessing, model training and evaluation.
- `ColumnTransformer` (standard scaling plus one-hot encoding) fitted on the training split only.
- Imbalanced classes handled with balanced class weights and early stopping on validation loss.
- Per-class evaluation with a confusion matrix, not just overall accuracy.

## Dataset

A 480-student sample (`academic_success_sample.csv`, 37 columns: 36 features plus `Target`) with the schema of the UCI dataset [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697). The CSV is not included in this repo.

| Target class | Students in sample |
|---|---|
| Graduate | 274 |
| Dropout | 122 |
| Enrolled | 84 |

## Approach

1. **EDA:** correlation heatmap and feature-versus-target plots.
2. **Preprocessing:** standard scaling for numerical columns, one-hot encoding for categorical columns, label encoding for the target, stratified 80/20 train/test split.
3. **Model:** feed-forward network (128 → 64 → 32 → 3 softmax) with batch normalisation and dropout, Adam (learning rate 0.0005), balanced class weights, early stopping.
4. **Evaluation:** classification report and confusion matrix on the held-out test set.

## Results

Evaluated on the 96-student test set:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Dropout | 0.72 | 0.54 | 0.62 | 24 |
| Enrolled | 0.27 | 0.59 | 0.37 | 17 |
| Graduate | 0.85 | 0.64 | 0.73 | 55 |
| **Accuracy** | | | **0.60** | 96 |
| Macro average | 0.62 | 0.59 | 0.57 | 96 |

`Enrolled` is the hardest class: recall is decent but precision is low, mostly because 18 Graduate students are predicted as Enrolled. With only 96 test students, these figures are noisy and should be read as indicative.

## Project structure

```
student-dropout-prediction/
├── student_outcomes_classification.ipynb
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Mark-be4o/student-dropout-prediction.git
cd student-dropout-prediction
pip install -r requirements.txt
jupyter notebook
```

Place `academic_success_sample.csv` next to the notebook (in Google Colab the notebook opens an upload dialog instead), then run all cells.

## Next steps

- Benchmark against XGBoost, Random Forest and Logistic Regression. On a dataset this small they may match the neural network.
- Use the full UCI dataset (4,424 students) for more stable estimates, and cross-validation instead of a single split.
- Tune the architecture and thresholds to improve `Enrolled` precision.

## License

MIT, see [LICENSE](LICENSE).

## Author

Mark Ayman · [GitHub](https://github.com/Mark-be4o)
