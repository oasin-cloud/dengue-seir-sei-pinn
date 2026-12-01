# Epidemiologically Constrained SEIR–SEI PINN for Dengue Outbreak Reconstruction

Official PyTorch implementation reproducing all tables, Holm–Bonferroni statistical tests, and publication figures for:

> **Epidemiologically Constrained Physics-Informed Neural Networks with Scale-Normalized Host–Vector Residuals for Dengue Outbreak Reconstruction Under Contiguous Surveillance Blackouts**  
> Oasin, Mst. Shapla Khatun, Md. Aslam Hossain  
> Department of Mathematics, Pabna University of Science and Technology, Pabna, Bangladesh

## Data Preparation
Download the public DengAI benchmark files (`dengue_features_train.csv` and `dengue_labels_train.csv`) from [DrivenData DengAI](https://www.drivendata.org/competitions/44/dengai-predicting-disease-spread/) and place them inside `./data/` (or mount them under `/kaggle/input/` on Kaggle).

## Reproducing All Results & Figures
```bash
pip install -r requirements.txt
python dengue_pinn_v19.py
