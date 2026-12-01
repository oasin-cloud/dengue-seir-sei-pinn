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
```
Running on an NVIDIA Tesla T4 GPU (~44 minutes) executes the unified 1,000-epoch, 5-seed (`{42, 102, 202, 302, 402}`) evaluation with exact Huber loss (`delta = 5.0`) across San Juan and Iquitos and exports:
- `Fig1_V19_FullRecon_Reff.pdf`
- `Fig2_V19_Compartments_Profile.pdf`
- `Fig3_V19_Blackout_Zoom.pdf`
- `Fig4_V19_Ablation_Residuals.pdf`
