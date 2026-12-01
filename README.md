# Epidemiologically Constrained SEIR–SEI PINN for Dengue Outbreak Reconstruction

Official PyTorch implementation reproducing all tables, chronology audits, Holm–Bonferroni statistical tests, and publication figures for:

> **Epidemiologically Constrained Physics-Informed Neural Networks with Scale-Normalized Host–Vector Residuals for Dengue Outbreak Reconstruction Under Contiguous Surveillance Blackouts**  
> Oasin, Mst. Shapla Khatun, Md. Aslam Hossain  
> Department of Mathematics, Pabna University of Science and Technology, Pabna, Bangladesh

## Data Preparation & Chronological Ordering
Download the public DengAI benchmark files (`dengue_features_train.csv` and `dengue_labels_train.csv`) from [DrivenData DengAI](https://www.drivendata.org/competitions/44/dengai-predicting-disease-spread/) and place them inside `./data/` (or mount them under `/kaggle/input/` on Kaggle).

`dengue_pinn_v20.py` strictly sorts both city time series by parsed `week_start_date` (avoiding New Year week-52/53 calendar-year sorting inversions), verifies standard dataset spans (`1990-04-30` to `2008-04-22` for San Juan, $N=936$; `2000-07-01` to `2010-06-25` for Iquitos, $N=520$), retains one nominal reporting week per sequential row (`TIME_STEP_WEEKS = 1.0`, matching Eq. 16), and exports calendar spacing audits (`V20_date_gap_audit_sj.csv` and `V20_date_gap_audit_iq.csv`).

```bash
pip install -r requirements.txt
python dengue_pinn_v20.py
```
Running on an NVIDIA Tesla T4 GPU (~45 minutes) executes the unified 1,000-epoch, 5-seed (`{42, 102, 202, 302, 402}`) evaluation with exact Huber loss (`delta = 5.0`, `w_ode = 125.0`, `w_anc = 100.0`) across San Juan and Iquitos and exports:
- `Fig1_V20_FullRecon_Reff.pdf`
- `Fig2_V20_Compartments_Profile.pdf`
- `Fig3_V20_Blackout_Zoom.pdf`
- `Fig4_V20_Ablation_Residuals.pdf`
- `V20_date_gap_audit_sj.csv` & `V20_date_gap_audit_iq.csv`
