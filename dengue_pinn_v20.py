import os, math, time, platform, warnings
import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore')
SEEDS_5 = [42, 102, 202, 302, 402]
SEEDS_3 = [42, 102, 202]
EPOCHS = 1000
TIME_STEP_WEEKS = 1.0  # Nominal reporting week per chronological row (Eq. 16)
W_ODE_DEF = 125.0      # Exact Huber(delta=5.0) equivalent of SmoothL1(beta=5.0) with w_ode=25
W_ANC_DEF = 100.0      # Exact Huber(delta=5.0) equivalent of SmoothL1(beta=5.0) with w_anc=20
BETA_MIN_DEF = 0.25
BETA_SPAN_DEF = 0.70
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
t0 = time.time()

print("=== [V20 HARDWARE & SOFTWARE ENVIRONMENT] ===")
print(f"Python: {platform.python_version()} | PyTorch: {torch.__version__} | NumPy: {np.__version__} | SciPy: {scipy.__version__} | Sklearn: {sklearn.__version__}")
print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
print(f"Unified Config: EPOCHS={EPOCHS} | TIME_STEP_WEEKS={TIME_STEP_WEEKS} | True Huber(delta=5.0) | w_ode={W_ODE_DEF} | w_anc={W_ANC_DEF} | beta=[{BETA_MIN_DEF}, {BETA_MIN_DEF+BETA_SPAN_DEF:.2f}]")

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 10, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
    'axes.labelsize': 9.5, 'legend.fontsize': 7.4, 'figure.dpi': 300,
    'savefig.dpi': 300, 'axes.spines.top': False, 'axes.spines.right': False
})

search_roots = ['./data', '.', '/kaggle/input']
csv_paths = {}
for root_dir in search_roots:
    if os.path.exists(root_dir):
        for r, _, fs in os.walk(root_dir):
            for f in fs:
                if f.endswith('.csv') and f not in csv_paths:
                    csv_paths[f] = os.path.join(r, f)

OUT_DIR = '/kaggle/working' if os.path.exists('/kaggle/working') else './figures'
os.makedirs(OUT_DIR, exist_ok=True)

def parse_week_start_date(values):
    raw = values.astype(str).str.strip()
    iso_mask = raw.str.fullmatch(r"\d{4}-\d{2}-\d{2}")
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(raw.loc[iso_mask], format="%Y-%m-%d", errors="coerce")
    if (~iso_mask).any():
        parsed.loc[~iso_mask] = pd.to_datetime(raw.loc[~iso_mask], dayfirst=True, errors="coerce")
    if parsed.isna().any():
        bad = raw.loc[parsed.isna()].head(10).tolist()
        raise ValueError(f"Could not parse week_start_date values: {bad}")
    return parsed

# ==============================================================================
# 1. CHRONOLOGICAL DATA LOADING & RAW PEAK / DATE VERIFICATION
# ==============================================================================
def load_city(city='sj', pop_Nh=2.3e6):
    features = pd.read_csv(csv_paths['dengue_features_train.csv'])
    labels = pd.read_csv(csv_paths['dengue_labels_train.csv'])
    df = pd.merge(features, labels, on=['city', 'year', 'weekofyear'], how='inner', validate='one_to_one')

    df_c = df.loc[df['city'].eq(city)].copy()
    df_c['_date_sort'] = parse_week_start_date(df_c['week_start_date'])
    df_c = df_c.sort_values('_date_sort', kind='mergesort').reset_index(drop=True)

    if df_c['_date_sort'].duplicated().any():
        dup = df_c.loc[df_c['_date_sort'].duplicated(keep=False), ['year', 'weekofyear', 'week_start_date']]
        raise ValueError(f"Duplicate week_start_date values for city={city}:\n{dup.to_string(index=False)}")
    if not df_c['_date_sort'].is_monotonic_increasing:
        raise ValueError(f"Chronological sorting failed for city={city}.")

    expected = {
        'sj': (936, '1990-04-30', '2008-04-22'),
        'iq': (520, '2000-07-01', '2010-06-25'),
    }
    if city not in expected:
        raise ValueError(f"Unexpected city code: {city}")
    expected_n, expected_start, expected_end = expected[city]
    actual_start = df_c['_date_sort'].iloc[0].strftime('%Y-%m-%d')
    actual_end = df_c['_date_sort'].iloc[-1].strftime('%Y-%m-%d')
    if len(df_c) != expected_n or (actual_start, actual_end) != (expected_start, expected_end):
        raise ValueError(f"{city}: expected ({expected_n}, {expected_start}..{expected_end}), got ({len(df_c)}, {actual_start}..{actual_end})")

    date_gap_days = df_c['_date_sort'].diff().dt.days
    gap_audit = pd.DataFrame({
        'city': city,
        'sorted_index': np.arange(len(df_c)),
        'date': df_c['_date_sort'].dt.strftime('%Y-%m-%d'),
        'year': df_c['year'].to_numpy(),
        'weekofyear': df_c['weekofyear'].to_numpy(),
        'days_since_previous': date_gap_days.to_numpy(),
        'total_cases': df_c['total_cases'].to_numpy(),
    })
    gap_audit.to_csv(os.path.join(OUT_DIR, f'V20_date_gap_audit_{city}.csv'), index=False)
    gap_counts = date_gap_days.dropna().value_counts().sort_index().to_dict()
    print(f"[V20 CHRONOLOGY] {city.upper()}: N={len(df_c)}, {actual_start}..{actual_end}, calendar gaps (days)={gap_counts}")

    df_c['week_start_date'] = df_c['_date_sort'].dt.strftime('%Y-%m-%d')
    met_cols = ['reanalysis_air_temp_k', 'reanalysis_relative_humidity_percent', 'precipitation_amt_mm']
    df_c[met_cols] = df_c[met_cols].ffill()
    if df_c[met_cols].isna().any().any():
        missing_cols = df_c[met_cols].columns[df_c[met_cols].isna().any()].tolist()
        raise ValueError(f"{city}: leading meteorological values missing after causal ffill: {missing_cols}")

    df_c['temp_c'] = df_c['reanalysis_air_temp_k'] - 273.15
    df_c['rh_norm'] = np.clip(df_c['reanalysis_relative_humidity_percent'] / 100.0, 0.0, 1.0)
    df_c['rain_lag2w'] = df_c['precipitation_amt_mm'].shift(2).fillna(df_c['precipitation_amt_mm'].iloc[0])

    raw_cases = df_c['total_cases'].values.astype(np.float64)
    n = len(raw_cases)
    T_max = float((n - 1) * TIME_STEP_WEEKS)
    t_obs = (np.arange(n, dtype=np.float32) * TIME_STEP_WEEKS) / T_max
    sc = StandardScaler()
    w_norm = sc.fit_transform(df_c[['temp_c', 'rh_norm', 'rain_lag2w']].values).astype(np.float32)
    t_col = np.linspace(0.0, 1.0, 2500, dtype=np.float32)
    w_col = np.column_stack([np.interp(t_col, t_obs, w_norm[:, i]) for i in range(3)]).astype(np.float32)

    pk1 = int(np.argmax(raw_cases))
    cand_sec = raw_cases.copy(); cand_sec[:60] = -1.0; cand_sec[-20:] = -1.0
    cand_sec[max(0, pk1 - 52):min(n, pk1 + 53)] = -1.0
    pk2 = int(np.argmax(cand_sec))

    return {
        'city': city, 'df': df_c, 'pop_Nh': pop_Nh, 'raw_cases': raw_cases, 'T_max': T_max, 'scaler': sc,
        'pk1': pk1, 'pk2': pk2, 'w_norm_np': w_norm, 't_obs_np': t_obs,
        't_obs': torch.tensor(t_obs, device=device).unsqueeze(1), 'w_obs': torch.tensor(w_norm, device=device),
        'T_obs': torch.tensor(df_c['temp_c'].values.astype(np.float32), device=device).unsqueeze(1),
        'H_obs': torch.tensor(df_c['rh_norm'].values.astype(np.float32), device=device).unsqueeze(1),
        'R_obs': torch.tensor(df_c['rain_lag2w'].values.astype(np.float32), device=device).unsqueeze(1),
        't_col': torch.tensor(t_col, device=device).unsqueeze(1), 'w_col': torch.tensor(w_col, device=device),
        'T_col': torch.tensor(np.interp(t_col, t_obs, df_c['temp_c'].values).astype(np.float32), device=device).unsqueeze(1),
        'H_col': torch.tensor(np.interp(t_col, t_obs, df_c['rh_norm'].values).astype(np.float32), device=device).unsqueeze(1),
        'R_col': torch.tensor(np.interp(t_col, t_obs, df_c['rain_lag2w'].values).astype(np.float32), device=device).unsqueeze(1),
    }

sj = load_city('sj', 2.3e6)
iq = load_city('iq', 4.5e5)

def bionomic(T, H, R, cb=0.0028, alpha_R=0.35, R_scale=50.0):
    Tv = torch.clamp(T, 12.0, 40.0)
    b = cb * Tv * (Tv - 12.0) * torch.sqrt(torch.clamp(40.0 - Tv, min=0.01)) * (0.70 + 0.60 * torch.clamp(H, 0.0, 1.0))
    mu_v = 0.35 + 0.005 * (Tv - 26.0) ** 2
    sig_v = 0.65 + 0.045 * torch.clamp(Tv - 18.0, min=0.0)
    lam_v = mu_v * (1.0 + alpha_R * torch.tanh(torch.clamp(R, min=0.0) / R_scale))
    return b, mu_v, sig_v, lam_v

def smape(y, p):
    return float(100.0 * np.mean(2.0 * np.abs(y - p) / (np.abs(y) + np.abs(p) + 1e-8)))

def peak_err(y, p):
    return int(abs(int(np.argmax(y)) - int(np.argmax(p))))

print("\n=== [DATA & BIONOMIC AUDIT] ===")
for name, cd in [('San Juan (SJ)', sj), ('Iquitos (IQ)', iq)]:
    df_c = cd['df']; pk1, pk2 = cd['pk1'], cd['pk2']
    with torch.no_grad():
        b_v, muv_v, _, lamv_v = bionomic(cd['T_obs'], cd['H_obs'], cd['R_obs'])
        nv_star = (lamv_v / muv_v).cpu().numpy().flatten()
        b_np = b_v.cpu().numpy().flatten()
    print(f"{name}: N={len(df_c)} | Span: {df_c.loc[0,'week_start_date']}..{df_c.loc[len(df_c)-1,'week_start_date']} | "
          f"Biting=[{b_np.min():.2f}, {b_np.max():.2f}] (mean {b_np.mean():.2f}) | Mean Nv*={nv_star.mean():.4f}")
    print(f"  Primary Peak (idx={pk1}): {df_c.loc[pk1,'year']} W{df_c.loc[pk1,'weekofyear']} ({df_c.loc[pk1,'week_start_date']}), cases={int(cd['raw_cases'][pk1])}")
    print(f"  Second. Peak (idx={pk2}): {df_c.loc[pk2,'year']} W{df_c.loc[pk2,'weekofyear']} ({df_c.loc[pk2,'week_start_date']}), cases={int(cd['raw_cases'][pk2])}")

# ==============================================================================
# 2. CLASSICAL STATIC ODE SEIR BASELINE (TRUE HUBER LOSS, DELTA=5.0)
# ==============================================================================
def fit_static_seir(cd):
    y = cd['raw_cases']; n = len(y); Nh = cd['pop_Nh']
    mu_h, sig_h, gam_h = 1.0 / 3640.0, 7.0 / 5.5, 1.0
    def sim(params):
        beta = np.exp(params[0]); rho = 1.0 / (1.0 + np.exp(-params[1]))
        e0 = np.exp(params[2]); i0 = np.exp(params[3])
        s, e, i, r = max(1.0 - e0 - i0, 1e-4), e0, i0, 0.0
        dt = TIME_STEP_WEEKS / 4.0
        rates = np.zeros(n)
        for wk in range(n):
            rates[wk] = sig_h * e
            for _ in range(4):
                ds = mu_h - beta * s * i - mu_h * s
                de = beta * s * i - (sig_h + mu_h) * e
                di = sig_h * e - (gam_h + mu_h) * i
                dr = gam_h * i - mu_h * r
                s = max(s + dt*ds, 0.0); e = max(e + dt*de, 0.0)
                i = max(i + dt*di, 0.0); r = max(r + dt*dr, 0.0)
                tot = s + e + i + r
                if tot > 0: s /= tot; e /= tot; i /= tot; r /= tot
        inc = np.concatenate([[rates[0]], 0.5 * (rates[:-1] + rates[1:])]) * TIME_STEP_WEEKS
        return rho * Nh * inc
    def obj(params):
        err = np.abs(sim(params) - y)
        return float(np.mean(np.where(err <= 5.0, 0.5*err**2, 5.0*(err - 2.5))))
    res = minimize(obj, x0=[0.15, -1.5, -9.0, -9.0], method='Nelder-Mead', options={'maxiter': 250})
    return sim(res.x)

pred_static = fit_static_seir(sj)
print(f"\n[Static ODE SEIR Baseline (SJ)] MAE={mean_absolute_error(sj['raw_cases'], pred_static):.2f} | "
      f"sMAPE={smape(sj['raw_cases'], pred_static):.2f}% | PeakErr={peak_err(sj['raw_cases'], pred_static)} wks")

# ==============================================================================
# 3. NEURAL ARCHITECTURES: TRUE HUBER LOSS (F.huber_loss, delta=5.0)
# ==============================================================================
class FourierEmbedding(nn.Module):
    def __init__(self, sigma_B=8.0):
        super().__init__()
        self.register_buffer('B', torch.randn(1, 32) * sigma_B)
    def forward(self, t):
        proj = 2.0 * math.pi * (t @ self.B)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

class DirectFourierNN(nn.Module):
    def __init__(self, y_scale=30.0, sigma_B=8.0):
        super().__init__()
        self.y_scale = float(y_scale)
        self.fourier = FourierEmbedding(sigma_B)
        self.net = nn.Sequential(
            nn.Linear(67, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1)
        )
    def forward(self, t, w):
        return self.y_scale * F.softplus(self.net(torch.cat([self.fourier(t), w], dim=-1)))

def fit_direct_fourier(cd, mask, epochs=EPOCHS, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    y_scale = max(float(np.mean(cd['raw_cases'][mask])), 1.0)
    m = DirectFourierNN(y_scale=y_scale).to(device)
    y_raw_t = torch.tensor(cd['raw_cases'].astype(np.float32), device=device).unsqueeze(1)
    mask_t = torch.tensor(mask, dtype=torch.bool, device=device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.huber_loss(m(cd['t_obs'], cd['w_obs'])[mask_t], y_raw_t[mask_t], delta=5.0)
        loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return m(cd['t_obs'], cd['w_obs']).cpu().numpy().flatten()

class V20PINN(nn.Module):
    def __init__(self, use_fourier=True, use_vector=True, time_varying_beta=True,
                 learn_rho=True, alpha_R=0.35, beta_min=BETA_MIN_DEF, beta_span=BETA_SPAN_DEF):
        super().__init__()
        self.use_fourier, self.use_vector = use_fourier, use_vector
        self.time_varying_beta, self.learn_rho = time_varying_beta, learn_rho
        self.K_v = 1.0 + alpha_R
        self.beta_min, self.beta_span = beta_min, beta_span
        in_dim = 67 if use_fourier else 4
        if use_fourier:
            self.fourier = FourierEmbedding(8.0)
        self.trunk = nn.Sequential(nn.Linear(in_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.h_head, self.v_head, self.beta_head = nn.Linear(128, 4), nn.Linear(128, 4), nn.Linear(128, 2)
        with torch.no_grad():
            self.h_head.bias.copy_(torch.tensor([2.5, -5.0, -5.0, 0.5]))
            self.v_head.bias.copy_(torch.tensor([3.0, -4.5, -4.5, -1.0]))
        self.static_beta = nn.Parameter(torch.tensor([0.0, 0.0]))
        self.logit_rho = nn.Parameter(torch.tensor([-1.5])) if learn_rho else nn.Parameter(torch.tensor([10.0]), requires_grad=False)

    def forward(self, t, w):
        tf = self.fourier(t) if self.use_fourier else t
        h = self.trunk(torch.cat([tf, w], dim=-1))
        uh = F.softmax(self.h_head(h), dim=-1)
        uv = self.K_v * F.softmax(self.v_head(h), dim=-1)[:, :3]
        betas = (self.beta_min + self.beta_span * torch.sigmoid(self.beta_head(h))) if self.time_varying_beta else (self.beta_min + self.beta_span * torch.sigmoid(self.static_beta)).unsqueeze(0).expand(t.shape[0], -1)
        return uh, uv, betas, torch.sigmoid(self.logit_rho)

def get_scales(K_v=1.35, normalized=True):
    return [1.0, 0.01, 0.01, 1.0, K_v, 0.01, 0.01] if normalized else [1.0] * 7

def fit_v20(cd, mask, epochs=EPOCHS, seed=42, obs_mode='symptomatic', normalized_ode=True,
            w_ode=W_ODE_DEF, w_anc=W_ANC_DEF, sh_min=0.75, sv_min=0.80, cb=0.0028, alpha_R=0.35, R_scale=50.0,
            fixed_rho=None, **kwargs):
    torch.manual_seed(seed); np.random.seed(seed)
    m = V20PINN(alpha_R=alpha_R, **kwargs).to(device)
    K_v = 1.0 + alpha_R
    if fixed_rho is not None:
        with torch.no_grad():
            m.logit_rho.fill_(math.log(fixed_rho / (1.0 - fixed_rho)))
            m.logit_rho.requires_grad_(False)
    y_raw_t = torch.tensor(cd['raw_cases'].astype(np.float32), device=device).unsqueeze(1)
    mask_t = torch.tensor(mask, dtype=torch.bool, device=device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    mu_h, sig_h, gam_h = 1.0 / 3640.0, 7.0 / 5.5, 1.0
    scales = get_scales(K_v, normalized=normalized_ode)
    dt_wk = TIME_STEP_WEEKS

    for _ in range(epochs):
        opt.zero_grad()
        uh, uv, betas, rho = m(cd['t_obs'], cd['w_obs'])
        b, _, _, _ = bionomic(cd['T_obs'], cd['H_obs'], cd['R_obs'], cb, alpha_R, R_scale)
        if obs_mode == 'symptomatic':
            rate = sig_h * uh[:, 1:2]
        else:
            rate = (b * betas[:, 0:1] * uh[:, 0:1] * uv[:, 2:3]) if m.use_vector else (b * betas[:, 0:1] * uh[:, 0:1] * uh[:, 2:3])

        inc = torch.cat([rate[:1], 0.5 * (rate[:-1] + rate[1:])], dim=0) * dt_wk
        l_obs = F.huber_loss((rho * cd['pop_Nh'] * inc)[mask_t], y_raw_t[mask_t], delta=5.0)
        l_anc = F.relu(sh_min - uh[:, 0]).mean() + (F.relu(sv_min * K_v - uv[:, 0]).mean() if m.use_vector else 0.0)

        if w_ode > 0.0:
            tr = cd['t_col'].clone().detach().requires_grad_(True)
            uhc, uvc, bc, _ = m(tr, cd['w_col'])
            bc_r, muv, sigv, lamv = bionomic(cd['T_col'], cd['H_col'], cd['R_col'], cb, alpha_R, R_scale)
            dt = lambda y: torch.autograd.grad(y, tr, torch.ones_like(y), create_graph=True)[0] / cd['T_max']
            if m.use_vector:
                lhc = bc_r * bc[:, 0:1] * uhc[:, 0:1] * uvc[:, 2:3]
                rl = [
                    dt(uhc[:,0:1])-(mu_h-lhc-mu_h*uhc[:,0:1]),
                    dt(uhc[:,1:2])-(lhc-(sig_h+mu_h)*uhc[:,1:2]),
                    dt(uhc[:,2:3])-(sig_h*uhc[:,1:2]-(gam_h+mu_h)*uhc[:,2:3]),
                    dt(uhc[:,3:4])-(gam_h*uhc[:,2:3]-mu_h*uhc[:,3:4]),
                    dt(uvc[:,0:1])-(lamv-bc_r*bc[:,1:2]*uvc[:,0:1]*uhc[:,2:3]-muv*uvc[:,0:1]),
                    dt(uvc[:,1:2])-(bc_r*bc[:,1:2]*uvc[:,0:1]*uhc[:,2:3]-(sigv+muv)*uvc[:,1:2]),
                    dt(uvc[:,2:3])-(sigv*uvc[:,1:2]-muv*uvc[:,2:3]),
                ]
            else:
                lhc = bc_r * bc[:, 0:1] * uhc[:, 0:1] * uhc[:, 2:3]
                rl = [
                    dt(uhc[:,0:1])-(mu_h-lhc-mu_h*uhc[:,0:1]),
                    dt(uhc[:,1:2])-(lhc-(sig_h+mu_h)*uhc[:,1:2]),
                    dt(uhc[:,2:3])-(sig_h*uhc[:,1:2]-(gam_h+mu_h)*uhc[:,2:3]),
                    dt(uhc[:,3:4])-(gam_h*uhc[:,2:3]-mu_h*uhc[:,3:4]),
                ]
            l_ode = sum((r / scales[i]).pow(2).mean() for i, r in enumerate(rl)) / len(rl)
        else:
            l_ode = torch.tensor(0.0, device=device)

        loss = l_obs + w_ode * l_ode + w_anc * l_anc
        loss.backward(); opt.step(); sched.step()

    with torch.no_grad():
        uh, uv, betas, rho = m(cd['t_obs'], cd['w_obs'])
        b, muv, sigv, lamv = bionomic(cd['T_obs'], cd['H_obs'], cd['R_obs'], cb, alpha_R, R_scale)
        if obs_mode == 'symptomatic':
            rate = sig_h * uh[:, 1:2]
        else:
            rate = (b * betas[:, 0:1] * uh[:, 0:1] * uv[:, 2:3]) if m.use_vector else (b * betas[:, 0:1] * uh[:, 0:1] * uh[:, 2:3])
        pred = (rho * cd['pop_Nh'] * torch.cat([rate[:1], 0.5 * (rate[:-1] + rate[1:])], dim=0) * dt_wk).cpu().numpy().flatten()
        Nv_star = lamv / muv
        R0_dfe = torch.sqrt((b.pow(2) * betas[:,0:1] * betas[:,1:2] * sig_h * sigv * Nv_star) /
                            (muv * (sig_h + mu_h) * (gam_h + mu_h) * (sigv + muv))).cpu().numpy().flatten()
        Reff_dfe = R0_dfe * np.sqrt((uh[:, 0].cpu().numpy() * uv[:, 0].cpu().numpy()) / Nv_star.cpu().numpy().flatten())
    return m, pred, uh.cpu().numpy(), uv.cpu().numpy(), float(rho.item()), R0_dfe, Reff_dfe, (float(l_obs.item()), float(l_ode.item()), float(l_anc.item()), float(loss.item()))

def eval_dense_residuals(model, cd):
    t_d = np.linspace(0.0, 1.0, 10000, dtype=np.float32)
    td_t = torch.tensor(t_d, device=device).unsqueeze(1).requires_grad_(True)
    wd_t = torch.tensor(np.column_stack([np.interp(t_d, cd['t_obs_np'], cd['w_norm_np'][:, i]) for i in range(3)]).astype(np.float32), device=device)
    Td_t = torch.tensor(np.interp(t_d, cd['t_obs_np'], cd['T_obs'].cpu().numpy().flatten()).astype(np.float32), device=device).unsqueeze(1)
    Hd_t = torch.tensor(np.interp(t_d, cd['t_obs_np'], cd['H_obs'].cpu().numpy().flatten()).astype(np.float32), device=device).unsqueeze(1)
    Rd_t = torch.tensor(np.interp(t_d, cd['t_obs_np'], cd['R_obs'].cpu().numpy().flatten()).astype(np.float32), device=device).unsqueeze(1)
    uhd, uvd, bd, _ = model(td_t, wd_t)
    b_d, muv_d, sigv_d, lamv_d = bionomic(Td_t, Hd_t, Rd_t)
    lhd = b_d * bd[:, 0:1] * uhd[:, 0:1] * uvd[:, 2:3]
    dt_d = lambda y: torch.autograd.grad(y, td_t, torch.ones_like(y), create_graph=True)[0] / cd['T_max']
    mu_h, sig_h, gam_h = 1.0/3640.0, 7.0/5.5, 1.0
    rl = [
        dt_d(uhd[:,0:1])-(mu_h-lhd-mu_h*uhd[:,0:1]), dt_d(uhd[:,1:2])-(lhd-(sig_h+mu_h)*uhd[:,1:2]),
        dt_d(uhd[:,2:3])-(sig_h*uhd[:,1:2]-(gam_h+mu_h)*uhd[:,2:3]), dt_d(uhd[:,3:4])-(gam_h*uhd[:,2:3]-mu_h*uhd[:,3:4]),
        dt_d(uvd[:,0:1])-(lamv_d-b_d*bd[:,1:2]*uvd[:,0:1]*uhd[:,2:3]-muv_d*uvd[:,0:1]),
        dt_d(uvd[:,1:2])-(b_d*bd[:,1:2]*uvd[:,0:1]*uhd[:,2:3]-(sigv_d+muv_d)*uvd[:,1:2]),
        dt_d(uvd[:,2:3])-(sigv_d*uvd[:,1:2]-muv_d*uvd[:,2:3])
    ]
    scales = get_scales(1.35, normalized=True)
    raw_rmse, norm_rmse, norm_mse = [], [], []
    for i, r in enumerate(rl):
        rm = math.sqrt(float(r.pow(2).mean().item()))
        nm = rm / scales[i]
        raw_rmse.append(rm); norm_rmse.append(nm); norm_mse.append(nm**2)
    simplex_err = float(torch.max(torch.abs(uhd.sum(dim=1) - 1.0)).item())
    max_nv = float(torch.max(uvd.sum(dim=1)).item())
    return raw_rmse, norm_rmse, [100.0 * v / sum(norm_mse) for v in norm_mse], simplex_err, max_nv

# ==============================================================================
# 4. FULL-SERIES 5-SEED EVALUATION & FIGURE 1
# ==============================================================================
n_sj = len(sj['raw_cases']); full_mask = np.ones(n_sj, dtype=bool)
print(f"\n[{time.time()-t0:.1f}s] Step 1/5: Running 5-Seed Full-Series Reconstruction (EPOCHS={EPOCHS})...")
f_preds, f_rhos, f_R0s, f_Reffs, f_maes, f_smapes, f_pks = [], [], [], [], [], [], []
m_full_42, uh_42, uv_42, loss_42 = None, None, None, None

for s in SEEDS_5:
    m_s, pr_s, uh_s, uv_s, rh_s, r0_s, ref_s, lc_s = fit_v20(sj, full_mask, epochs=EPOCHS, seed=s)
    f_preds.append(pr_s); f_rhos.append(rh_s); f_R0s.append(r0_s); f_Reffs.append(ref_s)
    f_maes.append(mean_absolute_error(sj['raw_cases'], pr_s))
    f_smapes.append(smape(sj['raw_cases'], pr_s))
    f_pks.append(peak_err(sj['raw_cases'], pr_s))
    if s == 42:
        m_full_42, uh_42, uv_42, loss_42 = m_s, uh_s, uv_s, lc_s

m_unw_42, pr_unw, _, _, _, _, _, _ = fit_v20(sj, full_mask, epochs=EPOCHS, seed=42, normalized_ode=False)
_, pr_inf, _, _, _, _, _, _ = fit_v20(sj, full_mask, epochs=EPOCHS, seed=42, obs_mode='infection')
pr_direct_full = fit_direct_fourier(sj, full_mask, epochs=EPOCHS, seed=42)

r0_arr, reff_arr = np.array(f_R0s), np.array(f_Reffs)
raw_n, norm_n, frac_n, simp_err, max_nv = eval_dense_residuals(m_full_42, sj)
raw_u, norm_u, frac_u, _, _ = eval_dense_residuals(m_unw_42, sj)

print("\n=== [TABLE 1: FULL-SERIES 5-SEED RESULTS (SAN JUAN, 1000 EPOCHS)] ===")
print(f"5-Seed Full PINN  : MAE={np.mean(f_maes):.2f} +/- {np.std(f_maes):.2f} (Seed 42: {f_maes[0]:.2f}) | sMAPE={np.mean(f_smapes):.2f}% | PeakErr={np.mean(f_pks):.1f} wks (Seed42={f_pks[0]})")
print(f"5-Seed rho        : {np.mean(f_rhos):.4f} +/- {np.std(f_rhos):.4f} (Seed 42: {f_rhos[0]:.4f})")
print(f"5-Seed Mean R0(t) : {np.mean(r0_arr):.2f} +/- {np.std(np.mean(r0_arr, axis=1)):.2f} | Mean Peak: {np.mean(np.max(r0_arr, axis=1)):.2f} | Min-Max Range: [{np.min(r0_arr):.2f}, {np.max(r0_arr):.2f}]")
print(f"5-Seed Mean Reff  : {np.mean(reff_arr):.2f} +/- {np.std(np.mean(reff_arr, axis=1)):.2f} | Mean Peak: {np.mean(np.max(reff_arr, axis=1)):.2f} | Min-Max Range: [{np.min(reff_arr):.2f}, {np.max(reff_arr):.2f}]")
print(f"Invariance Check  : Max Simplex Err={simp_err:.2e} | Max Vector Sum Nv={max_nv:.4f} (<= 1.35)")
print(f"Seed-42 Loss Comps: L_obs={loss_42[0]:.4f}, L_ODE_norm={loss_42[1]:.4e}, L_anc={loss_42[2]:.4e}, L_total={loss_42[3]:.4f}")
print(f"Direct Fourier NN : MAE={mean_absolute_error(sj['raw_cases'], pr_direct_full):.2f} | sMAPE={smape(sj['raw_cases'], pr_direct_full):.2f}% | PeakErr={peak_err(sj['raw_cases'], pr_direct_full)}")
print(f"Unweighted PINN   : MAE={mean_absolute_error(sj['raw_cases'], pr_unw):.2f} | sMAPE={smape(sj['raw_cases'], pr_unw):.2f}% | PeakErr={peak_err(sj['raw_cases'], pr_unw)}")
print(f"Infection PINN    : MAE={mean_absolute_error(sj['raw_cases'], pr_inf):.2f} | sMAPE={smape(sj['raw_cases'], pr_inf):.2f}% | PeakErr={peak_err(sj['raw_cases'], pr_inf)}")

print("\n=== [TABLE 2: DENSE-GRID (N=10,000) RESIDUAL AUDIT] ===")
for cname, ru, nu, fu, rn, nn_v, fn in zip(['s_h','e_h','i_h','r_h','s_v','e_v','i_v'], raw_u, norm_u, frac_u, raw_n, norm_n, frac_n):
    print(f"  {cname:3s} | Unweighted: RawRMSE={ru:.2e}, NormRMSE={nu:.2e} ({fu:5.1f}%) | Scale-Norm: RawRMSE={rn:.2e}, NormRMSE={nn_v:.2e} ({fn:5.1f}%) | Red={nu/nn_v:.1f}x")

weeks = np.arange(n_sj)
pred_mean, pred_lo, pred_hi = np.mean(f_preds, axis=0), np.min(f_preds, axis=0), np.max(f_preds, axis=0)
r0_mean = np.mean(r0_arr, axis=0)
reff_mean, reff_lo, reff_hi = np.mean(reff_arr, axis=0), np.min(reff_arr, axis=0), np.max(reff_arr, axis=0)

fig, axes = plt.subplots(2, 1, figsize=(11.2, 6.4), sharex=True)
axes[0].plot(weeks, sj['raw_cases'], color='#64748b', alpha=0.55, lw=1.0, label='Observed Weekly Reported Cases')
axes[0].plot(weeks, pred_mean, color='#dc2626', lw=1.5, label=f"Symptomatic-Onset PINN (5-Seed MAE = {np.mean(f_maes):.2f} $\\pm$ {np.std(f_maes):.2f})")
axes[0].fill_between(weeks, pred_lo, pred_hi, color='#dc2626', alpha=0.20, label='5-Seed Min-Max Envelope')
axes[0].set_ylim(-10, max(sj['raw_cases'].max(), pred_hi.max()) * 1.15)
axes[0].set_ylabel('Weekly Reported Cases')
axes[0].set_title('(A) Weekly Symptomatic Case Reconstruction via Scale-Normalized SEIR-SEI PINN (San Juan)')
axes[0].legend(loc='upper right', framealpha=0.90); axes[0].grid(True, ls=':', alpha=0.5)

axes[1].plot(weeks, r0_mean, color='#60a5fa', lw=1.15, label=rf'Instantaneous DFE $\mathcal{{R}}_0(t)$ (Mean = {np.mean(r0_arr):.2f})')
axes[1].plot(weeks, reff_mean, color='#1d4ed8', lw=1.55, label=rf'Effective $\mathcal{{R}}_{{\mathrm{{eff}}}}(t)$ (Mean = {np.mean(reff_arr):.2f} $\pm$ {np.std(np.mean(reff_arr, axis=1)):.2f})')
axes[1].fill_between(weeks, reff_lo, reff_hi, color='#3b82f6', alpha=0.22, label=r'5-Seed Min-Max Envelope for $\mathcal{R}_{\mathrm{eff}}(t)$')
axes[1].axhline(1.0, color='#ef4444', ls='-.', lw=1.2, label=r'Epidemic Threshold ($\mathcal{R}_{\mathrm{eff}} = 1.0$)')
axes[1].set_ylim(0.0, max(reff_hi.max(), r0_mean.max()) * 1.18)
axes[1].set_xlabel('Epidemiological Time (Weeks)'); axes[1].set_ylabel('Reproduction Number')
axes[1].set_title(r'(B) Exact DFE Instantaneous $\mathcal{R}_0(t)$ and Multi-Seed $\mathcal{R}_{\mathrm{eff}}(t)$ Envelope')
axes[1].legend(loc='upper right', framealpha=0.90); axes[1].grid(True, ls=':', alpha=0.5)
fig.savefig(os.path.join(OUT_DIR, 'Fig1_V20_FullRecon_Reff.pdf'), bbox_inches='tight'); plt.close(fig)

# ==============================================================================
# 5. 15-POINT PROFILE SENSITIVITY & FIGURE 2
# ==============================================================================
print(f"\n[{time.time()-t0:.1f}s] Step 2/5: Running 15-Point Profile Sensitivity for rho (EPOCHS={EPOCHS})...")
rho_grid = np.linspace(0.08, 0.36, 15)
prof_obs, prof_tot = [], []
for rf in rho_grid:
    _, _, _, _, _, _, _, lc_r = fit_v20(sj, full_mask, epochs=EPOCHS, seed=42, fixed_rho=rf)
    prof_obs.append(lc_r[0]); prof_tot.append(lc_r[3])

print("=== [15-POINT RHO PROFILE AUDIT (1000 EPOCHS, SEED 42)] ===")
for rf, po, pt in zip(rho_grid, prof_obs, prof_tot):
    print(f"  rho={rf:.2f} | L_obs={po:.4f} | L_total={pt:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.5))
plt.subplots_adjust(wspace=0.46)

axA_r = axes[0].twinx(); axA_r.spines['top'].set_visible(False)
eh_sc, ih_sc = uh_42[:, 1]*1e3, uh_42[:, 2]*1e3
l1, = axes[0].plot(weeks, uh_42[:, 0], color='#2563eb', lw=1.4, label=r'Susceptible $s_h(t)$')
l2, = axes[0].plot(weeks, uh_42[:, 3], color='#64748b', lw=1.3, label=r'Recovered $r_h(t)$')
l3, = axA_r.plot(weeks, eh_sc, color='#f59e0b', lw=1.2, label=r'Exposed $e_h(t)\times 10^3$')
l4, = axA_r.plot(weeks, ih_sc, color='#dc2626', lw=1.4, label=r'Infectious $i_h(t)\times 10^3$')
axes[0].set_ylim(-0.02, 1.08); axA_r.set_ylim(-0.02, max(eh_sc.max(), ih_sc.max()) * 1.18)
axes[0].set_xlabel('Time (Weeks)'); axes[0].set_ylabel(r'$s_h(t), r_h(t)$')
axA_r.set_ylabel(r'$e_h, i_h\;(\times 10^{-3})$', labelpad=5)
axes[0].set_title(r'(A) All 4 Host States ($\sum u_{h,k}=1.0000$)')
axes[0].legend(handles=[l1, l2, l3, l4], loc='center right', fontsize=6.9, framealpha=0.90)
axes[0].grid(True, ls=':', alpha=0.5)

axB_r = axes[1].twinx(); axB_r.spines['top'].set_visible(False)
ev_sc, iv_sc = uv_42[:, 1]*1e3, uv_42[:, 2]*1e3
v1, = axes[1].plot(weeks, uv_42[:, 0], color='#0284c7', lw=1.3, label=r'Susceptible $s_v(t)$')
v2, = axes[1].plot(weeks, np.sum(uv_42, axis=1), color='#111827', ls=':', lw=1.2, label=r'Total $N_v(t) \leq K_v$')
v3 = axes[1].axhline(1.35, color='#ef4444', ls='--', lw=1.1, label=r'Carrying Cap. $K_v=1.35$')
v4, = axB_r.plot(weeks, ev_sc, color='#8b5cf6', lw=1.2, label=r'Exposed $e_v(t)\times 10^3$')
v5, = axB_r.plot(weeks, iv_sc, color='#059669', lw=1.35, label=r'Infectious $i_v(t)\times 10^3$')
axes[1].set_ylim(0.25, 1.44)
axB_r.set_ylim(-0.02, max(ev_sc.max(), iv_sc.max(), 1e-3) * 2.15)
axes[1].set_xlabel('Time (Weeks)'); axes[1].set_ylabel(r'$s_v(t), N_v(t)$')
axB_r.set_ylabel(r'$e_v, i_v\;(\times 10^{-3})$', labelpad=5)
axes[1].set_title(r'(B) All 3 Vector States & $K_v$ Bound')
axes[1].legend(handles=[v1, v2, v3, v4, v5], loc='center right', fontsize=6.8, framealpha=0.90)
axes[1].grid(True, ls=':', alpha=0.5)

axes[2].plot(rho_grid, prof_tot, 's-', color='#1e3a8a', lw=1.7, ms=4.2, label=r'Total Composite Loss $\mathcal{L}_{\mathrm{total}}$')
axes[2].plot(rho_grid, prof_obs, 'o--', color='#0d9488', lw=1.5, ms=4.0, label=r'Huber Observation Loss $\mathcal{L}_{\mathrm{obs}}$')
axes[2].axvline(f_rhos[0], color='#dc2626', ls='-.', lw=1.5, label=rf'Joint Estimate $\hat{{\rho}}={f_rhos[0]:.4f}$')
axes[2].set_xlabel(r'Fixed Reporting Fraction $\rho$'); axes[2].set_ylabel('Training Loss Magnitude')
axes[2].set_title(r'(C) 15-Point Profile Sensitivity for $\rho$')
axes[2].legend(loc='upper left', fontsize=7.0, framealpha=0.90); axes[2].grid(True, ls=':', alpha=0.5)
fig.savefig(os.path.join(OUT_DIR, 'Fig2_V20_Compartments_Profile.pdf'), bbox_inches='tight'); plt.close(fig)

# ==============================================================================
# 6. BIONOMIC PARAMETER SENSITIVITY
# ==============================================================================
print(f"\n[{time.time()-t0:.1f}s] Step 3/5: Running Bionomic Parameter Sensitivity (EPOCHS={EPOCHS})...")
print(f"  {'Baseline (cb=0.0028, aR=0.35, Rsc=50)':42s} | MAE={f_maes[0]:.2f} | rho={f_rhos[0]:.4f} | Mean R0={np.mean(f_R0s[0]):.2f} | Mean Reff={np.mean(f_Reffs[0]):.2f}")
for plbl, pkw in [
    ('Lower Biting (cb=0.0024)', dict(cb=0.0024, alpha_R=0.35, R_scale=50.0)),
    ('Higher Carrying Cap (aR=0.50, Kv=1.50)', dict(cb=0.0028, alpha_R=0.50, R_scale=50.0)),
    ('Slower Rainfall Saturation (Rsc=75)', dict(cb=0.0028, alpha_R=0.35, R_scale=75.0)),
]:
    _, pr_p, _, _, rh_p, r0_p, ref_p, _ = fit_v20(sj, full_mask, epochs=EPOCHS, seed=42, **pkw)
    print(f"  {plbl:42s} | MAE={mean_absolute_error(sj['raw_cases'], pr_p):.2f} | rho={rh_p:.4f} | Mean R0={np.mean(r0_p):.2f} | Mean Reff={np.mean(ref_p):.2f}")

# ==============================================================================
# 7. MULTI-SURGE 5-SEED BLACKOUT BENCHMARK + PAIRED STATS + HOLM ADJUSTMENT
# ==============================================================================
def paired_stats(base_vals, full_vals):
    diff = np.array(base_vals) - np.array(full_vals)
    md = float(np.mean(diff)); se = float(np.std(diff, ddof=1) / math.sqrt(len(diff)))
    t_crit = float(stats.t.ppf(0.975, df=len(diff)-1))
    _, pval = stats.ttest_rel(base_vals, full_vals)
    return md, md - t_crit*se, md + t_crit*se, float(pval)

def holm_bonferroni(pvals):
    m = len(pvals); idx = np.argsort(pvals); adj = np.zeros(m)
    prev = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, max(prev, (m - rank) * pvals[i]))
        adj[i] = val; prev = val
    return adj

print(f"\n[{time.time()-t0:.1f}s] Step 4/5: Running Multi-Surge 5-Seed Blackout Benchmark (8 Windows, EPOCHS={EPOCHS})...")
zoom_store, sj12_shared = {}, {}
p_dir_all, p_host_all, records_t4 = [], [], []
blackout_tasks = [
    ('SJ', 'Primary', sj, sj['pk1'], 8), ('SJ', 'Primary', sj, sj['pk1'], 12),
    ('SJ', 'Primary', sj, sj['pk1'], 16), ('SJ', 'Secondary', sj, sj['pk2'], 12),
    ('IQ', 'Primary', iq, iq['pk1'], 8), ('IQ', 'Primary', iq, iq['pk1'], 12),
    ('IQ', 'Primary', iq, iq['pk1'], 16), ('IQ', 'Secondary', iq, iq['pk2'], 12),
]

for clbl, slbl, cd_obj, pk_idx, W in blackout_tasks:
    y = cd_obj['raw_cases']; nc = len(y); df_c = cd_obj['df']
    st = max(52, min(nc - W - 15, pk_idx - W // 2)); en = st + W - 1
    mk = np.ones(nc, dtype=bool); mk[st:st+W] = False; un = ~mk

    t_arr = np.arange(nc)
    X_fr = np.column_stack([np.sin(2*np.pi*k*t_arr/52.0) for k in range(1,7)] + [np.cos(2*np.pi*k*t_arr/52.0) for k in range(1,7)] + [cd_obj['w_norm_np']])
    sn_mae = mean_absolute_error(y[un], y[st-52:st+W-52])
    fr_full_pred = np.clip(Ridge(alpha=1.0).fit(X_fr[mk], y[mk]).predict(X_fr), 0, None)
    fr_mae = mean_absolute_error(y[un], fr_full_pred[un])

    md_list, mh_list, mf_list, ms_list = [], [], [], []
    dir_trajs, full_trajs = [], []
    for s in SEEDS_5:
        p_dir  = fit_direct_fourier(cd_obj, mk, epochs=EPOCHS, seed=s)
        p_host = fit_v20(cd_obj, mk, epochs=EPOCHS, seed=s, use_vector=False)[1]
        p_full = fit_v20(cd_obj, mk, epochs=EPOCHS, seed=s)[1]
        md_list.append(mean_absolute_error(y[un], p_dir[un]))
        mh_list.append(mean_absolute_error(y[un], p_host[un]))
        mf_list.append(mean_absolute_error(y[un], p_full[un]))
        ms_list.append(smape(y[un], p_full[un]))
        dir_trajs.append(p_dir); full_trajs.append(p_full)

    d_d, lo_d, hi_d, pv_d = paired_stats(md_list, mf_list)
    d_h, lo_h, hi_h, pv_h = paired_stats(mh_list, mf_list)
    p_dir_all.append(pv_d); p_host_all.append(pv_h)
    records_t4.append((f"{clbl} {slbl} W={W}", d_d, lo_d, hi_d, pv_d, d_h, lo_h, hi_h, pv_h))
    print(f"[{time.time()-t0:.1f}s] {clbl} {slbl:9s} W={W:2d} [{st}:{en} | {df_c.loc[st,'week_start_date']}..{df_c.loc[en,'week_start_date']}]")
    print(f"   SN={sn_mae:.2f} | FR={fr_mae:.2f} | DirectFNN={np.mean(md_list):.2f}+/-{np.std(md_list):.2f} | "
          f"Host={np.mean(mh_list):.2f}+/-{np.std(mh_list):.2f} | Full={np.mean(mf_list):.2f}+/-{np.std(mf_list):.2f} | sMAPE={np.mean(ms_list):.1f}%")
    print(f"   Seed MAEs -> Direct={[round(v,2) for v in md_list]} | Host={[round(v,2) for v in mh_list]} | Full={[round(v,2) for v in mf_list]}")

    if slbl == 'Primary' and W == 12:
        zoom_store[clbl] = (st, en, y, fr_full_pred, np.array(dir_trajs), np.array(full_trajs))
        if clbl == 'SJ':
            sj12_shared = {'Full': mf_list, 'Host': mh_list, 'DirectFNN': md_list}

adj_dir = holm_bonferroni(p_dir_all)
adj_host = holm_bonferroni(p_host_all)
print("\n=== [TABLE 4: PAIRED STATS + HOLM-BONFERRONI MULTIPLICITY ADJUSTMENT (8 WINDOWS)] ===")
for (nm, dd, ld, hd, pvd, dh, lh, hh, pvh), ad, ah in zip(records_t4, adj_dir, adj_host):
    print(f"  {nm:20s} | vs DirectFNN: dMAE={dd:+6.2f} [{ld:+6.2f},{hd:+6.2f}], p={pvd:.4f} (Holm p={ad:.4f}) | "
          f"vs Host: dMAE={dh:+6.2f} [{lh:+6.2f},{hh:+6.2f}], p={pvh:.4f} (Holm p={ah:.4f})")

fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.7))
for ax, clbl, title in zip(axes, ['SJ', 'IQ'], ['(A) San Juan 12-Week Primary Peak Blackout', '(B) Iquitos 12-Week Primary Peak Blackout']):
    st, en, y, fr_p, d_tr, f_tr = zoom_store[clbl]
    win_l, win_r = max(0, st - 10), min(len(y), en + 11)
    idx_w = np.arange(win_l, win_r)
    ax.axvspan(st, en, color='#fef08a', alpha=0.35, label='Contiguous 12-Week Blackout')
    ax.plot(idx_w, y[win_l:win_r], 'ko-', ms=3.5, lw=1.3, label='Held-Out Raw Cases')
    ax.plot(idx_w, fr_p[win_l:win_r], '--', color='#64748b', lw=1.4, label='Fourier-Ridge Baseline')
    d_m, d_s = np.mean(d_tr[:, win_l:win_r], axis=0), np.std(d_tr[:, win_l:win_r], axis=0)
    f_m, f_s = np.mean(f_tr[:, win_l:win_r], axis=0), np.std(f_tr[:, win_l:win_r], axis=0)
    ax.plot(idx_w, d_m, color='#2563eb', lw=1.6, label='Unconstrained Direct FNN (5-Seed)')
    ax.fill_between(idx_w, np.clip(d_m - d_s, 0, None), d_m + d_s, color='#2563eb', alpha=0.15)
    ax.plot(idx_w, f_m, color='#16a34a', lw=2.0, label='Full SEIR-SEI PINN (5-Seed)')
    ax.fill_between(idx_w, np.clip(f_m - f_s, 0, None), f_m + f_s, color='#16a34a', alpha=0.22)
    ymax_v = max(float(np.max(y[win_l:win_r])), float(np.max(d_m + d_s)), float(np.max(f_m + f_s)))
    ax.set_ylim(-ymax_v * 0.03, ymax_v * 1.24)
    ax.set_xlabel('Epidemiological Week Index'); ax.set_ylabel('Weekly Reported Cases')
    ax.set_title(title); ax.legend(loc='upper left', fontsize=7.3, framealpha=0.92); ax.grid(True, ls=':', alpha=0.5)
fig.savefig(os.path.join(OUT_DIR, 'Fig3_V20_Blackout_Zoom.pdf'), bbox_inches='tight'); plt.close(fig)

# ==============================================================================
# 8. SYNCHRONIZED 5-SEED ABLATION & 3-SEED SENSITIVITY + FIGURE 4
# ==============================================================================
print(f"\n[{time.time()-t0:.1f}s] Step 5/5: Running Synchronized 5-Seed Ablation & 3-Seed Sensitivity (EPOCHS={EPOCHS})...")
st12 = max(52, min(n_sj - 12 - 15, sj['pk1'] - 6))
mk12 = np.ones(n_sj, dtype=bool); mk12[st12:st12+12] = False; un12 = ~mk12

m_stat  = [mean_absolute_error(sj['raw_cases'][un12], fit_v20(sj, mk12, EPOCHS, s, time_varying_beta=False)[1][un12]) for s in SEEDS_5]
m_noode = [mean_absolute_error(sj['raw_cases'][un12], fit_v20(sj, mk12, EPOCHS, s, w_ode=0.0)[1][un12]) for s in SEEDS_5]
m_nof   = [mean_absolute_error(sj['raw_cases'][un12], fit_v20(sj, mk12, EPOCHS, s, use_fourier=False)[1][un12]) for s in SEEDS_5]
m_rho1  = [mean_absolute_error(sj['raw_cases'][un12], fit_v20(sj, mk12, EPOCHS, s, learn_rho=False)[1][un12]) for s in SEEDS_5]

ab_rows = [
    ('Full PINN\n+ SEIR-SEI', sj12_shared['Full']),
    ('w/o Dynamic\nBeta(t)', m_stat),
    ('w/o Vector\nSEI', sj12_shared['Host']),
    ('w/o ODE\nLoss', m_noode),
    ('Direct\nFourier NN', sj12_shared['DirectFNN']),
    ('w/o Fourier\nEmbedding', m_nof),
    ('w/o Reporting\nrho=1.0', m_rho1),
]
print("=== [TABLE 5: 5-SEED ABLATION (SJ 12-WK, 1000 EPOCHS)] ===")
for lbl, vals in ab_rows:
    cl = lbl.replace('\n', ' ')
    print(f"  [5-Seed Ablation] {cl:26s}: {np.mean(vals):.2f} +/- {np.std(vals):.2f} | seeds={[round(v, 2) for v in vals]}")

print("  --- 3-Seed Sensitivity (Seeds 42, 102, 202, EPOCHS=1000) ---")
print(f"  Default (w_ode=125, beta=[0.25,0.95])     : {np.mean(sj12_shared['Full'][:3]):.2f} +/- {np.std(sj12_shared['Full'][:3]):.2f}")
for slbl, skw in [
    ('Higher ODE Weight (w_ode=250)', dict(w_ode=250.0)),
    ('Wider Beta Bounds [0.15, 0.98]', dict(beta_min=0.15, beta_span=0.83)),
    ('Unweighted Raw ODE Loss (S_q=1)', dict(normalized_ode=False)),
    ('w/o Susceptible Anchor (w_anc=0)', dict(w_anc=0.0)),
    ('Relaxed Anchor (sh>=0.65, sv>=0.70Kv)', dict(sh_min=0.65, sv_min=0.70)),
]:
    ms3 = [mean_absolute_error(sj['raw_cases'][un12], fit_v20(sj, mk12, EPOCHS, s, **skw)[1][un12]) for s in SEEDS_3]
    print(f"  {slbl:42s}: {np.mean(ms3):.2f} +/- {np.std(ms3):.2f}")

fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.8))
plt.subplots_adjust(wspace=0.25)
ab_means = [float(np.mean(v)) for _, v in ab_rows]
ab_stds  = [float(np.std(v)) for _, v in ab_rows]
bars = axes[0].bar(np.arange(7), ab_means, yerr=ab_stds, capsize=3.8, color=['#16a34a','#6366f1','#0284c7','#3b82f6','#8b5cf6','#f59e0b','#dc2626'], alpha=0.92)
axes[0].set_xticks(np.arange(7)); axes[0].set_xticklabels([l for l, _ in ab_rows], fontsize=7.8)
axes[0].set_ylim(0, max(m + s for m, s in zip(ab_means, ab_stds)) * 1.16)
axes[0].set_ylabel('Unseen 12-Week Raw MAE (5 Seeds)'); axes[0].set_title('(A) Five-Seed Architectural Ablation (San Juan 12-Wk)')
axes[0].grid(True, axis='y', ls=':', alpha=0.5)
for i, b in enumerate(bars):
    axes[0].annotate(f"{ab_means[i]:.1f}", xy=(b.get_x()+b.get_width()/2, ab_means[i] + ab_stds[i]),
                     xytext=(0, 4), textcoords='offset points', ha='center', fontsize=7.8, fontweight='bold')

x_c = np.arange(7); w_b = 0.36
axes[1].bar(x_c - w_b/2, norm_u, width=w_b, color='#94a3b8', label='Unweighted ODE Loss')
axes[1].bar(x_c + w_b/2, norm_n, width=w_b, color='#0f766e', label='Scale-Normalized ODE Loss (Ours)')
axes[1].set_yscale('log'); axes[1].set_xticks(x_c)
axes[1].set_xticklabels([r'$s_h$', r'$e_h$', r'$i_h$', r'$r_h$', r'$s_v$', r'$e_v$', r'$i_v$'])
axes[1].set_ylim(min(min(norm_u), min(norm_n)) * 0.5, max(max(norm_u), max(norm_n)) * 3.8)
axes[1].set_ylabel('Normalized ODE Residual RMSE (Log Scale)')
axes[1].set_title(r'(B) Dense-Grid ($N=10{,}000$) Compartment Residual Balance')
axes[1].legend(loc='upper right', fontsize=8.0, framealpha=0.90); axes[1].grid(True, axis='y', ls=':', alpha=0.5)
fig.savefig(os.path.join(OUT_DIR, 'Fig4_V20_Ablation_Residuals.pdf'), bbox_inches='tight', pad_inches=0.12); plt.close(fig)

print(f"\n[V20 MASTER AUDIT COMPLETE] Total elapsed time: {(time.time() - t0)/60.0:.1f} min!")
