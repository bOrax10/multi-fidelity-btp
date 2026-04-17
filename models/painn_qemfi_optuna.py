import os
import random
import re
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import optuna
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.nn import Linear, SiLU, Embedding, Dropout
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import radius_graph
from torch_geometric.utils import scatter
from tqdm import tqdm

# -----------------------
# Config
# -----------------------
SEED = 42
DATA_PATH = "../../data/interim/QeMFi.parquet"

property_name = "EV_1"

TARGET_PREFIX = f"def2-TZVP_{property_name}"
BASE_PREFIX = f"def2-SVP_{property_name}"

N_TRIALS = 30
EPOCHS_PER_TRIAL = 50
SPLIT = 0.75

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------
# Reproducibility
# -----------------------
def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


# -----------------------
# PaiNN Model Definitions
# -----------------------
class PaiNNMessage(torch.nn.Module):
    def __init__(self, hidden_channels, num_rbf, cutoff):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.lin_phi = Linear(hidden_channels, 3 * hidden_channels)
        self.lin_w = Linear(num_rbf, 3 * hidden_channels)
        self.cutoff = cutoff

    def forward(self, s, v, edge_index, edge_attr, edge_diff):
        row, col = edge_index
        phi_s = self.lin_phi(s)
        w_r = self.lin_w(edge_attr)
        phi_s_j = phi_s[col]
        x = phi_s_j * w_r
        d_phi, d_v1, d_v2 = torch.split(x, self.hidden_channels, dim=-1)
        v_j = v[col]
        norm_diff = edge_diff.unsqueeze(1)
        delta_v = d_v1.unsqueeze(-1) * v_j + d_v2.unsqueeze(-1) * norm_diff
        return d_phi, delta_v


class PaiNNUpdate(torch.nn.Module):
    def __init__(self, hidden_channels, dropout=0.0):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.dropout_p = dropout
        self.lin_u = Linear(hidden_channels, 2 * hidden_channels)
        self.lin_v = Linear(hidden_channels, hidden_channels, bias=False)
        self.lin_s_mix = Linear(2 * hidden_channels, 3 * hidden_channels)
        self.silu = SiLU()

    def forward(self, s, v):
        v_tran = v.transpose(1, 2)
        v_u_tran = self.lin_u(v_tran)
        v_v_tran = self.lin_v(v_tran)
        v_u = v_u_tran.transpose(1, 2)
        v_v = v_v_tran.transpose(1, 2)
        u_v, v_new = torch.split(v_u, self.hidden_channels, dim=1)
        uv_dot = torch.sum(u_v * v_v, dim=2)
        s_stack = torch.cat([s, uv_dot], dim=-1)
        s_mix = self.lin_s_mix(s_stack)
        s_mix = F.dropout(s_mix, p=self.dropout_p, training=self.training)
        a_ss, a_sv, a_vv = torch.split(s_mix, self.hidden_channels, dim=-1)
        ds = a_ss + a_sv * uv_dot
        dv = a_vv.unsqueeze(-1) * v_new
        return ds, dv


class PaiNN(torch.nn.Module):
    def __init__(self, hidden_channels, num_interactions, num_rbf, cutoff, dropout=0.0):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_interactions = num_interactions
        self.cutoff = cutoff
        self.num_rbf = num_rbf
        self.atom_embedding = Embedding(100, hidden_channels)
        self.rbf_centers = torch.linspace(0, cutoff, num_rbf)
        self.rbf_sigma = cutoff / num_rbf
        self.message_layers = torch.nn.ModuleList()
        self.update_layers = torch.nn.ModuleList()
        self.norm_layers = torch.nn.ModuleList()

        for _ in range(num_interactions):
            self.message_layers.append(PaiNNMessage(hidden_channels, num_rbf, cutoff))
            self.update_layers.append(PaiNNUpdate(hidden_channels, dropout=dropout))
            self.norm_layers.append(torch.nn.LayerNorm(hidden_channels))

    def radial_basis(self, x):
        coeff = -0.5 / (self.rbf_sigma**2)
        diff = x.unsqueeze(-1) - self.rbf_centers.to(x.device)
        return torch.exp(coeff * (diff**2))

    def get_edge_info(self, pos, batch):
        edge_index = radius_graph(pos, r=self.cutoff, batch=batch, max_num_neighbors=50)
        row, col = edge_index
        diff = pos[row] - pos[col]
        dist = torch.norm(diff, dim=-1) + 1e-8
        unit_diff = diff / dist.unsqueeze(-1)
        rbf = self.radial_basis(dist)
        cut = 0.5 * (torch.cos(dist * math.pi / self.cutoff) + 1.0)
        rbf = rbf * cut.unsqueeze(-1)
        return edge_index, rbf, unit_diff

    def forward(self, z, pos, batch):
        s = self.atom_embedding(z)
        v = torch.zeros(s.shape[0], self.hidden_channels, 3, device=s.device)
        edge_index, edge_attr, edge_diff = self.get_edge_info(pos, batch)

        for msg_layer, upd_layer, norm in zip(
            self.message_layers, self.update_layers, self.norm_layers
        ):
            ds_msg, dv_msg = msg_layer(s, v, edge_index, edge_attr, edge_diff)
            s_agg = scatter(
                ds_msg, edge_index[0], dim=0, dim_size=s.size(0), reduce="add"
            )
            v_agg = scatter(
                dv_msg, edge_index[0], dim=0, dim_size=s.size(0), reduce="add"
            )
            s = s + s_agg
            v = v + v_agg
            ds_upd, dv_upd = upd_layer(s, v)
            s = s + ds_upd
            v = v + dv_upd
            s = norm(s)
        return s, v


class GNNModel(torch.nn.Module):
    def __init__(self, hidden, interactions, cutoff, num_rbf, dropout):
        super(GNNModel, self).__init__()
        self.painn = PaiNN(hidden, interactions, num_rbf, cutoff, dropout=dropout)
        self.head = torch.nn.Sequential(
            Linear(hidden, hidden // 2),
            SiLU(),
            Dropout(dropout),
            Linear(hidden // 2, 1),
        )

    def forward(self, data):
        z = data.x.long()
        pos = data.pos
        batch = data.batch
        s, v = self.painn(z, pos, batch)
        atom_out = self.head(s)
        out = scatter(atom_out, batch, dim=0, reduce="add")
        return out.squeeze(1)


# -----------------------
# Helper Functions
# -----------------------
ATOM_MAP = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17}


def make_dynamic_graphs(df, target_col):
    pat = re.compile(r"^([A-Za-z]+)_(\d+)_[xyz]$")
    atom_labels = set()
    for c in df.columns:
        m = pat.match(c)
        if m:
            atom_labels.add((m.group(1), m.group(2)))

    sorted_labels = sorted(list(atom_labels), key=lambda x: (int(x[1]), x[0]))

    n_rows = len(df)
    n_slots = len(sorted_labels)

    coords_all = np.zeros((n_rows, n_slots, 3), dtype=np.float32)
    mask_all = np.zeros((n_rows, n_slots), dtype=bool)
    z_list = []

    for i, (sym, idx) in enumerate(sorted_labels):
        z_list.append(ATOM_MAP.get(sym, 0))

        cx, cy, cz = f"{sym}_{idx}_x", f"{sym}_{idx}_y", f"{sym}_{idx}_z"

        vx = df[cx].values if cx in df.columns else np.full(n_rows, np.nan)
        vy = df[cy].values if cy in df.columns else np.full(n_rows, np.nan)
        vz = df[cz].values if cz in df.columns else np.full(n_rows, np.nan)

        coords_all[:, i, 0] = vx
        coords_all[:, i, 1] = vy
        coords_all[:, i, 2] = vz

        mask_all[:, i] = ~np.isnan(vx)

    z_all = torch.tensor(z_list, dtype=torch.long)
    targets = torch.tensor(df[target_col].values, dtype=torch.float)

    graphs = []
    for i in tqdm(range(n_rows), desc="Constructing Graphs", leave=False):
        row_mask = mask_all[i]
        if not np.any(row_mask):
            continue

        pos = torch.tensor(coords_all[i][row_mask], dtype=torch.float)
        z = z_all[row_mask]
        y = targets[i].unsqueeze(0)

        graphs.append(Data(x=z, pos=pos, y=y))

    return graphs


def calc_magnitude(df, prefix):
    x_col, y_col, z_col = f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"
    if all(c in df.columns for c in [x_col, y_col, z_col]):
        print(
            f"[Auto-Detect] Vector columns found for '{prefix}'. Calculating Magnitude."
        )
        x = df[x_col].fillna(0.0)
        y = df[y_col].fillna(0.0)
        z = df[z_col].fillna(0.0)
        return np.sqrt(x**2 + y**2 + z**2)

    if prefix in df.columns:
        print(f"[Auto-Detect] Scalar column found for '{prefix}'. Using directly.")
        return df[prefix].values

    raise ValueError(f"Could not find columns for {prefix}")


# -----------------------
# Global Data Loading & Preprocessing
# -----------------------
print("Loading data for Optuna study...")
df = pd.read_parquet(DATA_PATH)
print(f"Total Rows: {len(df)}")

target_vals = calc_magnitude(df, TARGET_PREFIX)
base_vals = (
    calc_magnitude(df, BASE_PREFIX) if BASE_PREFIX else np.zeros_like(target_vals)
)

df["_target_mag"] = target_vals
df["_base_mag"] = base_vals
df["_delta"] = target_vals - base_vals

before = len(df)
df = df.dropna(subset=["_delta"])
if len(df) < before:
    print(f"Dropped {before - len(df)} rows with NaN targets.")


if "molecule" in df.columns:
    print("Performing Stratified Split by 'molecule' column...")
    train_df, val_df = train_test_split(
        df, test_size=(1 - SPLIT), stratify=df["molecule"], random_state=SEED
    )
else:
    print("No 'molecule' column found. Performing random shuffle split.")
    train_df, val_df = train_test_split(df, test_size=(1 - SPLIT), random_state=SEED)

print(f"Train Size: {len(train_df)} | Val Size: {len(val_df)}")


scaler = StandardScaler()
scaler.fit(train_df[["_delta"]].values)
train_df["_delta_s"] = scaler.transform(train_df[["_delta"]].values).flatten()
val_df["_delta_s"] = scaler.transform(val_df[["_delta"]].values).flatten()

print("\n--- Pre-Building Static Training Graphs ---")
train_ds_static = make_dynamic_graphs(train_df, "_delta_s")
print("\n--- Pre-Building Static Validation Graphs ---")
val_ds_static = make_dynamic_graphs(val_df, "_delta_s")
print("Data Ready.")


# -----------------------
# Optuna Objective
# -----------------------
def objective(trial):
    # 1. Hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True)
    hidden = trial.suggest_categorical("hidden_channels", [64, 128])
    interactions = trial.suggest_int("num_interactions", 2, 4)
    cutoff = trial.suggest_float("cutoff", 4.0, 6.0)
    num_rbf = trial.suggest_int("num_rbf", 15, 30)

    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    sched_factor = trial.suggest_float("scheduler_factor", 0.1, 0.9)
    sched_patience = trial.suggest_int("scheduler_patience", 3, 10)
    grad_clip = trial.suggest_float("grad_clip", 0.1, 10.0)

    # 2. Dynamic DataLoaders
    train_loader = DataLoader(train_ds_static, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds_static, batch_size=batch_size, shuffle=False)

    # 3. Setup Model
    model = GNNModel(
        hidden=hidden,
        interactions=interactions,
        cutoff=cutoff,
        num_rbf=num_rbf,
        dropout=dropout,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=sched_factor, patience=sched_patience
    )

    loss_fn = torch.nn.SmoothL1Loss()

    # 4. Training Loop
    for epoch in range(EPOCHS_PER_TRIAL):
        model.train()
        for batch in train_loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            out = model(batch)
            tgt = batch.y.view(-1).to(DEVICE)
            loss = loss_fn(out, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        model.eval()
        v_loss = 0.0
        v_graphs = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                out = model(batch)
                tgt = batch.y.view(-1).to(DEVICE)
                loss = loss_fn(out, tgt)
                v_loss += loss.item() * batch.num_graphs
                v_graphs += batch.num_graphs

        avg_val_loss = v_loss / max(1, v_graphs)

        scheduler.step(avg_val_loss)
        trial.report(avg_val_loss, epoch)

        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return avg_val_loss


# -----------------------
# Run Study
# -----------------------
if __name__ == "__main__":
    study_name = f"painn_multimol_{property_name}_opt"

    study = optuna.create_study(direction="minimize", study_name=study_name)

    print(f"Starting optimization for {property_name}")
    print(f"Trials: {N_TRIALS}, Epochs/Trial: {EPOCHS_PER_TRIAL}")

    try:
        study.optimize(objective, n_trials=N_TRIALS)
    except KeyboardInterrupt:
        print("Optimization interrupted by user. Saving current results...")

    print("-" * 50)
    print("Study Completed.")
    print(f"Best Trial Value (Val Loss): {study.best_value:.6f}")
    print("Best Params:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    with open(f"best_optuna_params_multimol_{property_name}.txt", "w") as f:
        f.write(str(study.best_params))
