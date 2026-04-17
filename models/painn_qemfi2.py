import os
import random
import re
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.nn import Linear, SiLU, Embedding, Dropout
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import radius_graph
from torch_geometric.utils import scatter
from tqdm import tqdm

# -----------------------
# CONFIG
# -----------------------
property_name = "RCo_a"
HYPERPARAMS = {
    # Dataset Config
    "seed": 42,
    "data_path": "../../data/interim/QeMFi.parquet",
    "target_prefix": f"def2-TZVP_{property_name}",
    "base_prefix": f"def2-SVP_{property_name}",
    "plot_path": f"../../reports/figures/painn_multimol_optimized_{property_name}.png",
    # Training Config
    "epochs": 5,
    "split_ratio": 0.75,
    "patience": 30,
    #  Optimized Params
    "lr": 1.732762471771829e-05,
    "weight_decay": 1.288915342585502e-05,
    "hidden_channels": 64,
    "num_interactions": 2,
    "cutoff": 5.648888620251019,
    "num_rbf": 25,
    "dropout": 0.31268488543662937,
    "batch_size": 32,
    "scheduler_factor": 0.26028927333452134,
    "scheduler_patience": 9,
    "grad_clip": 8.612377070934352,
}


# -----------------------
# Reproducibility
# -----------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(HYPERPARAMS["seed"])


# -----------------------
# PaiNN Model Definitions (Standard)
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
    for i in tqdm(range(n_rows), desc="Building Graphs", leave=False):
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
# Model Wrapper
# -----------------------
class GNNModel(torch.nn.Module):
    def __init__(self, hp):
        super(GNNModel, self).__init__()
        self.painn = PaiNN(
            hidden_channels=hp["hidden_channels"],
            num_interactions=hp["num_interactions"],
            num_rbf=hp["num_rbf"],
            cutoff=hp["cutoff"],
            dropout=hp["dropout"],
        )
        self.head = torch.nn.Sequential(
            Linear(hp["hidden_channels"], hp["hidden_channels"] // 2),
            SiLU(),
            Dropout(hp["dropout"]),
            Linear(hp["hidden_channels"] // 2, 1),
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
# Training Routine
# -----------------------
def train_magnitude(hp):
    print(f"Loading {hp['data_path']}...")
    df = pd.read_parquet(hp["data_path"])
    print(f"Total Rows Initial: {len(df)}")

    # Calculate Targets
    target_vals = calc_magnitude(df, hp["target_prefix"])

    if hp["base_prefix"]:
        base_vals = calc_magnitude(df, hp["base_prefix"])
    else:
        base_vals = np.zeros_like(target_vals)

    df["_target_mag"] = target_vals
    df["_base_mag"] = base_vals
    df["_delta"] = target_vals - base_vals

    # Drop NaNs
    before_nan = len(df)
    df = df.dropna(subset=["_delta"])
    if len(df) < before_nan:
        print(f"Dropped {before_nan - len(df)} rows with NaN targets.")

    # IQR Outlier Filtering
    Q1 = df["_delta"].quantile(0.25)
    Q3 = df["_delta"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    before_iqr = len(df)
    outliers = df[(df["_delta"] < lower_bound) | (df["_delta"] > upper_bound)]
    df = df[(df["_delta"] >= lower_bound) & (df["_delta"] <= upper_bound)].reset_index(
        drop=True
    )

    print(f"\n--- IQR Filtering ---")
    print(f"Q1: {Q1:.4f} | Q3: {Q3:.4f} | IQR: {IQR:.4f}")
    print(f"Safe Range: [{lower_bound:.4f} to {upper_bound:.4f}]")
    print(f"Removed {before_iqr - len(df)} extreme outliers.")
    if len(outliers) > 0:
        print(
            f"Sample Outliers:\n{outliers[['molecule', '_target_mag', '_base_mag', '_delta']].head()}\n"
        )

    # Stratified Split
    if "molecule" in df.columns:
        print("Performing Stratified Split by 'molecule' column...")
        train_df, val_df = train_test_split(
            df,
            test_size=(1 - hp["split_ratio"]),
            stratify=df["molecule"],
            random_state=hp["seed"],
        )
    else:
        print("No 'molecule' column found. Performing random shuffle split.")
        train_df, val_df = train_test_split(
            df, test_size=(1 - hp["split_ratio"]), random_state=hp["seed"]
        )

    print(f"Train Size: {len(train_df)} | Val Size: {len(val_df)}")

    # Scale Targets
    scaler = StandardScaler()
    scaler.fit(train_df[["_delta"]].values)
    train_df["_delta_s"] = scaler.transform(train_df[["_delta"]].values).flatten()
    val_df["_delta_s"] = scaler.transform(val_df[["_delta"]].values).flatten()

    # Build Graphs
    print("\n--- Building Training Graphs ---")
    train_ds = make_dynamic_graphs(train_df, "_delta_s")
    print("\n--- Building Validation Graphs ---")
    val_ds = make_dynamic_graphs(val_df, "_delta_s")

    train_loader = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=hp["batch_size"], shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\nDevice:", device)

    model = GNNModel(hp).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=hp["scheduler_factor"],
        patience=hp["scheduler_patience"],
    )
    loss_fn = torch.nn.SmoothL1Loss()

    ckpt_path = Path("checkpoints") / f"best_model_multimol_{hp['target_prefix']}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    patience_cnt = 0

    # Track metrics for plotting
    train_losses = []
    val_losses = []

    print(f"Starting Training...")
    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        t_loss, t_graphs = 0.0, 0
        for batch in tqdm(train_loader, desc=f"Ep {epoch} [Train]", leave=False):
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            tgt = batch.y.view(-1).to(device)
            loss = loss_fn(out, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=hp["grad_clip"])
            optimizer.step()
            t_loss += loss.item() * batch.num_graphs
            t_graphs += batch.num_graphs

        avg_t = t_loss / max(1, t_graphs)

        model.eval()
        v_loss, v_graphs = 0.0, 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Ep {epoch} [Val]", leave=False):
                batch = batch.to(device)
                out = model(batch)
                tgt = batch.y.view(-1).to(device)
                loss = loss_fn(out, tgt)
                v_loss += loss.item() * batch.num_graphs
                v_graphs += batch.num_graphs

        avg_v = v_loss / max(1, v_graphs)

        train_losses.append(avg_t)
        val_losses.append(avg_v)

        scheduler.step(avg_v)

        if epoch == 1 or epoch % 5 == 0 or epoch == hp["epochs"]:
            print(f"Ep {epoch:03d} | Train: {avg_t:.6f} | Val: {avg_v:.6f}")

        if avg_v < best_val - 1e-8:
            best_val = avg_v
            patience_cnt = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": float(best_val),
                    "delta_scaler": scaler,
                    "hyperparams": hp,
                },
                str(ckpt_path),
            )
            print(f">>> Val improved to {best_val:.6f}. Saved {ckpt_path}")
        else:
            patience_cnt += 1

        if patience_cnt >= hp["patience"]:
            print(f"Early stopping at epoch {epoch}.")
            break

    # Evaluation & Plotting
    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        scaler = ckpt.get("delta_scaler", scaler)
        print("Loaded best model.")

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Final eval"):
            batch = batch.to(device)
            out = model(batch)
            all_preds.append(out.cpu())
            all_targets.append(batch.y.view(-1).cpu())

    all_preds = torch.cat(all_preds).numpy().reshape(-1, 1)
    all_targets = torch.cat(all_targets).numpy().reshape(-1, 1)

    preds_delta = scaler.inverse_transform(all_preds).flatten()
    targets_delta = scaler.inverse_transform(all_targets).flatten()

    val_base = (
        val_df["_base_mag"].values
        if "_base_mag" in val_df
        else np.zeros_like(targets_delta)
    )
    preds_final = preds_delta + val_base
    targets_final = targets_delta + val_base

    # Calculate Residuals
    residuals = targets_final - preds_final

    mae = mean_absolute_error(targets_final, preds_final)
    r2 = r2_score(targets_final, preds_final)
    print(f"\nFinal Validation MAE: {mae:.6f} | R2: {r2:.6f}")

    Path(os.path.dirname(hp["plot_path"]) or ".").mkdir(parents=True, exist_ok=True)

    # Generate 1x3 Subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Plot 1: Parity Plot
    sns.scatterplot(x=targets_final, y=preds_final, alpha=0.5, ax=axes[0])
    mn, mx = min(targets_final.min(), preds_final.min()), max(
        targets_final.max(), preds_final.max()
    )
    axes[0].plot([mn, mx], [mn, mx], "r--")
    axes[0].set_xlabel("Actual Magnitude")
    axes[0].set_ylabel("Predicted Magnitude")
    axes[0].set_title(f"Parity Plot\nMAE={mae:.4f} | R²={r2:.4f}")

    # Plot 2: Training & Validation Loss Curve
    epochs_range = range(1, len(train_losses) + 1)
    axes[1].plot(
        epochs_range, train_losses, label="Train Loss", color="blue", linewidth=2
    )
    axes[1].plot(
        epochs_range, val_losses, label="Val Loss", color="orange", linewidth=2
    )
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Smooth L1 Loss (Scaled)")
    axes[1].set_title("Training Curve")
    axes[1].legend()

    # Plot 3: Residual Histogram
    sns.histplot(residuals, bins=50, kde=True, ax=axes[2], color="purple")
    axes[2].axvline(0, color="black", linestyle="--", linewidth=1.5)
    axes[2].set_xlabel("Residual (Actual - Predicted)")
    axes[2].set_ylabel("Frequency")
    axes[2].set_title("Error Distribution")

    plt.tight_layout()
    plt.savefig(hp["plot_path"], dpi=300)
    print(
        f"Saved evaluation plots (Parity, Training Curve, Residuals) to: {hp['plot_path']}"
    )
    plt.show()


if __name__ == "__main__":
    train_magnitude(HYPERPARAMS)
