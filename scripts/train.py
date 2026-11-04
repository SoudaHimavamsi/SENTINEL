#!/usr/bin/env python3
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from cmapss_rul.models.lstm import LSTMRegressor
from cmapss_rul.metrics import regression_metrics, constant_mean_predictor
from cmapss_rul.validation_protocol import multi_cutoff_validation_indices
from cmapss_rul.models.cnn import CNNRegressor
from cmapss_rul.models.cnn_lstm import CNNLSTMRegressor
from cmapss_rul.models.multistep_lstm import MultiStepLSTMRegressor
from cmapss_rul.evaluation import horizon_wise_metrics

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def predict(model, loader, device):
    model.eval(); preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.append(model(xb.to(device)).cpu().numpy())
            targets.append(yb.numpy())
    return np.concatenate(preds), np.concatenate(targets)

def main():
    p = argparse.ArgumentParser(description="Train LSTM with multi-cutoff pseudo-terminal validation.")
    p.add_argument("--data", default="data/C-MAPSS/processed/FD001_windows.npz")
    p.add_argument("--run-dir", default="runs/fd001_sensor_only_v4")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden-size", type=int, default=64)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--cutoff-fractions", default="0.50,0.60,0.70,0.80,0.90")
    p.add_argument("--cnn-channels", type=int, default=64)
    p.add_argument("--loss", choices=["mse", "huber"], default="mse")
    p.add_argument("--huber-delta", type=float, default=10.0)
    p.add_argument(
    "--model",
    choices=["lstm", "cnn", "cnn_lstm", "lstm_multistep"],
    default="lstm",
    )
    p.add_argument("--cnn-lstm-hidden-size", type=int, default=64)
    p.add_argument("--forecast-horizon", type=int, default=5)
    a = p.parse_args()
    set_seed(a.seed)
    fractions = tuple(float(x.strip()) for x in a.cutoff_fractions.split(",") if x.strip())
    run_dir = Path(a.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    with np.load(a.data) as z:
        required = {"X_train","y_train","X_val","y_val","val_units","val_cycles"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"Preprocessed NPZ lacks {sorted(missing)}; rerun preprocessing with updated module.")
        X_train, y_train = z["X_train"], z["y_train"]
        X_val, y_val = z["X_val"], z["y_val"]
        val_units, val_cycles = z["val_units"], z["val_cycles"]
    if len(val_units) != len(y_val) or len(val_cycles) != len(y_val):
        raise ValueError("Validation metadata lengths do not match validation targets.")
    pseudo = multi_cutoff_validation_indices(val_units, val_cycles, fractions)
    ix, y_pseudo = pseudo["indices"], pseudo["targets"]
    n_engines = len(np.unique(val_units))
    counts = {int(uid): int(np.sum(pseudo["unit_ids"] == uid)) for uid in np.unique(pseudo["unit_ids"])}
    baseline_all = regression_metrics(y_val, constant_mean_predictor(y_train, len(y_val)))
    baseline_pseudo = regression_metrics(y_pseudo, constant_mean_predictor(y_train, len(y_pseudo)))
    offsets = np.arange(1, a.forecast_horizon + 1, dtype=np.float32)
    if a.model == "lstm_multistep":
        if a.forecast_horizon < 1:
            raise ValueError("--forecast-horizon must be >= 1.")
        y_train_model = np.maximum(y_train[:, None] - offsets[None, :], 0.0)
        y_val_model = np.maximum(y_val[:, None] - offsets[None, :], 0.0)
        y_pseudo_model = np.maximum(y_pseudo[:, None] - offsets[None, :], 0.0)
    else:
        y_train_model, y_val_model, y_pseudo_model = y_train, y_val, y_pseudo
    with (run_dir/"baseline_validation.json").open("w") as f:
        json.dump({"all_validation_windows": baseline_all,
                   "multi_cutoff_pseudo_terminal": baseline_pseudo,
                   "cutoff_fractions": list(fractions), "points_per_engine": counts}, f, indent=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train_model).float()),
        batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
        generator=torch.Generator().manual_seed(a.seed))
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val_model).float()),
        batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
    if a.model == "lstm":
        model_config = {
            "input_size": X_train.shape[2],
            "hidden_size": a.hidden_size,
            "num_layers": a.num_layers,
            "dropout": a.dropout,
        }
        model = LSTMRegressor(**model_config).to(device)

    elif a.model == "cnn":
        model_config = {
            "input_size": X_train.shape[2],
            "channels": a.cnn_channels,
            "dropout": a.dropout,
        }
        model = CNNRegressor(**model_config).to(device)

    elif a.model == "cnn_lstm":
        model_config = {
            "input_size": X_train.shape[2],
            "channels": a.cnn_channels,
            "hidden_size": a.cnn_lstm_hidden_size,
            "num_layers": 1,
            "dropout": a.dropout,
        }
        model = CNNLSTMRegressor(**model_config).to(device)
    else:
        model_config = {
            "input_size": X_train.shape[2],
            "horizon": a.forecast_horizon,
            "hidden_size": a.hidden_size,
            "num_layers": a.num_layers,
            "dropout": a.dropout,
        }
        model = MultiStepLSTMRegressor(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)

    if a.loss == "mse":
        criterion = nn.MSELoss()
    else:
        criterion = nn.HuberLoss(delta=a.huber_delta)
    history=[]; best_rmse=float("inf"); best_epoch=0; stale=0; started=time.time()
    for epoch in range(1, a.epochs+1):
        model.train(); losses=[]
        for xb,yb in train_loader:
            xb,yb=xb.to(device),yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(xb),yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            losses.append(float(loss.detach().cpu()))
        pred_all, true_all = predict(model,val_loader,device)
        if a.model == "lstm_multistep":
            m_all = horizon_wise_metrics(true_all, pred_all)
            m_pseudo = horizon_wise_metrics(y_pseudo_model, pred_all[ix])
            selection_rmse = m_pseudo["mean_rmse"]
        else:
            m_all = regression_metrics(true_all,pred_all)
            m_pseudo = regression_metrics(y_pseudo,pred_all[ix])
            selection_rmse = m_pseudo["rmse"]
        if a.model == "lstm_multistep":
            all_mae, all_rmse = m_all["mean_mae"], m_all["mean_rmse"]
            pseudo_mae, pseudo_rmse = m_pseudo["mean_mae"], m_pseudo["mean_rmse"]
            pseudo_nasa = m_pseudo["mean_nasa_score"]
        else:
            all_mae, all_rmse = m_all["mae"], m_all["rmse"]
            pseudo_mae, pseudo_rmse = m_pseudo["mae"], m_pseudo["rmse"]
            pseudo_nasa = m_pseudo["nasa_score"]
        row={"epoch":epoch,"train_loss":float(np.mean(losses)),
             "val_all_mae":all_mae,"val_all_rmse":all_rmse,
             "val_pseudo_mae":pseudo_mae,"val_pseudo_rmse":pseudo_rmse,
             "val_pseudo_nasa_score":pseudo_nasa}
        if a.model == "lstm_multistep":
            row["forecast_horizon"] = a.forecast_horizon
            row["val_horizon_mean_rmse"] = m_pseudo["mean_rmse"]
        history.append(row)
        print(f"Epoch {epoch:03d}/{a.epochs} | train MSE {row['train_loss']:.3f} | "
              f"val-all RMSE {row['val_all_rmse']:.3f} | multi-cutoff MAE {row['val_pseudo_mae']:.3f} | "
              f"RMSE {row['val_pseudo_rmse']:.3f} | NASA {row['val_pseudo_nasa_score']:.2f}")
        if selection_rmse < best_rmse:
            best_rmse=selection_rmse; best_epoch=epoch; stale=0
            torch.save({
                "loss_type": a.loss,
                "huber_delta": a.huber_delta if a.loss == "huber" else None,
                "model_type": a.model,
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "seed": a.seed,
                "best_epoch": best_epoch,
                "best_val_pseudo_rmse": best_rmse,
                "validation_protocol": (
                    "fixed multi-cutoff pseudo-terminal points; "
                    "targets from actual cycles"
                ),
            "cutoff_fractions": list(fractions),
            }, run_dir / "best_model.pt")
        else:
            stale+=1
            if stale>=a.patience:
                print(f"Early stopping: multi-cutoff validation RMSE did not improve for {a.patience} epochs.")
                break
    (run_dir/"history.json").write_text(json.dumps(history,indent=2))
    ckpt=torch.load(run_dir/"best_model.pt",map_location=device,weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    pred_all,true_all=predict(model,val_loader,device)
    if a.model == "lstm_multistep":
        m_all = horizon_wise_metrics(true_all, pred_all)
        m_pseudo = horizon_wise_metrics(y_pseudo_model, pred_all[ix])
    else:
        m_all=regression_metrics(true_all,pred_all)
        m_pseudo=regression_metrics(y_pseudo,pred_all[ix])
    summary={"data":str(Path(a.data)),"seed":a.seed,"device":str(device),
        "train_shape":list(X_train.shape),"validation_shape":list(X_val.shape),
        "model_type":a.model,"model_config":model_config,
        "loss":a.loss,"huber_delta":a.huber_delta if a.loss == "huber" else None,
        "forecast_horizon": a.forecast_horizon if a.model == "lstm_multistep" else None,
        "learning_rate":a.lr,"batch_size":a.batch_size,
        "max_epochs":a.epochs,"early_stopping_patience":a.patience,
        "validation_engine_count":n_engines,"pseudo_terminal_points":len(ix),
        "cutoff_fractions":list(fractions),"points_per_engine":counts,
        "checkpoint_selection_metric":"multi-cutoff pseudo-terminal RMSE using actual cycle numbers",
        "best_epoch":best_epoch,"elapsed_seconds":round(time.time()-started,2),
        "baseline_validation_all_windows":baseline_all,"baseline_validation_pseudo_terminal":baseline_pseudo,
        f"{a.model}_validation_all_windows": m_all,
        f"{a.model}_validation_pseudo_terminal": m_pseudo,
        "checkpoint":str(run_dir/"best_model.pt")}
    (run_dir/"training_summary.json").write_text(json.dumps(summary,indent=2))
    print("\\nTraining summary:"); print(json.dumps(summary,indent=2))

if __name__ == "__main__": main()
