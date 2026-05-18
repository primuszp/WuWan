from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import WuWan_pavement_forward

DATA_DIR = Path(r"C:\Users\primusz\Desktop\M3_86+600")
OUT_PATH = DATA_DIR / "M3_86+600_WuWan_jo_beallitas.xlsx"
RADIUS_MM = 150.0
N_EVAL = 10


def read_input(path: Path) -> tuple[dict, pd.DataFrame]:
    structure = pd.read_excel(path, sheet_name="Structure", header=None, engine="openpyxl")
    deflection = pd.read_excel(path, sheet_name="Deflection", header=None, engine="openpyxl")
    layers = []
    for row in range(2, 7):
        h_raw = structure.iat[row, 3]
        layers.append(
            {
                "E_MPa": float(structure.iat[row, 1]) / 1000.0,
                "nu": float(structure.iat[row, 2]),
                "h_mm": 0.0 if isinstance(h_raw, str) else float(h_raw) * 1000.0,
            }
        )
    radii_mm = deflection.iloc[1, 2:9].astype(float).to_numpy() * 1000.0
    data = deflection.iloc[3:, 0:9].dropna(how="all").copy()
    data.columns = ["No", "Stress_kPa", *[f"D{i}_um" for i in range(7)]]
    data = data.dropna(subset=["No", "Stress_kPa"])
    data["No"] = data["No"].astype(int)
    data["Stress_MPa"] = data["Stress_kPa"].astype(float) / 1000.0
    for i in range(7):
        data[f"D{i}_um"] = data[f"D{i}_um"].astype(float)
    return {"layers": layers, "radii_mm": radii_mm}, data


def build_arr(meta, stress_mpa, h3_mm, e5_mpa, x):
    layers = meta["layers"]
    e_all = np.array([x[0], x[1], x[2], x[2], e5_mpa], dtype=float)
    arr = np.zeros((11, 8), dtype=float)
    for i, layer in enumerate(layers):
        arr[i + 2, 0] = i + 1
        arr[i + 2, 1] = e_all[i]
        arr[i + 2, 2] = layer["nu"]
        arr[i + 2, 3] = h3_mm if i == 2 else layer["h_mm"]
    r_eval = np.concatenate([meta["radii_mm"], np.full(N_EVAL - len(meta["radii_mm"]), meta["radii_mm"][-1])])
    for j, r in enumerate(r_eval):
        arr[j + 1, 5] = j + 1
        arr[j + 1, 6] = r
    arr[10, 1] = stress_mpa
    arr[10, 3] = RADIUS_MM
    return arr


class Model:
    def __init__(self, meta, stress_mpa, measured_mm, h3_mm, e5_mpa):
        self.meta = meta
        self.stress_mpa = stress_mpa
        self.measured_mm = measured_mm
        self.h3_mm = h3_mm
        self.e5_mpa = e5_mpa
        self.last_log_x = None
        self.last_u = None
        self.last_j = None

    def _calc(self, log_x, grad):
        if self.last_log_x is not None and np.array_equal(log_x, self.last_log_x):
            if not grad or self.last_j is not None:
                return self.last_u, self.last_j
        x = np.exp(log_x)
        arr = build_arr(self.meta, self.stress_mpa, self.h3_mm, self.e5_mpa, x)
        res = WuWan_pavement_forward.Calculation(np.ascontiguousarray(arr), calc_grad=grad)
        u = np.asarray(res.result_displacement[:7], dtype=float)
        j = None
        if grad:
            j_phys = np.asarray(res.J_E[:7, :], dtype=float)
            j = np.column_stack([j_phys[:, 0] * x[0], j_phys[:, 1] * x[1], (j_phys[:, 2] + j_phys[:, 3]) * x[2]])
        self.last_log_x = log_x.copy()
        self.last_u = u
        self.last_j = j
        return u, j

    def fun(self, log_x):
        u, _ = self._calc(log_x, False)
        return (u - self.measured_mm) / self.measured_mm

    def jac(self, log_x):
        _, j = self._calc(log_x, True)
        return j / self.measured_mm[:, None]

    def predict_um(self, log_x):
        u, _ = self._calc(log_x, False)
        return u * 1000.0


def run_case(meta, data, h3_mm, e5_mpa):
    lower = np.array([500.0, 300.0, 30.0])
    upper = np.array([15000.0, 15000.0, 1000.0])
    current = np.clip(np.array([meta["layers"][0]["E_MPa"], meta["layers"][1]["E_MPa"], meta["layers"][2]["E_MPa"]]), lower * 1.001, upper * 0.999)
    rows = []
    for rec in data.itertuples(index=False):
        d_um = np.array([getattr(rec, f"D{i}_um") for i in range(7)], dtype=float)
        model = Model(meta, rec.Stress_MPa, d_um / 1000.0, h3_mm, e5_mpa)
        opt = least_squares(
            model.fun,
            np.log(current),
            jac=model.jac,
            bounds=(np.log(lower), np.log(upper)),
            method="trf",
            x_scale="jac",
            max_nfev=400,
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        x = np.exp(opt.x)
        current = np.clip(x, lower * 1.001, upper * 0.999)
        residual = model.fun(opt.x)
        pred = model.predict_um(opt.x)
        rows.append(
            {
                "No": int(rec.No),
                "E1(kPa)": x[0] * 1000.0,
                "E2(kPa)": x[1] * 1000.0,
                "E3(kPa)": x[2] * 1000.0,
                "E4(kPa)": x[2] * 1000.0,
                "E5(kPa)": e5_mpa * 1000.0,
                "RMS(%)": float(np.sqrt(np.mean(residual**2)) * 100.0),
                **{f"D{i}(x10^-3 mm)": d_um[i] for i in range(7)},
                **{f"Calc D{i}(x10^-3 mm)": pred[i] for i in range(7)},
            }
        )
    return pd.DataFrame(rows)


def summarize(df, h3_mm, e5_mpa, base=None):
    e1 = df["E1(kPa)"] / 1000.0
    e2 = df["E2(kPa)"] / 1000.0
    e3 = df["E3(kPa)"] / 1000.0
    out = {
        "H3_foldmu_mm": h3_mm,
        "E5_fix_MPa": e5_mpa,
        "mean_RMS_pct": df["RMS(%)"].mean(),
        "max_RMS_pct": df["RMS(%)"].max(),
        "p95_RMS_pct": df["RMS(%)"].quantile(0.95),
        "median_E1_MPa": e1.median(),
        "median_E2_MPa": e2.median(),
        "median_E3_E4_MPa": e3.median(),
        "min_E3_E4_MPa": e3.min(),
        "max_E3_E4_MPa": e3.max(),
    }
    if base is not None:
        merged = df.merge(base[["No", "E1(kPa)", "E2(kPa)", "E3(kPa)", "RMS(%)"]], on="No", suffixes=("", "_base"))
        out["mean_RMS_delta_pctpt"] = (merged["RMS(%)"] - merged["RMS(%)_base"]).mean()
        for col in ["E1(kPa)", "E2(kPa)", "E3(kPa)"]:
            out[f"median_{col}_abs_delta_pct"] = ((merged[col] / merged[f"{col}_base"] - 1.0).abs() * 100.0).median()
    return out


def main():
    meta, data = read_input(DATA_DIR / "Elastic_Backcalculation_Input.xlsm")
    base = run_case(meta, data, 4000.0, 50000.0)
    h_values = [4000.0, 3000.0, 2500.0, 2000.0, 1750.0, 1500.0, 1250.0, 1000.0, 800.0, 600.0, 500.0]
    e5_values = [50000.0, 20000.0, 10000.0, 5000.0, 3000.0, 2000.0, 1500.0, 1000.0, 750.0, 500.0, 300.0, 200.0, 150.0, 100.0]
    rows = []
    cases = {}
    for h3, e5 in itertools.product(h_values, e5_values):
        df = run_case(meta, data, h3, e5)
        cases[(h3, e5)] = df
        s = summarize(df, h3, e5, base)
        rows.append(s)
        print(f"H={h3:5.0f} E5={e5:6.0f} meanRMS={s['mean_RMS_pct']:.3f}% dRMS={s['mean_RMS_delta_pctpt']:.3f}")
    summary = pd.DataFrame(rows)
    viable = summary[
        (summary["mean_RMS_delta_pctpt"] <= 0.25)
        & (summary["max_RMS_pct"] <= summary.loc[(summary.H3_foldmu_mm == 4000.0) & (summary.E5_fix_MPa == 50000.0), "max_RMS_pct"].iloc[0] + 1.0)
        & (summary["median_E1(kPa)_abs_delta_pct"] <= 20.0)
        & (summary["median_E2(kPa)_abs_delta_pct"] <= 20.0)
        & (summary["median_E3(kPa)_abs_delta_pct"] <= 20.0)
        & (summary["median_E3_E4_MPa"].between(60.0, 300.0))
    ].copy()
    if viable.empty:
        selected = summary.sort_values(["mean_RMS_delta_pctpt"]).iloc[0]
    else:
        selected = viable.sort_values(["H3_foldmu_mm", "E5_fix_MPa"]).iloc[0]
    key = (float(selected["H3_foldmu_mm"]), float(selected["E5_fix_MPa"]))
    selected_df = cases[key]
    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        pd.DataFrame([selected.to_dict()]).to_excel(writer, sheet_name="Valasztott beallitas", index=False)
        summary.sort_values(["mean_RMS_pct"]).head(30).to_excel(writer, sheet_name="Top beallitasok", index=False)
        selected_df.to_excel(writer, sheet_name="Backcalculation", index=False)
    print("SELECTED", selected.to_dict())
    print(OUT_PATH)


if __name__ == "__main__":
    main()
