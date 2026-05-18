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

DATA_DIR = Path(r"C:\Users\primusz\Desktop\M85_CKT")
OUT_PATH = DATA_DIR / "M85_CKT_WuWan_jo_beallitas.xlsx"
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


def build_arr(meta, stress_mpa, h1_mm, h3_mm, e5_mpa, x, radii_mm):
    layers = meta["layers"]
    e_all = np.array([x[0], x[1], x[2], x[2], e5_mpa], dtype=float)
    arr = np.zeros((11, 8), dtype=float)
    for i, layer in enumerate(layers):
        arr[i + 2, 0] = i + 1
        arr[i + 2, 1] = e_all[i]
        arr[i + 2, 2] = layer["nu"]
        if i == 0:
            arr[i + 2, 3] = h1_mm
        elif i == 2:
            arr[i + 2, 3] = h3_mm
        else:
            arr[i + 2, 3] = layer["h_mm"]
    r_eval = np.concatenate([radii_mm, np.full(N_EVAL - len(radii_mm), radii_mm[-1])])
    for j, r in enumerate(r_eval):
        arr[j + 1, 5] = j + 1
        arr[j + 1, 6] = r
    arr[10, 1] = stress_mpa
    arr[10, 3] = RADIUS_MM
    return arr


class Model:
    def __init__(self, meta, stress_mpa, measured_mm, h1_mm, h3_mm, e5_mpa):
        self.meta = meta
        self.stress_mpa = stress_mpa
        self.measured_mm = measured_mm
        self.h1_mm = h1_mm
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
        arr = build_arr(self.meta, self.stress_mpa, self.h1_mm, self.h3_mm, self.e5_mpa, x, self.meta["radii_mm"])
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


def run_case(meta, data, h1_mm, h3_mm, e5_mpa, e2_upper_mpa):
    lower = np.array([1000.0, 1500.0, 50.0])
    upper = np.array([20000.0, e2_upper_mpa, 1500.0])
    current = np.clip(np.array([meta["layers"][0]["E_MPa"], min(meta["layers"][1]["E_MPa"], e2_upper_mpa * 0.8), meta["layers"][2]["E_MPa"]]), lower * 1.001, upper * 0.999)
    rows = []
    for rec in data.itertuples(index=False):
        d_um = np.array([getattr(rec, f"D{i}_um") for i in range(7)], dtype=float)
        model = Model(meta, rec.Stress_MPa, d_um / 1000.0, h1_mm, h3_mm, e5_mpa)
        opt = least_squares(
            model.fun,
            np.log(current),
            jac=model.jac,
            bounds=(np.log(lower), np.log(upper)),
            method="trf",
            x_scale="jac",
            max_nfev=500,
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


def metrics(df, h1_mm, h3_mm, e5_mpa, e2_upper_mpa):
    e1 = df["E1(kPa)"] / 1000.0
    e2 = df["E2(kPa)"] / 1000.0
    e3 = df["E3(kPa)"] / 1000.0
    upper_hits = (e2 > e2_upper_mpa * 0.995).mean() * 100.0
    return {
        "H1_aszfalt_mm": h1_mm,
        "H3_foldmu_mm": h3_mm,
        "E5_fix_MPa": e5_mpa,
        "E2_upper_MPa": e2_upper_mpa,
        "mean_RMS_pct": df["RMS(%)"].mean(),
        "max_RMS_pct": df["RMS(%)"].max(),
        "p95_RMS_pct": df["RMS(%)"].quantile(0.95),
        "median_E1_MPa": e1.median(),
        "median_E2_MPa": e2.median(),
        "median_E3_E4_MPa": e3.median(),
        "min_E3_E4_MPa": e3.min(),
        "max_E3_E4_MPa": e3.max(),
        "E2_upper_hit_pct": upper_hits,
    }


def main():
    meta, data = read_input(DATA_DIR / "1_Elastic_Backcalculation_Input.xlsm")
    h1_values = [200.0, 230.0]
    h3_values = [1000.0, 800.0, 600.0, 500.0, 400.0, 300.0]
    e5_values = [800.0, 600.0, 500.0, 400.0, 300.0]
    e2_uppers = [12000.0, 15000.0, 20000.0, 25000.0]
    all_metrics = []
    cases = {}
    for h1, h3, e5, e2_up in itertools.product(h1_values, h3_values, e5_values, e2_uppers):
        df = run_case(meta, data, h1, h3, e5, e2_up)
        m = metrics(df, h1, h3, e5, e2_up)
        all_metrics.append(m)
        cases[(h1, h3, e5, e2_up)] = df
        print(
            f"H1={h1:3.0f} H3={h3:4.0f} E5={e5:4.0f} E2max={e2_up:5.0f} "
            f"meanRMS={m['mean_RMS_pct']:.3f}% E2hit={m['E2_upper_hit_pct']:.0f}%"
        )

    summary = pd.DataFrame(all_metrics)
    viable = summary[
        (summary["mean_RMS_pct"] <= 2.5)
        & (summary["max_RMS_pct"] <= 6.0)
        & (summary["E2_upper_hit_pct"] <= 35.0)
        & (summary["median_E2_MPa"].between(3000.0, 20000.0))
        & (summary["median_E3_E4_MPa"].between(100.0, 700.0))
    ].copy()
    if viable.empty:
        selected = summary.sort_values(["mean_RMS_pct", "E2_upper_hit_pct"]).iloc[0]
    else:
        selected = viable.sort_values(["H3_foldmu_mm", "E5_fix_MPa", "mean_RMS_pct"]).iloc[0]
    key = (
        float(selected["H1_aszfalt_mm"]),
        float(selected["H3_foldmu_mm"]),
        float(selected["E5_fix_MPa"]),
        float(selected["E2_upper_MPa"]),
    )
    selected_df = cases[key]

    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        pd.DataFrame([selected.to_dict()]).to_excel(writer, sheet_name="Valasztott beallitas", index=False)
        summary.sort_values(["mean_RMS_pct"]).head(30).to_excel(writer, sheet_name="Top beallitasok", index=False)
        selected_df.to_excel(writer, sheet_name="Backcalculation", index=False)
    print("SELECTED", selected.to_dict())
    print(OUT_PATH)


if __name__ == "__main__":
    main()
