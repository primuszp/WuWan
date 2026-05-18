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
OUT_PATH = DATA_DIR / "M85_CKT_WuWan_visszaszamolt_modulusok.xlsx"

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
                "layer": int(structure.iat[row, 0]),
                "E_MPa": float(structure.iat[row, 1]) / 1000.0,
                "nu": float(structure.iat[row, 2]),
                "h_mm": 0.0 if isinstance(h_raw, str) else float(h_raw) * 1000.0,
                "backcalc": int(structure.iat[row, 4]) if pd.notna(structure.iat[row, 4]) else 0,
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


def build_arr(layers: list[dict], stress_mpa: float, radii_mm: np.ndarray, h3_mm: float, e5_mpa: float, x: np.ndarray) -> np.ndarray:
    e_all = np.array([x[0], x[1], x[2], x[2], e5_mpa], dtype=float)
    arr = np.zeros((11, 8), dtype=float)
    for i, layer in enumerate(layers):
        arr[i + 2, 0] = i + 1
        arr[i + 2, 1] = e_all[i]
        arr[i + 2, 2] = layer["nu"]
        arr[i + 2, 3] = h3_mm if i == 2 else layer["h_mm"]
    r_eval = np.concatenate([radii_mm, np.full(N_EVAL - len(radii_mm), radii_mm[-1])])
    for j, r in enumerate(r_eval):
        arr[j + 1, 5] = j + 1
        arr[j + 1, 6] = r
    arr[10, 1] = stress_mpa
    arr[10, 3] = RADIUS_MM
    return arr


class ThreeParamModel:
    def __init__(self, layers, stress_mpa, radii_mm, measured_mm, h3_mm, e5_mpa):
        self.layers = layers
        self.stress_mpa = stress_mpa
        self.radii_mm = radii_mm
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
        arr = build_arr(self.layers, self.stress_mpa, self.radii_mm, self.h3_mm, self.e5_mpa, x)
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
    lower = np.array([500.0, 500.0, 20.0])
    upper = np.array([30000.0, 100000.0, 2000.0])
    current = np.clip(np.array([meta["layers"][0]["E_MPa"], meta["layers"][1]["E_MPa"], meta["layers"][2]["E_MPa"]]), lower * 1.001, upper * 0.999)
    rows = []
    for rec in data.itertuples(index=False):
        d_um = np.array([getattr(rec, f"D{i}_um") for i in range(7)], dtype=float)
        model = ThreeParamModel(meta["layers"], rec.Stress_MPa, meta["radii_mm"], d_um / 1000.0, h3_mm, e5_mpa)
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
        measured = d_um
        rows.append(
            {
                "No": int(rec.No),
                "E1(kPa)": x[0] * 1000.0,
                "E2(kPa)": x[1] * 1000.0,
                "E3(kPa)": x[2] * 1000.0,
                "E4(kPa)": x[2] * 1000.0,
                "E5(kPa)": e5_mpa * 1000.0,
                "RMS(%)": float(np.sqrt(np.mean(residual**2)) * 100.0),
                **{f"D{i}(x10^-3 mm)": measured[i] for i in range(7)},
                **{f"Calc D{i}(x10^-3 mm)": pred[i] for i in range(7)},
                "H3_foldmu_mm": h3_mm,
                "E5_fix_MPa": e5_mpa,
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, base: pd.DataFrame | None = None) -> dict:
    out = {
        "H3_foldmu_mm": df["H3_foldmu_mm"].iloc[0],
        "E5_fix_MPa": df["E5_fix_MPa"].iloc[0],
        "mean_RMS_pct": df["RMS(%)"].mean(),
        "max_RMS_pct": df["RMS(%)"].max(),
        "median_E1_MPa": (df["E1(kPa)"] / 1000.0).median(),
        "median_E2_MPa": (df["E2(kPa)"] / 1000.0).median(),
        "median_E3_E4_MPa": (df["E3(kPa)"] / 1000.0).median(),
        "min_E2_MPa": (df["E2(kPa)"] / 1000.0).min(),
        "min_E3_E4_MPa": (df["E3(kPa)"] / 1000.0).min(),
    }
    if base is not None:
        merged = df.merge(base[["No", "E1(kPa)", "E2(kPa)", "E3(kPa)", "RMS(%)"]], on="No", suffixes=("", "_base"))
        out["mean_RMS_delta_pctpt"] = (merged["RMS(%)"] - merged["RMS(%)_base"]).mean()
        for col in ["E1(kPa)", "E2(kPa)", "E3(kPa)"]:
            out[f"median_{col}_abs_delta_pct"] = ((merged[col] / merged[f"{col}_base"] - 1.0).abs() * 100.0).median()
    return out


def main() -> None:
    meta, data = read_input(DATA_DIR / "1_Elastic_Backcalculation_Input.xlsm")
    base = run_case(meta, data, 1000.0, 500.0)

    h_values = [1000.0, 800.0, 600.0, 500.0, 400.0, 300.0, 250.0, 200.0]
    e5_values = [500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0, 75.0, 50.0]
    summaries = []
    cases = {}
    for h3_mm, e5_mpa in itertools.product(h_values, e5_values):
        df = run_case(meta, data, h3_mm, e5_mpa)
        cases[(h3_mm, e5_mpa)] = df
        summaries.append(summarize(df, base))
        print(f"H={h3_mm:5.0f} mm E5={e5_mpa:6.0f} MPa meanRMS={df['RMS(%)'].mean():.3f}%")

    summary = pd.DataFrame(summaries)
    stable = summary[
        (summary["mean_RMS_delta_pctpt"] <= 0.25)
        & (summary["median_E1(kPa)_abs_delta_pct"] <= 20.0)
        & (summary["median_E2(kPa)_abs_delta_pct"] <= 20.0)
        & (summary["median_E3(kPa)_abs_delta_pct"] <= 20.0)
        & (summary["min_E2_MPa"] > 500.5)
        & (summary["min_E3_E4_MPa"] > 20.5)
    ].copy()
    if stable.empty:
        selected = summary.sort_values(["H3_foldmu_mm", "mean_RMS_delta_pctpt"]).iloc[0]
    else:
        selected = stable.sort_values(["H3_foldmu_mm", "E5_fix_MPa"]).iloc[0]

    h_sel = float(selected["H3_foldmu_mm"])
    e5_sel = float(selected["E5_fix_MPa"])
    selected_df = cases[(h_sel, e5_sel)].copy()

    with pd.ExcelWriter(OUT_PATH, engine="openpyxl") as writer:
        pd.DataFrame([selected.to_dict()]).to_excel(writer, sheet_name="Valasztott parameterek", index=False)
        selected_df.drop(columns=["H3_foldmu_mm", "E5_fix_MPa"]).to_excel(writer, sheet_name="Backcalculation", index=False)

    print(f"SELECTED H={h_sel:.0f} mm E5={e5_sel:.0f} MPa")
    print(OUT_PATH)


if __name__ == "__main__":
    main()
