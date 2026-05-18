from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import WuWan_pavement_forward

DATA_DIR = Path(r"C:\Users\primusz\Desktop\M85_FZKA")
OUT_DIR = DATA_DIR / "wuwan_analysis"

RADIUS_MM = 150.0
N_EVAL = 10


def read_input(path: Path) -> tuple[dict, pd.DataFrame]:
    structure = pd.read_excel(path, sheet_name="Structure", header=None, engine="openpyxl")
    deflection = pd.read_excel(path, sheet_name="Deflection", header=None, engine="openpyxl")

    layers = []
    for row in range(2, 7):
        layer = int(structure.iat[row, 0])
        e_kpa = float(structure.iat[row, 1])
        nu = float(structure.iat[row, 2])
        h_raw = structure.iat[row, 3]
        h_mm = 0.0 if isinstance(h_raw, str) else float(h_raw) * 1000.0
        backcalc = int(structure.iat[row, 4]) if pd.notna(structure.iat[row, 4]) else 0
        layers.append({"layer": layer, "E_MPa": e_kpa / 1000.0, "nu": nu, "h_mm": h_mm, "backcalc": backcalc})

    radii_mm = deflection.iloc[1, 2:9].astype(float).to_numpy() * 1000.0
    data = deflection.iloc[3:, 0:9].dropna(how="all").copy()
    data.columns = ["No", "Stress_kPa", *[f"D{i}_um" for i in range(7)]]
    data = data.dropna(subset=["No", "Stress_kPa"])
    data["No"] = data["No"].astype(int)
    data["Stress_MPa"] = data["Stress_kPa"].astype(float) / 1000.0
    for i in range(7):
        data[f"D{i}_um"] = data[f"D{i}_um"].astype(float)

    return {"layers": layers, "radii_mm": radii_mm}, data


def read_excel_output(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Backcalculation", header=None, engine="openpyxl")
    header_hits = np.argwhere(raw.eq("No").to_numpy())
    if len(header_hits) == 0:
        raise ValueError(f"No output header row found in {path}")
    hdr_row, _ = header_hits[0]
    cols = raw.iloc[hdr_row].tolist()
    df = raw.iloc[hdr_row + 1 :].copy()
    df.columns = cols
    df = df.dropna(subset=["No"])
    keep = ["No", "E1(kPa)", "E2(kPa)", "E3(kPa)", "E4(kPa)", "E5(kPa)", "RMS(%)"]
    return df[keep].astype(float)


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


def run_case(meta, data, h3_mm, e5_mpa, x_start=None):
    lower = np.array([1000.0, 50.0, 20.0])
    upper = np.array([25000.0, 20000.0, 1500.0])
    x0 = np.array([meta["layers"][0]["E_MPa"], meta["layers"][1]["E_MPa"], meta["layers"][2]["E_MPa"]]) if x_start is None else x_start
    x0 = np.clip(x0, lower * 1.001, upper * 0.999)
    rows = []
    current = x0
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
            max_nfev=300,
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
                "No": rec.No,
                "H3_foldmu_mm": h3_mm,
                "E5_fix_MPa": e5_mpa,
                "E1_MPa": x[0],
                "E2_MPa": x[1],
                "E3_E4_MPa": x[2],
                "E5_MPa": e5_mpa,
                "RMS_pct": float(np.sqrt(np.mean(residual**2)) * 100.0),
                "max_abs_resid_pct": float(np.max(np.abs(residual)) * 100.0),
                "nfev": opt.nfev,
                "status": opt.status,
                **{f"calc_D{i}_um": pred[i] for i in range(7)},
            }
        )
    return pd.DataFrame(rows)


def summarize_case(df: pd.DataFrame, baseline: pd.DataFrame | None = None) -> dict:
    out = {
        "H3_foldmu_mm": df["H3_foldmu_mm"].iloc[0],
        "E5_fix_MPa": df["E5_fix_MPa"].iloc[0],
        "mean_RMS_pct": df["RMS_pct"].mean(),
        "p95_RMS_pct": df["RMS_pct"].quantile(0.95),
        "max_RMS_pct": df["RMS_pct"].max(),
        "median_E1_MPa": df["E1_MPa"].median(),
        "median_E2_MPa": df["E2_MPa"].median(),
        "median_E3_E4_MPa": df["E3_E4_MPa"].median(),
        "min_E3_E4_MPa": df["E3_E4_MPa"].min(),
        "max_E3_E4_MPa": df["E3_E4_MPa"].max(),
    }
    if baseline is not None:
        merged = df.merge(baseline[["No", "RMS_pct", "E1_MPa", "E2_MPa", "E3_E4_MPa"]], on="No", suffixes=("", "_base"))
        out["mean_RMS_delta_vs_base_pctpt"] = (merged["RMS_pct"] - merged["RMS_pct_base"]).mean()
        out["p95_RMS_delta_vs_base_pctpt"] = (merged["RMS_pct"] - merged["RMS_pct_base"]).quantile(0.95)
        for col in ["E1_MPa", "E2_MPa", "E3_E4_MPa"]:
            out[f"median_{col}_rel_delta_vs_base_pct"] = ((merged[col] / merged[f"{col}_base"] - 1.0).abs() * 100.0).median()
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta, data = read_input(DATA_DIR / "1_Elastic_Backcalculation_Input.xlsm")

    excel_summaries = []
    for version in [1, 2]:
        inp_meta, _ = read_input(DATA_DIR / f"{version}_Elastic_Backcalculation_Input.xlsm")
        out = read_excel_output(DATA_DIR / f"{version}_Elastic_Backcalculation_Output.xlsx")
        out_norm = pd.DataFrame(
            {
                "No": out["No"].astype(int),
                "H3_foldmu_mm": inp_meta["layers"][2]["h_mm"],
                "E5_fix_MPa": out["E5(kPa)"] / 1000.0,
                "E1_MPa": out["E1(kPa)"] / 1000.0,
                "E2_MPa": out["E2(kPa)"] / 1000.0,
                "E3_E4_MPa": out["E3(kPa)"] / 1000.0,
                "RMS_pct": out["RMS(%)"],
            }
        )
        excel_summaries.append(summarize_case(out_norm))
        out_norm.to_csv(OUT_DIR / f"excel_v{version}_normalized.csv", index=False)

    baseline = run_case(meta, data, 2000.0, 5000.0)
    baseline.to_csv(OUT_DIR / "wuwan_baseline_H2000_E5_5000.csv", index=False)

    h_values = [2000.0, 1750.0, 1500.0, 1250.0, 1000.0, 800.0, 600.0, 500.0, 400.0, 300.0]
    e5_values = [5000.0, 3000.0, 2000.0, 1500.0, 1000.0, 750.0, 500.0, 300.0, 200.0, 150.0, 100.0]
    summaries = []
    all_detail = []
    t0 = time.time()
    for h3_mm, e5_mpa in itertools.product(h_values, e5_values):
        case = run_case(meta, data, h3_mm, e5_mpa)
        summaries.append(summarize_case(case, baseline))
        all_detail.append(case)
        print(f"H={h3_mm:6.0f} mm E5={e5_mpa:7.0f} MPa meanRMS={case['RMS_pct'].mean():.3f}%")

    summary_df = pd.DataFrame(summaries)
    detail_df = pd.concat(all_detail, ignore_index=True)
    excel_summary_df = pd.DataFrame(excel_summaries)

    summary_df.to_csv(OUT_DIR / "wuwan_grid_summary.csv", index=False)
    detail_df.to_csv(OUT_DIR / "wuwan_grid_detail.csv", index=False)
    excel_summary_df.to_csv(OUT_DIR / "excel_summary.csv", index=False)

    with pd.ExcelWriter(OUT_DIR / "M85_FZKA_wuwan_comparison.xlsx", engine="openpyxl") as writer:
        excel_summary_df.to_excel(writer, sheet_name="Excel output summary", index=False)
        pd.DataFrame([summarize_case(baseline)]).to_excel(writer, sheet_name="WuWan baseline summary", index=False)
        baseline.to_excel(writer, sheet_name="WuWan baseline detail", index=False)
        summary_df.to_excel(writer, sheet_name="WuWan grid summary", index=False)
        detail_df.to_excel(writer, sheet_name="WuWan grid detail", index=False)

    print(f"Finished in {time.time() - t0:.1f}s")
    print(OUT_DIR / "M85_FZKA_wuwan_comparison.xlsx")


if __name__ == "__main__":
    main()
