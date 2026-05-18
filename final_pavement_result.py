from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
OPENPAVE_DIR = Path(r"D:\OneDrive\pyPAVE\openpave_py")

for path in [SRC_DIR, OPENPAVE_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import WuWan_pavement_forward
from openpave import bottom_strain

RADIUS_MM = 150.0
N_EVAL = 10
N_SENSORS = 7


@dataclass
class Candidate:
    version: str
    input_path: Path
    output_path: Path
    meta: dict
    measurements: pd.DataFrame
    baksiplex: pd.DataFrame
    wuwan_backcalc: pd.DataFrame
    final_table: pd.DataFrame
    deflections: pd.DataFrame
    strains: pd.DataFrame
    score: dict


def norm_prefix(path: Path, kind: str) -> str:
    name = path.name
    name = re.sub(rf"{kind}\.xlsm?$", "", name, flags=re.IGNORECASE)
    name = re.sub(rf"{kind}\.xlsx$", "", name, flags=re.IGNORECASE)
    name = name.replace("Elastic_Backcalculation_", "")
    return name.strip("_- ") or "default"


def find_pairs(folder: Path) -> list[tuple[str, Path, Path]]:
    inputs = sorted(folder.glob("*Elastic_Backcalculation_Input.xlsm"))
    outputs = sorted(folder.glob("*Elastic_Backcalculation_Output.xlsx"))
    output_by_prefix = {norm_prefix(p, "Output"): p for p in outputs}
    pairs = []
    for inp in inputs:
        prefix = norm_prefix(inp, "Input")
        out = output_by_prefix.get(prefix)
        if out is None and len(inputs) == 1 and len(outputs) == 1:
            out = outputs[0]
        if out is not None:
            pairs.append((prefix, inp, out))
    return pairs


def read_input(path: Path) -> tuple[dict, pd.DataFrame]:
    structure = pd.read_excel(path, sheet_name="Structure", header=None, engine="openpyxl")
    deflection = pd.read_excel(path, sheet_name="Deflection", header=None, engine="openpyxl")
    layers = []
    for row in range(2, 7):
        h_raw = structure.iat[row, 3]
        h_mm = 0.0 if isinstance(h_raw, str) else float(h_raw) * 1000.0
        backcalc = int(structure.iat[row, 4]) if pd.notna(structure.iat[row, 4]) else 0
        layers.append(
            {
                "layer": int(structure.iat[row, 0]),
                "E0_MPa": float(structure.iat[row, 1]) / 1000.0,
                "nu": float(structure.iat[row, 2]),
                "h_mm": h_mm,
                "backcalc": backcalc,
            }
        )
    radii_mm = deflection.iloc[1, 2 : 2 + N_SENSORS].astype(float).to_numpy() * 1000.0
    data = deflection.iloc[3:, 0 : 2 + N_SENSORS].dropna(how="all").copy()
    data.columns = ["No", "Stress_kPa", *[f"D{i}_um" for i in range(N_SENSORS)]]
    data = data.dropna(subset=["No", "Stress_kPa"])
    data["No"] = data["No"].astype(int)
    data["Stress_MPa"] = data["Stress_kPa"].astype(float) / 1000.0
    for i in range(N_SENSORS):
        data[f"D{i}_um"] = data[f"D{i}_um"].astype(float)
    return {"layers": layers, "radii_mm": radii_mm}, data


def read_baksiplex_output(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Backcalculation", header=None, engine="openpyxl")
    hits = np.argwhere(raw.eq("No").to_numpy())
    if len(hits) == 0:
        raise ValueError(f"No Backcalculation header row found in {path}")
    header_row = int(hits[0][0])
    cols = raw.iloc[header_row].tolist()
    df = raw.iloc[header_row + 1 :].copy()
    df.columns = cols
    df = df.dropna(subset=["No"])
    keep = ["No", "E1(kPa)", "E2(kPa)", "E3(kPa)", "E4(kPa)", "E5(kPa)", "RMS(%)"]
    calc_cols = [c for c in df.columns if isinstance(c, str) and c.startswith("D") and "x10" in c]
    out = df[keep].astype(float)
    out["No"] = out["No"].astype(int)
    return out


def layer_ranges(meta: dict) -> list[tuple[float, float, str]]:
    e0 = [layer["E0_MPa"] for layer in meta["layers"]]
    ranges = [(1000.0, 20000.0, "Aszfalt")]
    if e0[1] >= 2500.0:
        ranges.append((1500.0, 25000.0, "Kötött/CKt jellegű alap"))
    elif e0[1] >= 800.0:
        ranges.append((300.0, 8000.0, "Alapréteg"))
    else:
        ranges.append((100.0, 3000.0, "Szemcsés/gyenge alap"))
    ranges.append((30.0, 700.0, "Földmű"))
    ranges.append((30.0, 700.0, "Alsó földmű/fixált réteg"))
    ranges.append((100.0, 1000.0, "Fix féltér"))
    return ranges


def range_penalty(values: pd.Series, lo: float, hi: float) -> tuple[float, float]:
    x = values.astype(float) / 1000.0
    below = x[x < lo]
    above = x[x > hi]
    out_pct = (len(below) + len(above)) / max(len(x), 1) * 100.0
    rel = 0.0
    if len(below):
        rel += float(np.mean((lo / below - 1.0).clip(lower=0.0)))
    if len(above):
        rel += float(np.mean((above / hi - 1.0).clip(lower=0.0)))
    return out_pct, rel


def build_wuwan_arr(meta: dict, stress_mpa: float, e_mpa: np.ndarray) -> np.ndarray:
    arr = np.zeros((11, 8), dtype=float)
    for i, layer in enumerate(meta["layers"]):
        arr[i + 2, 0] = i + 1
        arr[i + 2, 1] = e_mpa[i]
        arr[i + 2, 2] = layer["nu"]
        arr[i + 2, 3] = layer["h_mm"]
    r_eval = np.concatenate([meta["radii_mm"], np.full(N_EVAL - N_SENSORS, meta["radii_mm"][-1])])
    for j, r in enumerate(r_eval):
        arr[j + 1, 5] = j + 1
        arr[j + 1, 6] = r
    arr[10, 1] = stress_mpa
    arr[10, 3] = RADIUS_MM
    return arr


def wuwan_deflections_um(meta: dict, stress_mpa: float, e_mpa: np.ndarray) -> np.ndarray:
    arr = build_wuwan_arr(meta, stress_mpa, e_mpa)
    result = WuWan_pavement_forward.Calculation(np.ascontiguousarray(arr), calc_grad=False)
    return np.asarray(result.result_displacement[:N_SENSORS], dtype=float) * 1000.0


class WuwanTiedModel:
    def __init__(self, meta: dict, stress_mpa: float, measured_um: np.ndarray, e5_mpa: float):
        self.meta = meta
        self.stress_mpa = stress_mpa
        self.measured_mm = measured_um / 1000.0
        self.e5_mpa = e5_mpa
        self.last_log_x = None
        self.last_u = None
        self.last_j = None

    def _calc(self, log_x: np.ndarray, grad: bool):
        if self.last_log_x is not None and np.array_equal(log_x, self.last_log_x):
            if not grad or self.last_j is not None:
                return self.last_u, self.last_j
        x = np.exp(log_x)
        e_mpa = np.array([x[0], x[1], x[2], x[2], self.e5_mpa], dtype=float)
        arr = build_wuwan_arr(self.meta, self.stress_mpa, e_mpa)
        result = WuWan_pavement_forward.Calculation(np.ascontiguousarray(arr), calc_grad=grad)
        u = np.asarray(result.result_displacement[:N_SENSORS], dtype=float)
        j = None
        if grad:
            j_phys = np.asarray(result.J_E[:N_SENSORS, :], dtype=float)
            j = np.column_stack([j_phys[:, 0] * x[0], j_phys[:, 1] * x[1], (j_phys[:, 2] + j_phys[:, 3]) * x[2]])
        self.last_log_x = log_x.copy()
        self.last_u = u
        self.last_j = j
        return u, j

    def fun(self, log_x: np.ndarray) -> np.ndarray:
        u, _ = self._calc(log_x, False)
        return (u - self.measured_mm) / self.measured_mm

    def jac(self, log_x: np.ndarray) -> np.ndarray:
        _, j = self._calc(log_x, True)
        return j / self.measured_mm[:, None]

    def predict_um(self, log_x: np.ndarray) -> np.ndarray:
        u, _ = self._calc(log_x, False)
        return u * 1000.0


def wuwan_backcalculate_row(meta: dict, stress_mpa: float, measured_um: np.ndarray, baks_e_mpa: np.ndarray) -> dict:
    ranges = layer_ranges(meta)
    lower = np.array([ranges[0][0], ranges[1][0], ranges[2][0]], dtype=float)
    upper = np.array([ranges[0][1], ranges[1][1], ranges[2][1]], dtype=float)
    e5_mpa = float(baks_e_mpa[4])
    x0 = np.clip(np.array([baks_e_mpa[0], baks_e_mpa[1], baks_e_mpa[2]], dtype=float), lower * 1.001, upper * 0.999)
    model = WuwanTiedModel(meta, stress_mpa, measured_um, e5_mpa)
    opt = least_squares(
        model.fun,
        np.log(x0),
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
    pred_um = model.predict_um(opt.x)
    residual = (pred_um - measured_um) / measured_um
    return {
        "E1_WuWan [MPa]": x[0],
        "E2_WuWan [MPa]": x[1],
        "E3_WuWan [MPa]": x[2],
        "E4_WuWan [MPa]": x[2],
        "E5_WuWan_fix [MPa]": e5_mpa,
        "WuWan_backcalc_RMS [%]": float(np.sqrt(np.mean(residual**2)) * 100.0),
        **{f"D{i}_WuWan_backcalc [um]": pred_um[i] for i in range(N_SENSORS)},
    }


def openpave_asphalt_strain_micro(meta: dict, stress_mpa: float, e_mpa: np.ndarray) -> dict:
    if np.any(~np.isfinite(e_mpa)) or np.any(e_mpa <= 0):
        return {
            "Aszfalt_also_exx_microstrain": np.nan,
            "Aszfalt_also_eyy_microstrain": np.nan,
            "Aszfalt_also_ezz_microstrain": np.nan,
            "Aszfalt_also_huzo_microstrain": np.nan,
        }
    layers = []
    for layer, e in zip(meta["layers"], e_mpa):
        layers.append((float(layer["h_mm"]), float(e), float(layer["nu"])))
    layers[-1] = (0.0, layers[-1][1], layers[-1][2])
    exx, eyy, ezz = bottom_strain(layers, stress_mpa, RADIUS_MM, layer_index=0, x=0.0, y=0.0)
    tensile = max(exx, eyy)
    return {
        "Aszfalt_also_exx_microstrain": exx * 1e6,
        "Aszfalt_also_eyy_microstrain": eyy * 1e6,
        "Aszfalt_also_ezz_microstrain": ezz * 1e6,
        "Aszfalt_also_huzo_microstrain": tensile * 1e6,
    }


def evaluate_candidate(version: str, input_path: Path, output_path: Path) -> Candidate:
    meta, measurements = read_input(input_path)
    baks = read_baksiplex_output(output_path)
    merged = measurements.merge(baks, on="No", how="inner")
    if len(merged) == 0:
        raise ValueError(f"No matching measurement rows for {input_path} / {output_path}")

    deflection_rows = []
    strain_rows = []
    final_rows = []
    wuwan_backcalc_rows = []
    rms_wuwan = []
    rms_baks = []
    abs_diff_wuwan_vs_baks = []
    for _, row in merged.iterrows():
        e_mpa = np.array([row[f"E{i}(kPa)"] / 1000.0 for i in range(1, 6)], dtype=float)
        measured = np.array([row[f"D{i}_um"] for i in range(N_SENSORS)], dtype=float)
        if np.any(~np.isfinite(e_mpa)) or np.any(e_mpa <= 0):
            calc_wuwan = np.full(N_SENSORS, np.nan)
            wuwan_rms = np.nan
            wbc = {
                "E1_WuWan [MPa]": np.nan,
                "E2_WuWan [MPa]": np.nan,
                "E3_WuWan [MPa]": np.nan,
                "E4_WuWan [MPa]": np.nan,
                "E5_WuWan_fix [MPa]": e_mpa[4],
                "WuWan_backcalc_RMS [%]": np.nan,
                **{f"D{i}_WuWan_backcalc [um]": np.nan for i in range(N_SENSORS)},
            }
        else:
            calc_wuwan = wuwan_deflections_um(meta, float(row["Stress_MPa"]), e_mpa)
            wbc = wuwan_backcalculate_row(meta, float(row["Stress_MPa"]), measured, e_mpa)
            wuwan_residual = (calc_wuwan - measured) / measured
            wuwan_rms = float(np.sqrt(np.mean(wuwan_residual**2)) * 100.0)
        rms_wuwan.append(wuwan_rms)
        rms_baks.append(float(row["RMS(%)"]))
        final_rows.append(
            {
                "No": int(row["No"]),
                "Stress [MPa]": float(row["Stress_MPa"]),
                "E1_Aszfalt [MPa]": e_mpa[0],
                "E2 [MPa]": e_mpa[1],
                "E3_Foldmu [MPa]": e_mpa[2],
                "E4 [MPa]": e_mpa[3],
                "E5_Felter [MPa]": e_mpa[4],
                "Baksiplex_RMS [%]": float(row["RMS(%)"]),
                "WuWan_RMS [%]": wuwan_rms,
                "WuWan_backcalc_RMS [%]": wbc["WuWan_backcalc_RMS [%]"],
                "E1_WuWan [MPa]": wbc["E1_WuWan [MPa]"],
                "E2_WuWan [MPa]": wbc["E2_WuWan [MPa]"],
                "E3_WuWan [MPa]": wbc["E3_WuWan [MPa]"],
            }
        )
        drow = {"No": int(row["No"])}
        for i in range(N_SENSORS):
            drow[f"D{i}_mert [um]"] = measured[i]
            drow[f"D{i}_WuWan [um]"] = calc_wuwan[i]
            drow[f"D{i}_WuWan_resid [%]"] = (calc_wuwan[i] / measured[i] - 1.0) * 100.0
        deflection_rows.append(drow)
        strain_rows.append({"No": int(row["No"]), **openpave_asphalt_strain_micro(meta, float(row["Stress_MPa"]), e_mpa)})
        wuwan_backcalc_rows.append({"No": int(row["No"]), **wbc})

    ranges = layer_ranges(meta)
    penalty = 0.0
    outlier_parts = []
    for idx, (lo, hi, label) in enumerate(ranges, start=1):
        out_pct, rel = range_penalty(baks[f"E{idx}(kPa)"], lo, hi)
        penalty += out_pct * 0.08 + rel * 20.0
        outlier_parts.append(f"E{idx} {label}: {out_pct:.0f}% tartományon kívül")
    nonpositive_modulus_rows = int((baks[[f"E{i}(kPa)" for i in range(1, 6)]] <= 0).any(axis=1).sum())
    if nonpositive_modulus_rows:
        penalty += nonpositive_modulus_rows * 50.0
        outlier_parts.append(f"{nonpositive_modulus_rows} sorban nem pozitív modulus")

    mean_wbc_rms = float(pd.DataFrame(wuwan_backcalc_rows)["WuWan_backcalc_RMS [%]"].mean())
    if not math.isfinite(mean_wbc_rms):
        mean_wbc_rms = 999.0
    mean_wuwan_rms = float(np.nanmean(rms_wuwan))
    max_wuwan_rms = float(np.nanmax(rms_wuwan))
    if not math.isfinite(mean_wuwan_rms):
        mean_wuwan_rms = 999.0
    if not math.isfinite(max_wuwan_rms):
        max_wuwan_rms = 999.0
    score = {
        "version": version,
        "input_file": input_path.name,
        "output_file": output_path.name,
        "n_measurements": len(merged),
        "mean_Baksiplex_RMS_pct": float(np.mean(rms_baks)),
        "max_Baksiplex_RMS_pct": float(np.max(rms_baks)),
        "mean_WuWan_RMS_pct": mean_wuwan_rms,
        "max_WuWan_RMS_pct": max_wuwan_rms,
        "mean_WuWan_backcalc_RMS_pct": mean_wbc_rms,
        "mean_WuWan_minus_Baksiplex_RMS_pctpt": mean_wuwan_rms - float(np.mean(rms_baks)),
        "realism_penalty": penalty,
        "range_notes": "; ".join(outlier_parts),
    }
    wdf = pd.DataFrame(wuwan_backcalc_rows)
    fdf = pd.DataFrame(final_rows)
    for b_col, w_col, key in [
        ("E1_Aszfalt [MPa]", "E1_WuWan [MPa]", "median_E1_Baksiplex_vs_WuWan_abs_delta_pct"),
        ("E2 [MPa]", "E2_WuWan [MPa]", "median_E2_Baksiplex_vs_WuWan_abs_delta_pct"),
        ("E3_Foldmu [MPa]", "E3_WuWan [MPa]", "median_E3_Baksiplex_vs_WuWan_abs_delta_pct"),
    ]:
        val = float(((fdf[b_col] / fdf[w_col] - 1.0).abs() * 100.0).median())
        score[key] = val if math.isfinite(val) else 999.0
    score["selection_score"] = (
        penalty
        + float(np.mean(rms_baks)) * 0.4
        + score["mean_WuWan_backcalc_RMS_pct"] * 0.5
        + (score["median_E1_Baksiplex_vs_WuWan_abs_delta_pct"] + score["median_E2_Baksiplex_vs_WuWan_abs_delta_pct"] + score["median_E3_Baksiplex_vs_WuWan_abs_delta_pct"]) * 0.08
    )
    return Candidate(
        version=version,
        input_path=input_path,
        output_path=output_path,
        meta=meta,
        measurements=measurements,
        baksiplex=baks,
        wuwan_backcalc=pd.DataFrame(wuwan_backcalc_rows),
        final_table=pd.DataFrame(final_rows),
        deflections=pd.DataFrame(deflection_rows),
        strains=pd.DataFrame(strain_rows),
        score=score,
    )


def write_output(folder: Path, candidates: list[Candidate]) -> Path:
    scores = pd.DataFrame([c.score for c in candidates]).sort_values("selection_score")
    selected = candidates[int(scores.index[0])]
    out = folder / f"{folder.name}_vegleges_eredmeny.xlsx"

    layer_rows = []
    for i, layer in enumerate(selected.meta["layers"], start=1):
        lo, hi, label = layer_ranges(selected.meta)[i - 1]
        layer_rows.append(
            {
                "Layer": i,
                "Tipus": label,
                "Thickness [mm]": layer["h_mm"] if layer["h_mm"] > 0 else "semi-inf",
                "Poisson [-]": layer["nu"],
                "Input estimated E [MPa]": layer["E0_MPa"],
                "Realistic min [MPa]": lo,
                "Realistic max [MPa]": hi,
            }
        )

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        pd.DataFrame([selected.score]).to_excel(writer, sheet_name="Valasztott modell", index=False)
        scores.to_excel(writer, sheet_name="Jeloltek pontozasa", index=False)
        pd.DataFrame(layer_rows).to_excel(writer, sheet_name="Szerkezet", index=False)
        selected.final_table.to_excel(writer, sheet_name="Vegleges modulusok", index=False)
        selected.wuwan_backcalc.to_excel(writer, sheet_name="WuWan visszaszamitas", index=False)
        selected.deflections.to_excel(writer, sheet_name="Behajlasok", index=False)
        selected.strains.to_excel(writer, sheet_name="Aszfalt megnyulas", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Select and validate final Baksiplex/WuWan/OpenPave pavement results.")
    parser.add_argument("folder", type=Path, help="Folder containing Elastic_Backcalculation input/output Excel files.")
    args = parser.parse_args()
    folder = args.folder.resolve()
    pairs = find_pairs(folder)
    if not pairs:
        raise SystemExit(f"No input/output pairs found in {folder}")

    candidates = []
    for version, inp, out in pairs:
        print(f"Processing {version}: {inp.name} / {out.name}")
        candidates.append(evaluate_candidate(version, inp, out))
    output = write_output(folder, candidates)
    selected = min(candidates, key=lambda c: c.score["selection_score"])
    print(f"Selected: {selected.version}")
    print(output)


if __name__ == "__main__":
    main()
