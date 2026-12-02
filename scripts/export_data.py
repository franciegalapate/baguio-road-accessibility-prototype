"""Export simulation results and model predictions into small web-ready files.

Run once from the repository root whenever the simulation or models change:

    python scripts/export_data.py \
        --preprocessing path/to/preprocessing/processed \
        --simulation path/to/outputs/simulation \
        --hgb path/to/outputs/models/histgradientboosting \
        --rf path/to/outputs/models/random_forest/final \
        --out data

Writes into --out:
    roads.geojson       road segment lines with simulated and predicted loss
    barangays.geojson   barangay boundaries
    hospitals.geojson   hospital entrance points
    landslide.geojson   landslide susceptibility polygons
    closure_impacts.json  per-road list of barangays that lose access
    metrics.json        cross-validation and test metrics for both models
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

WGS84 = "EPSG:4326"
SIMPLIFY_M = 1.5          # line simplification tolerance in metres (projected CRS)
COORD_DECIMALS = 5         # ~1 m precision
MODELS = {"hgb": "HistGradientBoosting", "rf": "Random Forest"}
HAZARD_CLASSES = ["LL", "ML", "HL", "VHL", "DF", "UNKNOWN"]


def rnd(x, n=6):
    """Round floats for compact JSON; keep None for missing values."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), n)


def round_coords(geom_json):
    def walk(c):
        if isinstance(c[0], (list, tuple)):
            return [walk(x) for x in c]
        return [round(c[0], COORD_DECIMALS), round(c[1], COORD_DECIMALS)]
    geom_json["coordinates"] = walk(geom_json["coordinates"])
    return geom_json


def write_geojson(gdf: gpd.GeoDataFrame, prop_cols: list[str], path: Path) -> None:
    features = []
    for _, row in gdf.iterrows():
        geom = row.geometry.__geo_interface__
        geom = round_coords({"type": geom["type"], "coordinates": json.loads(json.dumps(geom["coordinates"]))})
        props = {}
        for c in prop_cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                v = rnd(v)
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.bool_,)):
                v = bool(v)
            elif v is not None and not isinstance(v, (str, int, bool)) and pd.isna(v):
                v = None
            props[c] = v
        features.append({"type": "Feature", "geometry": geom, "properties": props})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":")))
    print(f"  wrote {path.name}: {len(features)} features, {path.stat().st_size / 1e6:.2f} MB")


def load_predictions(model_dir: Path, key: str) -> pd.DataFrame:
    cv = pd.read_csv(model_dir / "cv_predictions.csv")
    test = pd.read_csv(model_dir / "test_predictions.csv")
    cv["split"] = "cv"
    test["split"] = "test"
    both = pd.concat([cv, test], ignore_index=True)
    if both.physical_segment_id.duplicated().any():
        raise ValueError(f"{key}: a segment appears in both CV and test predictions")
    return both.rename(columns={"predicted_accessibility_loss": f"pred_{key}"})[
        ["physical_segment_id", "barangay_id", "split", "cv_fold", "actual_accessibility_loss", f"pred_{key}"]
    ]


def load_metrics(model_dir: Path) -> dict:
    m = pd.read_csv(model_dir / "metrics_summary.csv")
    return {
        r.metric: {"cv_mean": rnd(r.cv_mean, 8), "cv_std": rnd(r.cv_std, 8), "test": rnd(r.test, 8)}
        for r in m.itertuples()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preprocessing", type=Path, required=True, help="preprocessing/processed folder")
    ap.add_argument("--simulation", type=Path, required=True, help="outputs/simulation folder")
    ap.add_argument("--hgb", type=Path, required=True, help="HistGradientBoosting results folder")
    ap.add_argument("--rf", type=Path, required=True, help="Random Forest final results folder")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("Loading inputs...")
    roads = gpd.read_file(args.preprocessing / "physical_road_segments_with_exposure.gpkg")
    barangays = gpd.read_file(args.preprocessing / "barangays_processed.gpkg")
    hospitals = gpd.read_file(args.preprocessing / "hospital_access_points_processed.gpkg")
    landslide = gpd.read_file(args.preprocessing / "landslide_susceptibility_processed.gpkg", layer="susceptibility")
    seg = pd.read_csv(args.simulation / "segment_accessibility_loss.csv")
    hgb = load_predictions(args.hgb, "hgb")
    rf = load_predictions(args.rf, "rf")

    # ---- Barangay boundaries --------------------------------------------------
    barangays = barangays.sort_values("barangay_name").reset_index(drop=True)
    barangays["b"] = barangays.index
    name_to_b = dict(zip(barangays.barangay_name, barangays.b))
    id_to_name = dict(zip(barangays.barangay_id.astype(str), barangays.barangay_name))
    b_out = barangays.to_crs(WGS84)
    b_out["geometry"] = barangays.geometry.simplify(3).to_crs(WGS84)
    b_out = b_out.rename(columns={"barangay_name": "name"})
    print("Exporting...")
    write_geojson(b_out, ["b", "name"], args.out / "barangays.geojson")

    # ---- Road segments ----------------------------------------------------------
    roads = roads.copy()
    roads["geometry"] = roads.geometry.simplify(SIMPLIFY_M)
    preds = hgb.merge(
        rf[["physical_segment_id", "pred_rf", "split"]], on="physical_segment_id", suffixes=("", "_rf")
    )
    if (preds.split != preds.split_rf).any():
        raise ValueError("HGB and RF disagree on which segments are test segments")
    sim_cols = [
        "physical_segment_id", "accessibility_loss", "newly_isolated_origins", "detour_origins",
        "affected_origins", "affected_barangays", "mean_added_distance_m", "max_barangay_loss",
    ]
    r = roads.merge(seg[sim_cols], on="physical_segment_id", how="left").merge(
        preds.drop(columns=["split_rf"]), on="physical_segment_id", how="left"
    )
    simulated = r.accessibility_loss.notna()
    check = r.loc[simulated & r.actual_accessibility_loss.notna()]
    gap = (check.accessibility_loss - check.actual_accessibility_loss).abs().max()
    if gap > 1e-9:
        raise ValueError(f"Simulation target and model 'actual' values differ by {gap}")
    print(f"  simulated segments: {simulated.sum()} of {len(r)}; with predictions: {r.pred_hgb.notna().sum()}")

    # Percentile rank of simulated loss among simulated roads (for the side panel)
    r["sim_pct"] = r.accessibility_loss.rank(pct=True)
    r["home"] = r.barangay_id.map(lambda x: id_to_name.get(str(int(x))) if pd.notna(x) else None)
    r = r.reset_index(drop=True)
    r["i"] = r.index
    out = r.to_crs(WGS84).rename(columns={
        "physical_segment_id": "id", "accessibility_loss": "sim", "pred_hgb": "hgb", "pred_rf": "rf",
        "road_length_m": "len", "highway": "hw", "name": "nm", "newly_isolated_origins": "iso",
        "detour_origins": "det", "affected_barangays": "ab", "mean_added_distance_m": "add",
        "max_barangay_loss": "maxb", "split": "sp", "routing_access_mode": "acc",
    })
    for c in HAZARD_CLASSES:
        out[f"h_{c}"] = out[f"exposure_{c}_share"].round(3)
    out["bridge"] = out.bridge.fillna("").astype(str).ne("")
    keep = ["i", "id", "nm", "hw", "len", "acc", "bridge", "sim", "sim_pct", "hgb", "rf", "sp",
            "home", "iso", "det", "ab", "add", "maxb"] + [f"h_{c}" for c in HAZARD_CLASSES]
    for c in ["iso", "det", "ab"]:
        out[c] = out[c].astype("Int64").astype(object).where(out[c].notna(), None)
    out["nm"] = out.nm.fillna("").astype(str)
    write_geojson(out, keep, args.out / "roads.geojson")

    # ---- Per-closure barangay impacts (non-zero rows only) ------------------------
    seg_index = dict(zip(r.physical_segment_id, r.i))
    impacts: dict[str, list] = {}
    cols = ["physical_segment_id", "barangay", "accessibility_loss", "newly_isolated_origins", "detour_origins"]
    for chunk in pd.read_csv(args.simulation / "barangay_accessibility_loss.csv", usecols=cols, chunksize=200_000):
        chunk = chunk[chunk.accessibility_loss > 0]
        for row in chunk.itertuples(index=False):
            b = name_to_b.get(row.barangay)
            if b is None:
                raise ValueError(f"Unknown barangay name in simulation output: {row.barangay}")
            impacts.setdefault(str(seg_index[row.physical_segment_id]), []).append(
                [int(b), rnd(row.accessibility_loss, 5), int(row.newly_isolated_origins), int(row.detour_origins)]
            )
    for v in impacts.values():
        v.sort(key=lambda x: -x[1])
    p = args.out / "closure_impacts.json"
    p.write_text(json.dumps(impacts, separators=(",", ":")))
    print(f"  wrote {p.name}: {len(impacts)} roads with impacts, {p.stat().st_size / 1e6:.2f} MB")

    # ---- Hospitals and landslide polygons ------------------------------------------
    h = hospitals[hospitals.eligible_for_routing.astype(bool)].to_crs(WGS84)
    write_geojson(h, ["entrance_id", "hospital_name", "entrance_type_reported"], args.out / "hospitals.geojson")
    ls = landslide.copy()
    ls["geometry"] = ls.geometry.simplify(5)
    write_geojson(ls.to_crs(WGS84), ["class_code"], args.out / "landslide.geojson")

    # ---- Metrics ------------------------------------------------------------------
    metrics = {
        "models": {k: {"label": MODELS[k], "metrics": load_metrics(d)} for k, d in [("hgb", args.hgb), ("rf", args.rf)]},
        "counts": {
            "segments_total": int(len(r)),
            "segments_simulated": int(simulated.sum()),
            "segments_test": int((r.split == "test").sum()),
            "segments_cv": int((r.split == "cv").sum()),
            "barangays": int(len(barangays)),
            "hospital_entrances": int(len(h)),
        },
        "top_share": 0.01,
    }
    p = args.out / "metrics.json"
    p.write_text(json.dumps(metrics, indent=1))
    print(f"  wrote {p.name}")
    print("Done.")


if __name__ == "__main__":
    main()
