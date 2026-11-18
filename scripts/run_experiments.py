"""Yerel CPU uzerinde uctan uca egitim, walk-forward, tarih derinligi ve katki deneyi calistiricisi.

Kullanim:
    python scripts/run_experiments.py --mode synthetic --out-dir artifacts
    python scripts/run_experiments.py --mode csv-dir --data-dir data/football_csv --out-dir artifacts
    python scripts/run_experiments.py --mode maclar-csv --csv-path data/maclar.csv --out-dir artifacts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kitsune.config import ORIGINAL_11_LEAGUES, TARGET_LEAGUES
from kitsune.data.ingestion import (
    build_pilot_coverage_report,
    ingest_combined_maclar_csv,
    ingest_football_data_csv,
)
from kitsune.data.schema import ParquetDuckDBStore
from kitsune.data.temporal import compute_cutoff
from kitsune.evaluation.metrics import evaluate_predictions
from kitsune.evaluation.walk_forward import (
    WalkForwardRunner,
    check_promotion_gate,
    evaluate_common_and_full,
)
from kitsune.features.elo_form import PointInTimeElo, PointInTimeTeamForm
from kitsune.models.baselines import BetaLogisticModel, ClassFrequencyModel, EloProbabilityModel
from kitsune.models.calibration import TemperatureCalibrator
from kitsune.models.dixon_coles import DixonColesModel
from kitsune.models.rich_model import (
    CORE_FEATURE_COLS,
    EXPANDED_FEATURE_COLS,
    XG_FEATURE_COLS,
    FallbackModelRouter,
    MarketAdjustedModel,
    RichTabularModel,
)
from kitsune.pipeline.live import LivePredictionService


def generate_synthetic_pilot_dataset(
    seasons: tuple[str, ...] = ("2021/22", "2022/23", "2023/24", "2024/25", "2025/26", "2026/27"),
    leagues: tuple[str, ...] = ("T1", "E0"),
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Pilot ligler (T1, E0) icin cok sezonlu gercekci sentetik mac, xG ve oran veri seti uretir."""
    rng = np.random.default_rng(seed)
    all_fx, all_tm, all_odds = [], [], []

    for lg in leagues:
        teams = [f"{lg}:team_{i:02d}" for i in range(18)]
        true_att = rng.normal(0.0, 0.35, size=len(teams))
        true_def = rng.normal(0.0, 0.30, size=len(teams))

        for s_idx, szn in enumerate(seasons):
            start_year = 2021 + s_idx
            season_start = pd.Timestamp(f"{start_year}-08-12T16:00:00Z")
            # Cift devreli lig takvimi (alt kumesi ile hizli deney)
            pairs = [(i, j) for i in range(len(teams)) for j in range(len(teams)) if i != j]
            rng.shuffle(pairs)
            pairs = pairs[:180]  # Sezon basina 180 mac
            if szn == "2026/27":
                pairs = pairs[:72]  # Devam eden sezonun bitmis bolumu

            csv_rows = []
            for m_idx, (hi, ai) in enumerate(pairs):
                ko = season_start + pd.Timedelta(days=(m_idx // 9) * 7 + (m_idx % 3))
                lam = float(np.exp(0.32 + true_att[hi] - true_def[ai]))
                mu = float(np.exp(0.05 + true_att[ai] - true_def[hi]))
                hg = int(rng.poisson(lam))
                ag = int(rng.poisson(mu))
                res = "H" if hg > ag else ("A" if ag > hg else "D")

                # Kesim oncesi gercekci piyasa oranlari (%5 marj)
                p_h = max(0.1, min(0.8, 0.45 + 0.15 * (lam - mu)))
                p_a = max(0.1, min(0.8, 0.28 - 0.12 * (lam - mu)))
                p_d = max(0.12, 1.0 - p_h - p_a)
                s = p_h + p_d + p_a
                p_h, p_d, p_a = p_h / s, p_d / s, p_a / s

                csv_rows.append(
                    {
                        "Date": ko.strftime("%d/%m/%Y"),
                        "Time": ko.strftime("%H:%M"),
                        "HomeTeam": teams[hi].split(":")[1],
                        "AwayTeam": teams[ai].split(":")[1],
                        "FTHG": hg,
                        "FTAG": ag,
                        "FTR": res,
                        "HS": int(rng.poisson(6 + 4 * lam)),
                        "AS": int(rng.poisson(5 + 4 * mu)),
                        "HST": int(rng.poisson(2.5 + 2.0 * lam)),
                        "AST": int(rng.poisson(2.0 + 2.0 * mu)),
                        "HC": int(rng.poisson(5)),
                        "AC": int(rng.poisson(4)),
                        "B365H": round(1.0 / (p_h * 1.05), 2),
                        "B365D": round(1.0 / (p_d * 1.05), 2),
                        "B365A": round(1.0 / (p_a * 1.05), 2),
                        "_true_xg_h": round(max(0.05, lam + rng.normal(0.0, 0.25)), 3),
                        "_true_xg_a": round(max(0.05, mu + rng.normal(0.0, 0.25)), 3),
                    }
                )
            raw_df = pd.DataFrame(csv_rows)
            ing = ingest_football_data_csv(
                raw_df, league_code=lg, season=szn, odds_are_closing=False
            )
            fx_df = ing["fixture_version"]
            tm_df = ing["team_match"]
            # Zengin xG kapsamasi son 5 sezonda (2022/23+) ve %90 oranda mevcut olsun (gercekci eksik testi)
            if szn >= "2022/23":
                xg_h_map = dict(zip(fx_df["fixture_id"], raw_df["_true_xg_h"]))
                xg_a_map = dict(zip(fx_df["fixture_id"], raw_df["_true_xg_a"]))
                for r_idx, r in tm_df.iterrows():
                    if rng.random() < 0.90:
                        tm_df.at[r_idx, "xg"] = xg_h_map[r["fixture_id"]] if r["is_home"] else xg_a_map[r["fixture_id"]]
                        tm_df.at[r_idx, "xga"] = xg_a_map[r["fixture_id"]] if r["is_home"] else xg_h_map[r["fixture_id"]]
                        tm_df.at[r_idx, "npxg"] = tm_df.at[r_idx, "xg"] * 0.92
                        tm_df.at[r_idx, "npxga"] = tm_df.at[r_idx, "xga"] * 0.92
            all_fx.append(fx_df)
            all_tm.append(tm_df)
            all_odds.append(ing["odds_snapshot"])

    return {
        "fixture_version": pd.concat(all_fx, ignore_index=True),
        "team_match": pd.concat(all_tm, ignore_index=True),
        "odds_snapshot": pd.concat(all_odds, ignore_index=True),
    }


def load_csv_dir_dataset(data_dir: Path) -> dict[str, pd.DataFrame]:
    """`<league>_<season>.csv` (orn. T1_2024-25.csv) formatindaki yerel CSV dosyalarini yukler."""
    all_fx, all_tm, all_odds = [], [], []
    for csv_path in sorted(data_dir.glob("*.csv")):
        parts = csv_path.stem.split("_", 1)
        lg = parts[0] if parts[0] in TARGET_LEAGUES else "T1"
        szn = parts[1].replace("-", "/") if len(parts) > 1 else "2025/26"
        ing = ingest_football_data_csv(csv_path, league_code=lg, season=szn, odds_are_closing=False)
        all_fx.append(ing["fixture_version"])
        all_tm.append(ing["team_match"])
        all_odds.append(ing["odds_snapshot"])
    if not all_fx:
        raise FileNotFoundError(f"{data_dir} icinde CSV dosyasi bulunamadi.")
    return {
        "fixture_version": pd.concat(all_fx, ignore_index=True),
        "team_match": pd.concat(all_tm, ignore_index=True),
        "odds_snapshot": pd.concat(all_odds, ignore_index=True),
    }


def run_pipeline(tables: dict[str, pd.DataFrame], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    store = ParquetDuckDBStore(out_dir / "parquet_lake", db_path=out_dir / "kitsune.duckdb")

    fx = tables["fixture_version"].copy()
    tm = tables["team_match"].copy()
    odds = tables["odds_snapshot"].copy()

    fx["cutoff_at"] = [
        compute_cutoff(k, "T-45m", has_exact_kickoff_time=bool(e))
        for k, e in zip(fx["kickoff_utc"], fx["has_exact_kickoff_time"])
    ]

    store.write_parquet("fixture_version", fx, partition_cols=("league_code", "season"))
    store.write_parquet("team_match", tm, partition_cols=("league_code", "season"))

    print("[1/5] Kesim-duyarli Elo ve form ozellikleri hesaplaniyor...")
    elo_feat = PointInTimeElo().compute_features(fx, tm, mode="historical")
    form_feat = PointInTimeTeamForm().compute_features(fx, tm, mode="historical")

    # Piyasa ozellikleri (yalniz kesim oncesi kapanis olmayan oranlar)
    from kitsune.features.squad_context import ContextAndMarketFeatureBuilder

    ctx_feat = ContextAndMarketFeatureBuilder().compute_features(
        fx, tm, context_df=None, odds_df=odds, mode="historical"
    )
    dataset = pd.concat(
        [
            fx.reset_index(drop=True),
            elo_feat.drop(columns=["fixture_id"]).reset_index(drop=True),
            form_feat.drop(columns=["fixture_id"]).reset_index(drop=True),
            ctx_feat.drop(columns=["fixture_id"]).reset_index(drop=True),
        ],
        axis=1,
    )

    test_seasons = [s for s in ("2024/25", "2025/26", "2026/27") if s in set(dataset["season"])]
    if not test_seasons:
        all_s = sorted(dataset["season"].unique())
        test_seasons = all_s[-1:]

    print(f"[2/5] Walk-forward degerlendirmesi ({test_seasons})...")
    runner = WalkForwardRunner()
    model_specs = {
        "class_frequency": lambda: ClassFrequencyModel(),
        "elo_prob": lambda: EloProbabilityModel(),
        "beta_logistic": lambda: BetaLogisticModel(),
        "dixon_coles": lambda: DixonColesModel(),
        "rich_core_only": lambda: RichTabularModel(feature_cols=CORE_FEATURE_COLS, use_lightgbm=True),
        "rich_expanded": lambda: RichTabularModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True),
        "rich_core_plus_xg": lambda: RichTabularModel(
            feature_cols=CORE_FEATURE_COLS + XG_FEATURE_COLS, use_lightgbm=True
        ),
        "market_adjusted": lambda: MarketAdjustedModel(),
    }

    reports: dict[str, Any] = {}
    preds_by_model: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for name, factory in model_specs.items():
        try:
            t_df, p_arr, rep = runner.run_season_folds(dataset, factory, test_seasons=test_seasons)
        except ValueError as exc:
            print(f"  - {name}: atlandi ({exc})")
            continue
        reports[name] = rep
        preds_by_model[name] = (t_df, p_arr)
        print(f"  - {name}: n={rep.get('n_matches', 0)}, log_loss={rep.get('log_loss', float('nan')):.4f}")

    dc_rep = reports.get("dixon_coles", {})
    time_split_log_loss = {
        "log_loss_exact_time": dc_rep.get("log_loss_exact_time"),
        "log_loss_missing_time_safe_cutoff": dc_rep.get("log_loss_missing_time_safe_cutoff"),
    }
    if any(v is not None for v in time_split_log_loss.values()):
        print(f"  [Saat Kırılımı] exact={time_split_log_loss['log_loss_exact_time']}, safe_daily={time_split_log_loss['log_loss_missing_time_safe_cutoff']}")

    print("[3/5] Tarih derinligi deneyi (5/10/15/20 veya mevcut sezonlar)...")
    available_train_seasons = max(1, len(set(dataset["season"])) - len(test_seasons))
    depths = tuple(d for d in (5, 10, 15, 20) if d <= available_train_seasons) or tuple(
        sorted({1, min(2, available_train_seasons), available_train_seasons})
    )
    depth_df = runner.run_depth_experiment(
        dataset, lambda: BetaLogisticModel(), test_seasons=test_seasons, depths=depths
    )

    print("[4/5] Iki orneklem, katki (ablation) ve 0.003 gecis kapisi kontrolu...")
    df_core, p_core = preds_by_model["rich_core_only"]
    df_xg, p_xg = preds_by_model["rich_core_plus_xg"]
    if not df_xg.empty and "home_xg_ewm" in df_xg.columns and "away_xg_ewm" in df_xg.columns:
        rich_mask = df_xg["home_xg_ewm"].notna() & df_xg["away_xg_ewm"].notna()
    else:
        rich_mask = pd.Series(False, index=df_xg.index)

    # Fallback router ile iki orneklem degerlendirmesi
    train_all = dataset[~dataset["season"].isin(test_seasons) & dataset["result_label"].notna()]
    test_all = dataset[dataset["season"].isin(test_seasons) & dataset["result_label"].notna()]
    dc_prod = DixonColesModel().fit(train_all)
    rich_prod = RichTabularModel(feature_cols=CORE_FEATURE_COLS + XG_FEATURE_COLS).fit(
        train_all, train_all["result_label"]
    )
    router = FallbackModelRouter(
        core_model=dc_prod, rich_model=rich_prod, required_rich_cols=("home_xg_ewm", "away_xg_ewm")
    )
    routed_test = router.predict_routed(test_all)
    two_sample_rep = evaluate_common_and_full(
        test_all,
        ~routed_test["is_fallback_core"],
        dc_prod.predict_proba_adh(test_all),
        routed_test[["p_away", "p_draw", "p_home"]].to_numpy(),
    )

    gate_xg = (
        check_promotion_gate(
            df_xg.loc[rich_mask],
            "result_label",
            p_core[rich_mask.to_numpy()],
            p_xg[rich_mask.to_numpy()],
            n_boot=200,
        )
        if int(rich_mask.sum()) >= 20
        else {"passed": False, "reason": "Yetersiz ortak xG maci"}
    )

    # Mevcut 11-lig (2006/07+) cekirdek model vs 16-lig (2000/01+) genisletilmis model adil kiyaslama
    baseline_vs_expanded: dict[str, Any] = {}
    base_slice = dataset[
        dataset["league_code"].isin(ORIGINAL_11_LEAGUES) & (dataset["season"].astype(str) >= "2006/07")
    ].copy()
    if not base_slice.empty and "rich_expanded" in preds_by_model:
        try:
            b_df, b_probs, _ = runner.run_season_folds(
                base_slice,
                lambda: RichTabularModel(feature_cols=CORE_FEATURE_COLS, use_lightgbm=True),
                test_seasons=test_seasons,
            )
            e_df, e_probs = preds_by_model["rich_expanded"]
            if not b_df.empty and not e_df.empty:
                b_work = b_df[["fixture_id", "league_code", "season", "kickoff_utc", "result_label"]].copy()
                b_work["b_a"], b_work["b_d"], b_work["b_h"] = b_probs[:, 0], b_probs[:, 1], b_probs[:, 2]
                e_work = pd.DataFrame(
                    {
                        "fixture_id": e_df["fixture_id"].to_numpy(),
                        "e_a": e_probs[:, 0],
                        "e_d": e_probs[:, 1],
                        "e_h": e_probs[:, 2],
                    }
                )
                common_cmp = b_work.merge(e_work, on="fixture_id", how="inner")
                if len(common_cmp) >= 20:
                    pb = common_cmp[["b_a", "b_d", "b_h"]].to_numpy(dtype=float)
                    pe = common_cmp[["e_a", "e_d", "e_h"]].to_numpy(dtype=float)
                    baseline_vs_expanded = {
                        "common_test_matches": int(len(common_cmp)),
                        "baseline_11lg_2006": evaluate_predictions(common_cmp, pb),
                        "expanded_16lg_2000": evaluate_predictions(common_cmp, pe),
                        "promotion_gate": check_promotion_gate(common_cmp, "result_label", pb, pe, n_boot=200),
                    }
                    print(
                        f"  [Adil Kiyaslama n={len(common_cmp)}] "
                        f"eski_11lig={baseline_vs_expanded['baseline_11lg_2006']['log_loss']:.4f} vs "
                        f"yeni_16lig={baseline_vs_expanded['expanded_16lg_2000']['log_loss']:.4f}"
                    )
        except ValueError as exc:
            baseline_vs_expanded = {"error": str(exc)}

    print("[5/5] Pilot kapsama raporu ve ornek canli JSON/CSV teslimi...")
    cov = build_pilot_coverage_report(fx, odds, data_family="odds_1x2", horizon="T-45m")
    cal = TemperatureCalibrator().fit(
        dc_prod.predict_proba_adh(test_all),
        test_all["result_label"],
        horizons=pd.Series(["T-45m"] * len(test_all)),
    )
    live_svc = LivePredictionService(router=router, calibrator=cal)
    sample_test = test_all.tail(5)
    sample_fx = fx[fx["fixture_id"].isin(sample_test["fixture_id"])]
    live_as_of = sample_fx["kickoff_utc"].max() - pd.Timedelta(minutes=44)
    live_svc.generate_predictions(sample_fx, sample_test, horizon="T-45m", as_of=live_as_of)
    json_p, csv_p = live_svc.export_daily_files(out_dir, "local_demo")

    summary = {
        "model_reports": reports,
        "time_split_log_loss": time_split_log_loss,
        "depth_experiment": depth_df.to_dict(orient="records"),
        "two_sample_evaluation": two_sample_rep,
        "xg_promotion_gate": gate_xg,
        "baseline_vs_expanded_comparison": baseline_vs_expanded,
        "coverage_report_rows": len(cov),
        "live_exports": {"json": str(json_p), "csv": str(csv_p)},
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=str, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Tamamlandi! Ozet: {out_dir / 'experiment_summary.json'}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Kitsune yerel deney calistiricisi")
    parser.add_argument("--mode", choices=("synthetic", "csv-dir", "maclar-csv"), default="synthetic")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    if args.mode == "synthetic":
        tables = generate_synthetic_pilot_dataset()
    elif args.mode == "maclar-csv":
        if args.csv_path is None:
            raise ValueError("--mode maclar-csv icin --csv-path gereklidir.")
        tables = ingest_combined_maclar_csv(args.csv_path)
    else:
        if args.data_dir is None:
            raise ValueError("--mode csv-dir icin --data-dir gereklidir.")
        tables = load_csv_dir_dataset(args.data_dir)

    run_pipeline(tables, args.out_dir)


if __name__ == "__main__":
    main()
