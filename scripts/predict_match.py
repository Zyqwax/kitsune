"""Tek mac veya bilinmeyen takimlar icin Elo/Form cozuculu tahmin CLI araci.

Kullanim:
    python scripts/predict_match.py --home "T1:galatasaray" --away "N1:psv" --kickoff "2026-11-24T20:00:00Z"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kitsune.config import CLASSES
from kitsune.data.temporal import compute_cutoff, ensure_utc_series
from kitsune.features.elo_form import PointInTimeElo, PointInTimeTeamForm
from kitsune.features.elo_resolver import EloAndFormResolver
from kitsune.features.squad_context import ContextAndMarketFeatureBuilder
from kitsune.models.baselines import EloProbabilityModel
from kitsune.models.goals import BttsModel, GoalRangeModel, OverUnderModel
from kitsune.models.rich_model import EXPANDED_FEATURE_COLS, RichTabularModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Kitsune tek mac 1X2 olasilik ve oran tahmin araci")
    parser.add_argument("--home", required=True, help="Ev sahibi takim (orn. 'T1:galatasaray' veya 'Galatasaray')")
    parser.add_argument("--away", required=True, help="Deplasman takimi (orn. 'N1:psv' veya 'PSV')")
    parser.add_argument("--kickoff", required=True, help="Mac baslangic zamani ISO UTC (orn. 2026-11-24T20:00:00Z)")
    parser.add_argument("--league", default="UEFA", help="Hedef musabaka kodu (varsayilan: UEFA)")
    parser.add_argument("--horizon", default="T-45m", choices=("T-24h", "T-45m"))
    parser.add_argument("--train-from-season", default="2020/21", help="Egitim penceresi baslangic sezonu")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--no-fetch", action="store_true", help="Dis kaynaktan eksik takim verisi cekme")
    args = parser.parse_args()

    resolver = EloAndFormResolver(
        parquet_dir=args.data_dir / "parquet_lake",
        maclar_csv=args.data_dir / "maclar.csv",
        cache_dir=args.data_dir / "raw_cache",
    )
    fx_all, tm_all = resolver.ensure_loaded()
    if fx_all.empty or tm_all.empty:
        raise RuntimeError(f"Gecmis veri bulunamadi: {args.data_dir}")

    target_df, meta = resolver.resolve_match(
        home_team=args.home,
        away_team=args.away,
        kickoff_utc=args.kickoff,
        league_code=args.league,
        horizon=args.horizon,
        allow_fetch=not args.no_fetch,
    )

    cutoff_ts = pd.Timestamp(meta["cutoff_at"])
    ko_s = ensure_utc_series(fx_all["kickoff_utc"])
    fin_s = ensure_utc_series(fx_all["match_finished_at"])
    train_fx = fx_all[
        (fx_all["season"].astype(str) >= args.train_from_season)
        & (ko_s < cutoff_ts)
        & fin_s.notna()
        & (fin_s <= cutoff_ts)
        & fx_all["result_label"].notna()
    ].copy()
    train_fx["cutoff_at"] = [
        compute_cutoff(k, args.horizon, has_exact_kickoff_time=bool(e))
        for k, e in zip(train_fx["kickoff_utc"], train_fx["has_exact_kickoff_time"])
    ]

    elo_tr = PointInTimeElo().compute_features(train_fx, tm_all, mode="historical")
    form_tr = PointInTimeTeamForm().compute_features(train_fx, tm_all, mode="historical")
    ctx_tr = ContextAndMarketFeatureBuilder().compute_features(train_fx, tm_all, mode="historical")
    train_ds = pd.concat(
        [
            train_fx.reset_index(drop=True),
            elo_tr.drop(columns=["fixture_id"]).reset_index(drop=True),
            form_tr.drop(columns=["fixture_id"]).reset_index(drop=True),
            ctx_tr.drop(columns=["fixture_id"]).reset_index(drop=True),
        ],
        axis=1,
    )

    elo_model = EloProbabilityModel().fit(train_ds, train_ds["result_label"])
    rich_model = RichTabularModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True, n_estimators=80).fit(
        train_ds, train_ds["result_label"]
    )
    ou_model = OverUnderModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True).fit(train_ds)
    gr_model = GoalRangeModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True).fit(train_ds)
    btts_model = BttsModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=True).fit(train_ds)

    p_elo = elo_model.predict_proba_adh(target_df)[0]
    p_rich = rich_model.predict_proba_adh(target_df)[0]
    ou_pred = ou_model.predict_ou(target_df)[0]
    gr_pred = gr_model.predict_ranges(target_df)[0]
    btts_pred = btts_model.predict_btts(target_df)[0]

    print(f"\nMac: {meta['home_team_id']} vs {meta['away_team_id']} ({args.league}, kesim: {meta['cutoff_at']})")
    print(
        f"Gecmis mac sayisi -> Ev: {meta['home_matches_found']}, Dep: {meta['away_matches_found']} | "
        f"Elo: {meta['elo_home']:.0f} vs {meta['elo_away']:.0f} (lig-duzeltmeli fark={meta['elo_cross_diff']:+.1f})"
    )
    if meta["fetched_leagues"]:
        print(f"Otomatik tamamlanan ligler: {meta['fetched_leagues']}")

    for m_name, probs in (("RichTabular (Expanded)", p_rich), ("EloProbability (Cross)", p_elo)):
        pa, pd_, ph = float(probs[0]), float(probs[1]), float(probs[2])
        pred = CLASSES[int(np.argmax(probs))]
        print(
            f"  {m_name:24s} | H={ph:.3f} D={pd_:.3f} A={pa:.3f} | "
            f"Oran MS1={1.0/max(ph,1e-6):.2f} MS0={1.0/max(pd_,1e-6):.2f} MS2={1.0/max(pa,1e-6):.2f} | Tahmin={pred}"
        )

    ou_summary = " | ".join(
        f"{ln}U={ou_pred['lines'][ln]['p_over']:.3f}/{ln}A={ou_pred['lines'][ln]['p_under']:.3f}"
        for ln in ("1.5", "2.5", "3.5")
    )
    print(
        f"  {'OverUnder (1.5/2.5/3.5)':24s} | BeklenenGol={ou_pred['expected_total_goals']:.2f} | "
        f"{ou_summary} | Tahmin={ou_pred['pick']}"
    )
    tl = ou_pred.get("team_lines") or {}
    team_ou_summary = " | ".join(
        f"{tl[sk][ln]['over_code']}={tl[sk][ln]['p_over']:.3f}/{tl[sk][ln]['under_code']}={tl[sk][ln]['p_under']:.3f}"
        for sk in ("home", "away")
        for ln in ("0.5", "1.5")
        if ln in (tl.get(sk) or {})
    )
    print(
        f"  {'Team O/U (Ev/Dep 0.5-1.5)':24s} | EvExp={ou_pred['expected_home_goals']:.2f} DepExp={ou_pred['expected_away_goals']:.2f} | "
        f"{team_ou_summary}"
    )
    print(
        f"  {'BTTS (KG Var/Yok)':24s} | Var={btts_pred['p_yes']:.3f} (Oran={btts_pred['odds_yes']:.2f}) | "
        f"Yok={btts_pred['p_no']:.3f} (Oran={btts_pred['odds_no']:.2f}) | Tahmin={btts_pred['pick']}"
    )
    dj_summary = " ".join(
        f"{rng}={obj['prob']:.3f}" for rng, obj in gr_pred["disjoint_ranges"].items()
    )
    pop_summary = " ".join(
        f"{rng}={gr_pred['popular_ranges'][rng]['prob']:.3f}" for rng in ("1-2", "0-2", "3-6")
    )
    print(
        f"  {'GoalRange (Aralik)':24s} | {dj_summary} | Esnek: {pop_summary} | Tahmin={gr_pred['pick']}"
    )


if __name__ == "__main__":
    main()
