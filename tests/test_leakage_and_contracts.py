"""Bolum 2.2 sinif sozlesmesi, bolum 7.7 sentetik sizinti testleri ve model dogrulamalari."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kitsune.config import CLASSES
from kitsune.data.ingestion import (
    build_pilot_coverage_report,
    clean_and_deduplicate_maclar_df,
    convert_footballcsv_mirror_df,
    convert_xgabora_matches_df,
    ingest_combined_maclar_csv,
    ingest_football_data_csv,
    normalize_season_label,
    parse_footballcsv_ucl_zip,
    parse_openfootball_uefa_zip,
)
from kitsune.data.schema import LineupStatus, validate_no_overlapping_membership
from kitsune.data.temporal import compute_cutoff, filter_available_as_of
from kitsune.evaluation.metrics import compute_brier_multiclass, compute_log_loss, compute_rps
from kitsune.evaluation.walk_forward import block_bootstrap_ci, check_promotion_gate, evaluate_common_and_full
from kitsune.features.elo_form import PointInTimeElo, PointInTimeTeamForm
from kitsune.features.elo_resolver import EloAndFormResolver
from kitsune.features.squad_context import (
    ContextAndMarketFeatureBuilder,
    SquadFeatureBuilder,
    normalize_1x2_odds,
)
from kitsune.models.baselines import BetaLogisticModel, ClassFrequencyModel, EloProbabilityModel
from kitsune.models.calibration import TemperatureCalibrator
from kitsune.models.contracts import align_proba_to_adh, probs_to_prediction_df
from kitsune.models.dixon_coles import DixonColesModel
from kitsune.models.rich_model import FallbackModelRouter, MarketAdjustedModel, RichTabularModel
from kitsune.pipeline.live import LivePredictionService


def test_class_alignment_and_single_class_slice_regression() -> None:
    """Bolum 2.2: Model farkli classes_ sirasi verse bile A, D, H ve p_home/p_draw/p_away dogru eslenir."""
    raw = np.array(
        [
            [0.85, 0.05, 0.10],  # H=0.85, A=0.05, D=0.10
            [0.10, 0.80, 0.10],  # H=0.10, A=0.80, D=0.10
            [0.15, 0.10, 0.75],  # H=0.15, A=0.10, D=0.75
        ]
    )
    aligned = align_proba_to_adh(raw, model_classes=["H", "A", "D"])
    # Kanonik sira: (A, D, H)
    assert aligned[0, 2] > 0.80  # H
    assert aligned[1, 0] > 0.75  # A
    assert aligned[2, 1] > 0.70  # D
    assert np.allclose(aligned.sum(axis=1), 1.0)

    named = probs_to_prediction_df(aligned)
    assert named.iloc[0]["p_home"] > 0.80
    assert named.iloc[1]["p_away"] > 0.75
    assert named.iloc[2]["p_draw"] > 0.70

    # Tek sinifli test diliminde log_loss hata vermemeli
    single_slice_loss = compute_log_loss(np.array(["D", "D"]), aligned[[2, 2]])
    assert np.isfinite(single_slice_loss) and single_slice_loss < 0.35

    rps = compute_rps(np.array(["H", "A", "D"]), aligned)
    brier = compute_brier_multiclass(np.array(["H", "A", "D"]), aligned)
    assert 0.0 <= rps <= 1.0 and 0.0 <= brier <= 2.0


def test_same_kickoff_hour_and_target_match_no_leakage() -> None:
    """Bolum 2.3 & 7.7: Ayni saatte oynanan maclar ve hedef mac sonucu Elo/form hesabina sizmaz."""
    ko = pd.Timestamp("2026-10-10T17:00:00Z")
    fin = ko + pd.Timedelta(minutes=115)
    cutoff = compute_cutoff(ko, "T-45m")

    # Iki mac TAM AYNI SAATTE oynaniyor (m1 ve m2) + daha once biten m0
    prev_ko = ko - pd.Timedelta(days=7)
    prev_fin = prev_ko + pd.Timedelta(minutes=115)
    fixtures = pd.DataFrame(
        [
            {
                "fixture_id": "m0",
                "league_code": "T1",
                "season": "2026/27",
                "home_team_id": "T1:a",
                "away_team_id": "T1:b",
                "kickoff_utc": prev_ko,
                "cutoff_at": compute_cutoff(prev_ko, "T-45m"),
                "ft_home_goals": 3.0,
                "ft_away_goals": 0.0,
                "match_finished_at": prev_fin,
                "stats_available_at": prev_fin + pd.Timedelta(hours=1),
            },
            {
                "fixture_id": "m1",
                "league_code": "T1",
                "season": "2026/27",
                "home_team_id": "T1:a",
                "away_team_id": "T1:c",
                "kickoff_utc": ko,
                "cutoff_at": cutoff,
                "ft_home_goals": 0.0,
                "ft_away_goals": 5.0,
                "match_finished_at": fin,
                "stats_available_at": fin + pd.Timedelta(hours=1),
            },
            {
                "fixture_id": "m2",
                "league_code": "T1",
                "season": "2026/27",
                "home_team_id": "T1:b",
                "away_team_id": "T1:d",
                "kickoff_utc": ko,
                "cutoff_at": cutoff,
                "ft_home_goals": 1.0,
                "ft_away_goals": 1.0,
                "match_finished_at": fin,
                "stats_available_at": fin + pd.Timedelta(hours=1),
            },
        ]
    )

    elo = PointInTimeElo().compute_features(fixtures, mode="live")
    # m1 ve m2 icin T-45m kesiminde yalniz m0 islenmis olmali; m1'in 0-5 skoru kendi veya m2 tahminini bozmaz
    assert elo.loc[1, "elo_home_matches"] == 1
    assert elo.loc[1, "elo_home"] > 1500.0  # m0'da T1:a 3-0 kazanmisti
    assert elo.loc[2, "elo_home_matches"] == 1
    assert elo.loc[2, "elo_home"] < 1500.0  # m0'da T1:b kaybetmisti

    # Takim formunda da ayni kesimde sadece m0 gorunmeli ve hedef mac sonucu/puan cezasi sonradan sizmamali
    tm_rows = pd.DataFrame(
        [
            {
                "fixture_id": "m0",
                "team_id": "T1:a",
                "opponent_id": "T1:b",
                "is_home": True,
                "league_code": "T1",
                "season": "2026/27",
                "goals_for": 3.0,
                "goals_against": 0.0,
                "shots": 14.0,
                "shots_against": 4.0,
                "shots_on_target": 7.0,
                "shots_on_target_against": 1.0,
                "corners": 6.0,
                "xg": np.nan,  # Eksik xG sifira cevrilmemeli
                "xga": np.nan,
                "npxg": np.nan,
                "npxga": np.nan,
                "points_deduction": 0.0,
                "match_finished_at": prev_fin,
                "event_at": prev_ko,
                "available_at": prev_fin + pd.Timedelta(hours=1),
                "first_seen_at": prev_fin + pd.Timedelta(hours=1),
            },
            # Kesim sonrasinda aciklanan puan cezasi / gecikmis istatistik
            {
                "fixture_id": "m1",
                "team_id": "T1:a",
                "opponent_id": "T1:c",
                "is_home": True,
                "league_code": "T1",
                "season": "2026/27",
                "goals_for": 0.0,
                "goals_against": 5.0,
                "shots": 2.0,
                "shots_against": 15.0,
                "shots_on_target": 0.0,
                "shots_on_target_against": 8.0,
                "corners": 1.0,
                "xg": 0.2,
                "xga": 3.5,
                "npxg": 0.2,
                "npxga": 3.5,
                "points_deduction": 3.0,
                "match_finished_at": fin,
                "event_at": ko,
                "available_at": fin + pd.Timedelta(hours=2),
                "first_seen_at": fin + pd.Timedelta(hours=2),
            },
        ]
    )
    form = PointInTimeTeamForm().compute_features(fixtures.iloc[[1]], tm_rows, mode="live")
    assert form.iloc[0]["home_goals_for_ewm"] == pytest.approx(3.0)
    assert form.iloc[0]["home_season_points"] == pytest.approx(3.0)
    assert np.isnan(form.iloc[0]["home_xg_ewm"])  # Eksik olcum NaN kalmali


def test_1815_cutoff_lineup_1814_used_1817_ignored_and_future_transfer() -> None:
    """Bolum 5 ornegi & 7.7: 19:00 macinda 18:14'te ulasan 11 kullanilir, 18:17 duzeltmesi sizmaz."""
    ko = pd.Timestamp("2026-11-21T16:00:00Z")  # UTC+3 19:00 -> UTC 16:00, kesim 15:15Z (18:15 TR)
    cutoff = compute_cutoff(ko, "T-45m")
    fx_row = pd.Series(
        {
            "fixture_id": "fx1900",
            "league_code": "T1",
            "home_team_id": "T1:gs",
            "away_team_id": "T1:fb",
            "cutoff_at": cutoff,
        }
    )
    lineups = pd.DataFrame(
        [
            {
                "fixture_id": "fx1900",
                "team_id": "T1:gs",
                "player_id": "p_1814",
                "lineup_kind": "official",
                "is_starter": True,
                "position_group": "FWD",
                "expected_minutes": 90.0,
                "available_at": cutoff - pd.Timedelta(minutes=1),  # 18:14
                "first_seen_at": cutoff - pd.Timedelta(minutes=1),
            },
            {
                "fixture_id": "fx1900",
                "team_id": "T1:gs",
                "player_id": "p_1817_late",
                "lineup_kind": "official",
                "is_starter": True,
                "position_group": "FWD",
                "expected_minutes": 90.0,
                "available_at": cutoff + pd.Timedelta(minutes=2),  # 18:17 -> sizmamali!
                "first_seen_at": cutoff + pd.Timedelta(minutes=2),
            },
        ]
    )
    pm = pd.DataFrame(
        [
            {
                "fixture_id": "old1",
                "player_id": "p_1814",
                "team_id": "T1:gs",
                "league_code": "T1",
                "position_group": "FWD",
                "minutes": 900.0,
                "is_starter": True,
                "xg": 5.0,
                "xa": 2.0,
                "defensive_actions": 10.0,
                "psxg_prevented": 0.0,
                "match_finished_at": ko - pd.Timedelta(days=10),
                "event_at": ko - pd.Timedelta(days=10),
                "available_at": ko - pd.Timedelta(days=10),
                "first_seen_at": ko - pd.Timedelta(days=10),
            },
            {
                "fixture_id": "old1",
                "player_id": "p_1817_late",
                "team_id": "T1:gs",
                "league_code": "T1",
                "position_group": "FWD",
                "minutes": 900.0,
                "is_starter": True,
                "xg": 0.0,
                "xa": 0.0,
                "defensive_actions": 0.0,
                "psxg_prevented": 0.0,
                "match_finished_at": ko - pd.Timedelta(days=10),
                "event_at": ko - pd.Timedelta(days=10),
                "available_at": ko - pd.Timedelta(days=10),
                "first_seen_at": ko - pd.Timedelta(days=10),
            },
        ]
    )
    scen_df, status = SquadFeatureBuilder().build_scenario_table(fx_row, lineups, pm, mode="live")
    assert status == LineupStatus.RESMI.value
    assert scen_df.iloc[0]["home_xi_strength"] > 1.0  # Yalniz p_1814 kullanildi

    # Cift kulup transfer cakisma testi
    bad_membership = pd.DataFrame(
        [
            {
                "player_id": "p1",
                "team_id": "T1:gs",
                "is_primary_club": True,
                "valid_from": "2026-01-01T00:00:00Z",
                "valid_to": "2026-09-01T00:00:00Z",
            },
            {
                "player_id": "p1",
                "team_id": "T1:fb",
                "is_primary_club": True,
                "valid_from": "2026-08-15T00:00:00Z",
                "valid_to": "2027-06-01T00:00:00Z",
            },
        ]
    )
    with pytest.raises(ValueError, match="Cift kulup"):
        validate_no_overlapping_membership(bad_membership)


def test_weather_reanalysis_closing_odds_and_live_vs_historical_parity() -> None:
    """Bolum 7.7: Hava reanalizi ve kapanis oranlari sizmaz; live ve historical esit girdiyle esittir."""
    ko = pd.Timestamp("2026-11-21T17:00:00Z")
    cutoff = compute_cutoff(ko, "T-24h")
    fixtures = pd.DataFrame(
        [
            {
                "fixture_id": "fx1",
                "league_code": "E0",
                "home_team_id": "E0:ars",
                "away_team_id": "E0:che",
                "kickoff_utc": ko,
                "cutoff_at": cutoff,
            }
        ]
    )
    ctx = pd.DataFrame(
        [
            {
                "fixture_id": "fx1",
                "temperature_c": 11.0,
                "precipitation_mm": 0.2,
                "wind_kph": 14.0,
                "is_reanalysis": False,
                "available_at": cutoff - pd.Timedelta(hours=1),
                "first_seen_at": cutoff - pd.Timedelta(hours=1),
                "ingested_at": cutoff - pd.Timedelta(hours=1),
            },
            {
                "fixture_id": "fx1",
                "temperature_c": 99.0,  # Reanaliz -> kesinlikle sizmamali
                "precipitation_mm": 50.0,
                "wind_kph": 90.0,
                "is_reanalysis": True,
                "available_at": cutoff - pd.Timedelta(hours=1),
                "first_seen_at": cutoff - pd.Timedelta(hours=1),
                "ingested_at": cutoff - pd.Timedelta(hours=1),
            },
        ]
    )
    odds = pd.DataFrame(
        [
            {
                "fixture_id": "fx1",
                "bookmaker": "Pinnacle",
                "odds_home": 2.0,
                "odds_draw": 3.5,
                "odds_away": 4.0,
                "is_closing_odds": False,
                "available_at": cutoff - pd.Timedelta(minutes=10),
                "first_seen_at": cutoff - pd.Timedelta(minutes=10),
                "ingested_at": cutoff - pd.Timedelta(minutes=10),
            },
            {
                "fixture_id": "fx1",
                "bookmaker": "Bet365",
                "odds_home": 1.1,  # Kapanis orani -> sizmamali
                "odds_draw": 9.0,
                "odds_away": 15.0,
                "is_closing_odds": True,
                "available_at": cutoff - pd.Timedelta(minutes=5),
                "first_seen_at": cutoff - pd.Timedelta(minutes=5),
                "ingested_at": cutoff - pd.Timedelta(minutes=5),
            },
        ]
    )
    empty_tm = pd.DataFrame(
        columns=["fixture_id", "team_id", "match_finished_at", "event_at", "available_at", "first_seen_at"]
    )
    builder = ContextAndMarketFeatureBuilder()
    live_feat = builder.compute_features(fixtures, empty_tm, context_df=ctx, odds_df=odds, mode="live")
    hist_feat = builder.compute_features(fixtures, empty_tm, context_df=ctx, odds_df=odds, mode="historical")

    assert live_feat.iloc[0]["temperature_c"] == pytest.approx(11.0)
    assert live_feat.iloc[0]["mkt_bookmaker_count"] == 1
    expected_adh = normalize_1x2_odds(2.0, 3.5, 4.0)
    assert live_feat.iloc[0]["mkt_p_home"] == pytest.approx(expected_adh[2])
    pd.testing.assert_frame_equal(live_feat, hist_feat)


def test_postponement_idempotency_rescoring_and_end_to_end_models() -> None:
    """Bolum 8 & 9: Erteleme surumlemesi, idempotent yayin, yedek yönlendirici ve modeller."""
    rng = np.random.default_rng(7)
    teams = ["T1:a", "T1:b", "T1:c", "T1:d", "T1:e", "T1:f"]
    rows = []
    start = pd.Timestamp("2025-08-10T17:00:00Z")
    for idx in range(60):
        h, a = rng.choice(teams, size=2, replace=False)
        ko = start + pd.Timedelta(days=idx * 2)
        hg = int(rng.poisson(1.5))
        ag = int(rng.poisson(1.1))
        res = "H" if hg > ag else ("A" if ag > hg else "D")
        rows.append(
            {
                "Date": ko.strftime("%d/%m/%Y"),
                "Time": ko.strftime("%H:%M"),
                "HomeTeam": h.split(":")[1],
                "AwayTeam": a.split(":")[1],
                "FTHG": hg,
                "FTAG": ag,
                "FTR": res,
                "HS": 12,
                "AS": 9,
                "HST": 5,
                "AST": 3,
                "B365H": 2.1,
                "B365D": 3.3,
                "B365A": 3.5,
            }
        )
    ing = ingest_football_data_csv(pd.DataFrame(rows), league_code="T1", season="2025/26")
    fx = ing["fixture_version"].copy()
    fx["cutoff_at"] = [compute_cutoff(k, "T-45m") for k in fx["kickoff_utc"]]

    elo_f = PointInTimeElo().compute_features(fx, ing["team_match"], mode="historical")
    form_f = PointInTimeTeamForm().compute_features(fx, ing["team_match"], mode="historical")
    feat = pd.concat([fx.reset_index(drop=True), elo_f.drop(columns=["fixture_id"]).reset_index(drop=True), form_f.drop(columns=["fixture_id"]).reset_index(drop=True)], axis=1)
    feat["home_xg_ewm"] = np.where(np.arange(len(feat)) % 3 == 0, np.nan, feat["home_goals_for_ewm"] + 0.1)
    feat["away_xg_ewm"] = np.where(np.arange(len(feat)) % 3 == 0, np.nan, feat["away_goals_for_ewm"] + 0.1)
    feat["mkt_p_away"], feat["mkt_p_draw"], feat["mkt_p_home"] = 0.25, 0.27, 0.48

    train, test = feat.iloc[:45], feat.iloc[45:]
    cf = ClassFrequencyModel().fit(train, train["result_label"])
    elo_m = EloProbabilityModel().fit(train, train["result_label"])
    beta = BetaLogisticModel().fit(train, train["result_label"])
    dc = DixonColesModel().fit(train)
    rich = RichTabularModel(use_lightgbm=False, n_estimators=20).fit(train, train["result_label"])
    mkt_m = MarketAdjustedModel().fit(train, train["result_label"])

    for m in (cf, elo_m, beta, dc, rich, mkt_m):
        p = m.predict_proba_adh(test)
        assert p.shape == (len(test), 3)
        assert np.all(p >= 0.0) and np.allclose(p.sum(axis=1), 1.0)

    router = FallbackModelRouter(core_model=dc, rich_model=rich, required_rich_cols=("home_xg_ewm", "away_xg_ewm"))
    routed = router.predict_routed(test)
    assert routed["is_fallback_core"].any() and (~routed["is_fallback_core"]).any()

    # Kalibrasyon & iki orneklem + gecis kapisi testi
    cal = TemperatureCalibrator().fit(dc.predict_proba_adh(test), test["result_label"], horizons=pd.Series(["T-45m"] * len(test)))
    cal_p = cal.transform(dc.predict_proba_adh(test), horizons=pd.Series(["T-45m"] * len(test)))
    assert np.allclose(cal_p.sum(axis=1), 1.0)

    boot = block_bootstrap_ci(test, test["result_label"], cf.predict_proba_adh(test), cal_p, block_size_matches=5, n_boot=50)
    assert "ci_low" in boot and "ci_high" in boot
    two_s = evaluate_common_and_full(test, ~routed["is_fallback_core"], cf.predict_proba_adh(test), routed[["p_away", "p_draw", "p_home"]].to_numpy())
    assert "common_sample" in two_s and "full_target_sample" in two_s
    gate = check_promotion_gate(test, "result_label", cf.predict_proba_adh(test), cal_p, n_boot=50)
    assert "passed" in gate

    # Canli servis: idempotent yayin, erteleme surumleme ve sonuc duzeltme puanlama
    live_ko = pd.Timestamp("2026-11-21T17:00:00Z")
    live_fx = pd.DataFrame(
        [
            {
                "fixture_id": "live-1",
                "version_id": 1,
                "league_code": "T1",
                "season": "2026/27",
                "home_team_id": "T1:a",
                "away_team_id": "T1:b",
                "kickoff_utc": live_ko,
                "has_exact_kickoff_time": True,
                "available_at": live_ko - pd.Timedelta(days=3),
                "first_seen_at": live_ko - pd.Timedelta(days=3),
                "ingested_at": live_ko - pd.Timedelta(days=3),
            }
        ]
    )
    live_feat = test.iloc[[0]].copy()
    live_feat["fixture_id"] = "live-1"
    svc = LivePredictionService(router=router, calibrator=cal)
    first = svc.generate_predictions(live_fx, live_feat, horizon="T-45m", as_of=live_ko - pd.Timedelta(minutes=44))
    retry = svc.generate_predictions(live_fx, live_feat, horizon="T-45m", as_of=live_ko - pd.Timedelta(minutes=43))
    assert len(first) == 1 and len(retry) == 0  # Yeniden deneme mukerrer uretmez

    # Mac 1 gun ertelenir -> eski tahmin is_superseded=True olur, yeni tahmin acilir
    postponed = live_fx.copy()
    postponed["version_id"] = 2
    postponed["kickoff_utc"] = live_ko + pd.Timedelta(days=1)
    postponed["available_at"] = live_ko - pd.Timedelta(minutes=30)
    postponed["first_seen_at"] = live_ko - pd.Timedelta(minutes=30)
    postponed["ingested_at"] = live_ko - pd.Timedelta(minutes=30)
    all_fx = pd.concat([live_fx, postponed], ignore_index=True)
    second = svc.generate_predictions(all_fx, live_feat, horizon="T-45m", as_of=live_ko + pd.Timedelta(days=1) - pd.Timedelta(minutes=44))
    assert len(second) == 1
    assert svc.records[0]["is_superseded"] is True and svc.records[1]["is_superseded"] is False

    # Pilot kapsama raporu testi
    cov_df = build_pilot_coverage_report(
        expected_fixtures=fx.assign(cutoff_at=fx["cutoff_at"]),
        provider_records=ing["odds_snapshot"],
        data_family="odds",
        horizon="T-45m",
    )
    assert not cov_df.empty and "coverage_pct" in cov_df.columns


def test_maclar_csv_ingestion_and_closing_odds_separation() -> None:
    """Sezon kod normalizasyonu, birlesik maclar.csv alimi ve kapanis oranlarinin ayrilmasi."""
    assert normalize_season_label("0607") == "2006/07"
    assert normalize_season_label("2425") == "2024/25"
    assert normalize_season_label("2024-25") == "2024/25"

    maclar = pd.DataFrame(
        [
            {
                "Lig": "T1",
                "Sezon": "2425",
                "Date": "18/08/2024",
                "Time": np.nan,
                "Referee": "Halil Umut Meler",
                "HomeTeam": "Galatasaray",
                "AwayTeam": "Hatayspor",
                "FTHG": 2,
                "FTAG": 1,
                "FTR": "H",
                "B365H": 1.35,
                "B365D": 5.0,
                "B365A": 8.0,
                "B365CH": 1.30,
                "B365CD": 5.2,
                "B365CA": 9.0,
            }
        ]
    )
    out = ingest_combined_maclar_csv(maclar)
    fx = out["fixture_version"]
    odds = out["odds_snapshot"]

    assert fx.iloc[0]["season"] == "2024/25"
    assert fx.iloc[0]["has_exact_kickoff_time"] == False  # noqa: E712
    assert fx.iloc[0]["referee_id"] == "Halil Umut Meler"
    assert (odds["is_closing_odds"] == False).sum() == 1  # noqa: E712
    assert (odds["is_closing_odds"] == True).sum() == 1  # noqa: E712


def test_dedup_prefers_rich_row_and_cleans_invalid_values() -> None:
    """Kopya maclarda tam istatistikli satir korunur, negatif veya imkansiz degerler temizlenir."""
    mirror_raw = pd.DataFrame(
        [
            {"Date": "Fri Aug 11 2023", "Team 1": "PSV Eindhoven", "FT": "2-0", "HT": "1-0", "Team 2": "FC Utrecht"},
            {"Date": "Sat Aug 12 2023", "Team 1": "Ajax", "FT": "4-1", "HT": "2-0", "Team 2": "Heracles"},
        ]
    )
    conv = convert_footballcsv_mirror_df(mirror_raw, league_code="N1", season_code="2324")
    assert len(conv) == 2
    assert conv.iloc[0]["HTHG"] == 1.0 and conv.iloc[0]["HTAG"] == 0.0

    rich_dup = pd.DataFrame(
        [
            {
                "Date": "11/08/2023",
                "Time": "20:00",
                "HomeTeam": "PSV",
                "AwayTeam": "Utrecht",
                "FTHG": 2,
                "FTAG": 0,
                "FTR": "H",
                "HS": 15,
                "HST": 6,
                "B365H": 1.35,
                "B365D": 5.0,
                "B365A": 8.0,
                "Lig": "N1",
                "Sezon": "2023/24",
            },
            {
                "Date": "13/08/2023",
                "HomeTeam": "Feyenoord",
                "AwayTeam": "Zwolle",
                "FTHG": 1,
                "FTAG": 1,
                "FTR": "D",
                "HS": 4,
                "HST": 9,  # Imkansiz: HST > HS -> NaN olmali
                "B365H": 0.9,  # Gecersiz oran <= 1.0 -> NaN olmali
                "Lig": "N1",
                "Sezon": "2023/24",
            },
        ]
    )
    cleaned = clean_and_deduplicate_maclar_df(pd.concat([conv, rich_dup], ignore_index=True))
    assert len(cleaned) == 3  # PSV-Utrecht tekillestirilmis olmali
    psv_row = cleaned[cleaned["HomeTeam"].isin(["PSV", "PSV Eindhoven"])].iloc[0]
    assert psv_row["HS"] == 15.0 and psv_row["B365H"] == 1.35
    fey_row = cleaned[cleaned["HomeTeam"] == "Feyenoord"].iloc[0]
    assert pd.isna(fey_row["HST"]) and pd.isna(fey_row["B365H"])


def test_expanded_features_and_elo_resolver_no_leakage() -> None:
    """Yeni HT/H2H/kart/ligler-arasi Elo ozellikleri ve EloAndFormResolver kesim kilidi testi."""
    rows = [
        {
            "Date": "01/09/2024", "Time": "18:00", "HomeTeam": "Galatasaray", "AwayTeam": "Fenerbahce",
            "FTHG": 3, "FTAG": 1, "FTR": "H", "HTHG": 2, "HTAG": 0,
            "HS": 14, "AS": 10, "HST": 7, "AST": 3, "HF": 12, "AF": 15, "HY": 2, "AY": 4, "HR": 0, "AR": 1,
        },
        {
            # Gelecekteki mac (hedef mac 2024-10-01 sonrasinda): kesinlikle dislanmali!
            "Date": "10/10/2024", "Time": "18:00", "HomeTeam": "Galatasaray", "AwayTeam": "Fenerbahce",
            "FTHG": 0, "FTAG": 5, "FTR": "A", "HTHG": 0, "HTAG": 3,
            "HS": 5, "AS": 18, "HST": 1, "AST": 9, "HF": 18, "AF": 8, "HY": 5, "AY": 1, "HR": 1, "AR": 0,
        },
    ]
    ing = ingest_football_data_csv(pd.DataFrame(rows), league_code="T1", season="2024/25")
    n1_rows = [
        {
            "Date": "02/09/2024", "Time": "18:00", "HomeTeam": "PSV", "AwayTeam": "Ajax",
            "FTHG": 2, "FTAG": 0, "FTR": "H", "HTHG": 1, "HTAG": 0,
            "HS": 12, "AS": 8, "HST": 6, "AST": 2, "HF": 10, "AF": 11, "HY": 1, "AY": 2, "HR": 0, "AR": 0,
        }
    ]
    ing_n1 = ingest_football_data_csv(pd.DataFrame(n1_rows), league_code="N1", season="2024/25")
    fx_all = pd.concat([ing["fixture_version"], ing_n1["fixture_version"]], ignore_index=True)
    tm_all = pd.concat([ing["team_match"], ing_n1["team_match"]], ignore_index=True)

    resolver = EloAndFormResolver(fixtures_df=fx_all, team_matches_df=tm_all)
    feat_t1, meta_t1 = resolver.resolve_match(
        "T1:galatasaray", "T1:fenerbahce", kickoff_utc="2024-10-01T18:00:00Z", league_code="T1", allow_fetch=False
    )
    assert meta_t1["home_matches_found"] == 1
    assert meta_t1["away_matches_found"] == 1
    assert feat_t1.iloc[0]["h2h_matches"] == 1
    assert feat_t1.iloc[0]["h2h_home_gd_shrunk"] == pytest.approx(2.0 / 5.0)
    assert feat_t1.iloc[0]["home_ht_goals_for_ewm"] == pytest.approx(2.0)
    assert feat_t1.iloc[0]["home_2h_goals_for_ewm"] == pytest.approx(1.0)
    assert feat_t1.iloc[0]["home_shot_acc_ewm"] == pytest.approx(0.5)
    assert feat_t1.iloc[0]["away_cards_ewm"] == pytest.approx(7.0)  # 4 sari + 3*1 kirmizi

    # Ligler arasi Elo kalibrasyonu (T1=1460 vs N1=1490): elo_cross_diff, elo_diff'ten -30 puan dusuk olmali
    feat_uefa, _ = resolver.resolve_match(
        "T1:galatasaray", "N1:psv", kickoff_utc="2024-10-01T18:00:00Z", league_code="UEFA", allow_fetch=False
    )
    assert (feat_uefa.iloc[0]["elo_cross_diff"] - feat_uefa.iloc[0]["elo_diff"]) == pytest.approx(-30.0)


def test_convert_xgabora_matches_df_and_rich_dedup() -> None:
    """xgabora Matches.csv donusturme, Temmuz 2020 COVID sezon duzeltmesi ve hakem/kapanis onceligi."""
    xg_raw = pd.DataFrame(
        [
            {
                "Division": "N1", "MatchDate": "2025-10-18", "MatchTime": "20:00:00",
                "HomeTeam": "PSV", "AwayTeam": "Ajax", "FTHome": 3.0, "FTAway": 1.0,
                "HTHome": 1.0, "HTAway": 0.0, "HomeShots": 16.0, "AwayShots": 8.0,
                "HomeTarget": 7.0, "AwayTarget": 3.0, "HomeYellow": 1.0, "AwayYellow": 3.0,
                "OddHome": 1.65, "OddDraw": 4.2, "OddAway": 4.8,
            },
            {
                "Division": "D1", "MatchDate": "2020-07-05", "MatchTime": "15:30:00",
                "HomeTeam": "MGladbach", "AwayTeam": "Leverkusen", "FTHome": 1.0, "FTAway": 2.0,
                "HomeShots": 11.0, "OddHome": 2.3, "OddDraw": 3.5, "OddAway": 2.9,
            },
        ]
    )
    conv = convert_xgabora_matches_df(xg_raw, leagues=["N1", "D1"], start_year=2000, end_year=2026)
    assert len(conv) == 2
    n1_row = conv[conv["Lig"] == "N1"].iloc[0]
    assert n1_row["Sezon"] == "2025/26" and n1_row["Time"] == "20:00" and n1_row["B365H"] == 1.65
    d1_row = conv[conv["Lig"] == "D1"].iloc[0]
    assert d1_row["Sezon"] == "2019/20"  # COVID Temmuz 2020 -> 2019/20

    # Orijinal maclar.csv satiri (Referee + B365CH iceren) ayni macin xgabora kopyasina ustun gelmeli
    orig = pd.DataFrame(
        [
            {
                "Date": "05/07/2020", "Time": "15:30", "Referee": "Felix Brych",
                "HomeTeam": "M'gladbach", "AwayTeam": "Leverkusen", "FTHG": 1, "FTAG": 2, "FTR": "A",
                "HS": 11, "B365H": 2.3, "B365D": 3.5, "B365A": 2.9, "B365CH": 2.25, "B365CD": 3.6, "B365CA": 3.0,
                "Lig": "D1", "Sezon": "2019/20",
            }
        ]
    )
    deduped = clean_and_deduplicate_maclar_df(pd.concat([conv[conv["Lig"] == "D1"], orig], ignore_index=True))
    assert len(deduped) == 1
    assert deduped.iloc[0]["Referee"] == "Felix Brych" and deduped.iloc[0]["B365CH"] == 2.25


def test_uefa_parsers_and_cross_competition_team_id(tmp_path) -> None:
    """openfootball/footballcsv UEFA ayristiricilari, a.e.t. 90dk skoru ve yerel team_id eslesmesi."""
    import zipfile

    of_zip = tmp_path / "openfootball.zip"
    cl_txt = (
        "= UEFA Champions League 2023/24\n\n"
        "  Tue Sep 19 2023\n"
        "    21:00  Real Madrid CF (ESP)   v FC Bayern München (GER)    2-1 (0-0)\n"
        "  Wed Apr 17 2024\n"
        "    21:00  Manchester City FC (ENG) v Real Madrid CF (ESP)    3-4 pen. 1-1 a.e.t. (1-1, 0-1)\n"
    )
    conf_txt = (
        "= UEFA Conference League 2023/24\n\n"
        "  Thu Oct 5 2023\n"
        "    18:45  ŠK Slovan Bratislava (SVK) v FK Bodø/Glimt (NOR)   1-2 (0-1)\n"
    )
    with zipfile.ZipFile(of_zip, "w") as zf:
        zf.writestr("champions-league-master/2023-24/cl.txt", cl_txt)
        zf.writestr("champions-league-master/2023-24/conf.txt", conf_txt)

    df_of = parse_openfootball_uefa_zip(of_zip, start_year=2023, end_year=2024)
    assert len(df_of) == 3
    aet_row = df_of[df_of["Date"] == "17/04/2024"].iloc[0]
    assert aet_row["FTHG"] == 1 and aet_row["FTAG"] == 1 and aet_row["FTR"] == "D"
    assert aet_row["HTHG"] == 0.0 and aet_row["HTAG"] == 1.0

    fcsv_zip = tmp_path / "fcsv.zip"
    champs_csv = (
        "Stage,Round,Group,Date,Team 1,FT,HT,Team 2,∑FT,ET,P,Comments\n"
        "Group,MD1,A,(Tue) 18 Sep 2007 (W38),FC Porto › POR (1),1-1,1-1,Liverpool FC › ENG (1),,,,\n"
    )
    with zipfile.ZipFile(fcsv_zip, "w") as zf:
        zf.writestr("europe-champions-league-master/2007-08/champs.csv", champs_csv)

    df_fc = parse_footballcsv_ucl_zip(fcsv_zip, start_year=2000, end_year=2015)
    assert len(df_fc) == 1 and df_fc.iloc[0]["Lig"] == "UCL" and df_fc.iloc[0]["Sezon"] == "2007/08"

    # Kanonik team_id eslesmesi: ayni ulke/takim farkli lig ve UEFA'da tek ID uretmeli
    ing = ingest_combined_maclar_csv(pd.concat([df_of, df_fc], ignore_index=True))
    fids = set(ing["fixture_version"]["home_team_id"]) | set(ing["fixture_version"]["away_team_id"])
    assert "SP1:real_madrid" in fids
    assert "D1:bayern_munich" in fids
    assert "E0:man_city" in fids
    assert "SVK:slovan_bratislava" in fids
    assert "NOR:bodo_glimt" in fids
    assert "P1:porto" in fids
    assert "E0:liverpool" in fids

    # Almanca Eszett (ß -> ss) kontrolu
    from kitsune.data.ingestion import _canonical_team_id
    assert _canonical_team_id("D2", "Preußen Münster") == "D1:preussen_munster"


def test_openai_compatible_api_and_webui_endpoints(tmp_path) -> None:
    """OpenAI uyumlu /v1/models, /v1/chat/completions, /v1/predict, /v1/teams, /health ve Web UI HTML testi."""
    import json
    import threading
    import urllib.request

    from web.server import KitsuneAPIService, create_http_server
    from kitsune.models.rich_model import EXPANDED_FEATURE_COLS

    rng = np.random.default_rng(11)
    teams = ["Galatasaray", "Fenerbahce", "Besiktas", "Trabzonspor"]
    rows = []
    start = pd.Timestamp("2025-08-10T18:00:00Z")
    for idx in range(40):
        h, a = rng.choice(teams, size=2, replace=False)
        ko = start + pd.Timedelta(days=idx * 2)
        hg, ag = int(rng.poisson(1.5)), int(rng.poisson(1.1))
        rows.append(
            {
                "Date": ko.strftime("%d/%m/%Y"), "Time": "18:00",
                "HomeTeam": h, "AwayTeam": a, "FTHG": hg, "FTAG": ag,
                "FTR": "H" if hg > ag else ("A" if ag > hg else "D"),
                "HTHG": min(hg, 1), "HTAG": min(ag, 1),
                "HS": 12, "AS": 9, "HST": 5, "AST": 3, "HF": 10, "AF": 12, "HY": 2, "AY": 2, "HR": 0, "AR": 0,
            }
        )
    ing = ingest_football_data_csv(pd.DataFrame(rows), league_code="T1", season="2025/26")
    fx = ing["fixture_version"].copy()
    tm = ing["team_match"].copy()
    fx["cutoff_at"] = [compute_cutoff(k, "T-45m") for k in fx["kickoff_utc"]]

    elo_f = PointInTimeElo().compute_features(fx, tm, mode="historical")
    form_f = PointInTimeTeamForm().compute_features(fx, tm, mode="historical")
    ctx_f = ContextAndMarketFeatureBuilder().compute_features(fx, tm, mode="historical")
    ds = pd.concat(
        [
            fx.reset_index(drop=True),
            elo_f.drop(columns=["fixture_id"]).reset_index(drop=True),
            form_f.drop(columns=["fixture_id"]).reset_index(drop=True),
            ctx_f.drop(columns=["fixture_id"]).reset_index(drop=True),
        ],
        axis=1,
    )

    elo_m = EloProbabilityModel().fit(ds, ds["result_label"])
    rich_m = RichTabularModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=False, n_estimators=10).fit(
        ds, ds["result_label"]
    )
    resolver = EloAndFormResolver(fixtures_df=fx, team_matches_df=tm, cache_dir=tmp_path / "cache")
    svc = KitsuneAPIService(
        data_dir=tmp_path, artifacts_dir=tmp_path, resolver=resolver, rich_model=rich_m, elo_model=elo_m
    )
    svc.initialize()

    srv = create_http_server(svc, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            landing_html = r.read().decode("utf-8")
            assert r.status == 200 and 'id="landingPage"' in landing_html
            assert 'id="appShell"' not in landing_html and 'id="authModal"' not in landing_html
            assert 'href="/app"' in landing_html and 'Tahminlere başla' in landing_html
            assert '<script src=' not in landing_html
            assert 'landingStatsBadge' not in landing_html and 'modelCardsGrid' not in landing_html
            assert 'Point-in-Time' not in landing_html
            for slug, name in (("rich", "Rich"), ("elo", "Elo"), ("pulse", "Pulse"), ("spectrum", "Spectrum"), ("sync", "Sync")):
                assert f'src="/model-icons/{slug}.svg"' in landing_html
                assert f'<h3>{name}</h3>' in landing_html
            assert 'src="/app.js"' not in landing_html
        with urllib.request.urlopen(f"{base}/app") as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "Kitsune" in html and "homeList" in html
            assert 'id="landingPage"' not in html and 'id="appShell" class="app-shell"' in html
            assert 'href="/"' in html and 'src="/app.js"' in html
            assert 'src="/landing.js"' not in html
            assert "OpenAI Chat / API Testi" not in html
            assert 'id="modelSel"' not in html and 'id="resultModelTabs"' in html
            assert '<details id="lineupDetails"' in html and '<details id="lineupDetails" open' not in html

        with urllib.request.urlopen(f"{base}/health") as r:
            h_json = json.loads(r.read().decode("utf-8"))
            assert h_json["status"] == "ok" and h_json["total_matches"] == 40

        with urllib.request.urlopen(f"{base}/v1/models") as r:
            m_json = json.loads(r.read().decode("utf-8"))
            assert {m["id"] for m in m_json["data"]} == {
                "kitsune-rich-v1",
                "kitsune-elo-v1",
                "kitsune-pulse-v1",
                "kitsune-spectrum-v1",
                "kitsune-sync-v1",
            }
            assert {m["id"]: m["name"] for m in m_json["data"]} == {
                "kitsune-rich-v1": "Kitsune Rich v1",
                "kitsune-elo-v1": "Kitsune Elo v1",
                "kitsune-pulse-v1": "Kitsune Pulse v1",
                "kitsune-spectrum-v1": "Kitsune Spectrum v1",
                "kitsune-sync-v1": "Kitsune Sync v1",
            }
            assert all(m.get("predicts") and m.get("description") for m in m_json["data"])
            for model in m_json["data"]:
                assert model["icon"].startswith("/model-icons/")
                with urllib.request.urlopen(f"{base}{model['icon']}") as r:
                    assert r.headers.get_content_type() == "image/svg+xml"
                    assert 'viewBox="0 0 100 100"' in r.read().decode("utf-8")

        with urllib.request.urlopen(f"{base}/v1/teams?league=T1") as r:
            t_json = json.loads(r.read().decode("utf-8"))
            assert len(t_json["teams"]) == 4

        req_p0 = urllib.request.Request(
            f"{base}/v1/predict",
            data=json.dumps(
                {"home": "Galatasaray", "away": "Fenerbahce", "league_code": "T1", "draw_margin": 0.0, "allow_fetch": False}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_p0) as r:
            p0_json = json.loads(r.read().decode("utf-8"))
            r0 = p0_json["models"]["kitsune-rich-v1"]
            assert abs(r0["p_home"] + r0["p_draw"] + r0["p_away"] - 1.0) < 1e-3

        req_p1 = urllib.request.Request(
            f"{base}/v1/predict",
            data=json.dumps(
                {"home": "Galatasaray", "away": "Fenerbahce", "league_code": "T1", "draw_margin": 0.25, "allow_fetch": False}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_p1) as r:
            p1_json = json.loads(r.read().decode("utf-8"))
            r1 = p1_json["models"]["kitsune-rich-v1"]
            assert abs(r1["p_home"] + r1["p_draw"] + r1["p_away"] - 1.0) < 1e-3
            assert r1["p_draw"] > r0["p_draw"]
            assert r1["odds_ms0"] < r0["odds_ms0"]

        req_p2 = urllib.request.Request(
            f"{base}/v1/predict",
            data=json.dumps(
                {"home": "Galatasaray", "away": "Fenerbahce", "league_code": "T1", "draw_margin": 0.40, "allow_fetch": False}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_p2) as r:
            p2_json = json.loads(r.read().decode("utf-8"))
            r2 = p2_json["models"]["kitsune-rich-v1"]
            assert abs(r2["p_home"] + r2["p_draw"] + r2["p_away"] - 1.0) < 1e-3
            assert r2["p_draw"] > r1["p_draw"]
            assert r2["balanced_pick"] == "D"

        req_c = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({
                "model": "kitsune-rich-v1",
                "messages": [{"role": "user", "content": "Galatasaray vs Fenerbahce 2026-11-24"}],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_c) as r:
            c_json = json.loads(r.read().decode("utf-8"))
            assert c_json["object"] == "chat.completion"
            assert "MS1" in c_json["choices"][0]["message"]["content"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_live_fixtures_and_matchday_lineup_prediction(tmp_path) -> None:
    """Canli fikstur listesi, tahmini/resmi kadro + yedek ve kadro bazli 1X2 duzeltmesi dogrulanir."""
    import json
    import threading
    import urllib.request

    from web.server import KitsuneAPIService, create_http_server
    from kitsune.data.live_feed import LiveFixtureAndSquadFeed, apply_squad_probability_shift
    from kitsune.models.rich_model import EXPANDED_FEATURE_COLS

    def _mk_athlete(pid: str, name: str, pos: str, apps: int, subs: int, goals: int = 0, assists: int = 0, saves: int = 0) -> dict:
        return {
            "id": pid,
            "displayName": name,
            "jersey": pid,
            "headshot": {"href": f"https://a.espncdn.com/i/headshots/soccer/players/full/{pid}.png"},
            "position": {"abbreviation": pos},
            "statistics": {
                "splits": {
                    "categories": [
                        {
                            "stats": [
                                {"name": "appearances", "value": float(apps)},
                                {"name": "subIns", "value": float(subs)},
                                {"name": "totalGoals", "value": float(goals)},
                                {"name": "goalAssists", "value": float(assists)},
                                {"name": "shotsOnTarget", "value": float(goals * 2)},
                                {"name": "totalShots", "value": float(goals * 4)},
                                {"name": "saves", "value": float(saves)},
                                {"name": "goalsConceded", "value": float(max(0, apps - subs))},
                            ]
                        }
                    ]
                }
            },
        }

    def _mk_squad(prefix: str, star_boost: int) -> list[dict]:
        players = [_mk_athlete(f"{prefix}1", f"{prefix} GK1", "G", 12, 0, saves=35 + star_boost)]
        for i in range(4):
            players.append(_mk_athlete(f"{prefix}d{i}", f"{prefix} DEF{i}", "D", 12, 0, goals=1, assists=1))
        for i in range(4):
            players.append(_mk_athlete(f"{prefix}m{i}", f"{prefix} MID{i}", "M", 12, 1, goals=2 + star_boost, assists=3))
        for i in range(3):
            players.append(_mk_athlete(f"{prefix}f{i}", f"{prefix} FWD{i}", "F", 12, 1, goals=6 + star_boost, assists=2))
        # Yedek / dusuk sureli oyuncular
        players.append(_mk_athlete(f"{prefix}gk2", f"{prefix} GK2", "G", 1, 0, saves=2))
        for i in range(4):
            players.append(_mk_athlete(f"{prefix}res{i}", f"{prefix} RES{i}", "M", 3, 3, goals=0, assists=0))
        return players

    home_athletes = _mk_squad("h", star_boost=2)
    away_athletes = _mk_squad("a", star_boost=0)
    official_home = [
        {"starter": idx < 11, "jersey": a["jersey"], "position": a["position"], "athlete": {"id": a["id"], "displayName": a["displayName"]}}
        for idx, a in enumerate(home_athletes[:16])
    ]
    official_away = [
        {"starter": idx < 11, "jersey": a["jersey"], "position": a["position"], "athlete": {"id": a["id"], "displayName": a["displayName"]}}
        for idx, a in enumerate(away_athletes[:16])
    ]

    feed = LiveFixtureAndSquadFeed(cache_dir=tmp_path / "cache")

    def _fake_get_json(url: str, ttl_sec: int = 600, force_refresh: bool = False) -> dict:
        if "/scoreboard" in url:
            if "tur.1" in url:
                return {
                    "leagues": [{"shortName": "Süper Lig", "calendar": []}],
                    "events": [
                        {
                            "id": "ev_expected",
                            "date": "2026-11-24T17:45Z",
                            "competitions": [
                                {
                                    "date": "2026-11-24T17:45Z",
                                    "status": {"type": {"completed": False, "shortDetail": "Planli"}},
                                    "competitors": [
                                        {"homeAway": "home", "team": {"id": "432", "displayName": "Galatasaray", "logo": "https://img/gs.png"}},
                                        {"homeAway": "away", "team": {"id": "362", "displayName": "Fenerbahce", "logo": "https://img/fb.png"}},
                                    ],
                                }
                            ],
                        }
                    ],
                }
            return {"leagues": [{"calendar": []}], "events": []}
        if "/teams/432/roster" in url:
            return {"athletes": home_athletes}
        if "/teams/362/roster" in url:
            return {"athletes": away_athletes}
        if "event=ev_expected" in url:
            return {"rosters": [{"homeAway": "home", "roster": []}, {"homeAway": "away", "roster": []}]}
        if "event=ev_official" in url:
            return {
                "rosters": [
                    {"homeAway": "home", "formation": "4-2-3-1", "roster": official_home},
                    {"homeAway": "away", "formation": "4-4-2", "roster": official_away},
                ]
            }
        return {}

    feed._get_json = _fake_get_json  # type: ignore[method-assign]

    fxs = feed.list_upcoming_fixtures(league_code="T1")
    assert len(fxs) == 1
    assert fxs[0]["home_name"] == "Galatasaray" and fxs[0]["home_logo"] == "https://img/gs.png"

    lu_exp = feed.get_match_lineup(
        event_id="ev_expected",
        espn_league_slug="tur.1",
        league_code="T1",
        home_espn_id="432",
        away_espn_id="362",
        home_name="Galatasaray",
        away_name="Fenerbahce",
    )
    assert lu_exp["status"] == "beklenen"
    assert len(lu_exp["home"]["starters"]) == 11
    assert len(lu_exp["home"]["bench"]) >= 4
    for side in ("home", "away"):
        for player in lu_exp[side]["starters"] + lu_exp[side]["bench"]:
            assert player["photo_url"].endswith(f"/{player['player_id']}.png")

    lu_off = feed.get_match_lineup(
        event_id="ev_official",
        espn_league_slug="tur.1",
        league_code="T1",
        home_espn_id="432",
        away_espn_id="362",
        home_name="Galatasaray",
        away_name="Fenerbahce",
    )
    assert lu_off["status"] == "resmi"
    assert lu_off["home"]["formation"] == "4-2-3-1"
    assert all(p["photo_url"] for p in lu_off["home"]["starters"])

    # Yildiz oyunculari ilk 11'den cikarinca ev sahibi olasiligi dusmeli
    base_p = np.array([0.25, 0.25, 0.50])
    p_full, meta_full = apply_squad_probability_shift(base_p, lu_exp)
    degraded_starter_ids = [p["player_id"] for p in lu_exp["home"]["starters"][:6]] + [
        p["player_id"] for p in lu_exp["home"]["bench"][:5]
    ]
    lu_deg = feed.get_match_lineup(
        event_id="ev_expected",
        espn_league_slug="tur.1",
        league_code="T1",
        home_espn_id="432",
        away_espn_id="362",
        home_name="Galatasaray",
        away_name="Fenerbahce",
        custom_lineup={"home_starter_ids": degraded_starter_ids, "home_bench_ids": []},
    )
    assert lu_deg["home"]["metrics"]["completeness_delta"] < 0
    p_deg, meta_deg = apply_squad_probability_shift(base_p, lu_deg)
    assert abs(float(p_deg.sum()) - 1.0) < 1e-6
    assert meta_deg["net_elo_shift"] < meta_full["net_elo_shift"]
    assert p_deg[2] < p_full[2] and p_deg[0] > p_full[0]

    # HTTP uclari uzerinden /v1/fixtures, /v1/lineup ve /v1/predict (custom_lineup) testi
    rng = np.random.default_rng(7)
    teams = ["Galatasaray", "Fenerbahce", "Besiktas", "Trabzonspor"]
    rows = []
    start = pd.Timestamp("2025-08-10T18:00:00Z")
    for idx in range(32):
        h, a = rng.choice(teams, size=2, replace=False)
        ko = start + pd.Timedelta(days=idx * 2)
        hg, ag = int(rng.poisson(1.5)), int(rng.poisson(1.1))
        rows.append(
            {
                "Date": ko.strftime("%d/%m/%Y"), "Time": "18:00",
                "HomeTeam": h, "AwayTeam": a, "FTHG": hg, "FTAG": ag,
                "FTR": "H" if hg > ag else ("A" if ag > hg else "D"),
                "HTHG": min(hg, 1), "HTAG": min(ag, 1),
                "HS": 12, "AS": 9, "HST": 5, "AST": 3, "HF": 10, "AF": 12, "HY": 2, "AY": 2, "HR": 0, "AR": 0,
            }
        )
    ing = ingest_football_data_csv(pd.DataFrame(rows), league_code="T1", season="2025/26")
    fx = ing["fixture_version"].copy()
    tm = ing["team_match"].copy()
    fx["cutoff_at"] = [compute_cutoff(k, "T-45m") for k in fx["kickoff_utc"]]

    elo_f = PointInTimeElo().compute_features(fx, tm, mode="historical")
    form_f = PointInTimeTeamForm().compute_features(fx, tm, mode="historical")
    ctx_f = ContextAndMarketFeatureBuilder().compute_features(fx, tm, mode="historical")
    ds = pd.concat(
        [
            fx.reset_index(drop=True),
            elo_f.drop(columns=["fixture_id"]).reset_index(drop=True),
            form_f.drop(columns=["fixture_id"]).reset_index(drop=True),
            ctx_f.drop(columns=["fixture_id"]).reset_index(drop=True),
        ],
        axis=1,
    )

    elo_m = EloProbabilityModel().fit(ds, ds["result_label"])
    rich_m = RichTabularModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=False, n_estimators=10).fit(
        ds, ds["result_label"]
    )
    resolver = EloAndFormResolver(fixtures_df=fx, team_matches_df=tm, cache_dir=tmp_path / "res_cache")
    svc = KitsuneAPIService(
        data_dir=tmp_path,
        artifacts_dir=tmp_path,
        resolver=resolver,
        rich_model=rich_m,
        elo_model=elo_m,
        live_feed=feed,
    )
    svc.initialize()

    srv = create_http_server(svc, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/v1/fixtures?league=T1") as r:
            fx_json = json.loads(r.read().decode("utf-8"))
            assert len(fx_json["fixtures"]) == 1
            assert fx_json["fixtures"][0]["home_team_id"] == "T1:galatasaray"

        with urllib.request.urlopen(
            f"{base}/v1/lineup?event_id=ev_official&league=T1&espn_league_slug=tur.1&home_espn_id=432&away_espn_id=362&home=Galatasaray&away=Fenerbahce"
        ) as r:
            lu_json = json.loads(r.read().decode("utf-8"))
            assert lu_json["status"] == "resmi"

        req_full = urllib.request.Request(
            f"{base}/v1/predict",
            data=json.dumps(
                {
                    "home": "Galatasaray",
                    "away": "Fenerbahce",
                    "league_code": "T1",
                    "event_id": "ev_expected",
                    "espn_league_slug": "tur.1",
                    "home_espn_id": "432",
                    "away_espn_id": "362",
                    "draw_margin": 0.0,
                    "allow_fetch": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_full) as r:
            p_full_json = json.loads(r.read().decode("utf-8"))
            assert p_full_json["match_info"]["lineup_status"] == "beklenen"
            assert p_full_json["lineup"] is not None

        req_deg = urllib.request.Request(
            f"{base}/v1/predict",
            data=json.dumps(
                {
                    "home": "Galatasaray",
                    "away": "Fenerbahce",
                    "league_code": "T1",
                    "event_id": "ev_expected",
                    "espn_league_slug": "tur.1",
                    "home_espn_id": "432",
                    "away_espn_id": "362",
                    "draw_margin": 0.0,
                    "allow_fetch": True,
                    "custom_lineup": {"home_starter_ids": degraded_starter_ids, "home_bench_ids": []},
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_deg) as r:
            p_deg_json = json.loads(r.read().decode("utf-8"))
            m_full = p_full_json["models"]["kitsune-rich-v1"]
            m_deg = p_deg_json["models"]["kitsune-rich-v1"]
            assert abs(m_deg["p_home"] + m_deg["p_draw"] + m_deg["p_away"] - 1.0) < 1e-3
            assert m_deg["p_home"] < m_full["p_home"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_auth_quota_limits_and_history_persistence(tmp_path) -> None:
    """Misafir (3/gun) ve uye (20/gun) tahmin haklari, 429 siniri, gecmis gecisi ve logo proxy'si dogrulanir."""
    import json
    import threading
    import urllib.error
    import urllib.request

    from web.server import KitsuneAPIService, create_http_server
    from kitsune.data.live_feed import _extract_logo
    from kitsune.models.rich_model import EXPANDED_FEATURE_COLS

    espn_logo = _extract_logo({"logo": "https://a.espncdn.com/i/teamlogos/soccer/500/362.png"})
    assert espn_logo.startswith("https://wsrv.nl/?url=a.espncdn.com/i/teamlogos/soccer/500/362.png")

    rng = np.random.default_rng(19)
    teams = ["Galatasaray", "Fenerbahce", "Besiktas", "Trabzonspor"]
    rows = []
    start = pd.Timestamp("2025-08-10T18:00:00Z")
    for idx in range(32):
        h, a = rng.choice(teams, size=2, replace=False)
        ko = start + pd.Timedelta(days=idx * 2)
        hg, ag = int(rng.poisson(1.4)), int(rng.poisson(1.1))
        rows.append(
            {
                "Date": ko.strftime("%d/%m/%Y"), "Time": "18:00",
                "HomeTeam": h, "AwayTeam": a, "FTHG": hg, "FTAG": ag,
                "FTR": "H" if hg > ag else ("A" if ag > hg else "D"),
                "HTHG": min(hg, 1), "HTAG": min(ag, 1),
                "HS": 11, "AS": 9, "HST": 5, "AST": 3, "HF": 10, "AF": 12, "HY": 2, "AY": 2, "HR": 0, "AR": 0,
            }
        )
    ing = ingest_football_data_csv(pd.DataFrame(rows), league_code="T1", season="2025/26")
    fx = ing["fixture_version"].copy()
    tm = ing["team_match"].copy()
    fx["cutoff_at"] = [compute_cutoff(k, "T-45m") for k in fx["kickoff_utc"]]

    elo_f = PointInTimeElo().compute_features(fx, tm, mode="historical")
    form_f = PointInTimeTeamForm().compute_features(fx, tm, mode="historical")
    ctx_f = ContextAndMarketFeatureBuilder().compute_features(fx, tm, mode="historical")
    ds = pd.concat(
        [
            fx.reset_index(drop=True),
            elo_f.drop(columns=["fixture_id"]).reset_index(drop=True),
            form_f.drop(columns=["fixture_id"]).reset_index(drop=True),
            ctx_f.drop(columns=["fixture_id"]).reset_index(drop=True),
        ],
        axis=1,
    )

    elo_m = EloProbabilityModel().fit(ds, ds["result_label"])
    rich_m = RichTabularModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=False, n_estimators=10).fit(
        ds, ds["result_label"]
    )
    resolver = EloAndFormResolver(fixtures_df=fx, team_matches_df=tm, cache_dir=tmp_path / "cache")
    svc = KitsuneAPIService(
        data_dir=tmp_path, artifacts_dir=tmp_path, resolver=resolver, rich_model=rich_m, elo_model=elo_m
    )
    svc.initialize()

    srv = create_http_server(svc, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            html = r.read().decode("utf-8")
            assert "landingPage" in html and "screenSelect" not in html and "screenPredict" not in html
            assert 'rel="manifest"' in html and 'property="og:title"' in html and "application/ld+json" in html

        for asset_path, expected_substr in (
            ("/favicon.svg", "#E8642C"),
            ("/logo.svg", "12,14 36,32"),
            ("/styles.css", "--accent:"),
            ("/landing.css", ".land-wrap"),
            ("/app.css", ".app-shell"),
            ("/shared.js", "function esc"),
            ("/app.js", "renderPrediction"),
            ("/robots.txt", "Sitemap:"),
            ("/sitemap.xml", "<urlset"),
            ("/manifest.webmanifest", '"short_name": "Kitsune"'),
        ):
            with urllib.request.urlopen(f"{base}{asset_path}") as r:
                assert r.status == 200 and expected_substr in r.read().decode("utf-8")

        with urllib.request.urlopen(f"{base}/manifest.webmanifest") as r:
            manifest = json.loads(r.read().decode("utf-8"))
            assert manifest["background_color"] == "#14110F"
            assert manifest["theme_color"] == "#E8642C"
        for font in ("latin", "latin-ext"):
            with urllib.request.urlopen(f"{base}/fonts/space-grotesk-{font}.woff2") as r:
                assert r.headers.get_content_type() == "font/woff2"
                assert r.read(4) == b"wOF2"

        for app_path in ("/app", "/app/"):
            with urllib.request.urlopen(f"{base}{app_path}") as r:
                app_html = r.read().decode("utf-8")
                assert r.status == 200
                assert "screenSelect" in app_html and "screenPredict" in app_html
                assert "newPredictionTopBtn" in app_html and "landingPage" not in app_html

        with urllib.request.urlopen(f"{base}/v1/models") as r:
            m_data = json.loads(r.read().decode("utf-8"))["data"]
            assert all(
                m.get("name") and m.get("predicts") and m.get("tagline") and m.get("description") and m.get("capabilities")
                for m in m_data
            )

        guest_hdr = {"X-Guest-Id": "guest-test-1"}
        req_st = urllib.request.Request(f"{base}/v1/auth/status", headers=guest_hdr)
        with urllib.request.urlopen(req_st) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["authenticated"] is False and st["daily_limit"] == 3 and st["remaining"] == 3

        pred_body = json.dumps(
            {"home": "Galatasaray", "away": "Fenerbahce", "league_code": "T1", "allow_fetch": False}
        ).encode("utf-8")
        for i in range(3):
            req_p = urllib.request.Request(
                f"{base}/v1/predict",
                data=pred_body,
                headers={"Content-Type": "application/json", **guest_hdr},
                method="POST",
            )
            with urllib.request.urlopen(req_p) as r:
                out = json.loads(r.read().decode("utf-8"))
                assert out["quota"]["remaining"] == 2 - i

        with urllib.request.urlopen(urllib.request.Request(f"{base}/v1/history", headers=guest_hdr)) as r:
            hist = json.loads(r.read().decode("utf-8"))["history"]
            assert len(hist) == 3

        # 4. misafir tahmini 429 donmeli
        req_p4 = urllib.request.Request(
            f"{base}/v1/predict",
            data=pred_body,
            headers={"Content-Type": "application/json", **guest_hdr},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_p4)
        assert exc_info.value.code == 429

        # Kayit olunca misafir gecmisi hesaba tasinmali ve gunluk hak 20 olmali
        req_reg = urllib.request.Request(
            f"{base}/v1/auth/register",
            data=json.dumps({"username": "ali_test", "password": "secret123"}).encode("utf-8"),
            headers={"Content-Type": "application/json", **guest_hdr},
            method="POST",
        )
        with urllib.request.urlopen(req_reg) as r:
            reg_out = json.loads(r.read().decode("utf-8"))
            assert reg_out["authenticated"] is True
            assert reg_out["daily_limit"] == 20 and reg_out["remaining"] == 20
            assert len(reg_out["history"]) == 3
            token = reg_out["token"]

        auth_hdr = {"Authorization": f"Bearer {token}", "Content-Type": "application/json", **guest_hdr}
        with urllib.request.urlopen(urllib.request.Request(f"{base}/v1/predict", data=pred_body, headers=auth_hdr, method="POST")) as r:
            u_out = json.loads(r.read().decode("utf-8"))
            assert u_out["quota"]["daily_limit"] == 20 and u_out["quota"]["remaining"] == 19

        # Giris yapinca da 4 tahmin gecmisi hesapta kalmali
        req_login = urllib.request.Request(
            f"{base}/v1/auth/login",
            data=json.dumps({"username": "ali_test", "password": "secret123"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_login) as r:
            log_out = json.loads(r.read().decode("utf-8"))
            assert len(log_out["history"]) == 4 and log_out["remaining"] == 19
    finally:
        srv.shutdown()
        srv.server_close()


def test_over_under_and_goal_range_models_and_api(tmp_path) -> None:
    """Alt/Ust (1.5/2.5/3.5/4.5) ve Gol Araligi (0-1, 1-2, 0-2, 2-3, 3-6, 4-5, 6+) modelleri ve API uclari."""
    import json
    import threading
    import urllib.request

    from web.server import KitsuneAPIService, create_http_server
    from kitsune.models.goals import BttsModel, GoalRangeModel, OverUnderModel
    from kitsune.models.rich_model import EXPANDED_FEATURE_COLS

    rng = np.random.default_rng(29)
    teams = ["Galatasaray", "Fenerbahce", "Besiktas", "Trabzonspor"]
    rows = []
    start = pd.Timestamp("2025-08-10T18:00:00Z")
    for idx in range(70):
        h, a = rng.choice(teams, size=2, replace=False)
        ko = start + pd.Timedelta(days=idx)
        hg, ag = int(rng.poisson(1.6)), int(rng.poisson(1.2))
        rows.append(
            {
                "Date": ko.strftime("%d/%m/%Y"),
                "Time": "18:00",
                "HomeTeam": h,
                "AwayTeam": a,
                "FTHG": hg,
                "FTAG": ag,
                "FTR": "H" if hg > ag else ("A" if ag > hg else "D"),
                "HTHG": min(hg, 1),
                "HTAG": min(ag, 1),
                "HS": 12,
                "AS": 10,
                "HST": 5,
                "AST": 4,
                "HF": 10,
                "AF": 12,
                "HY": 2,
                "AY": 2,
                "HR": 0,
                "AR": 0,
            }
        )
    ing = ingest_football_data_csv(pd.DataFrame(rows), league_code="T1", season="2025/26")
    fx = ing["fixture_version"].copy()
    tm = ing["team_match"].copy()
    fx["cutoff_at"] = [compute_cutoff(k, "T-45m") for k in fx["kickoff_utc"]]

    elo_f = PointInTimeElo().compute_features(fx, tm, mode="historical")
    form_f = PointInTimeTeamForm().compute_features(fx, tm, mode="historical")
    ctx_f = ContextAndMarketFeatureBuilder().compute_features(fx, tm, mode="historical")
    ds = pd.concat(
        [
            fx.reset_index(drop=True),
            elo_f.drop(columns=["fixture_id"]).reset_index(drop=True),
            form_f.drop(columns=["fixture_id"]).reset_index(drop=True),
            ctx_f.drop(columns=["fixture_id"]).reset_index(drop=True),
        ],
        axis=1,
    )

    train_ds, test_ds = ds.iloc[:55], ds.iloc[55:]
    ou_m = OverUnderModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=False, n_estimators=20).fit(train_ds)
    gr_m = GoalRangeModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=False, n_estimators=20).fit(train_ds)
    bt_m = BttsModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=False, n_estimators=20).fit(train_ds)

    ou_preds = ou_m.predict_ou(test_ds)
    assert len(ou_preds) == len(test_ds)
    for pred in ou_preds:
        assert pred["pick"] in {"2.5Ü", "2.5A"}
        lines = pred["lines"]
        assert set(lines.keys()) == {"1.5", "2.5", "3.5", "4.5"}
        for ln_obj in lines.values():
            assert 0.0 < ln_obj["p_over"] < 1.0
            assert 0.0 < ln_obj["p_under"] < 1.0
            assert (ln_obj["p_over"] + ln_obj["p_under"]) == pytest.approx(1.0, abs=1e-4)
        assert (
            lines["1.5"]["p_over"]
            >= lines["2.5"]["p_over"]
            >= lines["3.5"]["p_over"]
            >= lines["4.5"]["p_over"]
        )
        tl = pred["team_lines"]
        assert set(tl.keys()) == {"home", "away"}
        for side_key, side_lbl in (("home", "Ev"), ("away", "Dep")):
            assert set(tl[side_key].keys()) == {"0.5", "1.5"}
            for ln in ("0.5", "1.5"):
                obj = tl[side_key][ln]
                assert (obj["p_over"] + obj["p_under"]) == pytest.approx(1.0, abs=1e-4)
                assert obj["pick"] in {f"{side_lbl} {ln}Ü", f"{side_lbl} {ln}A"}
            assert tl[side_key]["0.5"]["p_over"] >= tl[side_key]["1.5"]["p_over"]

    # Kadro eksikliginde beklenen toplam gol dusmeli
    full_lu = {
        "status": "resmi",
        "home": {"metrics": {"completeness_delta": 0.0, "xi_strength": 74.0, "gk_strength": 70.0}},
        "away": {"metrics": {"completeness_delta": 0.0, "xi_strength": 72.0, "gk_strength": 70.0}},
    }
    weak_lu = {
        "status": "resmi",
        "home": {"metrics": {"completeness_delta": -8.0, "xi_strength": 62.0, "gk_strength": 70.0}},
        "away": {"metrics": {"completeness_delta": -6.0, "xi_strength": 63.0, "gk_strength": 70.0}},
    }
    ou_full = ou_m.predict_ou(test_ds.iloc[[0]], lineup_data=full_lu)[0]
    ou_weak = ou_m.predict_ou(test_ds.iloc[[0]], lineup_data=weak_lu)[0]
    assert ou_weak["expected_total_goals"] < ou_full["expected_total_goals"]
    assert ou_weak["expected_home_goals"] < ou_full["expected_home_goals"]

    bt_preds = bt_m.predict_btts(test_ds)
    assert len(bt_preds) == len(test_ds)
    for pred in bt_preds:
        assert pred["pick"] in {"KG Var", "KG Yok"}
        assert (pred["p_yes"] + pred["p_no"]) == pytest.approx(1.0, abs=1e-4)
        sc = pred["scenarios"]
        assert set(sc.keys()) == {"both", "home_only", "away_only", "none"}
        assert all(v["prob"] >= 0.0 for v in sc.values())
        assert sum(v["prob"] for v in sc.values()) == pytest.approx(1.0, abs=1e-4)
    bt_full = bt_m.predict_btts(test_ds.iloc[[0]], lineup_data=full_lu)[0]
    bt_weak = bt_m.predict_btts(test_ds.iloc[[0]], lineup_data=weak_lu)[0]
    assert bt_weak["expected_home_goals"] < bt_full["expected_home_goals"]

    gr_preds = gr_m.predict_ranges(test_ds)
    assert len(gr_preds) == len(test_ds)
    for pred in gr_preds:
        dj = pred["disjoint_ranges"]
        assert set(dj.keys()) == {"0-1", "2-3", "4-5", "6+"}
        assert sum(v["prob"] for v in dj.values()) == pytest.approx(1.0, abs=1e-3)
        pop = pred["popular_ranges"]
        for k in ("0-2", "1-2", "1-3", "2-4", "3-5", "3-6", "4-5"):
            assert k in pop and 0.0 <= pop[k]["prob"] <= 1.0
        assert pop["1-2"]["prob"] <= pop["0-2"]["prob"]
        assert pop["1-2"]["prob"] <= pop["1-3"]["prob"]
        assert pop["4-5"]["prob"] <= pop["3-6"]["prob"]
        assert sum(pred["exact_goals"].values()) == pytest.approx(1.0, abs=1e-3)

    elo_m = EloProbabilityModel().fit(ds, ds["result_label"])
    rich_m = RichTabularModel(feature_cols=EXPANDED_FEATURE_COLS, use_lightgbm=False, n_estimators=10).fit(
        ds, ds["result_label"]
    )
    resolver = EloAndFormResolver(fixtures_df=fx, team_matches_df=tm, cache_dir=tmp_path / "cache")
    svc = KitsuneAPIService(
        data_dir=tmp_path,
        artifacts_dir=tmp_path,
        resolver=resolver,
        rich_model=rich_m,
        elo_model=elo_m,
        ou_model=ou_m,
        goal_range_model=gr_m,
        btts_model=bt_m,
    )
    svc.initialize()

    srv = create_http_server(svc, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        req_p = urllib.request.Request(
            f"{base}/v1/predict",
            data=json.dumps(
                {"home": "Galatasaray", "away": "Fenerbahce", "league_code": "T1", "allow_fetch": False}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_p) as r:
            p_json = json.loads(r.read().decode("utf-8"))
            assert "kitsune-pulse-v1" in p_json["models"]
            assert "kitsune-spectrum-v1" in p_json["models"]
            assert "kitsune-sync-v1" in p_json["models"]
            assert p_json["models"]["kitsune-pulse-v1"]["primary_line"] == "2.5"
            assert "0.5" in p_json["models"]["kitsune-pulse-v1"]["team_lines"]["home"]
            assert "1-2" in p_json["models"]["kitsune-spectrum-v1"]["popular_ranges"]
            assert p_json["models"]["kitsune-sync-v1"]["pick"] in {"KG Var", "KG Yok"}
            for model_id in ("kitsune-pulse-v1", "kitsune-spectrum-v1", "kitsune-sync-v1"):
                assert p_json["models"][model_id]["model"] == model_id
            assert p_json["key_features"]["expected_total_goals"] > 0.0

        for mdl, expected_txt in (
            ("kitsune-pulse-v1", "Ev/Dep 0.5 & 1.5 A/Ü"),
            ("kitsune-spectrum-v1", "Gol Aralığı"),
            ("kitsune-sync-v1", "Karşılıklı Gol"),
            ("kitsune-ou-v1", "Kitsune Pulse v1"),
            ("kitsune-goal-range-v1", "Kitsune Spectrum v1"),
            ("kitsune-btts-v1", "Kitsune Sync v1"),
        ):
            req_c = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": mdl,
                        "messages": [{"role": "user", "content": "Galatasaray vs Fenerbahce 2026-11-24"}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_c) as r:
                c_json = json.loads(r.read().decode("utf-8"))
                from kitsune.model_names import canonical_model_id
                assert c_json["model"] == canonical_model_id(mdl)
                assert expected_txt in c_json["choices"][0]["message"]["content"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_legacy_model_names_in_history(tmp_path) -> None:
    """Old saved predictions expose canonical IDs without changing numeric results."""
    from web.auth_store import AuthAndQuotaStore
    from kitsune.model_names import LEGACY_MODEL_IDS

    store = AuthAndQuotaStore(db_path=tmp_path / "history.sqlite")
    actor = store.resolve_actor(guest_id="rename-test")
    old_models = {
        old_id: {"model": old_id, "pick_prob": 0.75}
        for old_id in LEGACY_MODEL_IDS
    }
    store.save_prediction(actor, {"models": old_models})
    payload = store.list_history(actor)[0]["payload"]
    assert set(payload["models"]) == set(LEGACY_MODEL_IDS.values())
    for model_id, result in payload["models"].items():
        assert result == {"model": model_id, "pick_prob": 0.75}
    assert set(old_models) == set(LEGACY_MODEL_IDS)


def test_player_photos_and_official_roster_fallbacks(tmp_path) -> None:
    from kitsune.data.live_feed import LiveFixtureAndSquadFeed, _player_photo_url

    photo = "https://a.espncdn.com/i/headshots/soccer/players/full/142200.png"
    assert _player_photo_url({"id": "142200"}) == photo
    assert _player_photo_url({"id": "unknown"}) == ""
    assert _player_photo_url({"headshot": {"href": "javascript:alert(1)"}}) == ""
    assert _player_photo_url({"headshot": {"href": photo}}) == photo
    feed = LiveFixtureAndSquadFeed(cache_dir=tmp_path)
    rated = [{"player_id": "142200", "name": "Harry Kane", "pos_group": "FWD", "rating": 80., "photo_url": photo}]
    official = "https://a.espncdn.com/i/headshots/soccer/players/full/official.png"
    entries = [
        {"starter": True, "athlete": {"id": "142200", "displayName": "Harry Kane", "headshot": {"href": official}}},
        {"starter": False, "athlete": {"id": "236721", "displayName": "Alphonso Davies"}},
        {"starter": False, "athlete": {"id": "unknown", "displayName": "Unknown Player"}},
    ]
    starters, bench, _ = feed._apply_official_roster(entries, rated)
    assert starters[0]["photo_url"] == official
    assert bench[0]["photo_url"].endswith("/236721.png")
    assert bench[1]["photo_url"] == ""
    # Applying an official entry without a photo preserves the roster photo.
    entries[0]["athlete"].pop("headshot")
    assert feed._apply_official_roster(entries[:1], rated)[0][0]["photo_url"] == photo
