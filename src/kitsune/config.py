"""Proje geneli sabitler: hedef ligler, tahmin ufuklari, sinif sozlesmesi ve gecis esikleri."""

from __future__ import annotations

from datetime import timedelta

# Orijinal 11 hedef lig (ortak kiyaslama seti icin korunur)
ORIGINAL_11_LEAGUES: tuple[str, ...] = (
    "T1",
    "E0",
    "E1",
    "D1",
    "D2",
    "SP1",
    "SP2",
    "I1",
    "I2",
    "F1",
    "F2",
)

# 16 hedef lig
TARGET_LEAGUES: dict[str, str] = {
    "T1": "Süper Lig",
    "E0": "Premier League",
    "E1": "Championship",
    "D1": "Bundesliga",
    "D2": "2. Bundesliga",
    "SP1": "La Liga",
    "SP2": "La Liga 2",
    "I1": "Serie A",
    "I2": "Serie B",
    "F1": "Ligue 1",
    "F2": "Ligue 2",
    "N1": "Eredivisie",
    "P1": "Primeira Liga",
    "B1": "Pro League",
    "SC0": "Premiership",
    "G1": "Super League",
}

# Ligler arasi Elo taban kalibrasyonu
LEAGUE_BASE_ELO: dict[str, float] = {
    "E0": 1560.0,
    "SP1": 1560.0,
    "D1": 1550.0,
    "I1": 1550.0,
    "F1": 1510.0,
    "N1": 1490.0,
    "P1": 1490.0,
    "UEFA": 1540.0,
    "UCL": 1560.0,
    "UEL": 1500.0,
    "UECL": 1440.0,
    "T1": 1460.0,
    "B1": 1460.0,
    "SC0": 1430.0,
    "G1": 1430.0,
    "E1": 1450.0,
    "D2": 1390.0,
    "SP2": 1390.0,
    "I2": 1380.0,
    "F2": 1380.0,
    "T2": 1340.0,
    "CUP": 1450.0,
    "INTL": 1500.0,
    "AUT": 1450.0,
    "NOR": 1450.0,
    "UKR": 1480.0,
    "CZE": 1480.0,
    "SVK": 1380.0,
    "AZE": 1350.0,
}

# GitHub footballcsv/cache.footballdata ayna dosya eslemesi
FOOTBALLCSV_MIRROR_MAP: dict[str, str] = {
    "T1": "tr.1.csv",
    "E0": "eng.1.csv",
    "E1": "eng.2.csv",
    "D1": "de.1.csv",
    "D2": "de.2.csv",
    "SP1": "es.1.csv",
    "SP2": "es.2.csv",
    "I1": "it.1.csv",
    "I2": "it.2.csv",
    "F1": "fr.1.csv",
    "F2": "fr.2.csv",
    "N1": "nl.1.csv",
    "P1": "pt.1.csv",
    "B1": "be.1.csv",
    "SC0": "sco.1.csv",
    "G1": "gr.1.csv",
    "AUT": "at.1.csv",
}

# Yukselme gecmisi ve oyuncu yuku icin destek yarismalari
SUPPORT_LEAGUES: dict[str, str] = {
    "T2": "TFF 1. Lig",
    "CUP": "National Cups",
    "UEFA": "UEFA Club Competitions",
    "UCL": "UEFA Champions League",
    "UEL": "UEFA Europa League",
    "UECL": "UEFA Conference League",
    "INTL": "International Fixtures",
}

ALL_LEAGUES: dict[str, str] = {**TARGET_LEAGUES, **SUPPORT_LEAGUES}

PILOT_LEAGUES: tuple[str, ...] = ("T1", "E0")
PROMOTION_FEEDER_LEAGUES: tuple[str, ...] = ("E1", "T2")

# Tahmin ufuklari: baslama saatinden 24 saat once ve 45 dakika once
HORIZONS: dict[str, timedelta] = {
    "T-24h": timedelta(hours=24),
    "T-45m": timedelta(minutes=45),
}

# Beta ic sinif sirasi ve kanonik olasilik sutunlari (Away, Draw, Home)
CLASSES: tuple[str, str, str] = ("A", "D", "H")
CLASS_TO_PROB_FIELD: dict[str, str] = {
    "A": "p_away",
    "D": "p_draw",
    "H": "p_home",
}
PROB_FIELDS_ADH: tuple[str, str, str] = ("p_away", "p_draw", "p_home")
PROB_FIELDS_HDA: tuple[str, str, str] = ("p_home", "p_draw", "p_away")

# Tarihsel saat bilgisi eksik satirlarda guvenli gunluk kesim saati (UTC)
SAFE_DAILY_CUTOFF_HOUR_UTC: int = 0

# Gecis kurali ve istatistiksel esikler (bolum 7.6)
MIN_LOG_LOSS_IMPROVEMENT: float = 0.003
BOOTSTRAP_CI_LEVEL: float = 0.95
PROBABILITY_EPS: float = 1e-12
