"""Proje geneli sabitler: hedef ligler, tahmin ufuklari, sinif sozlesmesi ve gecis esikleri."""

from __future__ import annotations

from datetime import timedelta

# 11 hedef lig (plan bolum 1)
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
}

# Yukselme gecmisi ve oyuncu yuku icin destek yarismalari
SUPPORT_LEAGUES: dict[str, str] = {
    "T2": "TFF 1. Lig",
    "CUP": "National Cups",
    "UEFA": "UEFA Club Competitions",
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
