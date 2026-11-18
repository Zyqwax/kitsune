"""Bolum 5 veri semalari, eksik durum kodlari ve Parquet/DuckDB saklama yardimcisi."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd


class MissingStatus(str, Enum):
    """Eksik olcumlerin ayristirilmis durum kodlari (bolum 5)."""

    OK = "OK"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    NOT_YET_PUBLISHED = "NOT_YET_PUBLISHED"
    SOURCE_UNREACHABLE = "SOURCE_UNREACHABLE"
    UNMATCHED_ENTITY = "UNMATCHED_ENTITY"
    VERIFIED_ZERO = "VERIFIED_ZERO"


class LineupStatus(str, Enum):
    """Tahmin uretimindeki ilk 11 durum kodlari (bolum 8.3)."""

    RESMI = "resmi"
    BEKLENEN = "beklenen"
    BILINMIYOR = "bilinmiyor"


class EntityMatchStatus(str, Enum):
    """Merkezi kimlik esleme durumlari (bolum 5)."""

    VERIFIED = "verified"
    CANDIDATE = "candidate"
    QUARANTINE = "quarantine"


# Bolum 5'teki 7 kayit ailesinin kanonik sutun tanimlari
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "raw_ingestion": (
        "ingestion_id",
        "source",
        "request_scope",
        "ingested_at",
        "content_sha256",
        "schema_license_version",
        "raw_path",
    ),
    "entity_mapping": (
        "source",
        "entity_type",
        "source_id",
        "canonical_id",
        "valid_from",
        "valid_to",
        "status",
    ),
    "fixture_version": (
        "fixture_id",
        "version_id",
        "league_code",
        "season",
        "home_team_id",
        "away_team_id",
        "kickoff_utc",
        "has_exact_kickoff_time",
        "venue_id",
        "is_neutral",
        "status",
        "ft_home_goals",
        "ft_away_goals",
        "ht_home_goals",
        "ht_away_goals",
        "result_label",
        "event_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
        "match_finished_at",
        "is_reconstructed",
    ),
    "team_match": (
        "fixture_id",
        "team_id",
        "opponent_id",
        "is_home",
        "league_code",
        "season",
        "source",
        "metric_version",
        "goals_for",
        "goals_against",
        "ht_goals_for",
        "ht_goals_against",
        "shots",
        "shots_on_target",
        "shots_against",
        "shots_on_target_against",
        "corners",
        "fouls",
        "yellow_cards",
        "red_cards",
        "xg",
        "xga",
        "npxg",
        "npxga",
        "psxg",
        "psxg_against",
        "possession",
        "ppda",
        "extra_time_minutes",
        "points_deduction",
        "match_finished_at",
        "event_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
    ),
    "player_match": (
        "fixture_id",
        "player_id",
        "team_id",
        "league_code",
        "season",
        "position_group",
        "minutes",
        "is_starter",
        "xg",
        "xa",
        "psxg_prevented",
        "passes_completed",
        "defensive_actions",
        "source",
        "metric_version",
        "match_finished_at",
        "event_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
    ),
    "event": (
        "event_id",
        "fixture_id",
        "team_id",
        "player_id",
        "event_type",
        "minute",
        "second",
        "x_norm",
        "y_norm",
        "end_x_norm",
        "end_y_norm",
        "is_set_piece",
        "is_penalty",
        "xg",
        "source",
        "metric_version",
        "event_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
    ),
    "membership": (
        "player_id",
        "team_id",
        "role",
        "is_primary_club",
        "valid_from",
        "valid_to",
        "event_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
    ),
    "availability": (
        "fixture_id",
        "player_id",
        "team_id",
        "availability_status",
        "certainty",
        "source",
        "valid_for_date",
        "event_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
    ),
    "lineup": (
        "fixture_id",
        "team_id",
        "player_id",
        "lineup_kind",
        "is_starter",
        "position_group",
        "start_probability",
        "expected_minutes",
        "scenario_id",
        "scenario_weight",
        "source",
        "event_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
    ),
    "context_snapshot": (
        "fixture_id",
        "provider_id",
        "snapshot_version",
        "referee_id",
        "venue_id",
        "venue_lat",
        "venue_lon",
        "temperature_c",
        "precipitation_mm",
        "wind_kph",
        "is_reanalysis",
        "crowd_restricted",
        "manager_id_home",
        "manager_id_away",
        "published_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
    ),
    "odds_snapshot": (
        "fixture_id",
        "bookmaker",
        "odds_home",
        "odds_draw",
        "odds_away",
        "total_goals_line",
        "asian_handicap_line",
        "is_closing_odds",
        "snapshot_version",
        "published_at",
        "available_at",
        "first_seen_at",
        "ingested_at",
    ),
    "feature_snapshot": (
        "fixture_id",
        "horizon",
        "cutoff_at",
        "feature_version",
        "data_manifest",
        "generated_at",
    ),
    "prediction": (
        "prediction_id",
        "fixture_id",
        "league_code",
        "horizon",
        "kickoff_utc",
        "cutoff_at",
        "generated_at",
        "model_version",
        "calibration_version",
        "feature_version",
        "data_manifest",
        "p_home",
        "p_draw",
        "p_away",
        "lineup_status",
        "missing_flags",
        "is_fallback_core",
        "is_superseded",
        "scored_result_label",
        "scored_version",
    ),
}


def validate_no_overlapping_membership(membership_df: pd.DataFrame) -> None:
    """Ayni oyuncunun ayni tarih araliginda iki farkli ana kulube yazilmadigini dogrular."""
    if membership_df.empty:
        return
    primary = membership_df
    if "is_primary_club" in membership_df.columns:
        primary = membership_df[membership_df["is_primary_club"].fillna(True)]
    if primary.empty:
        return

    df = primary.copy()
    df["valid_from"] = pd.to_datetime(df["valid_from"], utc=True)
    df["valid_to"] = pd.to_datetime(df["valid_to"], utc=True).fillna(
        pd.Timestamp("2099-12-31T23:59:59Z")
    )

    for player_id, grp in df.groupby("player_id", sort=False):
        ordered = grp.sort_values("valid_from").reset_index(drop=True)
        for i in range(len(ordered) - 1):
            curr = ordered.iloc[i]
            nxt = ordered.iloc[i + 1]
            if curr["team_id"] != nxt["team_id"] and curr["valid_to"] > nxt["valid_from"]:
                raise ValueError(
                    f"Cift kulup uyeligi cakismasi: player={player_id}, "
                    f"teams=({curr['team_id']}, {nxt['team_id']})"
                )


class ParquetDuckDBStore:
    """Parquet ve DuckDB uzerinde bolumlenmis kayit okuma/yazma yardimcisi."""

    def __init__(self, base_dir: str | Path, db_path: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = ":memory:" if db_path is None else str(db_path)

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(database=self.db_path)

    def table_dir(self, table_name: str) -> Path:
        if table_name not in TABLE_COLUMNS:
            raise ValueError(f"Bilinmeyen tablo adi: {table_name}")
        path = self.base_dir / table_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_parquet(
        self,
        table_name: str,
        df: pd.DataFrame,
        partition_cols: Iterable[str] | None = None,
        filename: str = "data.parquet",
    ) -> Path:
        """DataFrame'i Parquet olarak yazar; istenirse kolonlara gore bolumler."""
        out_dir = self.table_dir(table_name)
        if not partition_cols:
            out_file = out_dir / filename
            df.to_parquet(out_file, index=False, compression="zstd")
            return out_file

        parts = list(partition_cols)
        for keys, sub in df.groupby(parts, dropna=False, sort=False):
            key_tuple = keys if isinstance(keys, tuple) else (keys,)
            part_dir = out_dir
            for col, val in zip(parts, key_tuple):
                safe_val = "unknown" if pd.isna(val) else str(val)
                part_dir = part_dir / f"{col}={safe_val}"
            part_dir.mkdir(parents=True, exist_ok=True)
            sub.to_parquet(part_dir / filename, index=False, compression="zstd")
        return out_dir

    def read_table(self, table_name: str, where_sql: str | None = None) -> pd.DataFrame:
        """DuckDB ile tablo klasorundeki tum Parquet dosyalarini sorgular."""
        t_dir = self.table_dir(table_name)
        files = list(t_dir.rglob("*.parquet"))
        if not files:
            return pd.DataFrame(columns=list(TABLE_COLUMNS[table_name]))
        glob_pattern = str(t_dir / "**" / "*.parquet")
        query = f"SELECT * FROM read_parquet('{glob_pattern}', hive_partitioning=true)"
        if where_sql:
            query += f" WHERE {where_sql}"
        with self._connect() as con:
            return con.execute(query).df()
