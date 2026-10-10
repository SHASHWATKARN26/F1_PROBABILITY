from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import fastf1
import numpy as np
import pandas as pd
from fastf1.ergast import Ergast


@dataclass
class SessionSelection:
    year: int
    race: str
    session_type: str = "R"


class F1DataLoader:
    def __init__(self, cache_dir: str = "./cache") -> None:
        self.cache_path = Path(cache_dir).resolve()
        self.cache_path.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(self.cache_path))
        self.ergast = Ergast()

    def _season_results_frame(
        self,
        year: int,
        upto_round: int | None = None,
        max_rounds: int | None = None,
    ) -> pd.DataFrame:
        try:
            race_results = self.ergast.get_race_results(season=year, limit=1000)
        except Exception:
            race_results = None

        if race_results is not None:
            flattened = self._flatten_race_result_content(race_results)
            if self._has_minimum_season_result_columns(flattened):
                return self._filter_season_results(flattened, upto_round, max_rounds)

        cached = self._load_cached_season_results(year, upto_round=upto_round, max_rounds=max_rounds)
        if self._has_minimum_season_result_columns(cached):
            return cached

        synthesized = self._season_results_frame_from_sessions(year, upto_round=upto_round, max_rounds=max_rounds)
        if not synthesized.empty:
            self._persist_cached_season_results(
                year,
                synthesized,
                upto_round=upto_round,
                max_rounds=max_rounds,
            )
        return synthesized

    @staticmethod
    def _filter_season_results(
        frame: pd.DataFrame,
        upto_round: int | None,
        max_rounds: int | None,
    ) -> pd.DataFrame:
        if frame is None or frame.empty:
            return frame

        filtered = frame.copy()
        if "round" not in filtered.columns:
            return filtered

        filtered["round"] = pd.to_numeric(filtered["round"], errors="coerce")
        filtered = filtered[filtered["round"].notna()].copy()
        if upto_round is not None:
            filtered = filtered[filtered["round"] <= upto_round].copy()
        if max_rounds is not None and max_rounds > 0:
            allowed_rounds = sorted(filtered["round"].astype(int).unique().tolist())[:max_rounds]
            filtered = filtered[filtered["round"].astype(int).isin(allowed_rounds)].copy()
        return filtered

    def _season_results_cache_path(
        self,
        year: int,
        upto_round: int | None = None,
        max_rounds: int | None = None,
    ) -> Path:
        suffix = "" if upto_round is None else f"_upto_{int(upto_round)}"
        if max_rounds is not None:
            suffix += f"_max_{int(max_rounds)}"
        return self.cache_path / f"season_results_{year}{suffix}.json"

    def _load_cached_season_results(
        self,
        year: int,
        upto_round: int | None = None,
        max_rounds: int | None = None,
    ) -> pd.DataFrame:
        path = self._season_results_cache_path(year, upto_round=upto_round, max_rounds=max_rounds)
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_json(path)
        except Exception:
            return pd.DataFrame()

    def _persist_cached_season_results(
        self,
        year: int,
        frame: pd.DataFrame,
        upto_round: int | None = None,
        max_rounds: int | None = None,
    ) -> None:
        if frame.empty:
            return
        self._season_results_cache_path(year, upto_round=upto_round, max_rounds=max_rounds).write_text(
            frame.to_json(orient="records"),
            encoding="utf-8",
        )

    @staticmethod
    def _has_minimum_season_result_columns(frame: pd.DataFrame) -> bool:
        if frame is None or frame.empty:
            return False
        required = {"driverCode", "round", "points", "position"}
        return required.issubset(set(frame.columns))

    def _season_results_frame_from_sessions(
        self,
        year: int,
        upto_round: int | None = None,
        max_rounds: int | None = None,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        races = sorted(self.races_for_year(year), key=lambda race: int(race["round"]))
        if upto_round is not None:
            races = [race for race in races if int(race["round"]) <= upto_round]
        if max_rounds is not None and max_rounds > 0:
            races = races[:max_rounds]

        started_at = perf_counter()
        for race in races:
            if perf_counter() - started_at > 12:
                break
            try:
                session = self.load_race_session(year, race["round"])
                race_rows = self._session_results_rows_from_timing(
                    session=session,
                    year=year,
                    round_number=int(race["round"]),
                    race_name=str(race["race_name"]),
                )
                rows.extend(race_rows)
            except Exception:
                continue

        return pd.DataFrame(rows)

    def _session_results_rows_from_timing(
        self,
        session,
        year: int,
        round_number: int,
        race_name: str,
    ) -> list[dict[str, Any]]:
        laps = session.laps.copy()
        laps = laps[
            laps["Driver"].notna()
            & laps["LapNumber"].notna()
            & laps["Time"].notna()
        ].copy()
        if laps.empty:
            return []

        last_laps = (
            laps.sort_values(["Driver", "LapNumber", "Time"])
            .groupby("Driver", as_index=False)
            .tail(1)
            .copy()
        )
        last_laps["LapNumber"] = pd.to_numeric(last_laps["LapNumber"], errors="coerce")
        last_laps["Position"] = pd.to_numeric(last_laps["Position"], errors="coerce")

        winner_lap = int(last_laps["LapNumber"].max()) if last_laps["LapNumber"].notna().any() else 0
        classified_threshold = winner_lap * 0.9 if winner_lap > 0 else 0
        classified = last_laps[last_laps["LapNumber"] >= classified_threshold].sort_values(
            ["Position", "LapNumber", "Time", "Driver"],
            ascending=[True, False, True, True],
        ).copy()
        retired = last_laps[last_laps["LapNumber"] < classified_threshold].sort_values(
            ["LapNumber", "Time", "Driver"],
            ascending=[False, True, True],
        ).copy()

        final_classification = pd.concat([classified, retired], ignore_index=True)
        final_classification["Position"] = range(1, len(final_classification) + 1)
        final_classification["points"] = final_classification["Position"].map(self._race_points_map()).fillna(0).astype(float)
        classified_drivers = set(classified["Driver"].astype(str))
        final_classification["status"] = final_classification.apply(
            lambda row: self._inferred_race_status(
                lap_number=row["LapNumber"],
                position=row["Position"],
                winner_lap=winner_lap,
                was_classified=str(row["Driver"]) in classified_drivers,
            ),
            axis=1,
        )

        self._apply_fastest_lap_bonus_if_applicable(
            year=year,
            laps=laps,
            final_classification=final_classification,
            winner_lap=winner_lap,
        )

        return [
            {
                "round": round_number,
                "raceName": race_name,
                "driverCode": str(row["Driver"]),
                "position": int(row["Position"]),
                "points": float(row["points"]),
                "status": str(row["status"]),
            }
            for _, row in final_classification.iterrows()
        ]

    @staticmethod
    def _race_points_map() -> dict[int, int]:
        return {
            1: 25,
            2: 18,
            3: 15,
            4: 12,
            5: 10,
            6: 8,
            7: 6,
            8: 4,
            9: 2,
            10: 1,
        }

    @staticmethod
    def _inferred_race_status(lap_number: float, position: int, winner_lap: int, was_classified: bool) -> str:
        if not was_classified:
            return "Retired"
        if winner_lap <= 0:
            return f"P{position}"

        lap_delta = winner_lap - int(lap_number)
        if lap_delta <= 0:
            return "Finished"
        suffix = "Lap" if lap_delta == 1 else "Laps"
        return f"+{lap_delta} {suffix}"

    @staticmethod
    def _apply_fastest_lap_bonus_if_applicable(
        year: int,
        laps: pd.DataFrame,
        final_classification: pd.DataFrame,
        winner_lap: int,
    ) -> None:
        if year < 2019 or year > 2024 or final_classification.empty or winner_lap <= 0:
            return

        eligible = final_classification[
            (final_classification["Position"] <= 10)
            & (final_classification["status"] != "Retired")
        ]["Driver"].astype(str)
        if eligible.empty:
            return

        fastest_laps = laps[
            laps["Driver"].astype(str).isin(eligible.tolist()) & laps["LapTime"].notna()
        ].copy()
        if fastest_laps.empty:
            return

        fastest_laps["lap_seconds"] = fastest_laps["LapTime"].dt.total_seconds()
        fastest_driver = str(fastest_laps.sort_values("lap_seconds").iloc[0]["Driver"])
        final_classification.loc[
            final_classification["Driver"].astype(str) == fastest_driver,
            "points",
        ] += 1.0

    @staticmethod
    def seasons() -> list[int]:
        return list(range(2018, 2026))

    def races_for_year(self, year: int) -> list[dict[str, Any]]:
        schedule = fastf1.get_event_schedule(year)
        races: list[dict[str, Any]] = []
        for _, row in schedule.iterrows():
            if str(row.get("EventFormat", "")).lower() == "testing":
                continue
            races.append(
                {
                    "round": int(row["RoundNumber"]),
                    "race_name": str(row["EventName"]),
                    "country": str(row.get("Country", "")),
                    "location": str(row.get("Location", "")),
                    "date": str(row.get("EventDate", "")),
                }
            )
        return races

    def load_race_session(self, year: int, race: str | int):
        session = fastf1.get_session(year, race, "R")
        session.load(laps=True, telemetry=False, weather=False, messages=False)
        return session

    def session_metadata(self, year: int, race: str | int) -> dict[str, Any]:
        session = self.load_race_session(year, race)
        laps = session.laps.copy()
        laps = laps[laps["LapTime"].notna()]

        drivers: list[dict[str, str]] = []
        for driver_code in sorted(laps["Driver"].dropna().unique().tolist()):
            driver_laps = laps[laps["Driver"] == driver_code]
            team_name = str(driver_laps["Team"].mode().iloc[0]) if not driver_laps.empty else "Unknown"
            drivers.append({"code": str(driver_code), "team": team_name})

        teams = sorted(laps["Team"].dropna().astype(str).unique().tolist())
        return {
            "year": year,
            "race": race,
            "drivers": drivers,
            "teams": teams,
        }

    @staticmethod
    def _lap_seconds(laps: pd.DataFrame) -> list[float]:
        clean = laps[laps["LapTime"].notna()].copy()
        return clean["LapTime"].dt.total_seconds().tolist()

    @staticmethod
    def _ergast_content_to_df(response: Any) -> pd.DataFrame:
        content = getattr(response, "content", None)
        if content is None:
            return pd.DataFrame()

        if isinstance(content, pd.DataFrame):
            return content.copy()

        if isinstance(content, list):
            if not content:
                return pd.DataFrame()
            if all(isinstance(item, pd.DataFrame) for item in content):
                return pd.concat(content, ignore_index=True)
            try:
                return pd.DataFrame(content)
            except Exception:
                return pd.DataFrame()

        try:
            return pd.DataFrame(content)
        except Exception:
            return pd.DataFrame()

    @staticmethod
    def _normalize_nested_df(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()

        try:
            normalized = pd.json_normalize(df.to_dict(orient="records"), sep=".")
            return normalized if not normalized.empty else df.copy()
        except Exception:
            return df.copy()

    @staticmethod
    def _flatten_race_result_content(response: Any) -> pd.DataFrame:
        content = getattr(response, "content", None)
        description = getattr(response, "description", None)
        if content is None:
            return pd.DataFrame()

        rows: list[dict[str, Any]] = []
        content_items = content if isinstance(content, list) else [content]
        description_records: list[dict[str, Any]] = []

        raw_description_items = description if isinstance(description, list) else [description]
        for desc_item in raw_description_items:
            desc_df = F1DataLoader._normalize_nested_df(
                F1DataLoader._ergast_content_to_df(type("Response", (), {"content": desc_item})())
            )
            if not desc_df.empty:
                description_records.extend(desc_df.to_dict(orient="records"))
            elif isinstance(desc_item, dict):
                description_records.append(desc_item)

        # FastF1 Ergast responses often split race metadata into `description`
        # and the result rows into `content`. Stitch them back together so
        # each result row carries the round and race info.
        if description_records and len(description_records) == len(content_items):
            for desc_row, content_item in zip(description_records, content_items):
                content_df = F1DataLoader._normalize_nested_df(
                    F1DataLoader._ergast_content_to_df(type("Response", (), {"content": content_item})())
                )
                if not content_df.empty:
                    merged_df = content_df.copy()
                    for key, value in desc_row.items():
                        if key not in merged_df.columns:
                            merged_df[key] = value
                    rows.extend(merged_df.to_dict(orient="records"))
                    continue

                if isinstance(content_item, dict):
                    nested_results = content_item.get("Results") or content_item.get("results") or []
                    if isinstance(nested_results, list) and nested_results:
                        for result in nested_results:
                            if isinstance(result, dict):
                                rows.append({**desc_row, **result})
                    else:
                        rows.append({**desc_row, **content_item})
                    continue

                if isinstance(content_item, pd.DataFrame):
                    merged_df = F1DataLoader._normalize_nested_df(content_item)
                    for key, value in desc_row.items():
                        if key not in merged_df.columns:
                            merged_df[key] = value
                    rows.extend(merged_df.to_dict(orient="records"))
            if rows:
                return pd.DataFrame(rows)

        direct_df = F1DataLoader._normalize_nested_df(F1DataLoader._ergast_content_to_df(response))
        if not direct_df.empty and {"driverCode", "round", "points", "position"}.issubset(direct_df.columns):
            return direct_df

        if isinstance(content, pd.DataFrame) and {"Results", "results"}.intersection(set(content.columns)):
            content_items = content.to_dict(orient="records")

        for item in content_items:
            if isinstance(item, pd.DataFrame):
                rows.extend(F1DataLoader._normalize_nested_df(item).to_dict(orient="records"))
                continue

            if not isinstance(item, dict):
                continue

            nested_results = item.get("Results") or item.get("results") or []
            base_fields = {
                key: value
                for key, value in item.items()
                if not isinstance(value, (list, dict, pd.DataFrame))
            }

            if isinstance(nested_results, list) and nested_results:
                for result in nested_results:
                    if not isinstance(result, dict):
                        continue

                    flat_row = base_fields.copy()
                    driver = result.get("Driver") if isinstance(result.get("Driver"), dict) else {}
                    flat_row.update(
                        {
                            "driverCode": result.get("driverCode") or driver.get("code"),
                            "position": result.get("position") or result.get("positionText"),
                            "points": result.get("points", 0),
                            "status": result.get("status") or result.get("Status"),
                        }
                    )
                    rows.append(flat_row)
            else:
                rows.append(base_fields)

        return pd.DataFrame(rows)

    @staticmethod
    def _resolve_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
        lower_to_actual = {str(column).lower(): str(column) for column in df.columns}
        for candidate in candidates:
            match = lower_to_actual.get(candidate.lower())
            if match:
                return match
        return None

    def driver_laps(self, session, driver_code: str) -> pd.DataFrame:
        laps = session.laps.copy()
        driver_df = laps[(laps["Driver"] == driver_code) & laps["LapTime"].notna()].copy()
        return driver_df

    def team_laps(self, session, team_name: str) -> pd.DataFrame:
        laps = session.laps.copy()
        return laps[(laps["Team"] == team_name) & laps["LapTime"].notna()].copy()

    def team_pit_stop_times(self, session, team_name: str) -> list[float]:
        team_laps = self.team_laps(session, team_name)
        has_pit = team_laps[team_laps["PitInTime"].notna() & team_laps["PitOutTime"].notna()].copy()
        if has_pit.empty:
            return []
        durations = (has_pit["PitOutTime"] - has_pit["PitInTime"]).dt.total_seconds()
        durations = durations[(durations > 0) & np.isfinite(durations)]
        return durations.tolist()

    def pit_stops_per_driver(self, session) -> dict[str, int]:
        laps = session.laps.copy()
        out_laps = laps[laps["PitOutTime"].notna()]
        return out_laps.groupby("Driver").size().astype(int).to_dict()

    def dnf_data(self, session) -> list[dict[str, str]]:
        results = session.results.copy()
        if results is None or results.empty:
            return []

        dnf_rows: list[dict[str, str]] = []
        for _, row in results.iterrows():
            status = str(row.get("Status", ""))
            if "Finished" in status or status.startswith("+"):
                continue
            dnf_rows.append(
                {
                    "driver": str(row.get("Abbreviation", row.get("DriverNumber", ""))),
                    "team": str(row.get("TeamName", "Unknown")),
                    "status": status,
                }
            )
        return dnf_rows

    def season_podium_stats(self, year: int, driver_code: str, upto_round: int | None = None) -> dict[str, int]:
        content = self._season_results_frame(year, upto_round=upto_round)
        if content.empty:
            races = len([race for race in self.races_for_year(year) if upto_round is None or int(race["round"]) <= upto_round])
            return {"races": races, "podiums": 0}

        races = int(content["round"].nunique()) if "round" in content.columns else 0
        if not {"driverCode", "position"}.issubset(content.columns):
            return {"races": races, "podiums": 0}

        positions = pd.to_numeric(content["position"], errors="coerce")
        podiums = content[(content["driverCode"] == driver_code) & (positions <= 3)].shape[0]
        return {"races": races, "podiums": int(podiums)}

    def mechanical_failure_intervals(self, year: int, driver_code: str, upto_round: int | None = None) -> list[int]:
        content = self._season_results_frame(year, upto_round=upto_round)
        if content.empty or not {"status", "driverCode", "round"}.issubset(content.columns):
            return []

        status_col = content["status"].astype(str).str.lower()
        mechanical_mask = status_col.str.contains(
            "engine|gearbox|brake|hydraulic|electrical|power unit|oil|water|suspension|mechanical",
            regex=True,
        )

        dnf_rounds = (
            content[(content["driverCode"] == driver_code) & mechanical_mask]["round"]
            .astype(int)
            .sort_values()
            .tolist()
        )
        if len(dnf_rounds) < 2:
            return []

        return [dnf_rounds[i] - dnf_rounds[i - 1] for i in range(1, len(dnf_rounds))]

    @staticmethod
    def lap_times_from_df(df: pd.DataFrame) -> list[float]:
        return df["LapTime"].dt.total_seconds().tolist() if not df.empty else []

    def season_driver_comparison(
        self,
        year: int,
        driver_codes: list[str],
        upto_round: int | None = None,
        max_rounds: int | None = None,
    ) -> dict[str, Any]:
        content = self._season_results_frame(year, upto_round=upto_round, max_rounds=max_rounds)
        if content.empty:
            return {
                "rounds": [],
                "drivers": {},
                "interpretation": "Season comparison data is temporarily unavailable for this season.",
            }

        driver_col = self._resolve_column(content, ["driverCode", "driver.code", "Driver.code", "Driver.driverCode"])
        round_col = self._resolve_column(content, ["round", "RoundNumber"])
        points_col = self._resolve_column(content, ["points", "Points"])
        position_col = self._resolve_column(content, ["position", "positionText", "Position"])

        if not all([driver_col, round_col, points_col, position_col]):
            return {"rounds": [], "drivers": {}, "interpretation": "Season comparison data is incomplete for this season."}

        normalized = content.rename(
            columns={
                driver_col: "driverCode",
                round_col: "round",
                points_col: "points",
                position_col: "position",
            }
        ).copy()

        normalized = normalized[normalized["driverCode"].notna() & normalized["round"].notna()].copy()
        if normalized.empty:
            return {"rounds": [], "drivers": {}, "interpretation": "No season comparison data available."}

        rounds = sorted(normalized["round"].dropna().astype(int).unique().tolist())
        schedule = {
            race["round"]: race["race_name"]
            for race in self.races_for_year(year)
            if upto_round is None or int(race["round"]) <= upto_round
        }
        if max_rounds is not None and max_rounds > 0:
            schedule = {
                round_number: race_name
                for round_number, race_name in schedule.items()
                if int(round_number) <= max_rounds
            }

        drivers: dict[str, Any] = {}
        for driver_code in driver_codes:
            driver_rows = normalized[normalized["driverCode"].astype(str) == str(driver_code)].copy()
            if driver_rows.empty:
                drivers[driver_code] = {
                    "race_names": [],
                    "rounds": [],
                    "points_by_round": [],
                    "cumulative_points": [],
                    "finishing_positions": [],
                    "total_points": 0.0,
                    "average_finish": None,
                }
                continue

            driver_rows["round"] = pd.to_numeric(driver_rows["round"], errors="coerce")
            driver_rows["points"] = pd.to_numeric(driver_rows["points"], errors="coerce").fillna(0.0)
            positions = pd.to_numeric(driver_rows["position"], errors="coerce")
            driver_rows["position_numeric"] = positions
            driver_rows = driver_rows.sort_values("round")

            drivers[driver_code] = {
                "race_names": [schedule.get(int(r), f"Round {int(r)}") for r in driver_rows["round"].tolist()],
                "rounds": [int(r) for r in driver_rows["round"].tolist()],
                "points_by_round": driver_rows["points"].astype(float).round(2).tolist(),
                "cumulative_points": driver_rows["points"].cumsum().astype(float).round(2).tolist(),
                "finishing_positions": driver_rows["position_numeric"].astype(float).tolist(),
                "total_points": round(float(driver_rows["points"].sum()), 2),
                "average_finish": round(float(driver_rows["position_numeric"].mean()), 2)
                if driver_rows["position_numeric"].notna().any()
                else None,
            }

        interpretation = "Season comparison uses cumulative points and finishing positions across the loaded season rounds."
        if rounds:
            interpretation += f" Data currently covers rounds 1-{max(rounds)}."
        return {"rounds": rounds, "drivers": drivers, "interpretation": interpretation}
