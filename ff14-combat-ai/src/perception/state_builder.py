"""Perception orchestrator that assembles full frame data into `GameState`."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from src.models.game_state import AbilityState, Buff, EntityState, GameState, JobGauge, PlayerState
from src.perception.act_bridge import DEFAULT_MERGE_TOLERANCES, merge_external_state
from src.perception.aoe_detector import AOEDetector
from src.perception.bar_reader import BarReader
from src.perception.enemy_list_reader import EnemyListReader
from src.perception.icon_detector import IconDetector
from src.perception.ocr_reader import OCRReader
from src.perception.party_reader import PartyReader
from src.perception.roi_manager import ROIManager


class StateBuilder:
    """Coordinate all perception modules and return one complete `GameState`."""

    def __init__(
        self,
        config: dict[str, Any],
        roi_manager: ROIManager,
        bar_reader: BarReader,
        icon_detector: IconDetector,
        ocr_reader: OCRReader,
        aoe_detector: AOEDetector,
        party_reader: PartyReader | None = None,
        enemy_list_reader: EnemyListReader | None = None,
    ) -> None:
        """Initialize with shared config, ROI manager, and module instances."""
        self.config = dict(config)
        self.roi_manager = roi_manager
        self.bar_reader = bar_reader
        self.icon_detector = icon_detector
        self.ocr_reader = ocr_reader
        self.aoe_detector = aoe_detector
        self.party_reader = party_reader
        self.enemy_list_reader = enemy_list_reader

        self.job_name = str(self.config.get("job", "unknown"))
        self.player_role = str(self.config.get("role", "dps")).lower()
        self.position_hint = str(self.config.get("position_hint", "center"))
        self.target_distance_hint = str(self.config.get("target_distance_hint", "ranged"))
        self.icon_cooldown_max_seconds = float(self.config.get("icon_cooldown_max_seconds", 30.0))
        self.icon_hotbars = self._normalize_hotbars(self.config.get("icon_hotbars", [1]))
        self.external_merge_tolerances = dict(
            self.config.get("external_merge_tolerances", DEFAULT_MERGE_TOLERANCES)
        )
        self.last_merge_disagreements: list[str] = []

        self._timing: dict[str, dict[str, float]] = {}
        self._fight_start_timestamp: float | None = None

    def build_state(
        self,
        frame: np.ndarray,
        timestamp: float,
        external_state: GameState | dict[str, Any] | None = None,
    ) -> GameState:
        """Run the full sequential perception pipeline and build `GameState`."""
        if self._fight_start_timestamp is None:
            self._fight_start_timestamp = float(timestamp)

        rois = self._timed("roi_extract", self.roi_manager.get_all_rois, frame)
        bars = self._timed("bars", self._run_bars, rois)
        icon_states = self._timed("icons", self._run_icons, frame)
        ocr_data = self._timed("ocr", self._run_ocr, rois)
        aoes = self._timed("aoe", self.aoe_detector.detect, frame)
        party_data = self._timed("party", self._run_party, frame, rois)
        enemy_data = self._timed("enemy_list", self._run_enemy_list, frame, rois)
        state = self._timed(
            "assemble",
            self._assemble_state,
            timestamp,
            bars,
            icon_states,
            ocr_data,
            aoes,
            party_data,
            enemy_data,
        )
        state = self._timed("sanity", self._sanity_check_state, state)
        return self._timed("external_merge", self._merge_external_state, state, external_state)

    def build_state_parallel(
        self,
        frame: np.ndarray,
        timestamp: float,
        external_state: GameState | dict[str, Any] | None = None,
    ) -> GameState:
        """Run independent perception modules concurrently and assemble `GameState`."""
        if self._fight_start_timestamp is None:
            self._fight_start_timestamp = float(timestamp)

        rois = self._timed("roi_extract", self.roi_manager.get_all_rois, frame)

        with ThreadPoolExecutor(max_workers=6) as executor:
            bars_future = executor.submit(self._timed, "bars", self._run_bars, rois)
            icons_future = executor.submit(self._timed, "icons", self._run_icons, frame)
            ocr_future = executor.submit(self._timed, "ocr", self._run_ocr, rois)
            aoe_future = executor.submit(self._timed, "aoe", self.aoe_detector.detect, frame)
            party_future = executor.submit(self._timed, "party", self._run_party, frame, rois)
            enemy_future = executor.submit(self._timed, "enemy_list", self._run_enemy_list, frame, rois)

            bars = bars_future.result()
            icon_states = icons_future.result()
            ocr_data = ocr_future.result()
            aoes = aoe_future.result()
            party_data = party_future.result()
            enemy_data = enemy_future.result()

        state = self._timed(
            "assemble",
            self._assemble_state,
            timestamp,
            bars,
            icon_states,
            ocr_data,
            aoes,
            party_data,
            enemy_data,
        )
        state = self._timed("sanity", self._sanity_check_state, state)
        return self._timed("external_merge", self._merge_external_state, state, external_state)

    def build(
        self,
        frame: np.ndarray,
        timestamp: float,
        external_state: GameState | dict[str, Any] | None = None,
    ) -> GameState:
        """Backward-compatible alias for current call sites."""
        return self.build_state(frame, timestamp, external_state=external_state)

    def get_timing_stats(self) -> dict[str, float]:
        """Return per-module average runtime in milliseconds."""
        stats: dict[str, float] = {}
        for module, values in self._timing.items():
            count = values.get("count", 0.0)
            total = values.get("total_ms", 0.0)
            stats[module] = (total / count) if count > 0 else 0.0
        return stats

    def get_merge_disagreements(self) -> list[str]:
        """Return latest external-vs-CV disagreement list."""
        return list(self.last_merge_disagreements)

    def _run_bars(self, rois: dict[str, np.ndarray]) -> dict[str, Any]:
        values: dict[str, Any] = {}

        bar_map = [
            ("player_hp_bar", "player_hp", "player_hp_pct"),
            ("player_mp_bar", "player_mp", "player_mp_pct"),
            ("player_job_gauge", "player_job_gauge", "player_job_gauge_pct"),
            ("target_hp_bar", "target_hp", "target_hp_pct"),
            ("focus_target_hp_bar", "focus_target_hp", "focus_target_hp_pct"),
        ]
        for roi_name, bar_type, output_key in bar_map:
            roi = rois.get(roi_name)
            if roi is None or roi.size == 0:
                values[output_key] = None
                continue
            values[output_key] = float(self.bar_reader.read_bar(roi, bar_type))

        gauge_roi = rois.get("player_job_gauge")
        if gauge_roi is not None and gauge_roi.size > 0:
            values["job_gauge_phase"] = self.bar_reader.detect_bar_color_phase(gauge_roi)
            segments = int(self.config.get("job_gauge_segments", 3))
            values["job_gauge_segments"] = self.bar_reader.read_bar_segmented(gauge_roi, segments)
        else:
            values["job_gauge_phase"] = "unknown"
            values["job_gauge_segments"] = []

        values["bar_confidence"] = dict(getattr(self.bar_reader, "last_confidence_by_bar", {}))
        return values

    def _run_icons(self, frame: np.ndarray) -> list[dict[str, Any]]:
        states: list[dict[str, Any]] = []
        for hotbar in self.icon_hotbars:
            slots = self.roi_manager.get_hotbar_slots(frame, hotbar=hotbar)
            for slot_index, slot_roi in enumerate(slots, start=1):
                slot_state = self.icon_detector.detect_slot_state(slot_roi)
                slot_state["hotbar"] = int(hotbar)
                slot_state["slot_index"] = int(slot_index)
                states.append(slot_state)
        return states

    def _run_ocr(self, rois: dict[str, np.ndarray]) -> dict[str, Any]:
        target_cast_roi = rois.get("target_cast_bar")
        focus_cast_roi = rois.get("focus_target_cast_bar")
        target_info_roi = rois.get("target_info")
        buff_roi = rois.get("buff_bar")
        debuff_roi = rois.get("debuff_bar")

        target_cast_name, target_cast_progress = ("", 0.0)
        if target_cast_roi is not None and target_cast_roi.size > 0:
            target_cast_name, target_cast_progress = self.ocr_reader.read_cast_bar(target_cast_roi)

        focus_cast_name, focus_cast_progress = ("", 0.0)
        if focus_cast_roi is not None and focus_cast_roi.size > 0:
            focus_cast_name, focus_cast_progress = self.ocr_reader.read_cast_bar(focus_cast_roi)

        target_name = ""
        if target_info_roi is not None and target_info_roi.size > 0:
            target_name = self.ocr_reader.read_text(target_info_roi, preprocess="light_on_dark")

        buffs = self.ocr_reader.read_buff_bar(buff_roi, max_buffs=30) if buff_roi is not None else []
        debuffs = self.ocr_reader.read_buff_bar(debuff_roi, max_buffs=30) if debuff_roi is not None else []

        target_cast_remaining = (
            self.ocr_reader.read_number(target_cast_roi) if target_cast_roi is not None else None
        )
        focus_cast_remaining = (
            self.ocr_reader.read_number(focus_cast_roi) if focus_cast_roi is not None else None
        )

        return {
            "target_name": target_name.strip(),
            "target_cast_name": target_cast_name.strip(),
            "target_cast_progress": float(target_cast_progress),
            "target_cast_remaining": target_cast_remaining,
            "focus_cast_name": focus_cast_name.strip(),
            "focus_cast_progress": float(focus_cast_progress),
            "focus_cast_remaining": focus_cast_remaining,
            "buffs": buffs,
            "debuffs": debuffs,
        }

    def _run_party(self, frame: np.ndarray, rois: dict[str, np.ndarray]) -> dict[str, Any]:
        if self.party_reader is None:
            return {"party": [], "party_emergency": None}
        # PartyReader uses its own configured ROI when available.
        party = self.party_reader.read_party_list(frame)
        emergency = self.party_reader.detect_party_emergency(party)
        return {"party": party, "party_emergency": emergency}

    def _run_enemy_list(self, frame: np.ndarray, rois: dict[str, np.ndarray]) -> dict[str, Any]:
        if self.enemy_list_reader is None:
            return {"enemy_list": [], "suggested_target_index": -1}
        # EnemyListReader uses its own configured ROI when available.
        enemies = self.enemy_list_reader.read_enemy_list(frame)
        suggested = self.enemy_list_reader.suggest_target_priority(enemies, self.player_role)
        return {"enemy_list": enemies, "suggested_target_index": int(suggested)}

    def _assemble_state(
        self,
        timestamp: float,
        bars: dict[str, Any],
        icon_states: list[dict[str, Any]],
        ocr_data: dict[str, Any],
        aoes: list[Any],
        party_data: dict[str, Any],
        enemy_data: dict[str, Any],
    ) -> GameState:
        player_buffs = [self._buff_from_entry(entry) for entry in ocr_data.get("buffs", [])]
        player_debuffs = [self._buff_from_entry(entry) for entry in ocr_data.get("debuffs", [])]
        abilities = self._ability_states_from_icons(icon_states)
        gcd_ready = any(ability.ready for ability in abilities) if abilities else True

        player = PlayerState(
            job=self.job_name,
            hp_pct=self._clamp01(bars.get("player_hp_pct"), default=1.0),
            mp_pct=self._clamp01(bars.get("player_mp_pct"), default=1.0),
            buffs=player_buffs,
            debuffs=player_debuffs,
            abilities=abilities,
            gcd_ready=gcd_ready,
            position_hint=self.position_hint,
        )

        job_gauge = JobGauge(
            raw_values={
                "gauge_pct": bars.get("player_job_gauge_pct"),
                "phase": ocr_data.get("job_gauge_phase", bars.get("job_gauge_phase")),
                "segments": bars.get("job_gauge_segments", []),
                "party_emergency": party_data.get("party_emergency"),
                "suggested_target_index": enemy_data.get("suggested_target_index", -1),
            }
        )

        target = self._build_entity(
            fallback_name=ocr_data.get("target_name") or "target",
            hp_pct=bars.get("target_hp_pct"),
            cast_name=ocr_data.get("target_cast_name"),
            cast_progress=ocr_data.get("target_cast_progress"),
            cast_remaining=ocr_data.get("target_cast_remaining"),
        )

        focus_target = self._build_entity(
            fallback_name="focus_target",
            hp_pct=bars.get("focus_target_hp_pct"),
            cast_name=ocr_data.get("focus_cast_name"),
            cast_progress=ocr_data.get("focus_cast_progress"),
            cast_remaining=ocr_data.get("focus_cast_remaining"),
        )

        if self._fight_start_timestamp is None:
            fight_time = 0.0
        else:
            fight_time = max(0.0, float(timestamp) - float(self._fight_start_timestamp))

        phase_raw = self.config.get("phase")
        phase = int(phase_raw) if isinstance(phase_raw, int) and phase_raw > 0 else None

        return GameState(
            timestamp=float(timestamp),
            player=player,
            job_gauge=job_gauge,
            target=target,
            focus_target=focus_target,
            party=list(party_data.get("party", [])),
            enemy_list=list(enemy_data.get("enemy_list", [])),
            ground_aoes=list(aoes),
            fight_time_sec=fight_time,
            phase=phase,
        )

    def _build_entity(
        self,
        fallback_name: str,
        hp_pct: Any,
        cast_name: Any,
        cast_progress: Any,
        cast_remaining: Any,
    ) -> EntityState | None:
        hp = self._clamp01(hp_pct, default=None)
        cast_name_text = str(cast_name).strip() if cast_name else None
        progress = self._clamp01(cast_progress, default=0.0)
        remaining = self._as_non_negative_float(cast_remaining, default=0.0)

        has_signal = hp is not None or cast_name_text
        if not has_signal:
            return None

        return EntityState(
            name=fallback_name if fallback_name else "target",
            hp_pct=hp if hp is not None else 1.0,
            casting=cast_name_text,
            cast_progress=progress if cast_name_text else 0.0,
            cast_remaining=remaining if cast_name_text else 0.0,
            distance=self.target_distance_hint if self.target_distance_hint in ("melee", "ranged", "far") else "ranged",
            debuffs=[],
        )

    def _ability_states_from_icons(self, icon_states: list[dict[str, Any]]) -> list[AbilityState]:
        abilities: list[AbilityState] = []
        for state in icon_states:
            slot = int(state.get("slot_index", 1))
            slot = min(max(1, slot), 12)
            cooldown_pct = float(state.get("cooldown_pct", 1.0))
            cooldown_remaining = max(0.0, (1.0 - cooldown_pct) * self.icon_cooldown_max_seconds)
            matched = str(state.get("matched_ability", "unknown"))
            name = matched if matched and matched != "unknown" else f"slot_{slot}"
            abilities.append(
                AbilityState(
                    name=name,
                    hotbar_slot=slot,
                    ready=bool(state.get("ready", False)),
                    cooldown_remaining=float(cooldown_remaining),
                    is_proc=bool(state.get("is_proc", False)),
                )
            )
        return abilities

    def _sanity_check_state(self, state: GameState) -> GameState:
        state.player.hp_pct = self._clamp01(state.player.hp_pct, default=1.0)
        state.player.mp_pct = self._clamp01(state.player.mp_pct, default=1.0)

        for ability in state.player.abilities:
            ability.cooldown_remaining = self._as_non_negative_float(ability.cooldown_remaining, default=0.0)
            if ability.cooldown_remaining > 0.0:
                ability.ready = False
        if state.target is not None:
            state.target.hp_pct = self._clamp01(state.target.hp_pct, default=1.0)
            state.target.cast_progress = self._clamp01(state.target.cast_progress, default=0.0)
            state.target.cast_remaining = self._as_non_negative_float(state.target.cast_remaining, default=0.0)
        if state.focus_target is not None:
            state.focus_target.hp_pct = self._clamp01(state.focus_target.hp_pct, default=1.0)
            state.focus_target.cast_progress = self._clamp01(state.focus_target.cast_progress, default=0.0)
            state.focus_target.cast_remaining = self._as_non_negative_float(
                state.focus_target.cast_remaining, default=0.0
            )
        return state

    def _merge_external_state(
        self,
        cv_state: GameState,
        external_state: GameState | dict[str, Any] | None,
    ) -> GameState:
        if external_state is None:
            self.last_merge_disagreements = []
            return cv_state
        merged, disagreements = merge_external_state(
            cv_state,
            external_state,
            tolerances=self.external_merge_tolerances,
        )
        self.last_merge_disagreements = disagreements
        return merged

    def _timed(self, key: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        bucket = self._timing.setdefault(key, {"total_ms": 0.0, "count": 0.0})
        bucket["total_ms"] += elapsed_ms
        bucket["count"] += 1.0
        return result

    @staticmethod
    def _clamp01(value: Any, default: float | None) -> float | None:
        if value is None:
            return default
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return default
        return float(min(1.0, max(0.0, numeric)))

    @staticmethod
    def _as_non_negative_float(value: Any, default: float) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return float(default)
        return float(max(0.0, numeric))

    @staticmethod
    def _normalize_hotbars(value: Any) -> list[int]:
        if isinstance(value, int):
            return [max(1, int(value))]
        if not isinstance(value, (list, tuple)):
            return [1]
        normalized: list[int] = []
        for item in value:
            try:
                normalized.append(max(1, int(item)))
            except (TypeError, ValueError):
                continue
        return normalized or [1]

    @staticmethod
    def _buff_from_entry(entry: dict[str, Any]) -> Buff:
        return Buff(
            name=str(entry.get("name", "unknown")),
            remaining=max(0.0, float(entry.get("remaining", 0.0))),
            stacks=max(1, int(entry.get("stacks", 1))),
        )
