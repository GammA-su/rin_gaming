"""Optional bridges for external FF14 telemetry sources (ACT/Dalamud)."""

from __future__ import annotations

import json
import socket
from typing import Any

from src.models.game_state import Buff, EntityState, GameState


DEFAULT_MERGE_TOLERANCES: dict[str, float] = {
    "player.hp_pct": 0.03,
    "player.mp_pct": 0.03,
    "target.hp_pct": 0.03,
    "target.cast_progress": 0.15,
    "target.cast_remaining": 0.75,
}


def merge_external_state(
    cv_state: GameState,
    external_state: GameState | dict[str, Any] | None,
    *,
    tolerances: dict[str, float] | None = None,
) -> tuple[GameState, list[str]]:
    """Merge external telemetry into CV state and report disagreement fields."""
    if external_state is None:
        return cv_state, []

    merged = cv_state.model_copy(deep=True)
    disagreements: list[str] = []
    thresholds = dict(DEFAULT_MERGE_TOLERANCES)
    if tolerances:
        thresholds.update({str(k): float(v) for k, v in tolerances.items()})

    overrides = _normalize_external_payload(external_state)
    if not overrides:
        return merged, disagreements

    player = overrides.get("player")
    if isinstance(player, dict):
        hp_pct = _as_pct(player.get("hp_pct"))
        mp_pct = _as_pct(player.get("mp_pct"))
        if hp_pct is not None:
            _track_numeric_disagreement(
                disagreements,
                "player.hp_pct",
                cv_state.player.hp_pct,
                hp_pct,
                thresholds["player.hp_pct"],
            )
            merged.player.hp_pct = hp_pct
        if mp_pct is not None:
            _track_numeric_disagreement(
                disagreements,
                "player.mp_pct",
                cv_state.player.mp_pct,
                mp_pct,
                thresholds["player.mp_pct"],
            )
            merged.player.mp_pct = mp_pct

        if isinstance(player.get("buffs"), list):
            merged.player.buffs = _coerce_buff_list(player.get("buffs"))
        if isinstance(player.get("debuffs"), list):
            merged.player.debuffs = _coerce_buff_list(player.get("debuffs"))

    target_override = overrides.get("target")
    if isinstance(target_override, dict):
        if merged.target is None:
            merged.target = EntityState(
                name=str(target_override.get("name", "target")),
                hp_pct=1.0,
                casting=None,
                cast_progress=0.0,
                cast_remaining=0.0,
                distance="ranged",
                debuffs=[],
            )
        hp_pct = _as_pct(target_override.get("hp_pct"))
        if hp_pct is not None and merged.target is not None:
            _track_numeric_disagreement(
                disagreements,
                "target.hp_pct",
                cv_state.target.hp_pct if cv_state.target is not None else None,
                hp_pct,
                thresholds["target.hp_pct"],
            )
            merged.target.hp_pct = hp_pct

        cast_name = _as_non_empty_str(target_override.get("casting"))
        if cast_name is not None and merged.target is not None:
            merged.target.casting = cast_name

        cast_progress = _as_pct(target_override.get("cast_progress"))
        if cast_progress is not None and merged.target is not None:
            _track_numeric_disagreement(
                disagreements,
                "target.cast_progress",
                cv_state.target.cast_progress if cv_state.target is not None else None,
                cast_progress,
                thresholds["target.cast_progress"],
            )
            merged.target.cast_progress = cast_progress

        cast_remaining = _as_non_negative_float(target_override.get("cast_remaining"))
        if cast_remaining is not None and merged.target is not None:
            _track_numeric_disagreement(
                disagreements,
                "target.cast_remaining",
                cv_state.target.cast_remaining if cv_state.target is not None else None,
                cast_remaining,
                thresholds["target.cast_remaining"],
            )
            merged.target.cast_remaining = cast_remaining

        if isinstance(target_override.get("debuffs"), list) and merged.target is not None:
            merged.target.debuffs = _coerce_buff_list(target_override.get("debuffs"))

    if isinstance(overrides.get("party"), list):
        try:
            merged.party = list(overrides["party"])
        except Exception:
            pass

    job_gauge_override = overrides.get("job_gauge")
    if isinstance(job_gauge_override, dict):
        raw_values = job_gauge_override.get("raw_values")
        if isinstance(raw_values, dict):
            if merged.job_gauge is None:
                merged.job_gauge = cv_state.job_gauge.model_copy(deep=True) if cv_state.job_gauge else None
                if merged.job_gauge is None:
                    from src.models.game_state import JobGauge  # local import to avoid heavy cycle at import time

                    merged.job_gauge = JobGauge(raw_values={})
            merged.job_gauge.raw_values.update(raw_values)

    return merged, disagreements


class ACTBridge:
    """OverlayPlugin WebSocket bridge for optional high-accuracy combat data."""

    def __init__(self, config: dict):
        """Initialize ACT bridge connection settings."""
        self.config = dict(config or {})
        self.enabled = bool(self.config.get("enabled", False))
        self.websocket_url = str(self.config.get("websocket_url", "ws://localhost:10501/MiniParse"))
        self.fallback_to_cv = bool(self.config.get("fallback_to_cv", True))
        self.timeout_sec = float(self.config.get("timeout_sec", 1.0))
        self.merge_tolerances = dict(
            self.config.get("merge_tolerances", DEFAULT_MERGE_TOLERANCES)
        )

        self.connected = False
        self._ws: Any = None
        self._ws_client_factory = self.config.get("_ws_client_factory")
        self.last_disagreements: list[str] = []

    def connect(self):
        """Connect to ACT OverlayPlugin WebSocket."""
        if not self.enabled:
            return False
        if self.connected:
            return True

        try:
            factory = self._ws_client_factory or _default_ws_client_factory
            self._ws = factory(self.websocket_url, self.timeout_sec)
            self.connected = True
            return True
        except Exception:
            self.connected = False
            self._ws = None
            return False

    def get_state(self) -> dict[str, Any] | None:
        """Read current combat payload from ACT and normalize it."""
        if not self.enabled:
            return None
        if not self.connected and not self.connect():
            return None
        if self._ws is None:
            return None

        try:
            raw_msg = self._ws.recv()
        except Exception as exc:
            self._handle_disconnect()
            if self.fallback_to_cv:
                return None
            raise ConnectionError("ACT bridge disconnected") from exc

        payload = _deserialize_payload(raw_msg)
        if payload is None:
            return None
        normalized = _normalize_act_payload(payload)
        if not normalized:
            return None
        return normalized

    def to_game_state(self, act_data: dict, cv_state: GameState) -> GameState:
        """Merge ACT data with CV state; ACT wins for overlapping scalar fields."""
        overrides = _act_data_to_overrides(act_data)
        merged, disagreements = merge_external_state(
            cv_state,
            overrides,
            tolerances=self.merge_tolerances,
        )
        self.last_disagreements = disagreements
        return merged

    def get_disagreements(self) -> list[str]:
        """Return latest confidence-merge mismatch fields."""
        return list(self.last_disagreements)

    def close(self) -> None:
        """Close WebSocket connection."""
        self._handle_disconnect()

    def _handle_disconnect(self) -> None:
        ws = self._ws
        self._ws = None
        self.connected = False
        if ws is None:
            return
        try:
            ws.close()
        except Exception:
            pass


class DalamudBridge:
    """Simple JSON-over-TCP bridge for custom Dalamud plugin state export."""

    def __init__(self, config: dict):
        """Initialize Dalamud bridge connection settings."""
        self.config = dict(config or {})
        self.enabled = bool(self.config.get("enabled", False))
        self.host = str(self.config.get("host", "localhost"))
        self.port = int(self.config.get("port", 7777))
        self.timeout_sec = float(self.config.get("timeout_sec", 1.0))
        self.fallback_to_cv = bool(self.config.get("fallback_to_cv", True))

        self.connected = False
        self._sock: socket.socket | None = None
        self._reader: Any = None

    def connect(self):
        """Connect to Dalamud TCP socket exporter."""
        if not self.enabled:
            return False
        if self.connected:
            return True
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.timeout_sec)
            sock.settimeout(self.timeout_sec)
            self._sock = sock
            self._reader = sock.makefile("r", encoding="utf-8", newline="\n")
            self.connected = True
            return True
        except Exception:
            self.connected = False
            self._sock = None
            self._reader = None
            return False

    def get_state(self) -> GameState | None:
        """Receive one state sample from Dalamud plugin and parse to `GameState`."""
        if not self.enabled:
            return None
        if not self.connected and not self.connect():
            return None
        if self._reader is None:
            return None

        try:
            line = self._reader.readline()
        except Exception as exc:
            self._disconnect()
            if self.fallback_to_cv:
                return None
            raise ConnectionError("Dalamud bridge disconnected") from exc

        if not line:
            self._disconnect()
            return None

        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return None

        state_payload = payload.get("state", payload) if isinstance(payload, dict) else payload
        if not isinstance(state_payload, dict):
            return None
        try:
            return GameState.model_validate(state_payload)
        except Exception:
            return None

    def close(self) -> None:
        """Close Dalamud socket connection."""
        self._disconnect()

    def _disconnect(self) -> None:
        self.connected = False
        if self._reader is not None:
            try:
                self._reader.close()
            except Exception:
                pass
        self._reader = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
        self._sock = None


def _default_ws_client_factory(url: str, timeout_sec: float) -> Any:
    """Create a WebSocket client using available runtime dependencies."""
    try:
        import websocket  # type: ignore

        return websocket.create_connection(url, timeout=timeout_sec)
    except Exception:
        pass

    try:
        from websockets.sync.client import connect  # type: ignore

        return connect(url, open_timeout=timeout_sec, close_timeout=timeout_sec)
    except Exception as exc:  # pragma: no cover - dependency-dependent path
        raise RuntimeError(
            "No WebSocket client backend available. Install websocket-client or websockets."
        ) from exc


def _deserialize_payload(raw_msg: Any) -> dict[str, Any] | None:
    if isinstance(raw_msg, bytes):
        try:
            raw_msg = raw_msg.decode("utf-8", errors="ignore")
        except Exception:
            return None

    if isinstance(raw_msg, dict):
        payload = raw_msg
    elif isinstance(raw_msg, str):
        raw_msg = raw_msg.strip()
        if not raw_msg:
            return None
        try:
            payload = json.loads(raw_msg)
        except json.JSONDecodeError:
            return None
    else:
        return None

    if isinstance(payload.get("msg"), str):
        msg_text = str(payload["msg"]).strip()
        if msg_text.startswith("{") and msg_text.endswith("}"):
            try:
                inner = json.loads(msg_text)
                if isinstance(inner, dict):
                    payload = inner
            except json.JSONDecodeError:
                pass
    return payload if isinstance(payload, dict) else None


def _normalize_act_payload(payload: dict[str, Any]) -> dict[str, Any]:
    # Already normalized input.
    if any(
        key in payload
        for key in (
            "player_hp",
            "player_mp",
            "target_hp",
            "dps",
            "buffs",
            "debuffs",
            "cast_name",
            "enmity",
        )
    ):
        return payload

    player_data = payload.get("player", payload.get("Player", {}))
    target_data = payload.get("target", payload.get("Target", {}))
    encounter = payload.get("Encounter", {})

    player_hp = _first_numeric(
        player_data,
        "CurrentHP",
        "current_hp",
        "hp",
        "HP",
        "player_hp",
    )
    player_hp_max = _first_numeric(player_data, "MaxHP", "max_hp", "max_hp_value", "player_hp_max")
    player_mp = _first_numeric(player_data, "CurrentMP", "current_mp", "mp", "MP", "player_mp")
    player_mp_max = _first_numeric(player_data, "MaxMP", "max_mp", "player_mp_max")

    target_hp = _first_numeric(target_data, "CurrentHP", "current_hp", "hp", "target_hp")
    target_hp_max = _first_numeric(target_data, "MaxHP", "max_hp", "target_hp_max")
    cast_name = _first_string(target_data, "CastName", "cast_name", "casting")
    cast_remaining = _first_numeric(target_data, "CastRemaining", "cast_remaining", "cast_remain")
    cast_progress = _first_numeric(target_data, "CastProgress", "cast_progress")

    dps = _first_numeric(payload, "dps", "DPS")
    if dps is None and isinstance(encounter, dict):
        dps = _first_numeric(encounter, "ENCDPS", "encdps", "dps")

    buffs = _first_list(player_data, "buffs", "Buffs", "Auras")
    debuffs = _first_list(target_data, "debuffs", "Debuffs", "Auras")
    enmity = _first_list(payload, "enmity", "Enmity", "enmity_list")

    out: dict[str, Any] = {
        "player_hp": player_hp,
        "player_hp_max": player_hp_max,
        "player_mp": player_mp,
        "player_mp_max": player_mp_max,
        "target_hp": target_hp,
        "target_hp_max": target_hp_max,
        "dps": dps,
        "buffs": buffs if isinstance(buffs, list) else [],
        "debuffs": debuffs if isinstance(debuffs, list) else [],
        "cast_name": cast_name,
        "cast_remaining": cast_remaining,
        "cast_progress": cast_progress,
        "enmity": enmity if isinstance(enmity, list) else [],
        "_raw": payload,
    }
    return out


def _act_data_to_overrides(act_data: dict[str, Any]) -> dict[str, Any]:
    player_hp = _compute_pct(act_data.get("player_hp"), act_data.get("player_hp_max"))
    player_mp = _compute_pct(act_data.get("player_mp"), act_data.get("player_mp_max"))
    target_hp = _compute_pct(act_data.get("target_hp"), act_data.get("target_hp_max"))
    cast_name = _as_non_empty_str(act_data.get("cast_name"))

    player: dict[str, Any] = {}
    target: dict[str, Any] = {}
    job_gauge: dict[str, Any] = {"raw_values": {}}

    if player_hp is not None:
        player["hp_pct"] = player_hp
    if player_mp is not None:
        player["mp_pct"] = player_mp
    buffs = act_data.get("buffs")
    if isinstance(buffs, list):
        player["buffs"] = buffs

    if target_hp is not None:
        target["hp_pct"] = target_hp
    if cast_name is not None:
        target["casting"] = cast_name
    cast_progress = _as_pct(act_data.get("cast_progress"))
    if cast_progress is not None:
        target["cast_progress"] = cast_progress
    cast_remaining = _as_non_negative_float(act_data.get("cast_remaining"))
    if cast_remaining is not None:
        target["cast_remaining"] = cast_remaining
    debuffs = act_data.get("debuffs")
    if isinstance(debuffs, list):
        target["debuffs"] = debuffs

    dps = _as_non_negative_float(act_data.get("dps"))
    if dps is not None:
        job_gauge["raw_values"]["act_dps"] = dps
    enmity = act_data.get("enmity")
    if isinstance(enmity, list):
        job_gauge["raw_values"]["act_enmity"] = enmity

    out: dict[str, Any] = {}
    if player:
        out["player"] = player
    if target:
        out["target"] = target
    if job_gauge["raw_values"]:
        out["job_gauge"] = job_gauge
    return out


def _normalize_external_payload(payload: GameState | dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload, GameState):
        result: dict[str, Any] = {
            "player": {
                "hp_pct": payload.player.hp_pct,
                "mp_pct": payload.player.mp_pct,
                "buffs": [buff.model_dump(mode="python") for buff in payload.player.buffs],
                "debuffs": [buff.model_dump(mode="python") for buff in payload.player.debuffs],
            },
            "job_gauge": {
                "raw_values": dict(payload.job_gauge.raw_values) if payload.job_gauge else {},
            },
            "party": list(payload.party),
        }
        if payload.target is not None:
            result["target"] = {
                "name": payload.target.name,
                "hp_pct": payload.target.hp_pct,
                "casting": payload.target.casting,
                "cast_progress": payload.target.cast_progress,
                "cast_remaining": payload.target.cast_remaining,
                "debuffs": [buff.model_dump(mode="python") for buff in payload.target.debuffs],
            }
        return result

    if not isinstance(payload, dict):
        return {}

    # If it looks like normalized ACT payload, convert it.
    if any(key in payload for key in ("player_hp", "player_mp", "target_hp", "dps", "cast_name")):
        return _act_data_to_overrides(payload)

    result: dict[str, Any] = {}
    for key in ("player", "target", "job_gauge", "party"):
        value = payload.get(key)
        if value is not None:
            result[key] = value
    return result


def _coerce_buff_list(items: Any) -> list[Buff]:
    if not isinstance(items, list):
        return []
    buffs: list[Buff] = []
    for item in items:
        if isinstance(item, Buff):
            buffs.append(item)
            continue
        if isinstance(item, dict):
            name = _as_non_empty_str(item.get("name")) or "unknown"
            remaining = _as_non_negative_float(item.get("remaining")) or 0.0
            stacks = item.get("stacks", 1)
            try:
                stacks_i = max(1, int(stacks))
            except (TypeError, ValueError):
                stacks_i = 1
            buffs.append(Buff(name=name, remaining=remaining, stacks=stacks_i))
            continue
        if isinstance(item, str):
            buffs.append(Buff(name=item.strip() or "unknown", remaining=0.0, stacks=1))
    return buffs


def _track_numeric_disagreement(
    disagreements: list[str],
    field_path: str,
    cv_value: Any,
    external_value: Any,
    tolerance: float,
) -> None:
    if cv_value is None or external_value is None:
        return
    try:
        cv_num = float(cv_value)
        ext_num = float(external_value)
    except (TypeError, ValueError):
        return
    if abs(cv_num - ext_num) > float(tolerance):
        disagreements.append(
            f"{field_path}: cv={cv_num:.3f} external={ext_num:.3f} tol={float(tolerance):.3f}"
        )


def _compute_pct(current: Any, max_value: Any) -> float | None:
    cur = _as_non_negative_float(current)
    mx = _as_non_negative_float(max_value)
    if cur is None:
        return None
    if mx is None or mx <= 0:
        return None
    return max(0.0, min(1.0, cur / mx))


def _as_pct(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric > 1.0 and numeric <= 100.0:
        numeric = numeric / 100.0
    return max(0.0, min(1.0, numeric))


def _as_non_negative_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric < 0:
        return 0.0
    return numeric


def _as_non_empty_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _first_numeric(source: Any, *keys: str) -> float | None:
    if not isinstance(source, dict):
        return None
    for key in keys:
        if key in source:
            number = _as_non_negative_float(source.get(key))
            if number is not None:
                return number
    return None


def _first_string(source: Any, *keys: str) -> str | None:
    if not isinstance(source, dict):
        return None
    for key in keys:
        if key in source:
            text = _as_non_empty_str(source.get(key))
            if text is not None:
                return text
    return None


def _first_list(source: Any, *keys: str) -> list[Any] | None:
    if not isinstance(source, dict):
        return None
    for key in keys:
        value = source.get(key)
        if isinstance(value, list):
            return value
    return None
