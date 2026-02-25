"""Windows-focused input execution for FF14 combat actions."""

from __future__ import annotations

import ctypes
import logging
import platform
import time
from collections import deque
from typing import Any

from src.models.action import Action, ActionType

try:
    import pydirectinput
except Exception:  # pragma: no cover - optional dependency on non-Windows hosts
    pydirectinput = None  # type: ignore[assignment]

LOGGER = logging.getLogger(__name__)

_KEYEVENTF_KEYUP = 0x0002


class InputExecutor:
    """Translate validated `Action` objects into keyboard input events."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.enabled: bool = bool(config.get("enabled", False))
        self.key_press_duration: float = float(config.get("key_press_duration", 0.05))
        self.gcd_lock_ms: int = int(config.get("gcd_lock_ms", 700))
        self.ogcd_delay_ms: int = int(config.get("ogcd_delay_ms", 50))
        self.movement_duration_ms: int = int(config.get("movement_duration_ms", 300))
        self.input_method: str = str(config.get("input_method", "directinput")).lower()

        self.keybind_map: dict[str, Any] = dict(config.get("keybind_map", {}))
        self.gcd_abilities: set[str] = {str(name) for name in config.get("gcd_abilities", [])}
        self.ogcd_abilities: set[str] = {str(name) for name in config.get("ogcd_abilities", [])}
        self.window_title_keywords: tuple[str, ...] = tuple(
            str(token).lower() for token in config.get("window_title_keywords", ["final fantasy xiv", "ffxiv"])
        )
        self.target_switch_key: str = str(config.get("target_switch_key", "tab"))
        self.party_target_keys: list[str] = [
            str(key)
            for key in config.get(
                "party_target_keys",
                ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"],
            )
        ]
        self.sprint_key: str = str(config.get("sprint_key", "shift"))
        self.panic_hotkey: str = str(config.get("panic_hotkey", "f12")).lower()
        self._panic_vk: int | None = self._virtual_key_code(self.panic_hotkey)
        self.max_inputs_per_second: int = int(config.get("max_inputs_per_second", 10))

        self._last_gcd_at: float | None = None
        self._last_ogcd_at: float | None = None
        self._input_times: deque[float] = deque(maxlen=max(1, self.max_inputs_per_second * 2))
        self._pressed_keys: set[str] = set()
        self.input_log: list[dict[str, Any]] = []

    def execute(self, action: Action) -> bool:
        """Execute one action and return whether it was accepted."""
        now = time.monotonic()
        if self._panic_pressed():
            self.emergency_stop()
            self.enabled = False
            LOGGER.warning("Panic hotkey detected; execution disabled")
            return False

        if action.type == ActionType.WAIT:
            self._log_input(action, "wait", allowed=True)
            return True

        if not self._is_window_focused():
            self._log_input(action, "blocked:window_not_focused", allowed=False)
            return False

        if not self._allow_rate_limit(now):
            self._log_input(action, "blocked:rate_limited", allowed=False)
            return False

        if action.type == ActionType.ABILITY:
            return self._execute_ability(action, now)
        if action.type == ActionType.DODGE:
            return self._execute_movement(action, dodge=True)
        if action.type == ActionType.MOVE:
            return self._execute_movement(action, dodge=False)
        if action.type == ActionType.TARGET_SWITCH:
            return self._execute_target_switch(action)
        return False

    def press_key(self, key: str, modifier: str | None = None, duration: float = 0.05) -> None:
        """Press one key with optional modifier for the configured backend."""
        if modifier:
            self.press_keys_combo([modifier, key], duration=duration)
            return

        key_norm = self._normalize_key(key)
        if self.enabled:
            self._key_down(key_norm)
            time.sleep(max(duration, 0.0))
            self._key_up(key_norm)

    def press_keys_combo(self, keys: list[str], duration: float = 0.05) -> None:
        """Press a key combination simultaneously."""
        if not keys:
            return
        normalized = [self._normalize_key(key) for key in keys]
        if self.enabled:
            for key in normalized:
                self._key_down(key)
            time.sleep(max(duration, 0.0))
            for key in reversed(normalized):
                self._key_up(key)

    @property
    def gcd_locked(self) -> bool:
        """True while inside the post-GCD lock window."""
        if self._last_gcd_at is None:
            return False
        elapsed_ms = (time.monotonic() - self._last_gcd_at) * 1000.0
        return elapsed_ms < self.gcd_lock_ms

    def emergency_stop(self) -> None:
        """Release all currently tracked keys immediately."""
        if self.enabled:
            for key in list(self._pressed_keys):
                self._key_up(key)
        self._pressed_keys.clear()
        LOGGER.warning("Emergency stop executed")

    def _execute_ability(self, action: Action, now: float) -> bool:
        binding = self._resolve_binding(action)
        if binding is None:
            self._log_input(action, "blocked:missing_keybind", allowed=False)
            return False

        ability_name = action.ability_name or ""
        is_ogcd = self._is_ogcd_ability(ability_name, binding)
        is_gcd = not is_ogcd

        if is_gcd and self.gcd_locked:
            self._log_input(action, "blocked:gcd_locked", allowed=False)
            return False
        if is_ogcd and not self._can_weave_ogcd(now):
            self._log_input(action, "blocked:ogcd_window", allowed=False)
            return False

        display = self._format_key_display(binding["key"], binding.get("modifier"))
        reason = action.reason.strip() or "no reason"
        if not self.enabled:
            print(f"[DRY RUN] Would press: {display} ({ability_name or 'ability'}) - reason: {reason}")
        self.press_key(
            key=binding["key"],
            modifier=binding.get("modifier"),
            duration=float(binding.get("duration_sec", self.key_press_duration)),
        )
        self._mark_input(now)
        if is_gcd:
            self._last_gcd_at = now
        if is_ogcd:
            self._last_ogcd_at = now
        self._log_input(action, f"pressed:{display}", allowed=True)
        return True

    def _execute_movement(self, action: Action, dodge: bool) -> bool:
        if action.direction is None:
            self._log_input(action, "blocked:missing_direction", allowed=False)
            return False

        direction_map = {"left": "a", "right": "d", "in": "w", "out": "s", "stack": "w"}
        key = direction_map.get(action.direction)
        if key is None:
            self._log_input(action, "blocked:invalid_direction", allowed=False)
            return False

        duration = (self.movement_duration_ms / 1000.0) if dodge else min(self.movement_duration_ms / 2000.0, 0.2)
        keys = [key]
        if dodge:
            keys.append(self.sprint_key)
        display = "+".join(self._normalize_key(value).upper() for value in keys)
        if not self.enabled:
            label = "DODGE" if dodge else "MOVE"
            print(f"[DRY RUN] Would press: {display} ({label}) - reason: {action.reason}")
        self.press_keys_combo(keys, duration=duration)
        self._mark_input(time.monotonic())
        self._log_input(action, f"pressed:{display}", allowed=True)
        return True

    def _execute_target_switch(self, action: Action) -> bool:
        target_key = self.target_switch_key
        if action.target_index is not None and action.target_index >= 0:
            if action.target_index < len(self.party_target_keys):
                target_key = self.party_target_keys[action.target_index]
        if not self.enabled:
            print(f"[DRY RUN] Would press: {target_key.upper()} (target_switch) - reason: {action.reason}")
        self.press_key(target_key, duration=self.key_press_duration)
        self._mark_input(time.monotonic())
        self._log_input(action, f"pressed:{target_key}", allowed=True)
        return True

    def _resolve_binding(self, action: Action) -> dict[str, Any] | None:
        if action.key:
            return {
                "key": action.key,
                "modifier": action.modifier,
                "duration_sec": (action.duration_ms / 1000.0) if action.duration_ms else self.key_press_duration,
            }

        if action.ability_name:
            binding = self.keybind_map.get(action.ability_name)
            normalized = self._normalize_binding(binding)
            if normalized is not None:
                return normalized

        if action.hotbar_slot is not None:
            for slot_key in (f"slot_{action.hotbar_slot}", str(action.hotbar_slot)):
                binding = self.keybind_map.get(slot_key)
                normalized = self._normalize_binding(binding)
                if normalized is not None:
                    return normalized
        return None

    def _normalize_binding(self, binding: Any) -> dict[str, Any] | None:
        if binding is None:
            return None
        if isinstance(binding, str):
            return {"key": binding, "modifier": None, "duration_sec": self.key_press_duration}
        if isinstance(binding, dict):
            key = binding.get("key")
            if not key:
                return None
            duration_ms = binding.get("duration_ms")
            duration_sec = self.key_press_duration
            if duration_ms is not None:
                duration_sec = float(duration_ms) / 1000.0
            return {
                "key": str(key),
                "modifier": binding.get("modifier"),
                "duration_sec": duration_sec,
                "kind": binding.get("kind"),
            }
        return None

    def _is_ogcd_ability(self, ability_name: str, binding: dict[str, Any]) -> bool:
        if binding.get("kind") == "ogcd":
            return True
        if ability_name and ability_name in self.ogcd_abilities:
            return True
        if ability_name and ability_name in self.gcd_abilities:
            return False
        return False

    def _can_weave_ogcd(self, now: float) -> bool:
        if self._last_gcd_at is None:
            return True
        elapsed_ms = (now - self._last_gcd_at) * 1000.0
        in_window = self.gcd_lock_ms <= elapsed_ms <= 2300.0
        if not in_window:
            return False
        if self._last_ogcd_at is None:
            return True
        return (now - self._last_ogcd_at) * 1000.0 >= self.ogcd_delay_ms

    def _allow_rate_limit(self, now: float) -> bool:
        cutoff = now - 1.0
        while self._input_times and self._input_times[0] < cutoff:
            self._input_times.popleft()
        return len(self._input_times) < self.max_inputs_per_second

    def _mark_input(self, now: float) -> None:
        self._input_times.append(now)

    def _is_window_focused(self) -> bool:
        if platform.system() != "Windows":
            return True
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            hwnd = user32.GetForegroundWindow()
            if hwnd == 0:
                return False
            length = user32.GetWindowTextLengthW(hwnd)
            buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buffer, length + 1)
            title = buffer.value.lower()
            if not self.window_title_keywords:
                return True
            return any(keyword in title for keyword in self.window_title_keywords)
        except Exception:  # pragma: no cover - OS/ctypes variability
            return True

    def _panic_pressed(self) -> bool:
        if platform.system() != "Windows":
            return False
        if self._panic_vk is None:
            return False
        try:
            state = ctypes.windll.user32.GetAsyncKeyState(self._panic_vk)  # type: ignore[attr-defined]
            return bool(state & 0x8000)
        except Exception:  # pragma: no cover - OS/ctypes variability
            return False

    def _key_down(self, key: str) -> None:
        if self.input_method == "virtual_key":
            self._vk_key_down(key)
        else:
            if pydirectinput is not None:
                pydirectinput.keyDown(key)
        self._pressed_keys.add(key)
        self.input_log.append({"timestamp": time.time(), "event": "key_down", "key": key})
        LOGGER.info("key_down key=%s ts=%.6f", key, time.time())

    def _key_up(self, key: str) -> None:
        if self.input_method == "virtual_key":
            self._vk_key_up(key)
        else:
            if pydirectinput is not None:
                pydirectinput.keyUp(key)
        self._pressed_keys.discard(key)
        self.input_log.append({"timestamp": time.time(), "event": "key_up", "key": key})
        LOGGER.info("key_up key=%s ts=%.6f", key, time.time())

    def _vk_key_down(self, key: str) -> None:
        if platform.system() != "Windows":
            return
        vk_code = self._virtual_key_code(key)
        if vk_code is None:
            return
        ctypes.windll.user32.keybd_event(vk_code, 0, 0, 0)  # type: ignore[attr-defined]

    def _vk_key_up(self, key: str) -> None:
        if platform.system() != "Windows":
            return
        vk_code = self._virtual_key_code(key)
        if vk_code is None:
            return
        ctypes.windll.user32.keybd_event(vk_code, 0, _KEYEVENTF_KEYUP, 0)  # type: ignore[attr-defined]

    @staticmethod
    def _virtual_key_code(key: str) -> int | None:
        special = {
            "tab": 0x09,
            "shift": 0x10,
            "ctrl": 0x11,
            "alt": 0x12,
            "f1": 0x70,
            "f2": 0x71,
            "f3": 0x72,
            "f4": 0x73,
            "f5": 0x74,
            "f6": 0x75,
            "f7": 0x76,
            "f8": 0x77,
            "f9": 0x78,
            "f10": 0x79,
            "f11": 0x7A,
            "f12": 0x7B,
        }
        normalized = key.lower().strip()
        if normalized in special:
            return special[normalized]
        if len(normalized) == 1:
            return ord(normalized.upper())
        return None

    @staticmethod
    def _normalize_key(key: str) -> str:
        return key.strip().lower()

    @staticmethod
    def _format_key_display(key: str, modifier: str | None) -> str:
        if modifier:
            return f"{modifier.title()}+{key.upper()}"
        return key.upper()

    def _log_input(self, action: Action, detail: str, allowed: bool) -> None:
        record = {
            "timestamp": time.time(),
            "action_type": action.type.value,
            "ability_name": action.ability_name,
            "direction": action.direction,
            "detail": detail,
            "allowed": allowed,
        }
        self.input_log.append(record)
        LOGGER.info("input action=%s detail=%s allowed=%s", action.type.value, detail, allowed)


class InputSimulator(InputExecutor):
    """Backward-compatible alias used by the current main loop."""
