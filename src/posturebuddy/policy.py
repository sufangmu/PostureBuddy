"""Reminder pacing: cooldowns, repeats and escalating voice lines."""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import (
    EVENT_PRIORITY,
    Event,
    EventRule,
    PolicyConfig,
    default_policy_config,
)


@dataclass(frozen=True, slots=True)
class Reminder:
    """One voice reminder chosen by the policy."""

    timestamp: float
    event: Event
    text: str
    attempt: int


@dataclass(slots=True)
class _Episode:
    count: int = 0
    last_at: float | None = None


class ReminderPolicy:
    """Decide *when* and *what* to speak.

    Rules:
    * at most one reminder per ``global_cooldown_s``;
    * a new episode of an event waits for that event's ``cooldown_s`` since
      its last reminder (measured across episodes);
    * while an event stays active it is repeated every ``repeat_interval_s``,
      up to ``max_reminders`` times, using progressively firmer messages;
    * at most one active event is chosen per update, highest priority first;
    * when an event clears, its episode counter resets.
    """

    def __init__(
        self,
        config: PolicyConfig | None = None,
        priority: tuple[Event, ...] = EVENT_PRIORITY,
    ) -> None:
        self.config = config or default_policy_config()
        self.priority = priority
        defaults = default_policy_config().rules
        self._rules: dict[Event, EventRule] = {}
        for event in priority:
            rule = self.config.rules.get(event, defaults[event])
            if not rule.messages:
                raise ValueError(f"Event {event.value} needs at least one message")
            if rule.max_reminders < 1:
                raise ValueError(f"Event {event.value} needs max_reminders >= 1")
            self._rules[event] = rule
        self._episodes: dict[Event, _Episode] = {}
        self._last_any: float | None = None
        self._last_by_event: dict[Event, float] = {}

    def reset(self) -> None:
        """Forget active episodes, but keep cooldown history."""

        self._episodes.clear()

    def update(self, now: float, active_events: tuple[Event, ...] | list[Event] | set[Event]) -> Reminder | None:
        active = set(active_events)

        # Episodes end when their event clears.
        for event in list(self._episodes):
            if event not in active:
                del self._episodes[event]
        for event in active:
            self._episodes.setdefault(event, _Episode())

        if self._last_any is not None:
            if now < self._last_any:
                raise ValueError("Policy timestamps must be non-decreasing")
            if now - self._last_any < self.config.global_cooldown_s:
                return None

        for event in self.priority:
            if event not in active:
                continue
            rule = self._rules[event]
            episode = self._episodes[event]
            last_event = self._last_by_event.get(event)

            if episode.count == 0:
                due = last_event is None or now - last_event >= rule.cooldown_s
            elif episode.count < rule.max_reminders:
                due = (
                    episode.last_at is not None
                    and now - episode.last_at >= rule.repeat_interval_s
                )
            else:
                due = False

            if not due:
                continue

            attempt = episode.count + 1
            text = rule.messages[min(episode.count, len(rule.messages) - 1)]
            episode.count = attempt
            episode.last_at = now
            self._last_any = now
            self._last_by_event[event] = now
            return Reminder(timestamp=now, event=event, text=text, attempt=attempt)

        return None
