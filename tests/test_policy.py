from __future__ import annotations

import pytest

from posturebuddy.models import (
    EVENT_PRIORITY,
    Event,
    EventRule,
    PolicyConfig,
    default_policy_config,
)
from posturebuddy.policy import ReminderPolicy


def custom_policy(
    *,
    cooldown_s: float = 20.0,
    repeat_interval_s: float = 25.0,
    max_reminders: int = 3,
    global_cooldown_s: float = 0.0,
) -> ReminderPolicy:
    rule = EventRule(
        messages=("a", "b", "c"),
        cooldown_s=cooldown_s,
        repeat_interval_s=repeat_interval_s,
        max_reminders=max_reminders,
    )
    config = PolicyConfig(
        global_cooldown_s=global_cooldown_s,
        rules={Event.HEAD_TILT: rule},
    )
    return ReminderPolicy(config)


def test_first_reminder_repeat_and_max_count():
    policy = custom_policy(cooldown_s=0.0, repeat_interval_s=5.0, max_reminders=2)
    first = policy.update(0.0, {Event.HEAD_TILT})
    assert first is not None and first.attempt == 1 and first.text == "a"
    assert policy.update(4.9, {Event.HEAD_TILT}) is None
    second = policy.update(5.0, {Event.HEAD_TILT})
    assert second is not None and second.attempt == 2 and second.text == "b"
    assert policy.update(10.0, {Event.HEAD_TILT}) is None
    assert policy.update(20.0, {Event.HEAD_TILT}) is None


def test_episode_counter_resets_when_event_clears():
    policy = custom_policy(cooldown_s=0.0, repeat_interval_s=5.0, max_reminders=3)
    assert policy.update(0.0, {Event.HEAD_TILT}).attempt == 1
    assert policy.update(1.0, set()) is None
    again = policy.update(2.0, {Event.HEAD_TILT})
    assert again is not None and again.attempt == 1 and again.text == "a"


def test_event_cooldown_across_episodes():
    policy = custom_policy(cooldown_s=10.0, repeat_interval_s=5.0, max_reminders=3)
    assert policy.update(0.0, {Event.HEAD_TILT}).attempt == 1
    assert policy.update(1.0, set()) is None
    assert policy.update(5.0, {Event.HEAD_TILT}) is None
    assert policy.update(9.99, {Event.HEAD_TILT}) is None
    again = policy.update(10.0, {Event.HEAD_TILT})
    assert again is not None and again.attempt == 1


def test_global_cooldown_and_priority():
    config = PolicyConfig(
        global_cooldown_s=12.0,
        rules={
            Event.TOO_CLOSE: EventRule(messages=("left",), cooldown_s=0.0, repeat_interval_s=5.0),
            Event.SIDE_VIEW: EventRule(messages=("side",), cooldown_s=0.0, repeat_interval_s=5.0),
            Event.HEAD_TILT: EventRule(messages=("tilt",), cooldown_s=0.0, repeat_interval_s=5.0),
        },
    )
    policy = ReminderPolicy(config)
    first = policy.update(0.0, {Event.HEAD_TILT, Event.SIDE_VIEW})
    assert first is not None and first.event == Event.SIDE_VIEW
    # Global cooldown blocks any reminder for 12 seconds.
    assert policy.update(11.9, {Event.TOO_CLOSE}) is None
    second = policy.update(12.0, {Event.TOO_CLOSE})
    assert second is not None and second.event == Event.TOO_CLOSE


def test_timestamps_must_be_non_decreasing():
    policy = custom_policy(cooldown_s=0.0, repeat_interval_s=5.0)
    assert policy.update(1.0, {Event.HEAD_TILT}) is not None
    with pytest.raises(ValueError):
        policy.update(0.5, {Event.HEAD_TILT})


def test_default_messages_are_complete_and_friendly():
    config = default_policy_config()
    too_close = config.rules[Event.TOO_CLOSE].messages
    assert too_close == ("宝贝，坐远一点看。",)
    assert all(message and len(message) >= 6 for message in too_close)
    assert all(not message.startswith("请") for message in too_close)
    # 转头/侧身、歪头/偏头共用同一条简短提示语。
    for event in (Event.SIDE_VIEW, Event.HEAD_TILT):
        assert config.rules[event].messages == ("宝贝：眼睛正过来看。",)


def test_default_side_and_tilt_repeat_the_same_phrase():
    policy = ReminderPolicy(
        PolicyConfig(
            global_cooldown_s=0.0,
            rules=default_policy_config().rules,
        )
    )
    first = policy.update(0.0, {Event.SIDE_VIEW})
    second = policy.update(25.0, {Event.SIDE_VIEW})
    assert first is not None and first.text == "宝贝：眼睛正过来看。"
    assert second is not None and second.text == "宝贝：眼睛正过来看。"


def test_invalid_rule_configuration_rejected():
    with pytest.raises(ValueError):
        ReminderPolicy(
            PolicyConfig(
                rules={Event.HEAD_TILT: EventRule(messages=(), cooldown_s=0.0)}
            )
        )
    with pytest.raises(ValueError):
        ReminderPolicy(
            PolicyConfig(
                rules={
                    Event.HEAD_TILT: EventRule(
                        messages=("x",), cooldown_s=0.0, max_reminders=0
                    )
                }
            )
        )
