from __future__ import annotations

import threading
from types import SimpleNamespace

from dsle.actions import ACTION_SPECS, LOCK_ON, Action
from dsle.runtime.x11 import X11Input

PRESS, RELEASE, BUTTON_PRESS, BUTTON_RELEASE = "press", "release", "button_press", "button_release"
GUARD = ACTION_SPECS[Action.RIGHT_CLICK]
FORWARD = ACTION_SPECS[Action.MOVE_FORWARD]
ROLL = ACTION_SPECS[Action.ROLL_BACKWARD]


def controller() -> tuple[X11Input, list[tuple[str, object]]]:
    events: list[tuple[str, object]] = []
    device = object.__new__(X11Input)
    device.display = ":test"
    device._X = SimpleNamespace(
        KeyPress=PRESS, KeyRelease=RELEASE, ButtonPress=BUTTON_PRESS, ButtonRelease=BUTTON_RELEASE
    )
    device._connection = SimpleNamespace(
        sync=lambda: None, close=lambda: events.append(("close", None))
    )
    device._closed = False
    device._lock = threading.RLock()
    device._held = None
    device._key_event = lambda event, key: events.append((event, key))
    device._button_event = lambda event, button: events.append((event, button))
    return device, events


def test_an_action_is_pressed_and_released_within_one_call_by_default() -> None:
    device, events = controller()
    device.perform(GUARD, 0)
    device.perform(GUARD, 0)
    assert events == [(BUTTON_PRESS, 3), (BUTTON_RELEASE, 3)] * 2


def test_a_kept_action_is_pressed_once_while_it_repeats() -> None:
    device, events = controller()
    for _ in range(4):
        device.perform(GUARD, 0, keep=True)
    assert events == [(BUTTON_PRESS, 3)]
    device.release_held()
    device.release_held()
    assert events == [(BUTTON_PRESS, 3), (BUTTON_RELEASE, 3)]


def test_any_other_input_releases_the_kept_action_first() -> None:
    device, events = controller()
    device.perform(GUARD, 0, keep=True)
    device.perform(FORWARD, 0)
    assert events == [(BUTTON_PRESS, 3), (BUTTON_RELEASE, 3), (PRESS, "w"), (RELEASE, "w")]
    del events[:]
    device.perform(GUARD, 0, keep=True)
    device.perform(LOCK_ON, 0)
    device.perform(GUARD, 0, keep=True)
    assert events == [
        (BUTTON_PRESS, 3),
        (BUTTON_RELEASE, 3),
        (PRESS, "q"),
        (RELEASE, "q"),
        (BUTTON_PRESS, 3),
    ]


def test_the_same_action_without_keep_ends_the_hold() -> None:
    device, events = controller()
    device.perform(GUARD, 0, keep=True)
    device.perform(GUARD, 0)
    assert events == [
        (BUTTON_PRESS, 3),
        (BUTTON_RELEASE, 3),
        (BUTTON_PRESS, 3),
        (BUTTON_RELEASE, 3),
    ]


def test_kept_keys_are_released_in_reverse_order_and_on_close() -> None:
    device, events = controller()
    device.perform(ROLL, 0, keep=True)
    device.close()
    assert events == [
        (PRESS, "s"),
        (PRESS, "space"),
        (RELEASE, "space"),
        (RELEASE, "s"),
        ("close", None),
    ]
