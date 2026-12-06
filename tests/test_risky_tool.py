"""Ризиковий інструмент schedule_firmware_upgrade: валідація, перевірка вікна, виконання."""

import json
from datetime import datetime

import pytest

import inventory as inv
from conftest import WINDOW
from tools import ScheduleUpgradeInput, check_change_window, preview_firmware_upgrade, schedule_firmware_upgrade

ARGS = {"hostname": "odesa-core-sw01", "target_version": "17.12.4", "window_start": WINDOW, "reason": "Застаріла прошивка"}


def preview(**overrides) -> dict:
    return preview_firmware_upgrade({**ARGS, **overrides})


def test_tool_is_marked_risky_and_documented():
    assert "РИЗИКОВА ДІЯ" in schedule_firmware_upgrade.description
    for name, field in ScheduleUpgradeInput.model_fields.items():
        assert field.description, f"{name} без description"


def test_preview_returns_details_for_approval_card(change_log):
    result = preview(hostname="ODESA-CORE-SW01", window_start="2026-12-05T22:00:00")
    assert result["ok"]
    assert result["args"] == ARGS  # параметри нормалізовано
    details = result["details"]
    assert details["maintenance_window"] == "суб 22:00–02:00"
    assert details["expected_downtime"] == "10–15 хв" and details["risk"] == "високий"
    assert inv.load_change_requests() == []  # preview нічого не змінює


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"target_version": "17.15.1"}, "не затверджена"),
        ({"hostname": "kyiv-core-sw02", "window_start": "2026-12-03 01:00"}, "вже встановлено"),
        ({"window_start": "2026-11-28 22:00"}, "уже минув"),
        ({"window_start": "2026-12-04 22:00"}, "не входить у вікно обслуговування"),
        ({"window_start": "2026-12-26 22:00"}, "мораторій"),
    ],
)
def test_preview_rejects_invalid_actions(change_log, overrides, message):
    result = preview(**overrides)
    assert not result["ok"]
    assert message in result["error"]


@pytest.mark.parametrize(
    ("site", "start", "allowed"),
    [
        ("KYIV-DC1", "2026-12-03 03:30", True),   # останній допустимий старт (05:00 - 90 хв)
        ("KYIV-DC1", "2026-12-03 03:31", False),
        ("ODESA-OF1", "2026-12-06 00:30", True),  # вікно суботи триває до 02:00 неділі
    ],
)
def test_change_window_boundaries(site, start, allowed):
    assert (check_change_window(site, datetime.strptime(start, "%Y-%m-%d %H:%M")) is None) is allowed


def test_tool_creates_change_request_and_blocks_duplicates(change_log):
    first = json.loads(schedule_firmware_upgrade.invoke(ARGS))
    assert first["status"] == "scheduled"
    record = first["change_request"]
    assert record["id"] == "CHG-2026-0001"
    assert (record["from_version"], record["to_version"], record["status"]) == ("17.9.4a", "17.12.4", "scheduled")
    assert inv.load_change_requests() == [record]

    second = json.loads(schedule_firmware_upgrade.invoke(ARGS))
    assert second["status"] == "rejected_by_system" and "вже заплановано" in second["error"]
    assert len(inv.load_change_requests()) == 1
