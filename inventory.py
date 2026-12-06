"""Доступ до data/inventory.json (пристрої, IPAM і життєвий цикл обладнання)
та журналу заявок на зміни data/change_requests.json.

Модуль перенесено з ДЗ1. Він не залежить від LangChain, тож доменну логіку
можна тестувати окремо від tools.
"""

import difflib
import ipaddress
import json
import re
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import config

DATA_PATH = Path(__file__).resolve().parent / "data" / "inventory.json"

# за скільки днів до кінця гарантії попереджати
WARRANTY_WARNING_DAYS = 90


@lru_cache(maxsize=1)
def load_inventory() -> dict[str, Any]:
    with DATA_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def get_sites() -> dict[str, dict]:
    return {site["code"]: site for site in load_inventory()["sites"]}


def get_change_freeze() -> dict:
    """Мораторій на планові зміни у форматі {"from": "MM-DD", "to": "MM-DD"}."""
    return load_inventory()["change_freeze"]


def get_device(hostname: str) -> dict | None:
    for device in load_inventory()["devices"]:
        if device["hostname"] == hostname:
            return device
    return None


def similar_hostnames(hostname: str, limit: int = 3) -> list[str]:
    """Підказки для hostname з помилкою (наприклад, 'kyiv-core-sw1')."""
    names = [d["hostname"] for d in load_inventory()["devices"]]
    return difflib.get_close_matches(hostname, names, n=limit, cutoff=0.6)


def find_devices(
    *,
    site: str | None = None,
    device_type: str | None = None,
    role: str | None = None,
    vendor: str | None = None,
    status: str | None = None,
) -> list[dict]:
    """Фільтр None означає будь-яке значення. Vendor шукається як підрядок, тож 'aruba' знайде 'HPE Aruba'."""
    result = []
    for d in load_inventory()["devices"]:
        if site and d["site"] != site:
            continue
        if device_type and d["device_type"] != device_type:
            continue
        if role and d["role"] != role:
            continue
        if vendor and vendor.lower() not in d["vendor"].lower():
            continue
        if status and d["status"] != status:
            continue
        result.append(d)
    return result


def get_neighbors(hostname: str) -> list[dict]:
    """Сусіди за таблицею з'єднань (аналог LLDP/CDP). Кожне з'єднання зберігається один раз."""
    neighbors = []
    for link in load_inventory()["links"]:
        if link["a_host"] == hostname:
            neighbors.append({"local_port": link["a_port"], "remote_host": link["b_host"], "remote_port": link["b_port"]})
        elif link["b_host"] == hostname:
            neighbors.append({"local_port": link["b_port"], "remote_host": link["a_host"], "remote_port": link["a_port"]})
    return neighbors


def get_subnets() -> list[dict]:
    return load_inventory()["subnets"]


def find_subnet_by_cidr(cidr: str) -> dict | None:
    target = ipaddress.ip_network(cidr)
    for subnet in get_subnets():
        if ipaddress.ip_network(subnet["cidr"]) == target:
            return subnet
    return None


def find_subnet_by_site(site: str, purpose: str) -> dict | None:
    for subnet in get_subnets():
        if subnet["site"] == site and subnet["purpose"] == purpose:
            return subnet
    return None


def find_subnet_for_ip(ip: str) -> dict | None:
    address = ipaddress.ip_address(ip)
    for subnet in get_subnets():
        if address in ipaddress.ip_network(subnet["cidr"]):
            return subnet
    return None


def overlapping_subnets(cidr: str) -> list[str]:
    """Підмережі IPAM, що перетинаються з заданою (підказка, коли CIDR не знайдено)."""
    target = ipaddress.ip_network(cidr)
    return [s["cidr"] for s in get_subnets() if ipaddress.ip_network(s["cidr"]).overlaps(target)]


def subnet_usage(subnet: dict, show_free: int = 5) -> dict:
    """Порахувати зайняті й вільні адреси. Зайнятими вважаються шлюз, IP пристроїв (крім списаних), резервування і DHCP-пули."""
    network = ipaddress.ip_network(subnet["cidr"])
    hosts = list(network.hosts())

    allocations: dict[ipaddress.IPv4Address, dict] = {}
    gateway = ipaddress.ip_address(subnet["gateway"])
    allocations[gateway] = {"ip": str(gateway), "owner": subnet.get("gateway_owner", "шлюз"), "kind": "gateway"}

    for device in load_inventory()["devices"]:
        if device["status"] == "decommissioned" or not device.get("mgmt_ip"):
            continue
        ip = ipaddress.ip_address(device["mgmt_ip"])
        if ip in network:
            allocations[ip] = {"ip": str(ip), "owner": device["hostname"], "kind": "device", "status": device["status"]}

    for reservation in subnet.get("reservations", []):
        ip = ipaddress.ip_address(reservation["ip"])
        allocations[ip] = {"ip": str(ip), "owner": reservation["owner"], "kind": "reservation"}

    # діапазони у відповіді не розгортаємо, лише рахуємо
    in_ranges: set[ipaddress.IPv4Address] = set()
    ranges = []
    for rng in subnet.get("reserved_ranges", []):
        start, end = ipaddress.ip_address(rng["start"]), ipaddress.ip_address(rng["end"])
        in_ranges.update(ip for ip in hosts if start <= ip <= end)
        ranges.append({"start": rng["start"], "end": rng["end"], "size": int(end) - int(start) + 1, "purpose": rng["purpose"]})

    free = [ip for ip in hosts if ip not in allocations and ip not in in_ranges]
    total = len(hosts)
    used = total - len(free)
    return {
        "cidr": subnet["cidr"],
        "site": subnet["site"],
        "purpose": subnet["purpose"],
        "vlan": subnet["vlan"],
        "description": subnet["description"],
        "gateway": subnet["gateway"],
        "total_usable": total,
        "used": used,
        "free": len(free),
        "utilization_pct": round(used / total * 100, 1) if total else 0.0,
        "allocations": [allocations[ip] for ip in sorted(allocations)],
        "reserved_ranges": ranges,
        "first_free": [str(ip) for ip in free[:show_free]],
    }


_VERSION_TOKEN_RE = re.compile(r"\d+|[A-Za-z]+")


def _version_key(version: str) -> tuple:
    """'15.2(7)E8' -> 15, 2, 7, 'E', 8. Числа порівнюються як числа, тому 17.12 > 17.9."""
    key = []
    for token in _VERSION_TOKEN_RE.findall(version):
        if token.isdigit():
            key.append((1, int(token), ""))
        else:
            key.append((0, 0, token.lower()))
    return tuple(key)


def compare_versions(current: str, reference: str) -> int:
    """Повертає -1, якщо current старша за reference, 0, якщо однакові, і 1, якщо новіша."""
    a, b = _version_key(current), _version_key(reference)
    return (a > b) - (a < b)


def _optional_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def lifecycle_report(device: dict, as_of: date) -> dict:
    model = load_inventory()["models"][device["model"]]
    actions: list[str] = []

    recommended = model["recommended_firmware"]
    firmware_status = {-1: "outdated", 0: "up_to_date", 1: "newer_than_recommended"}[
        compare_versions(device["firmware"], recommended)
    ]
    if firmware_status == "outdated":
        actions.append(f"Оновити прошивку з {device['firmware']} до {recommended}")

    warranty_until = date.fromisoformat(device["warranty_until"])
    days_left = (warranty_until - as_of).days
    if days_left < 0:
        warranty_status = "expired"
        actions.append(f"Гарантія закінчилася {warranty_until.isoformat()}: продовжити сервісний контракт або запланувати заміну")
    elif days_left <= WARRANTY_WARNING_DAYS:
        warranty_status = "expiring_soon"
        actions.append(f"Гарантія закінчується через {days_left} дн. ({warranty_until.isoformat()}): продовжити контракт")
    else:
        warranty_status = "active"

    end_of_sale = _optional_date(model.get("end_of_sale"))
    end_of_support = _optional_date(model.get("end_of_support"))
    if end_of_support and as_of >= end_of_support:
        support_status = "end_of_support"
        actions.append(f"Модель {device['model']} знята з підтримки вендора з {end_of_support.isoformat()}: терміново замінити пристрій")
    elif end_of_sale and as_of >= end_of_sale:
        support_status = "end_of_sale"
        deadline = f" до {end_of_support.isoformat()} (кінець підтримки)" if end_of_support else ""
        actions.append(f"Модель {device['model']} знята з продажу: запланувати заміну{deadline}")
    else:
        support_status = "supported"

    if support_status == "end_of_support":
        severity = "critical"
    elif actions:
        severity = "attention"
    else:
        severity = "ok"

    return {
        "hostname": device["hostname"],
        "site": device["site"],
        "vendor": device["vendor"],
        "model": device["model"],
        "status": device["status"],
        "firmware": {"current": device["firmware"], "recommended": recommended, "status": firmware_status},
        "warranty": {"until": warranty_until.isoformat(), "status": warranty_status, "days_left": days_left},
        "vendor_support": {
            "end_of_sale": model.get("end_of_sale"),
            "end_of_support": model.get("end_of_support"),
            "status": support_status,
        },
        "severity": severity,
        "actions": actions,
    }


# ── Журнал заявок на зміни (пише ризиковий tool schedule_firmware_upgrade) ──

def load_change_requests() -> list[dict]:
    path = Path(config.CHANGE_REQUESTS_PATH)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _save_change_requests(records: list[dict]) -> None:
    path = Path(config.CHANGE_REQUESTS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def find_scheduled_change(hostname: str) -> dict | None:
    """Заплановане (ще не виконане) оновлення для пристрою, якщо воно є."""
    for record in load_change_requests():
        if record["hostname"] == hostname and record["status"] == "scheduled":
            return record
    return None


def add_change_request(record: dict) -> dict:
    """Додати заявку з номером у форматі CHG-РРРР-NNNN (див. регламент kb-05)."""
    records = load_change_requests()
    year = date.today().year
    numbers = [int(r["id"].rsplit("-", 1)[1]) for r in records if r["id"].startswith(f"CHG-{year}-")]
    saved = {"id": f"CHG-{year}-{max(numbers, default=0) + 1:04d}", **record, "created_at": datetime.now().isoformat(timespec="seconds")}
    records.append(saved)
    _save_change_requests(records)
    return saved


def reset_change_requests() -> None:
    """Очистити журнал заявок (для демо й тестів)."""
    _save_change_requests([])
