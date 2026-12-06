"""Інструменти агента з Pydantic-схемами параметрів.

Чотири інструменти для роботи з інвентаризацією перенесено з ДЗ1 (ReAct-агент):
search_devices, get_device_details, get_subnet_usage, check_lifecycle.
Новий інструмент schedule_firmware_upgrade — ризикова дія: він ставить
оновлення прошивки в розклад, і в зазначене вікно пристрій перезавантажиться.
Агент викликає його лише після підтвердження людини (див. hitl.py).

    python tools.py   # приклади успішних і відхилених викликів
"""

import ipaddress
import json
import re
from datetime import date, datetime, timedelta
from typing import Any, Literal, get_args

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

import inventory as inv

DeviceType = Literal["router", "switch", "firewall", "ap"]
Role = Literal["edge", "perimeter", "core", "access", "wireless"]
Status = Literal["active", "planned", "maintenance", "decommissioned"]
Purpose = Literal["management", "servers", "users"]

# синоніми, які може написати LLM або користувач
DEVICE_TYPE_ALIASES = {
    "роутер": "router", "маршрутизатор": "router", "routers": "router",
    "комутатор": "switch", "світч": "switch", "свіч": "switch", "switches": "switch",
    "фаєрвол": "firewall", "файрвол": "firewall", "міжмережевий екран": "firewall", "firewalls": "firewall",
    "точка доступу": "ap", "access point": "ap", "access_point": "ap", "wifi": "ap", "wi-fi": "ap", "aps": "ap",
}
ROLE_ALIASES = {"ядро": "core", "доступ": "access", "периметр": "perimeter", "граничний": "edge", "wifi": "wireless"}
STATUS_ALIASES = {"активний": "active", "запланований": "planned", "обслуговування": "maintenance", "списаний": "decommissioned"}
PURPOSE_ALIASES = {"mgmt": "management", "oob": "management", "керування": "management", "сервери": "servers", "користувачі": "users"}

# латиниця, цифри й дефіс (не на початку і не в кінці), до 63 символів
HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
# код майданчика у форматі МІСТО-ТИП<номер>, напр. KYIV-DC1
SITE_CODE_RE = re.compile(r"^[A-Z]{3,12}-[A-Z]{2}\d{1,2}$")
VENDOR_RE = re.compile(r"^[\w .&-]{2,40}$")

MAX_LIFECYCLE_HOSTS = 20


def normalize_choice(value: Any, allowed_type: Any, aliases: dict[str, str], label: str) -> str | None:
    """Звести значення до канонічного з Literal, враховуючи регістр і синоніми."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} має бути рядком, отримано {type(value).__name__}")
    key = value.strip().lower()
    key = aliases.get(key, key)
    allowed = get_args(allowed_type)
    if key not in allowed:
        raise ValueError(f"Невідоме значення {label} '{value}'. Допустимі: {', '.join(allowed)}")
    return key


def normalize_hostname(value: str) -> str:
    """Перевірити hostname за RFC 1123 і звести до короткого імені в нижньому регістрі."""
    candidate = value.strip().lower()
    if not candidate:
        raise ValueError("Hostname не може бути порожнім")
    try:
        ipaddress.ip_address(candidate)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"'{value}' — це IP-адреса, а не hostname. "
            "Вкажіть ім'я пристрою (напр. 'kyiv-core-sw01') або знайдіть його через search_devices"
        )
    labels = candidate.split(".")
    if len(candidate) > 253 or not all(HOSTNAME_LABEL_RE.match(label) for label in labels):
        raise ValueError(
            f"Некоректний hostname '{value}': дозволені лише латинські літери, цифри та дефіс "
            "(RFC 1123), без пробілів, не на початку чи в кінці. Приклад: 'kyiv-core-sw01'"
        )
    # в інвентаризації короткі імена, тож з FQDN лишаємо першу мітку
    return labels[0]


def normalize_site(value: str) -> str:
    """Перевірити формат коду майданчика і звести до верхнього регістру."""
    candidate = value.strip().upper()
    if not SITE_CODE_RE.match(candidate):
        raise ValueError(
            f"Некоректний код майданчика '{value}'. Формат: МІСТО-ТИПномер латиницею, "
            "напр. 'KYIV-DC1', 'LVIV-DC1', 'ODESA-OF1'"
        )
    return candidate


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in ("", "null", "none"))


def _dump(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


def _known_sites() -> list[dict]:
    return [{"code": code, "name": site["name"]} for code, site in inv.get_sites().items()]


class ToolInput(BaseModel):
    """Базова схема, яка обрізає пробіли в рядках і забороняє невідомі параметри."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def prepare_input(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        unknown = sorted(set(data) - set(cls.model_fields))
        if unknown:
            raise ValueError(f"Невідомі параметри: {', '.join(unknown)}. Допустимі: {', '.join(cls.model_fields)}")
        # gpt-oss часто передає "" або "null" у необов'язкові параметри замість того,
        # щоб їх пропустити. Для таких полів це означає значення за замовчуванням.
        return {
            name: value
            for name, value in data.items()
            if cls.model_fields[name].is_required() or not _is_blank(value)
        }


class SearchDevicesInput(ToolInput):
    """Фільтри пошуку пристроїв. Усі необов'язкові, без фільтрів повертається весь перелік."""

    site: str | None = Field(
        default=None,
        description="Код майданчика латиницею, напр. 'KYIV-DC1' (ЦОД Київ), 'LVIV-DC1' (ЦОД Львів), 'ODESA-OF1' (офіс Одеса)",
    )
    device_type: DeviceType | None = Field(
        default=None,
        description="Тип пристрою: 'router', 'switch', 'firewall' або 'ap' (точка доступу Wi-Fi)",
    )
    role: Role | None = Field(
        default=None,
        description="Роль у мережі: 'edge' (вихід в інтернет), 'perimeter' (захист периметра), "
        "'core' (ядро), 'access' (рівень доступу), 'wireless' (Wi-Fi)",
    )
    vendor: str | None = Field(
        default=None,
        description="Вендор або частина назви без урахування регістру, напр. 'Cisco', 'Juniper', 'Aruba'",
    )
    status: Status | None = Field(
        default=None,
        description="Статус: 'active' (в роботі), 'planned' (заплановано), 'maintenance' (на обслуговуванні), 'decommissioned' (списано)",
    )
    limit: int = Field(default=20, description="Максимальна кількість записів у відповіді (1–50)")

    @field_validator("site")
    @classmethod
    def check_site(cls, v: str | None) -> str | None:
        return normalize_site(v) if v is not None else None

    @field_validator("device_type", mode="before")
    @classmethod
    def check_device_type(cls, v: Any) -> str | None:
        return normalize_choice(v, DeviceType, DEVICE_TYPE_ALIASES, "типу пристрою")

    @field_validator("role", mode="before")
    @classmethod
    def check_role(cls, v: Any) -> str | None:
        return normalize_choice(v, Role, ROLE_ALIASES, "ролі")

    @field_validator("status", mode="before")
    @classmethod
    def check_status(cls, v: Any) -> str | None:
        return normalize_choice(v, Status, STATUS_ALIASES, "статусу")

    @field_validator("vendor")
    @classmethod
    def check_vendor(cls, v: str | None) -> str | None:
        if v is not None and not VENDOR_RE.match(v):
            raise ValueError(f"Некоректна назва вендора '{v}': 2–40 символів (літери, цифри, пробіл, дефіс)")
        return v

    @field_validator("limit")
    @classmethod
    def check_limit(cls, v: int) -> int:
        if not 1 <= v <= 50:
            raise ValueError(f"limit має бути від 1 до 50, отримано {v}")
        return v


@tool(args_schema=SearchDevicesInput)
def search_devices(
    site: str | None = None,
    device_type: str | None = None,
    role: str | None = None,
    vendor: str | None = None,
    status: str | None = None,
    limit: int = 20,
) -> str:
    """Знайти мережеві пристрої в інвентаризації за фільтрами.

    Використовуйте, коли потрібен СПИСОК пристроїв: усі комутатори майданчика,
    обладнання певного вендора, пристрої на обслуговуванні тощо, або коли
    hostname невідомий і його треба знайти. Повертає короткі записи:
    hostname, тип, роль, вендор, модель, майданчик, статус, IP керування.
    Повну картку одного пристрою дає get_device_details, а актуальність
    прошивки й гарантії — check_lifecycle.

    Приклади:
      - «Які комутатори у Львові?» → site="LVIV-DC1", device_type="switch"
      - «Усе обладнання Fortinet» → vendor="Fortinet"
      - «Core-комутатор в Одесі» → site="ODESA-OF1", device_type="switch", role="core"
      - «Що зараз на обслуговуванні?» → status="maintenance"
    """
    if site and site not in inv.get_sites():
        return _dump({
            "count": 0,
            "devices": [],
            "error": f"Майданчик '{site}' відсутній в інвентаризації",
            "known_sites": _known_sites(),
        })

    found = inv.find_devices(site=site, device_type=device_type, role=role, vendor=vendor, status=status)
    brief_fields = ("hostname", "device_type", "role", "vendor", "model", "site", "status", "mgmt_ip")
    result: dict[str, Any] = {
        "count": len(found),
        "devices": [{k: d[k] for k in brief_fields} for d in found[:limit]],
    }
    if len(found) > limit:
        result["truncated"] = f"Показано {limit} з {len(found)}; збільшіть limit або уточніть фільтри"
    if not found:
        result["note"] = "За цими фільтрами пристроїв не знайдено. Спробуйте послабити фільтри."
    return _dump(result)


class DeviceDetailsInput(ToolInput):
    """Параметри запиту картки пристрою."""

    hostname: str = Field(
        description="Hostname пристрою, напр. 'kyiv-core-sw01'. FQDN теж приймається (домен буде відкинуто)",
    )

    @field_validator("hostname")
    @classmethod
    def check_hostname(cls, v: str) -> str:
        return normalize_hostname(v)


@tool(args_schema=DeviceDetailsInput)
def get_device_details(hostname: str) -> str:
    """Отримати повну картку мережевого пристрою за hostname.

    Використовуйте, коли hostname відомий і потрібні деталі: модель, серійний
    номер, стійка, IP-адреса керування та її підмережа, поточна версія
    прошивки, дата встановлення, термін гарантії, примітки та сусіди
    по портах (до чого підключений пристрій).
    Якщо hostname невідомий — спершу знайдіть його через search_devices.
    Щоб оцінити, чи прошивка актуальна і чи діє підтримка, — check_lifecycle.

    Приклади:
      - «Яка IP-адреса керування у kyiv-core-sw01?» → hostname="kyiv-core-sw01"
      - «До чого підключена точка доступу odesa-ap02?» → hostname="odesa-ap02"
    """
    device = inv.get_device(hostname)
    if device is None:
        return _dump({
            "error": f"Пристрій '{hostname}' не знайдено в інвентаризації",
            "similar_hostnames": inv.similar_hostnames(hostname),
            "hint": "Перевірте написання або знайдіть пристрій через search_devices",
        })

    subnet = inv.find_subnet_for_ip(device["mgmt_ip"]) if device.get("mgmt_ip") else None
    card = {
        **device,
        "site_name": inv.get_sites()[device["site"]]["name"],
        "mgmt_subnet": subnet["cidr"] if subnet else None,
        "neighbors": inv.get_neighbors(hostname),
    }
    return _dump(card)


class SubnetUsageInput(ToolInput):
    """Параметри запиту до IPAM. Задається або підмережа (cidr), або майданчик із призначенням."""

    cidr: str | None = Field(
        default=None,
        description="IPv4-підмережа у форматі CIDR з адресою мережі, напр. '10.30.0.0/27'. Вкажіть АБО cidr, АБО site",
    )
    site: str | None = Field(
        default=None,
        description="Код майданчика, напр. 'ODESA-OF1', щоб знайти його підмережу за призначенням (purpose), якщо CIDR невідомий",
    )
    purpose: Purpose = Field(
        default="management",
        description="Призначення підмережі при пошуку за site: 'management' (мережа керування обладнанням), 'servers' або 'users'",
    )
    show_free: int = Field(default=5, description="Скільки перших вільних IP-адрес показати (0–50)")

    @field_validator("cidr")
    @classmethod
    def check_cidr(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if "/" not in v:
            raise ValueError(f"Вкажіть префікс підмережі: '{v}' → напр. '{v}/24'")
        try:
            network = ipaddress.ip_network(v, strict=False)
        except ValueError:
            raise ValueError(f"'{v}' не є коректною IP-мережею (кожен октет 0–255, префікс /0–/32)") from None
        if network.version != 4:
            raise ValueError("Підтримуються лише IPv4-підмережі")
        if str(network) != v:
            raise ValueError(f"'{v}' — адреса хоста, а не мережі. Адреса мережі: '{network}'")
        if not 16 <= network.prefixlen <= 30:
            raise ValueError(f"Префікс /{network.prefixlen} поза допустимим діапазоном /16–/30")
        if not network.is_private:
            raise ValueError(f"{v} не є приватною мережею: IPAM містить лише адреси RFC 1918")
        return v

    @field_validator("site")
    @classmethod
    def check_site(cls, v: str | None) -> str | None:
        return normalize_site(v) if v is not None else None

    @field_validator("purpose", mode="before")
    @classmethod
    def check_purpose(cls, v: Any) -> str:
        return normalize_choice(v, Purpose, PURPOSE_ALIASES, "призначення підмережі")

    @field_validator("show_free")
    @classmethod
    def check_show_free(cls, v: int) -> int:
        if not 0 <= v <= 50:
            raise ValueError(f"show_free має бути від 0 до 50, отримано {v}")
        return v

    @model_validator(mode="after")
    def require_cidr_or_site(self) -> "SubnetUsageInput":
        if self.cidr is None and self.site is None:
            raise ValueError("Вкажіть cidr (напр. '10.30.0.0/27') або site (напр. 'ODESA-OF1')")
        return self


@tool(args_schema=SubnetUsageInput)
def get_subnet_usage(
    cidr: str | None = None,
    site: str | None = None,
    purpose: str = "management",
    show_free: int = 5,
) -> str:
    """Показати використання IP-адрес у підмережі (IPAM) і знайти вільні адреси.

    Використовуйте, коли потрібно: знайти вільну IP-адресу для нового пристрою,
    дізнатися заповненість підмережі, хто займає адреси, VLAN чи шлюз.
    Підмережу можна задати двома способами:
      - cidr="10.30.0.0/27" — якщо CIDR відомий;
      - site="ODESA-OF1", purpose="management" — якщо відомий лише майданчик.
    Повертає VLAN, шлюз, кількість зайнятих і вільних адрес, перелік зайнятих
    адрес з власниками, зарезервовані діапазони (DHCP-пули) та перші вільні IP.

    Приклади:
      - «Знайди вільну IP у мережі керування Одеси» → site="ODESA-OF1", purpose="management"
      - «Наскільки заповнена 10.10.10.0/24?» → cidr="10.10.10.0/24"
    """
    sites = inv.get_sites()
    if cidr:
        subnet = inv.find_subnet_by_cidr(cidr)
        if subnet is None:
            return _dump({
                "error": f"Підмережа {cidr} відсутня в IPAM",
                "overlapping_subnets": inv.overlapping_subnets(cidr),
                "known_subnets": [{"cidr": s["cidr"], "site": s["site"], "purpose": s["purpose"]} for s in inv.get_subnets()],
            })
    else:
        if site not in sites:
            return _dump({"error": f"Майданчик '{site}' відсутній в інвентаризації", "known_sites": _known_sites()})
        subnet = inv.find_subnet_by_site(site, purpose)
        if subnet is None:
            return _dump({
                "error": f"На майданчику {site} немає підмережі з призначенням '{purpose}'",
                "available_subnets": [
                    {"cidr": s["cidr"], "purpose": s["purpose"]} for s in inv.get_subnets() if s["site"] == site
                ],
            })
    return _dump(inv.subnet_usage(subnet, show_free=show_free))


class CheckLifecycleInput(ToolInput):
    """Параметри перевірки життєвого циклу пристроїв."""

    hostnames: list[str] = Field(
        description=f"Список hostname для перевірки (1–{MAX_LIFECYCLE_HOSTS}), напр. ['odesa-core-sw01', 'lviv-acc-sw01']",
    )
    as_of: date | None = Field(
        default=None,
        description="Дата, на яку виконується перевірка, у форматі YYYY-MM-DD. Якщо не вказано — сьогодні",
    )

    @field_validator("hostnames", mode="before")
    @classmethod
    def split_string(cls, v: Any) -> Any:
        # LLM інколи передає рядок "sw01, sw02" замість списку
        if isinstance(v, str):
            return [part for part in re.split(r"[,;\s]+", v) if part]
        return v

    @field_validator("hostnames")
    @classmethod
    def check_hostnames(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("Список hostnames не може бути порожнім")
        if len(v) > MAX_LIFECYCLE_HOSTS:
            raise ValueError(f"За один виклик можна перевірити не більше {MAX_LIFECYCLE_HOSTS} пристроїв, передано {len(v)}")
        return list(dict.fromkeys(normalize_hostname(h) for h in v))

    @field_validator("as_of", mode="before")
    @classmethod
    def parse_date(cls, v: Any) -> Any:
        if v is None or isinstance(v, date):
            return v
        text = str(v).strip()
        if text.lower() in ("", "today", "сьогодні"):
            return None
        try:
            return date.fromisoformat(text)
        except ValueError:
            raise ValueError(f"Некоректна дата '{v}'. Використовуйте формат YYYY-MM-DD, напр. '2026-11-21'") from None

    @field_validator("as_of")
    @classmethod
    def check_date_range(cls, v: date | None) -> date | None:
        if v is not None and not date(2015, 1, 1) <= v <= date(2035, 12, 31):
            raise ValueError(f"Дата {v.isoformat()} поза допустимим діапазоном 2015-01-01 … 2035-12-31")
        return v


@tool(args_schema=CheckLifecycleInput)
def check_lifecycle(hostnames: list[str], as_of: date | None = None) -> str:
    """Перевірити життєвий цикл пристроїв: прошивку, гарантію та підтримку вендора.

    Використовуйте, коли питають, чи актуальна прошивка, чи діє гарантія,
    чи не знята модель з продажу/підтримки (End-of-Sale / End-of-Support),
    що потрібно оновити або замінити. Для кожного пристрою повертає:
      - firmware: поточна та рекомендована версія, статус (up_to_date / outdated);
      - warranty: дата закінчення, статус (active / expiring_soon / expired), днів залишилось;
      - vendor_support: статус (supported / end_of_sale / end_of_support);
      - severity (ok / attention / critical) і перелік рекомендованих дій.
    Можна перевірити кілька пристроїв за один виклик — передайте всі hostname
    списком. Hostname беріть із search_devices.

    Приклади:
      - «Чи актуальна прошивка на odesa-core-sw01?» → hostnames=["odesa-core-sw01"]
      - «У яких комутаторів Львова прострочена гарантія?» → спершу search_devices(site="LVIV-DC1",
        device_type="switch"), потім hostnames=[усі знайдені hostname]
    """
    as_of = as_of or date.today()
    reports, not_found = [], []
    for hostname in hostnames:
        device = inv.get_device(hostname)
        if device is None:
            not_found.append({"hostname": hostname, "similar_hostnames": inv.similar_hostnames(hostname)})
            continue
        reports.append(inv.lifecycle_report(device, as_of))

    summary = {"checked": len(reports)}
    for level in ("ok", "attention", "critical"):
        summary[level] = sum(1 for r in reports if r["severity"] == level)

    result: dict[str, Any] = {"as_of": as_of.isoformat(), "summary": summary, "devices": reports}
    if not_found:
        result["not_found"] = not_found
    return _dump(result)


# ── Ризиковий інструмент: оновлення прошивки ─────────────────────

WINDOW_FORMAT = "%Y-%m-%d %H:%M"
# наскільки далеко наперед можна планувати роботи
MAX_SCHEDULE_DAYS = 90
VERSION_RE = re.compile(r"^[\w.()+-]{1,40}$")
WEEKDAYS_UK = ("понеділок", "вівторок", "середа", "четвер", "пʼятниця", "субота", "неділя")

# оцінка ризику й простою для картки підтвердження (HITL)
RISK_BY_ROLE = {"core": "високий", "edge": "високий", "perimeter": "високий", "access": "середній", "wireless": "низький"}
DOWNTIME_BY_TYPE = {"router": "15–20 хв", "firewall": "10–15 хв", "switch": "10–15 хв", "ap": "3–5 хв"}
UPGRADABLE_STATUSES = ("active", "maintenance")
# роботу починають не пізніше ніж за 90 хв до кінця вікна (регламент kb-01)
ROLLBACK_RESERVE = timedelta(minutes=90)


def now() -> datetime:
    """Поточний час. Окрема функція, щоб тести могли його підмінити."""
    return datetime.now().replace(second=0, microsecond=0)


def parse_window(value: Any) -> datetime:
    """Розібрати час початку робіт: 'YYYY-MM-DD HH:MM' або ISO 8601 ('2026-12-05T22:00:00')."""
    if isinstance(value, datetime):
        return value.replace(second=0, microsecond=0, tzinfo=None)
    text = str(value).strip().replace("T", " ")
    for fmt in (WINDOW_FORMAT, "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"Некоректний час '{value}'. Формат: 'YYYY-MM-DD HH:MM', напр. '2026-12-05 22:00'")


def _hhmm(text: str) -> timedelta:
    hours, minutes = map(int, text.split(":"))
    return timedelta(hours=hours, minutes=minutes)


def window_text(window: dict) -> str:
    days = ", ".join(WEEKDAYS_UK[d][:3] for d in window["weekdays"])
    return f"{days} {window['start']}–{window['end']}"


def check_change_window(site_code: str, start: datetime) -> str | None:
    """Перевірити час робіт за розкладом системи автоматизації (машиночитана копія kb-01 і kb-02).

    Повертає текст помилки або None, якщо час дозволений. Саме правило в помилці
    не розкриваємо: агент має знайти його в базі знань, як це зробив би інженер.
    """
    freeze = inv.get_change_freeze()
    month_day = start.strftime("%m-%d")
    in_freeze = (
        freeze["from"] <= month_day <= freeze["to"]
        if freeze["from"] <= freeze["to"]
        else month_day >= freeze["from"] or month_day <= freeze["to"]
    )
    if in_freeze:
        return (f"Дата {start.date().isoformat()} припадає на мораторій на планові зміни. "
                "Перевірте регламент мораторію в базі знань (search_knowledge) і оберіть дозволену дату")

    window = inv.get_sites()[site_code]["maintenance_window"]
    opens_at, closes_at = _hhmm(window["start"]), _hhmm(window["end"])
    duration = closes_at - opens_at if closes_at > opens_at else closes_at + timedelta(days=1) - opens_at
    # вікно могло відкритися в цей же день або напередодні (якщо переходить через північ)
    for day in (start.date(), start.date() - timedelta(days=1)):
        if day.weekday() not in window["weekdays"]:
            continue
        opened = datetime.combine(day, datetime.min.time()) + opens_at
        if opened <= start <= opened + duration - ROLLBACK_RESERVE:
            return None
    return (f"Час {start.strftime(WINDOW_FORMAT)} ({WEEKDAYS_UK[start.weekday()]}) не входить у вікно обслуговування "
            f"майданчика {site_code} або залишає менше 90 хв до його кінця. Знайдіть дозволені дні й години "
            "в регламенті вікон обслуговування (search_knowledge) і виправте window_start")


class ScheduleUpgradeInput(ToolInput):
    """Параметри планового оновлення прошивки."""

    hostname: str = Field(description="Hostname пристрою, напр. 'odesa-core-sw01'")
    target_version: str = Field(
        description="Цільова версія прошивки. Має збігатися з рекомендованою для моделі (поле firmware.recommended у check_lifecycle)",
    )
    window_start: datetime = Field(
        description="Початок робіт за київським часом у форматі 'YYYY-MM-DD HH:MM', напр. '2026-12-05 22:00'. "
        "Має бути в майбутньому і в межах вікна обслуговування за регламентом",
    )
    reason: str = Field(description="Коротке обґрунтування зміни (5–300 символів), напр. 'Прошивка застаріла, оновлення до рекомендованої'")

    @field_validator("hostname")
    @classmethod
    def check_hostname(cls, v: str) -> str:
        return normalize_hostname(v)

    @field_validator("target_version")
    @classmethod
    def check_version(cls, v: str) -> str:
        if not VERSION_RE.match(v):
            raise ValueError(f"Некоректна версія прошивки '{v}': 1–40 символів без пробілів, напр. '17.12.4'")
        return v

    @field_validator("window_start", mode="before")
    @classmethod
    def parse_window_start(cls, v: Any) -> datetime:
        return parse_window(v)

    @field_validator("window_start")
    @classmethod
    def check_window_range(cls, v: datetime) -> datetime:
        current = now()
        if v <= current:
            raise ValueError(f"Час {v.strftime(WINDOW_FORMAT)} уже минув (зараз {current.strftime(WINDOW_FORMAT)})")
        if v > current + timedelta(days=MAX_SCHEDULE_DAYS):
            raise ValueError(f"Роботи можна планувати не більше ніж на {MAX_SCHEDULE_DAYS} днів наперед")
        return v

    @field_validator("reason")
    @classmethod
    def check_reason(cls, v: str) -> str:
        if not 5 <= len(v) <= 300:
            raise ValueError(f"Обґрунтування має містити 5–300 символів, отримано {len(v)}")
        return v


def preview_firmware_upgrade(args: dict) -> dict:
    """Перевірити параметри оновлення і зібрати деталі для картки підтвердження.

    Нічого не змінює. Повертає {"ok": True, "args": ..., "details": ...}
    або {"ok": False, "error": ...}. Викликається до interrupt(), щоб людина
    не отримувала на підтвердження завідомо некоректну дію.
    """
    try:
        params = ScheduleUpgradeInput.model_validate(args)
    except ValidationError as e:
        messages = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
        return {"ok": False, "error": f"Некоректні параметри: {messages}"}

    device = inv.get_device(params.hostname)
    if device is None:
        similar = ", ".join(inv.similar_hostnames(params.hostname)) or "немає"
        return {"ok": False, "error": f"Пристрій '{params.hostname}' не знайдено в інвентаризації. Схожі: {similar}"}
    if device["status"] not in UPGRADABLE_STATUSES:
        return {"ok": False, "error": f"Пристрій {params.hostname} має статус '{device['status']}', оновлювати можна лише active або maintenance"}

    recommended = inv.load_inventory()["models"][device["model"]]["recommended_firmware"]
    if params.target_version != recommended:
        return {
            "ok": False,
            "error": f"Версія {params.target_version} не затверджена для моделі {device['model']}. "
            f"Затверджена (рекомендована) версія: {recommended}",
        }
    if device["firmware"] == recommended:
        return {"ok": False, "error": f"На {params.hostname} вже встановлено версію {recommended}, оновлення не потрібне"}

    scheduled = inv.find_scheduled_change(params.hostname)
    if scheduled:
        return {
            "ok": False,
            "error": f"Для {params.hostname} вже заплановано оновлення {scheduled['id']} на {scheduled['window_start']}",
        }

    window = params.window_start
    window_error = check_change_window(device["site"], window)
    if window_error:
        return {"ok": False, "error": window_error}

    site = inv.get_sites()[device["site"]]
    details = {
        "hostname": device["hostname"],
        "site": device["site"],
        "site_name": site["name"],
        "vendor": device["vendor"],
        "model": device["model"],
        "role": device["role"],
        "mgmt_ip": device["mgmt_ip"],
        "status": device["status"],
        "current_version": device["firmware"],
        "target_version": params.target_version,
        "window_start": window.strftime(WINDOW_FORMAT),
        "weekday": WEEKDAYS_UK[window.weekday()],
        "maintenance_window": window_text(site["maintenance_window"]),
        "expected_downtime": DOWNTIME_BY_TYPE.get(device["device_type"], "невідомо"),
        "risk": RISK_BY_ROLE.get(device["role"], "середній"),
        "impacted_neighbors": [n["remote_host"] for n in inv.get_neighbors(device["hostname"])],
        "reason": params.reason,
    }
    normalized = {
        "hostname": params.hostname,
        "target_version": params.target_version,
        "window_start": window.strftime(WINDOW_FORMAT),
        "reason": params.reason,
    }
    return {"ok": True, "args": normalized, "details": details}


@tool(args_schema=ScheduleUpgradeInput)
def schedule_firmware_upgrade(hostname: str, target_version: str, window_start: datetime, reason: str) -> str:
    """Запланувати оновлення прошивки пристрою (РИЗИКОВА ДІЯ, потребує підтвердження людини).

    Створює заявку на зміну (CHG-РРРР-NNNN) і ставить завдання в систему
    автоматизації: у вказаний час пристрій буде перепрошито й перезавантажено,
    тобто він і все, що підключено через нього, тимчасово стане недоступним.
    Викликайте лише тоді, коли користувач прямо просить запланувати оновлення
    і вже відомі цільова версія (рекомендована з check_lifecycle) та вікно
    обслуговування (з бази знань через search_knowledge).
    Не викликайте для перевірки прошивки — для цього є check_lifecycle.

    Приклади:
      - «Заплануй оновлення odesa-core-sw01 на суботу» → hostname="odesa-core-sw01",
        target_version="17.12.4", window_start="2026-12-05 22:00", reason="Прошивка застаріла"
    """
    check = preview_firmware_upgrade({
        "hostname": hostname,
        "target_version": target_version,
        "window_start": window_start,
        "reason": reason,
    })
    if not check["ok"]:
        return _dump({"status": "rejected_by_system", "error": check["error"]})

    details = check["details"]
    record = inv.add_change_request({
        "type": "firmware_upgrade",
        "hostname": details["hostname"],
        "site": details["site"],
        "model": details["model"],
        "from_version": details["current_version"],
        "to_version": details["target_version"],
        "window_start": details["window_start"],
        "reason": details["reason"],
        "status": "scheduled",
    })
    return _dump({
        "status": "scheduled",
        "change_request": record,
        "message": f"Оновлення {details['hostname']} з {details['current_version']} до {details['target_version']} "
        f"заплановано на {details['window_start']} ({details['weekday']}), заявка {record['id']}",
    })


# інструменти для читання даних (безпечні)
DATA_TOOLS = [search_devices, get_device_details, get_subnet_usage, check_lifecycle]


if __name__ == "__main__":
    print("Успішні виклики")
    ok_calls = [
        (search_devices, {"site": "lviv-dc1", "device_type": "Комутатор"}),
        (get_device_details, {"hostname": "KYIV-CORE-SW01.corp.local"}),
        (get_subnet_usage, {"site": "ODESA-OF1", "purpose": "mgmt", "show_free": 3}),
        (check_lifecycle, {"hostnames": "odesa-core-sw01, odesa-fw01"}),
    ]
    for t, args in ok_calls:
        print(f"\n{t.name}({args})\n{t.invoke(args)[:500]}")

    print("\nПеревірка ризикової дії без виконання (preview)")
    window = (now() + timedelta(days=4)).replace(hour=22, minute=0).strftime(WINDOW_FORMAT)
    previews = [
        {"hostname": "odesa-core-sw01", "target_version": "17.12.4", "window_start": window, "reason": "Застаріла прошивка"},
        {"hostname": "odesa-core-sw01", "target_version": "17.15.1", "window_start": window, "reason": "Застаріла прошивка"},
        {"hostname": "kyiv-core-sw02", "target_version": "17.12.4", "window_start": window, "reason": "Застаріла прошивка"},
        {"hostname": "odesa-core-sw01", "target_version": "17.12.4", "window_start": "2020-01-01 01:00", "reason": "Застаріла прошивка"},
    ]
    for args in previews:
        result = preview_firmware_upgrade(args)
        print(f"\n{args}\n  {'OK: ' + json.dumps(result['details'], ensure_ascii=False) if result['ok'] else 'відхилено: ' + result['error']}")

    print("\nНекоректні входи")
    bad_calls = [
        (search_devices, {"site": "Odesa"}),
        (get_device_details, {"hostname": "10.10.0.21"}),
        (get_subnet_usage, {"cidr": "10.30.0.5/27"}),
        (check_lifecycle, {"hostnames": []}),
        (schedule_firmware_upgrade, {"hostname": "odesa-core-sw01", "target_version": "17.12.4", "window_start": "завтра", "reason": "x"}),
    ]
    for t, args in bad_calls:
        try:
            t.invoke(args)
            print(f"\n{t.name}({args})\n  не відхилено")
        except ValidationError as e:
            messages = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
            print(f"\n{t.name}({args})\n  відхилено: {messages}")
