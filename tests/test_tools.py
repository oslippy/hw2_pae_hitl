"""Інструменти інвентаризації з ДЗ1: Pydantic-схеми, нормалізація й відхилення некоректних входів."""

import pytest
from pydantic import ValidationError

from tools import DATA_TOOLS, CheckLifecycleInput, DeviceDetailsInput, SearchDevicesInput, SubnetUsageInput


@pytest.mark.parametrize("tool", DATA_TOOLS, ids=lambda t: t.name)
def test_tool_has_docstring_and_field_descriptions(tool):
    # LLM обирає tool за описом
    assert len(tool.description) > 100
    assert "Приклади" in tool.description
    for name, field in tool.args_schema.model_fields.items():
        assert field.description, f"{tool.name}.{name} без description"


def test_inputs_are_normalized():
    search = SearchDevicesInput(site="  odesa-of1 ", device_type="Комутатор", role="ядро")
    assert (search.site, search.device_type, search.role) == ("ODESA-OF1", "switch", "core")
    assert DeviceDetailsInput(hostname="KYIV-CORE-SW01.corp.local").hostname == "kyiv-core-sw01"
    assert SubnetUsageInput(site="ODESA-OF1", purpose="mgmt").purpose == "management"
    lifecycle = CheckLifecycleInput(hostnames="odesa-fw01, ODESA-FW01; odesa-rt01")
    assert lifecycle.hostnames == ["odesa-fw01", "odesa-rt01"]


@pytest.mark.parametrize(
    ("schema", "kwargs", "message"),
    [
        (SearchDevicesInput, {"site": "Odesa"}, "Некоректний код майданчика"),
        (DeviceDetailsInput, {"hostname": "10.10.0.21"}, "це IP-адреса, а не hostname"),
        (SubnetUsageInput, {"cidr": "10.30.0.5/27"}, "Адреса мережі: '10.30.0.0/27'"),
    ],
)
def test_invalid_input_is_rejected(schema, kwargs, message):
    with pytest.raises(ValidationError) as exc_info:
        schema(**kwargs)
    assert message in str(exc_info.value)
