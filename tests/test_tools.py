"""Stage tests: catalog tools (deterministic, no LLM) and the verifier node (code, no LLM).

    .venv/bin/python -m tests.test_tools
"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import catalog_tools as ct
from agent.graph import verify_node


def names(items):
    return sorted(m["product_name"] for m in items)


# ---------------------------------------------------------------- tools

def test_find_products_exact_numeric_filter():
    r = ct.find_products([{"column": "poe_port_count", "op": ">=", "value": 2},
                          {"column": "min_operating_temp_device_c", "op": "<=", "value": -20}], "Systems")
    assert names(r["matches"]) == ["AIB-MN33-S1", "EAC-2100", "NRU-120S"], names(r["matches"])
    # Blox states neither a PoE count nor fails the temp: it must be 'unknown', never silently dropped
    assert names(r["unknown_not_stated_in_datasheet"]) == ["Blox - MX1010-1"]


def test_find_products_boolean_with_blanks():
    r = ct.find_products([{"column": "hdmi", "op": "==", "value": True}], "Systems")
    assert "NRU-120S" in names(r["unknown_not_stated_in_datasheet"])
    assert "EAC-2100" in names(r["matches"])


def test_find_products_rejects_unknown_column_and_op():
    assert "error" in ct.find_products([{"column": "price_usd", "op": "<", "value": 100}])
    assert "error" in ct.find_products([{"column": "poe_port_count", "op": "~", "value": 1}])


def test_find_products_text_contains():
    r = ct.find_products([{"column": "certifications", "op": "contains", "value": "EN50155"}])
    assert names(r["matches"]) == ["EAC-2100"]


def test_find_products_all_families():
    r = ct.find_products([{"column": "memory_gb", "op": ">=", "value": 128}])
    assert names(r["matches"]) == ["IGX T5000", "IGX Thor Developer Kit Mini", "Jetson AGX Thor T5000"]


def test_get_product_values_and_sources():
    p = ct.get_product("EAC-2100")
    thermal = {s["column"]: s for s in p["specs"]["Thermal"]}
    assert thermal["max_operating_temp_device_c"]["value"] == 65
    assert thermal["max_operating_temp_device_c"]["source"] == "Vecow_EAC_2100_datasheet.pdf p.1"
    lifecycle = next(s for s in p["specs"]["Identity"] if s["column"] == "lifecycle_status")
    assert lifecycle["value"] == "Active" and lifecycle["source"].endswith("p.1")


def test_get_product_unknown_name():
    assert "error" in ct.get_product("Raspberry Pi 5")


def test_resolve_typos_and_ids():
    assert ct._resolve("P020").product_name == "EAC-2100"
    assert ct._resolve("jetson agx orin 64gb").product_name == "Jetson AGX Orin 64GB"
    assert ct._resolve("recomputer industrial j2013").product_name == "reComputer Industrial J2012"


def test_compare_lists_differences_first():
    c = ct.compare_products(["Jetson AGX Orin 32GB", "Jetson AGX Orin 64GB"])
    diffs = {r["column"]: r for r in c["comparison"] if r["differs"]}
    assert diffs["gpu_cuda_cores"]["Jetson AGX Orin 32GB"]["value"] == 1792
    assert diffs["gpu_cuda_cores"]["Jetson AGX Orin 64GB"]["value"] == 2048
    first_same = next(i for i, r in enumerate(c["comparison"]) if not r["differs"])
    assert all(r["differs"] for r in c["comparison"][:first_same])


def test_alternatives_same_family_and_only_active():
    a = ct.find_alternatives("reComputer Industrial J2012", only_active=True)
    got = [x["product_name"] for x in a["alternatives"]]
    assert "NRU-120S" not in got  # EOL excluded
    assert all(x["lifecycle_status"] != "EOL" for x in a["alternatives"])
    assert a["family"] == "Systems"


def test_list_specs_types():
    s = ct.list_specs("Systems")["Systems"]
    assert s["poe"]["type"] == "boolean" and s["hdmi"]["type"] == "boolean"
    assert s["poe_port_count"]["type"] == "number" and s["cooling"]["type"] == "text"


# ---------------------------------------------------------------- verifier (fabrication must be caught)

def _state(answer, tool_payload):
    return {"messages": [HumanMessage("What is the max operating temperature of the EAC-2100?"),
                         AIMessage("", tool_calls=[{"name": "get_product", "args": {"name": "EAC-2100"}, "id": "1"}]),
                         ToolMessage(tool_payload, tool_call_id="1"),
                         AIMessage(answer)], "verify_retries": 0}


TOOL = '{"specs": {"Thermal": [{"value": 65, "source": "Vecow_EAC_2100_datasheet.pdf p.1"}]}}'


def test_verifier_passes_grounded_answer():
    out = verify_node(_state("It is 65 °C [Vecow_EAC_2100_datasheet.pdf p.1].", TOOL))
    assert out["verification"]["passed"], out


def test_verifier_catches_invented_number():
    out = verify_node(_state("It is 70 °C [Vecow_EAC_2100_datasheet.pdf p.1].", TOOL))
    assert not out["verification"]["passed"] and "70" in out["verification"]["problems"][0]
    assert out["messages"][0].name == "verifier"  # sent back to the agent


def test_verifier_catches_missing_citation():
    out = verify_node(_state("It is 65 °C.", TOOL))
    assert not out["verification"]["passed"]


def test_verifier_catches_invented_price():
    out = verify_node(_state("It is 65 °C [Vecow_EAC_2100_datasheet.pdf p.1] and costs $899.", TOOL))
    assert "899" in out["verification"]["problems"][0]


def test_verifier_gives_up_after_one_retry():
    state = _state("It is 70 °C [Vecow_EAC_2100_datasheet.pdf p.1].", TOOL)
    state["verify_retries"] = 1
    out = verify_node(state)
    assert not out["verification"]["passed"] and "messages" not in out  # reported, not looped forever


COMPARE = '{"x": [{"value": 1570, "source": "J2012 p.2"}, {"value": 1300, "source": "EAC p.1"}]}'


def _cmp_state(answer):
    return {"messages": [HumanMessage("Which is lighter, the EAC-2100 or the reComputer J2012, and by how much?"),
                         AIMessage("", tool_calls=[{"name": "compare_products", "args": {}, "id": "1"}]),
                         ToolMessage(COMPARE, tool_call_id="1"), AIMessage(answer)], "verify_retries": 0}


def test_verifier_accepts_derived_difference():
    out = verify_node(_cmp_state("Lighter by 270 g (1,570 g − 1,300 g) [Vecow_EAC_2100_datasheet.pdf p.1]."))
    assert out["verification"]["passed"], out


def test_verifier_still_rejects_underivable_number():
    out = verify_node(_cmp_state("Lighter by 275 g [Vecow_EAC_2100_datasheet.pdf p.1]."))
    assert not out["verification"]["passed"] and "275" in out["verification"]["problems"][0]


def test_verifier_catches_unstated_lifecycle_claim():
    out = verify_node(_state("It is 65 °C [Vecow_EAC_2100_datasheet.pdf p.1]. The Jetson AGX Thor T5000 is not EOL.", TOOL))
    assert any("states no lifecycle" in p for p in out["verification"]["problems"]), out


def test_verifier_catches_contradicted_lifecycle_claim():
    out = verify_node(_state("It is 65 °C [Vecow_EAC_2100_datasheet.pdf p.1]. The NRU-120S is still in production.", TOOL))
    assert any("datasheet says EOL" in p for p in out["verification"]["problems"]), out


def test_verifier_accepts_true_lifecycle_claim():
    out = verify_node(_state("It is 65 °C [Vecow_EAC_2100_datasheet.pdf p.1]. The reComputer Industrial J2012 is marked as EOL.", TOOL))
    assert out["verification"]["passed"], out


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); passed += 1; print(f"PASS {name}")
            except AssertionError as e:
                failed += 1; print(f"FAIL {name}: {e}")
    print(f"\n{passed} passed, {failed} failed")
