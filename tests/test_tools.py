import json

from ab_agent.agent.tools import _HANDLERS, TOOLS


def test_every_tool_has_a_handler_and_every_handler_a_tool():
    assert {tool["name"] for tool in TOOLS} == set(_HANDLERS)


def test_tool_definitions_are_valid_json():
    json.dumps(TOOLS)