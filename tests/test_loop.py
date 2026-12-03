from types import SimpleNamespace as NS

import pandas as pd

from ab_agent.agent.loop import ABTestAgent
from ab_agent.agent.session import ExperimentSession


def _response(stop_reason, *blocks):
    return NS(stop_reason=stop_reason, content=list(blocks), usage=NS(input_tokens=0, output_tokens=0))


class FakeClient:
    """Stands in for anthropic.Anthropic(): returns scripted replies, records requests."""
    def __init__(self, responses):
        self.calls = []
        self.messages = NS(create=self._create)
        self._responses = list(responses)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


def test_ask_user_answer_goes_back_as_tool_result():
    df = pd.DataFrame({"variant": ["a", "b"] * 10, "time_on_page": range(20)})
    client = FakeClient([
        _response("tool_use", NS(type="tool_use", id="t1", name="ask_user",
                                 input={"question": "Is a higher time_on_page better?"})),
        _response("end_turn", NS(type="text", text="Done.")),
    ])
    agent = ABTestAgent(ExperimentSession(df), ask_user_fn=lambda q, o=None: "yes, higher is better",
                        client=client)

    assert agent.ask("Analyze this") == "Done."
    # History: [user question, assistant tool_use, user tool_result, assistant answer]
    tool_result = agent.messages[2]["content"][0]
    assert tool_result["tool_use_id"] == "t1"
    assert "higher is better" in tool_result["content"]