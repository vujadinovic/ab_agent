"""The agent loop: send the conversation to Claude, run the tools it asks for, repeat."""
import anthropic

from ab_agent.agent import config
from ab_agent.agent.prompts import SYSTEM_PROMPT
from ab_agent.agent.tools import TOOLS, execute_tool


class AgentError(RuntimeError):
    pass


def _ignore_event(kind, payload):
    pass


class ABTestAgent:
    """One conversation about one CSV. Call ask() for each user question."""

    def __init__(self, session, ask_user_fn, on_event=_ignore_event, client=None):
        self.session = session
        self.ask_user_fn = ask_user_fn       # how to ask the user: terminal, web, test...
        self.on_event = on_event             # optional progress callback
        self.client = client or anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
        self.messages = []                   # the whole conversation, sent on every call
        self.input_tokens = 0
        self.output_tokens = 0

    def ask(self, question: str) -> str:
        start = len(self.messages)
        self.messages.append({"role": "user", "content": question})
        try:
            return self._run_until_answer()
        except Exception:
            # Undo this question, so the history stays valid for the next one.
            del self.messages[start:]
            raise

    def _run_until_answer(self) -> str:
        for _ in range(config.MAX_AGENT_STEPS):
            response = self.client.messages.create(
                model=config.MODEL,
                max_tokens=config.MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=self.messages,
            )
            self.input_tokens += response.usage.input_tokens
            self.output_tokens += response.usage.output_tokens
            # Claude's reply goes into the history unchanged, tool_use blocks included.
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                # One user message with a tool_result for every tool_use, and nothing else.
                self.messages.append({"role": "user", "content": self._run_tools(response.content)})
                continue

            text = "".join(b.text for b in response.content if b.type == "text").strip()
            if response.stop_reason == "end_turn":
                return text
            if response.stop_reason in ("max_tokens", "model_context_window_exceeded"):
                if any(b.type == "tool_use" for b in response.content):
                    raise AgentError("Reply was cut off in the middle of a tool call; raise MAX_TOKENS.")
                return text + "\n\n[The answer was cut off because it hit the length limit.]"
            if response.stop_reason == "refusal":
                raise AgentError("Claude declined to answer this request.")
            raise AgentError(f"Unexpected stop_reason: {response.stop_reason}")

        raise AgentError(f"No final answer after {config.MAX_AGENT_STEPS} steps.")

    def _run_tools(self, content) -> list[dict]:
        results = []
        for block in content:
            if block.type == "text" and block.text.strip():
                self.on_event("assistant_text", block.text)
            elif block.type == "tool_use":
                self.on_event("tool_call", {"name": block.name, "input": block.input})
                output, is_error = execute_tool(block.name, block.input, self.session, self.ask_user_fn)
                self.on_event("tool_result", {"name": block.name, "output": output, "is_error": is_error})
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output,
                    "is_error": is_error,
                })
        return results