"""Command line interface:  ab-agent data.csv "question" """
import argparse
import os
import sys

import anthropic

from ab_agent.agent.loop import ABTestAgent, AgentError
from ab_agent.agent.session import ExperimentSession
from ab_agent.agent.loading import load_csv


def ask_user_in_terminal(question, options=None):
    """Used by the ask_user tool: print the question and wait for an answer."""
    print(f"\n[agent asks] {question}")
    if options:
        for number, option in enumerate(options, start=1):
            print(f"  {number}. {option}")
        print("  (type a number or your own answer)")
    while True:
        answer = input("> ").strip()
        if not answer:
            continue
        if options and answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        return answer


def make_event_printer(verbose):
    def on_event(kind, payload):
        if kind == "tool_call" and payload["name"] != "ask_user":
            args = ", ".join(f"{k}={v!r}" for k, v in payload["input"].items())
            print(f"  -> {payload['name']}({args})")
        elif kind == "tool_result" and (verbose or payload["is_error"]):
            label = "error" if payload["is_error"] else "result"
            print(f"     {label}: {payload['output'][:500]}")
        elif kind == "assistant_text" and verbose:
            print(f"  [agent] {payload}")
    return on_event


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ab-agent", description="AI agent that analyses A/B tests from a CSV.")
    parser.add_argument("csv_path", help="Path to the experiment CSV.")
    parser.add_argument("question", nargs="?", help="Question about the experiment (asked interactively if omitted).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show tool results and intermediate messages.")
    args = parser.parse_args(argv)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set the ANTHROPIC_API_KEY environment variable first.", file=sys.stderr)
        return 1
    try:
        df = load_csv(args.csv_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"Could not load the CSV: {e}", file=sys.stderr)
        return 1

    agent = ABTestAgent(
        ExperimentSession(df),
        ask_user_fn=ask_user_in_terminal,
        on_event=make_event_printer(args.verbose),
    )
    try:
        question = args.question or input("What do you want to know about this experiment?\n> ").strip()
        while question:
            print()
            try:
                print(agent.ask(question))
            except (AgentError, anthropic.APIError) as e:
                print(f"Agent error: {e}", file=sys.stderr)
            question = input("\nFollow-up question (press Enter to quit):\n> ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
    print(f"\nTokens used: {agent.input_tokens} in, {agent.output_tokens} out.")
    return 0