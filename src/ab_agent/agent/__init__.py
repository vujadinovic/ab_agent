def main() -> int:
    # Imported here so that import ab_agent.stats does not load the Claude SDK.
    from ab_agent.cli import main as cli_main
    return cli_main()