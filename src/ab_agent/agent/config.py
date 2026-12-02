"""All settings in one place, so they are easy to find and change."""
import os

# Which Claude model runs the agent. Override with: export AB_AGENT_MODEL=claude-opus-5-5
MODEL = os.environ.get("AB_AGENT_MODEL", "claude-sonnet-5-5")
MAX_TOKENS = 4096        # longest single reply Claude may write
MAX_AGENT_STEPS = 30     # safety limit: model calls allowed for one question

DEFAULT_ALPHA = 0.05     # significance level for metric tests
SRM_ALPHA = 0.001        # stricter level for the SRM check (common industry practice)
DEFAULT_POWER = 0.8