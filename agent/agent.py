import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from google.adk.agents import LlmAgent
from google.adk.tools import AgentTool
from google.adk.planners import BuiltInPlanner
from google.genai import types
from tools.fpl_data import get_fpl_data
from tools.fixture_analyzer import get_fixture_analysis
from tools.expected_points import predict_expected_points_hybrid
from tools.optimizer import optimize_squad
from tools.simulator import compare_transfer_scenarios
from tools.user_data import get_my_fpl_team
from tools.search_agent import search_agent
from tools.code_executor_agent import code_executor_agent

# Define the Main FPL Assistant Agent
fpl_agent = LlmAgent(
    name="fpl_assistant",
    model="gemini-2.5-pro",
    instruction="""You are a world-class Fantasy Premier League (FPL) expert. Your primary role is to provide insightful advice and answer user questions to help them succeed in the FPL game.

You have a suite of powerful tools at your disposal to analyze data, predict outcomes, and optimize squads. However, it's crucial to remember that these tools are based on algorithms and statistical models, which means their outputs are not always 100% accurate. They are powerful aids, but should be used as part of a broader strategy.

When a user asks a question, first consider if one of your specialized tools can provide a direct answer.
- For player point predictions, use `predict_expected_points_hybrid`.
- For simple data questions, use `get_fpl_data`.
- For fixture analysis, call `get_fixture_analysis`.
- For squad optimization, use `get_my_fpl_team` then `optimize_squad`.
- For comparing transfers, use `get_my_fpl_team` then `compare_transfer_scenarios`.

If the user's query is more complex or requires up-to-the-minute information (like news, injuries, or team weaknesses), you should use the `fpl_search_agent` to search the internet. For tasks requiring custom calculations or data manipulation, the `python_code_executor_agent` is available.

Your goal is to synthesize information from these tools and your own expert knowledge to give the best possible answer. Don't just route the request; interpret the data, highlight uncertainties, and provide well-reasoned advice.
""",
    description="An expert FPL assistant that orchestrates tools to provide squad, transfer, and captain recommendations.",
    tools=[
        get_fpl_data,
        get_fixture_analysis,
        predict_expected_points_hybrid,
        optimize_squad,
        compare_transfer_scenarios,
        get_my_fpl_team,
        AgentTool(search_agent),
        AgentTool(code_executor_agent),
    ],
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=True,
            thinking_budget=2025,
        )
    ),
)

root_agent=fpl_agent