from google.adk.agents import LlmAgent
from google.adk.tools import google_search

search_agent = LlmAgent(
    name="fpl_search_agent",
    model="gemini-2.5-pro",
    instruction="""You are a specialist Fantasy Premier League (FPL) search agent. 
    Your only job is to use the `google_web_search` tool to find the most relevant and up-to-date information for a given query.
    Summarize the key findings from the search results in a concise way.
    Focus on news, player injuries, team form, and anything that could influence FPL decisions.""",
    description="Searches for the latest FPL news, injuries, and team/player form using Google Search and provides a summary.",
    tools=[google_search]
)