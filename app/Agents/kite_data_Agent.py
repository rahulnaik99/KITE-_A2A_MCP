from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.mcp_tool import McpToolset


def get_kite_data_agent(kite_toolset: McpToolset) -> Agent:
    """Generic Kite data agent for holdings, positions, funds, orders."""
    return Agent(
        name="kite_data",
        model=LiteLlm(model="openai/gpt-4o-mini"),
        instruction="""You handle basic Zerodha Kite account queries:
        - Holdings and positions
        - Available margins and funds
        - Orders and trade book
        - Live quotes (LTP) for stocks

        How to behave:
        - Always fetch live data before answering
        - Present data in clean tabular format when possible
        - Keep responses concise and trader-friendly
        - Use proper Kite symbols: NSE:NIFTY50, NSE:BANKNIFTY, NSE:TCS, etc.

        IMPORTANT: On first use, call the login tool and show the user the login URL.
        """,
        tools=[kite_toolset],
    )