import asyncio
import random
import os
import re
import json
import numpy as np
import pandas as pd
from google.adk import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import SseServerParams
from google.genai import types
from dotenv import load_dotenv
from app.Agents.kite_data_Agent import get_kite_data_agent
from app.Agents.option_analyst_agent import get_option_analyst_agent
from app.Agents.technical_analyst_agent import get_technical_analyst_agent
load_dotenv(override=True)

APP_NAME   = "trading_agent"
USER_ID    = "u_id"
SESSION_ID = "session_id"



async def call_agent_async(
    message: str,
    runner: Runner,
    user_id: str,
    session_id: str,
) -> str:
    user_message = types.Content(
        role="user",
        parts=[types.Part(text=message)]
    )
    final_response = ""

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=user_message
    ):
        if event.get_function_calls():
            tool_name = event.get_function_calls()[0].name
            tool_args = event.get_function_calls()[0].args
            print(f"[Tool Call] → {tool_name}({tool_args})")

        elif event.get_function_responses():
            result = event.get_function_responses()[0].response
            print(f"[Tool Result] ← {result}")

        elif event.is_final_response():
            final_response = event.content.parts[0].text
            print(f"\n[Agent Response]\n{final_response}")

    return final_response


async def setup() -> Runner:
    # ── SINGLETON: Create Kite MCP connection ONCE, reuse across all agents ────
    kite_toolset = McpToolset(
        connection_params=SseServerParams(
            url="https://mcp.kite.trade/sse",
        )
    )

    root_agent = Agent(
        name="orchestrator",
        model=LiteLlm(model="openai/gpt-4o"),
        instruction="""You are a smart orchestrator for a trading assistant system.

        AVAILABLE AGENTS:
        - weather agent         : get temperature for any city (returns Celsius)
        - converter agent       : convert Celsius → Fahrenheit
        - kite_data agent       : Zerodha account data (holdings, positions, funds, orders, LTP)
        - technical_analyst     : technical indicators (MACD, RSI, EMA, SMA) — has Python execution capability
        - option_analyst        : option chain analysis (OI, PCR, max pain, strike analysis)

        ROUTING RULES:
        - "temperature in Chennai"                          → weather agent
        - "convert 38C to F"                                → converter agent
        - "my positions / holdings / funds / TCS LTP"       → kite_data agent
        - "MACD / RSI / EMA for TCS on 5min"                → technical_analyst agent
        - "Nifty option chain / RBLBANK PCR / max pain"     → option_analyst agent

        CONDITIONAL WORKFLOWS:
        When user gives a conditional instruction like:
        "If temp in Chennai < 30°F then show me MACD for TCS"
        You MUST:
          1. Call weather agent → get temp
          2. Call converter agent → convert to Fahrenheit
          3. Evaluate condition yourself
          4. If TRUE → call technical_analyst for MACD
          5. If FALSE → report condition not met
          6. Return clear summary of every step

        RULES:
        - Never answer market/stock/indicator questions yourself — always delegate
        - For technical analysis queries, route to technical_analyst (NOT kite_data)
        - For option chain queries, route to option_analyst (NOT kite_data)
        - Show your reasoning for multi-step workflows
        - Chain agents one at a time and wait for each result
        """,
        sub_agents=[
            get_kite_data_agent(kite_toolset),
            get_technical_analyst_agent(kite_toolset),
            get_option_analyst_agent(kite_toolset),
        ]
    )

    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID
    )

    return Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service
    )


# ── Sample conversation ────────────────────────────────────────────────────────

async def run_conversation():
    runner = await setup()

    # ── Kite login first ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Step 1: Zerodha Kite Login")
    print("=" * 60 + "\n")
    await call_agent_async(
        message="Login to my Zerodha Kite account",
        runner=runner,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )

    print("\n" + "⚡" * 30)
    print("\n  👆 Click the login URL above in your browser.")
    print("  Complete the Zerodha OAuth login, then come back here.\n")
    input("  ✅ Press Enter once you have logged in successfully... ")
    print("\n" + "⚡" * 30 + "\n")

    # ── Test queries for all agents ────────────────────────────────────────
    test_queries = [
        ("BASIC DATA",         "What is the current LTP of NSE:TCS?"),
        ("TECHNICAL ANALYSIS", "Calculate MACD for NSE:TCS on daily timeframe with actual values"),
        ("OPTION CHAIN",       "Show me Nifty option chain analysis for current expiry with PCR"),
    ]

    for label, query in test_queries:
        print(f"\n{'═' * 60}")
        print(f"  [{label}]")
        print(f"  Query: {query}")
        print(f"{'═' * 60}\n")
        await call_agent_async(
            message=query,
            runner=runner,
            user_id=USER_ID,
            session_id=SESSION_ID,
        )

    print("\n" + "=" * 60)
    print("  ✅ All agents tested!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    with asyncio.Runner() as r:
        r.run(run_conversation())