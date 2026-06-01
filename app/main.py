import asyncio
import os

from dotenv import load_dotenv
from agent import setup, call_agent_async, USER_ID, SESSION_ID

load_dotenv(override=True)


async def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set in .env")
        return

    print("🔧 Initializing Multi-Agent Orchestrator...")
    print("📋 Agents: orchestrator → weather | converter | kite")
    print("🌐 Kite MCP: https://mcp.kite.trade/sse")
    print("📋 On first run, agent will provide a Zerodha login URL.\n")

    runner = await setup()

    print("✅ All agents ready! Type your query (or 'exit' to quit)\n")
    print("=" * 60)
    print("Example queries:")
    print("  → Show me Nifty option chain for current expiry")
    print("  → What is the ATM strike for Nifty right now?")
    print("  → Show my Zerodha positions")
    print("  → What is PCR for BankNifty?")
    print("  → What's the temperature in Chennai?")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Exiting...")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "q"):
            print("👋 Exiting...")
            break

        print("\n🤖 Orchestrator routing...\n")
        await call_agent_async(
            message=user_input,
            runner=runner,
            user_id=USER_ID,
            session_id=SESSION_ID,
        )
        print("\n" + "-" * 60 + "\n")


if __name__ == "__main__":
    # Use asyncio.Runner (Python 3.11+) for proper task/cancel-scope cleanup
    # This fixes: "RuntimeError: Attempted to exit cancel scope in a different task"
    with asyncio.Runner() as runner:
        runner.run(main())