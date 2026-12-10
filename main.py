"""
AI Investment Due Diligence System
====================================
Entry point for the hierarchical CrewAI multi-agent investment research system.

Run:
    python main.py

Then enter a company name when prompted. The system will produce a full
investment due diligence report covering market, financial, risk, and
competitive dimensions.
"""

import os
import socket
import sys
from dotenv import load_dotenv

# ── Load environment variables from .env ─────────────────────────────────────
load_dotenv()


def _check_env():
    """Validate required API keys before starting."""
    missing = []
    if not os.getenv("GEMINI_API_KEY", "").strip():
        missing.append("GEMINI_API_KEY → Get free key at https://aistudio.google.com/apikey")
    if not os.getenv("TAVILY_API_KEY", "").strip():
        missing.append("TAVILY_API_KEY  → Get free key at https://app.tavily.com (1,000 searches/month free)")

    if missing:
        print("\n⚠️  Missing required API keys in your .env file:\n")
        for m in missing:
            print(f"   • {m}")
        print("\n📋 Steps to fix:")
        print("   1. Copy .env.example → .env")
        print("   2. Add your API keys to .env")
        print("   3. Run main.py again\n")
        sys.exit(1)


def _check_connectivity():
    """Fail fast if the API hosts cannot be resolved.

    Without this, a DNS failure surfaces as [Errno 11001] getaddrinfo failed
    buried in hundreds of lines of CrewAI retry output -- and CrewAI's failure
    dump prints tool objects including API keys. Checking first keeps the
    message readable and keeps secrets out of the log.
    """
    hosts = ["generativelanguage.googleapis.com", "api.tavily.com"]
    unreachable = [h for h in hosts if not _can_resolve(h)]

    if unreachable:
        print("\n🌐  Cannot reach the APIs this project depends on:\n")
        for h in unreachable:
            print(f"   • {h}  (DNS lookup failed)")
        print("\n📋 Things to check:")
        print("   1. Is this machine online? Open any website in a browser.")
        print("   2. VPN or proxy active? Try disconnecting it.")
        print("   3. Corporate/campus firewall or DNS filtering?")
        print("   4. Try a public DNS server (1.1.1.1 or 8.8.8.8).")
        print("\n   This is a network problem, not a problem with the code.\n")
        sys.exit(1)


def _can_resolve(host: str) -> bool:
    """True if `host` resolves via DNS."""
    try:
        socket.getaddrinfo(host, 443)
        return True
    except socket.gaierror:
        return False


def _print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║          AI INVESTMENT DUE DILIGENCE SYSTEM                 ║
║          Hierarchical Multi-Agent Crew (CrewAI)             ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Agents:  5 (1 Manager Director + 4 Specialist Analysts)    ║
║  Process: Hierarchical (Process.hierarchical)                ║
║  LLM:     Gemini gemini-3.5-flash-lite                       ║
║  Tasks:   6 (4 research + manager draft + manager review)    ║
║  Tools:   6 (2 built-in + 4 custom)                         ║
║                                                              ║
║  What it does:                                               ║
║  → Researches any public company in real time                ║
║  → Analyzes market, financials, risks & competitors          ║
║  → Produces a full due diligence report with BUY/HOLD/AVOID ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")


def main():
    _check_env()
    _check_connectivity()
    _print_banner()

    # ── Get company name ──────────────────────────────────────────────────────
    if len(sys.argv) > 1:
        company = " ".join(sys.argv[1:])
        print(f"📌 Target company (from args): {company}")
    else:
        print("Enter a company name or ticker (e.g. 'Apple', 'TSLA', 'Microsoft'):")
        company = input("→ ").strip()

    if not company:
        print("❌ No company name entered. Exiting.")
        sys.exit(1)

    print(f"\n🚀 Starting investment due diligence for: {company}")
    print("   This will take 3–8 minutes depending on API speed...\n")

    # ── Run the crew ──────────────────────────────────────────────────────────
    from crew import InvestmentResearchCrew

    try:
        research_crew = InvestmentResearchCrew(company)
        result = research_crew.run()

        # result is a dict (from crew.py) or plain string (fallback)
        final_text = result.get("final", str(result)) if isinstance(result, dict) else str(result)

        print("\n" + "═" * 65)
        print("  ✅  RESEARCH COMPLETE")
        print("═" * 65)
        print(final_text)
        print("\n📁 Report also saved to the output/ folder.\n")

    except KeyboardInterrupt:
        print("\n\n⚠️  Research interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error during research: {e}")
        print("   Check your API keys and internet connection.")
        raise


if __name__ == "__main__":
    main()
