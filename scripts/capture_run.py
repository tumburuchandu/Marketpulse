import argparse
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.research_service import conduct_research


async def main():
    parser = argparse.ArgumentParser(description="Capture a real MarketPulse run")
    parser.add_argument("goal")
    parser.add_argument("output")
    parser.add_argument("--simulate-failure", action="store_true")
    args = parser.parse_args()
    events = []
    async def collect(event): events.append(event)
    result = await conduct_research(args.goal, args.simulate_failure, [collect])
    text = "# Captured MarketPulse run\n\n```json\n" + json.dumps({"plan": result.get("plan"), "events": events, "report": result.get("final_report")}, indent=2, ensure_ascii=False, default=str) + "\n```\n"
    Path(args.output).write_text(text, encoding="utf-8")
    print(f"Wrote real run transcript to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
