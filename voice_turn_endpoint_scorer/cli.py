"""CLI for Voice Turn Endpoint Scorer."""
import argparse
import json
from dataclasses import asdict
from typing import List, Optional
from .core import VoiceTurnEndpointScorer


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Score voice-AI end-of-turn detection predictions")
    parser.add_argument("--input-json", help="Path to JSON array of TurnSession objects")
    parser.add_argument("--max-delay-ms", type=float, default=1500.0, help="Max allowed delay after true EOT")
    args = parser.parse_args(argv)

    if args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as fh:
            sessions = json.load(fh)
    else:
        sessions = [
            {
                "session_id": "call-demo-1",
                "true_eots_ms": [1200.0, 3800.0, 6100.0],
                "predicted_eots_ms": [1420.0, 2600.0, 4050.0],
                "speech_segments": [[200.0, 1200.0], [2100.0, 3800.0], [4500.0, 6100.0]],
            }
        ]

    report = VoiceTurnEndpointScorer(max_delay_ms=args.max_delay_ms).score_sessions(sessions)
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
