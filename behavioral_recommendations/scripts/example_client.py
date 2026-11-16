"""Call the behavioral recommendation API from Python (e.g. from the ConnectCare backend).

    python scripts/example_client.py --url http://localhost:7860 --example screens_and_inactivity
"""
import argparse
import json
from pathlib import Path

from gradio_client import Client

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:7860")
parser.add_argument("--example", default="screens_and_inactivity", help=f"one of {[p.stem for p in EXAMPLES.glob('*.json')]}")
args = parser.parse_args()

client = Client(args.url, verbose=False)
print("health:", json.dumps(client.predict(api_name="/health")["llm"], indent=1))

request = json.loads((EXAMPLES / f"{args.example}.json").read_text())
response = client.predict(request, api_name="/recommend")
if "error" in response:
    raise SystemExit(json.dumps(response, indent=2))

print(f"\nstatus={response['status']} risk={response['risk']['level']} patterns={[p['id'] for p in response['patterns']]}")
for rec in response["weekly_plan"]:
    print(f"\n[{rec['id']}] {rec['title']} ({rec['language']}, personalised={rec['personalized']})")
    for audience, text in rec["messages"].items():
        if text:
            print(f"  {audience:>6}: {text}")
