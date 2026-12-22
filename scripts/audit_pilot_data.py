"""Reproducible audit of Dellivery's 2,000 NDR events and 300 sample conversations."""

from collections import Counter
import json
from pathlib import Path

PILOT_DIR = Path("_pilot_pack")


def main() -> None:
    ndr_path = PILOT_DIR / "ndr_events.jsonl"
    conv_path = PILOT_DIR / "sample_conversations.jsonl"

    ndrs = [json.loads(line) for line in ndr_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    convs = [json.loads(line) for line in conv_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    print(f"Total NDR Events: {len(ndrs)}")
    print("NDR Reasons:", dict(Counter(x["reason_code"] for x in ndrs).most_common()))
    print("NDR Attempts:", dict(Counter(x["attempt_no"] for x in ndrs).most_common()))
    print("NDR Languages:", dict(Counter(x["customer"]["preferred_language"] for x in ndrs).most_common()))
    print("NDR Brands:", dict(Counter(x["brand"] for x in ndrs).most_common()))
    print("NDR Payment Modes:", dict(Counter(x["payment_mode"] for x in ndrs).most_common()))

    cod_values = [x["cod_amount"] for x in ndrs]
    print(f"COD Amount: min=INR {min(cod_values)}, max=INR {max(cod_values)}, avg=INR {sum(cod_values)/len(cod_values):.2f}")

    print(f"\nTotal Sample Conversations: {len(convs)}")
    print("Conversation Languages:", dict(Counter(x["language"] for x in convs).most_common()))
    print("Gold Actions:", dict(Counter(x["gold"]["action"] for x in convs).most_common()))


if __name__ == "__main__":
    main()