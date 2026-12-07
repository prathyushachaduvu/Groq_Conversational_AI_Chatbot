"""Demonstrate persistent JSON memory across separate program runs."""
import json
from pathlib import Path
from datetime import datetime, timezone
import uuid

path = Path(__file__).resolve().parent / "memory.json"

def load():
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

def save(note):
    items = load()
    items.append({
        "id": str(uuid.uuid4()),
        "text": note,
        "created_at": datetime.now(timezone.utc).isoformat()
    })
    path.write_text(json.dumps(items, indent=2), encoding="utf-8")

save("I am testing persistent chatbot memory.")
print("Saved memory.")
print("Memories currently stored:")
for item in load():
    print("-", item["text"])
