"""Shared JSON-based long-term memory for app.py and memory_demo.py."""
import json
from pathlib import Path

MEMORY_FILE = Path(__file__).resolve().parent / "memory.json"


def load_memories():
    """Return all saved memories. A missing file means there are no memories."""
    if not MEMORY_FILE.exists():
        return []
    try:
        with MEMORY_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_memory(memory_text: str) -> bool:
    """Save a non-empty memory once and return whether it was accepted."""
    memory_text = memory_text.strip()
    if not memory_text:
        return False
    memories = load_memories()
    if memory_text not in memories:
        memories.append(memory_text)
        with MEMORY_FILE.open("w", encoding="utf-8") as file:
            json.dump(memories, file, ensure_ascii=False, indent=2)
    return True


def delete_memory(memory_text: str) -> bool:
    """Delete one exact memory; return False if it does not exist."""
    memories = load_memories()
    if memory_text not in memories:
        return False
    memories.remove(memory_text)
    with MEMORY_FILE.open("w", encoding="utf-8") as file:
        json.dump(memories, file, ensure_ascii=False, indent=2)
    return True
