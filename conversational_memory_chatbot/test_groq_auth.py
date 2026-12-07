import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Always load the .env beside this Python file.
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

api_key = os.getenv("GROQ_API_KEY", "").strip()

if not api_key:
    print("ERROR: GROQ_API_KEY was not found.")
    print("Check that .env is beside test_groq_auth.py")
    raise SystemExit(1)

print("API key found:", True)
print("Key starts with gsk_:", api_key.startswith("gsk_"))
print("Key length:", len(api_key))

try:
    client = Groq(api_key=api_key)
    models = client.models.list()
    print("SUCCESS: Groq accepted the API key.")
    print("Available models:", len(models.data))

except Exception as error:
    print("Groq authentication test failed:")
    print(type(error).__name__)
    print(error)