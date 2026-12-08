"""Small command-line demo using the same memory.json as app.py."""
from memory_store import load_memories, save_memory, delete_memory


def main():
    print("Shared chatbot memory demo")
    print("Commands: add, list, delete, exit")

    while True:
        command = input("\nChoose a command: ").strip().lower()

        if command in {"exit", "quit"}:
            print("Goodbye!")
            break

        if command == "add":
            memory_text = input("Memory to save: ").strip()
            if save_memory(memory_text):
                print("Memory saved to memory.json.")
            else:
                print("Please enter some text.")

        elif command == "list":
            memories = load_memories()
            if not memories:
                print("No memories saved yet.")
            else:
                for index, memory in enumerate(memories, start=1):
                    print(f"{index}. {memory}")

        elif command == "delete":
            memory_text = input("Enter the exact memory to delete: ").strip()
            if delete_memory(memory_text):
                print("Memory deleted.")
            else:
                print("That memory was not found.")

        else:
            print("Unknown command. Type add, list, delete, or exit.")


if __name__ == "__main__":
    main()
