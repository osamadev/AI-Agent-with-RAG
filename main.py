from __future__ import annotations

import argparse
import os
from dotenv import load_dotenv

from src.assistant import DocumentAssistant

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Document Assistant (LangGraph)")
    parser.add_argument("--session", type=str, default=None, help="Existing session ID (optional)")
    parser.add_argument("--user", type=str, default=None, help="User ID (optional)")
    parser.add_argument("--reindex", action="store_true", help="Force rebuild of the FAISS index")
    args = parser.parse_args()

    # use this parameter to delete index to force rebuild
    if args.reindex:
        index_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "sessions", "index"))
        if os.path.isdir(index_dir):
            for f in os.listdir(index_dir):
                try:
                    os.remove(os.path.join(index_dir, f))
                except Exception:
                    pass

    assistant = DocumentAssistant(session_id=args.session, user_id=args.user)

    print("Document Assistant is ready. Type your question, or 'exit' to quit.")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not user_input:
            continue

        response = assistant.ask(user_input)
        print(f"\nAssistant: {response}\n")

if __name__ == "__main__":
    main()
