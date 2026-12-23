"""Usage: python main.py "your prompt"   (or run without a prompt to be asked)"""

import sys

import httpx

from workflow import build_workflow


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Bangla and emoji on Windows
    prompt = " ".join(sys.argv[1:]) or input("You: ")
    try:
        result = build_workflow().invoke({"user_input": prompt})
    except ValueError as error:
        sys.exit(f"Error: {error}")
    except httpx.ConnectError:
        sys.exit("Error: Ollama is not running. Start it from the Start menu.")
    print(f"AI: {result['response']}")


if __name__ == "__main__":
    main()
