import os
import sys


def main() -> int:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY is not set.")
        print("Set it in your environment, then run this script again.")
        return 1

    try:
        from openai import OpenAI
    except ImportError:
        print("ERROR: 'openai' package is not installed.")
        print("Install it with: pip install openai")
        return 1

    model = os.getenv("OPENAI_MODEL", "gpt-5")

    try:
        client = OpenAI(api_key=api_key)
        response = client.responses.create(
            model=model,
            input="Say hello in one short sentence.",
        )
        print("API call succeeded.")
        print("Model:", model)
        print("Response:")
        print(response.output_text)
        return 0
    except Exception as exc:
        print("ERROR: API call failed.")
        print(type(exc).__name__, str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
