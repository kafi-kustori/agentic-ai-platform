"""Connection to the local Ollama model."""

from langchain_ollama import ChatOllama

MODEL_NAME = "qwen3:4b"
OLLAMA_URL = "http://127.0.0.1:11434"


def get_llm() -> ChatOllama:
    return ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_URL,
        num_ctx=4096,  # fits in 4 GB of VRAM
        temperature=0,
        # qwen3:4b always thinks first. True keeps the thinking out of the answer;
        # False would leave it mixed into the answer text.
        reasoning=True,
    )


if __name__ == "__main__":
    print(get_llm().invoke("Reply with one short sentence: what is Python?").text)
