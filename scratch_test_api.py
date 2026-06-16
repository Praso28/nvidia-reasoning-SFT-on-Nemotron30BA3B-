import importlib
import os
import sys

def main():
    print("Testing connection to integrate.api.nvidia.com...")
    try:
        OpenAI = importlib.import_module("openai").OpenAI
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install the openai package to run this test.") from exc

    api_key = os.getenv("NVIDIA_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set NVIDIA_API_KEY (or OPENAI_API_KEY) before running this test.")

    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
        timeout=10.0  # 10s timeout
    )
    
    try:
        completion = client.chat.completions.create(
            model="nvidia/nemotron-3-ultra-550b-a55b",
            messages=[{"role": "user", "content": "Convert 1893 to Roman numerals."}],
            temperature=1.0,
            top_p=0.95,
            max_tokens=100,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": 100},
            stream=True
        )
        print("Connected! Streaming response:")
        for chunk in completion:
            if not chunk.choices:
                continue
            content = chunk.choices[0].delta.content
            if content:
                print(content, end="")
                sys.stdout.flush()
        print("\nTest completed successfully!")
    except Exception as e:
        print("\nAPI Query Failed:", e)

if __name__ == "__main__":
    main()
