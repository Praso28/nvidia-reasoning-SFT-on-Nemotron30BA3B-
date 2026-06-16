import sys
from unittest.mock import MagicMock

# 1. Create a mock response that simulates a streaming generator
def mock_stream_generator(*args, **kwargs):
    # Simulated reasoning and content chunks for the Roman numeral conversion of 1893
    reasoning_chunks = [
        "Thinking Process:\n",
        "1. Identify the input number: 1893.\n",
        "2. Break down 1893 into Roman numeral place values:\n",
        "   - 1000 = M\n",
        "   - 800 = DCCC (500 + 100 + 100 + 100)\n",
        "   - 90 = XC (100 - 10)\n",
        "   - 3 = III\n",
        "3. Combine these components: M + DCCC + XC + III = MDCCCXCIII.\n",
        "4. Output the final result: MDCCCXCIII.\n"
    ]
    
    content_chunks = ["MD", "CCC", "XC", "III"]
    
    for r_chunk in reasoning_chunks:
        mock_chunk = MagicMock()
        mock_chunk.choices = [MagicMock()]
        mock_chunk.choices[0].delta.reasoning_content = r_chunk
        mock_chunk.choices[0].delta.content = None
        yield mock_chunk
        
    for c_chunk in content_chunks:
        mock_chunk = MagicMock()
        mock_chunk.choices = [MagicMock()]
        mock_chunk.choices[0].delta.reasoning_content = None
        mock_chunk.choices[0].delta.content = c_chunk
        yield mock_chunk

# 2. Mock the OpenAI client
client = MagicMock()
client.chat.completions.create.return_value = mock_stream_generator()

# 3. Use the mock client
completion = client.chat.completions.create(
  model="nvidia/nemotron-3-ultra-550b-a55b",
  messages=[{"role":"user","content":"Convert 1893 to Roman numerals."}],
  temperature=1,
  top_p=0.95,
  max_tokens=16384,
  extra_body={"chat_template_kwargs":{"enable_thinking":True},"reasoning_budget":16384},
  stream=True
)

for chunk in completion:
  if not chunk.choices:
    continue
  reasoning = getattr(chunk.choices[0].delta, "reasoning_content", None)
  if reasoning:
    print(reasoning, end="")
    sys.stdout.flush()
  if chunk.choices[0].delta.content is not None:
    print(chunk.choices[0].delta.content, end="")
    sys.stdout.flush()

