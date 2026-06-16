import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.traces.crypt_trace_v2 import generate_crypt_trace

prompt = """In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:
^/-<[ = -#`
[/*<` = /^<`
<!+#< = ^/
``*<" = /)^"
/!-/^ = -/
Now, determine the result for: [#-$["""

# Set default encoding to utf-8 for stdout
sys.stdout.reconfigure(encoding='utf-8')

trace = generate_crypt_trace(prompt, gt_ans="-$)")
if trace:
    print("GENERATED TRACE:")
    print(trace)
else:
    print("Trace generation FAILED (returned None)")
