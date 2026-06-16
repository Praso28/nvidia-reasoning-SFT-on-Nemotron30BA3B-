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

print("Starting trace generation...", flush=True)
import time
t0 = time.time()
trace = generate_crypt_trace(prompt, gt_ans="-`^")
t1 = time.time()
print(f"Finished in {t1 - t0:.2f} seconds", flush=True)
if trace:
    print("SUCCESS", flush=True)
    print(trace[:1000], flush=True)
else:
    print("FAILED", flush=True)
