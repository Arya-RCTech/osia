import sys
import os

# We just want to test registry.max_output_tokens
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_registry import registry
max_out = registry.max_output_tokens("gemma-4-12b-qat")
print(f"Max out for gemma-4-12b-qat: {max_out}")
