import sys
import json
sys.path.append('/home/arya/Documents/Project_OSIA/osia v0')
from dotenv import load_dotenv
load_dotenv('/home/arya/Documents/Project_OSIA/osia v0/.env')
from llm_transport import LLMTransport

messages = [
    {"role": "user", "content": "What time is it?"},
    {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_time", "arguments": "{}"}}]},
    {"role": "tool", "content": '{"time": "2026-08-27T17:20:00"}', "name": "get_time"}
]

t = LLMTransport()
try:
    gen = t.call_stream('gemma-4-31b-it', messages)
    print("Chunk:", next(gen))
except Exception as e:
    print("ERROR:", str(e))
