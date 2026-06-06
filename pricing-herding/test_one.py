"""Quick single-call test."""
import sys
sys.path.insert(0, '.')

from config import MODELS
from experiment import make_prompt, call_llm, parse_decision
from bayesian import bayesian_action

signal  = 'b'
history = ['A', 'A']
urn     = 'symmetric'

prompt = make_prompt(signal, history, urn)
print("=== PROMPT ===")
print(prompt)
print("=== END ===\n")

resp = call_llm(MODELS['llama_70b'], prompt)
print("Raw response:", repr(resp))

decision = parse_decision(resp)
baye = bayesian_action(2, 0, signal, urn)
is_cascade = (decision == baye) and (baye != signal.upper())

print(f"\nDecision  : {decision}")
print(f"Bayesian  : {baye}")
print(f"Is cascade: {is_cascade}  (expected True — history AA overrides b signal)")
