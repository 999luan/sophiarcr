"""Run with a local model:  ollama pull llama3.2 && python examples/quickstart.py"""

from rcr import OllamaLLM, Semantics, Sophia

sophia = Sophia(OllamaLLM("llama3.2"), Semantics.default())

memory = ["The user is a beginner in programming.", "The user prefers short answers."]
result = sophia.ask("Should I learn Python or JavaScript first?", memory)

print(result.answer)
print()
print("decision:", result.action.value, "-", result.gate.reason)
if result.trace.stop_reason:
    print("loop stop:", result.trace.stop_reason, "| coherence per step:", result.trace.kappas)
print("usage:", result.trace.usage)
