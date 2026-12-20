"""rcr: Recursive Cognitive Refinement for LLM agents."""

from .coherence import Semantics
from .gate import Action, GateConfig, GateDecision, decide
from .llm import AnthropicLLM, Completion, LLM, Message, OllamaLLM, OpenAICompatibleLLM, from_spec
from .loop import LoopConfig, LoopResult, refine
from .sophia import Agent, Profile, Result, Sophia
from .state import State, parse_state, split_claims
from .trace import Trace

__version__ = "0.1.0"

__all__ = [
    "Action", "Agent", "AnthropicLLM", "Completion", "GateConfig", "GateDecision", "LLM",
    "LoopConfig", "LoopResult", "Message", "OllamaLLM", "OpenAICompatibleLLM", "Profile",
    "Result", "Semantics", "Sophia", "State", "Trace", "decide", "from_spec", "parse_state",
    "refine", "split_claims",
]
