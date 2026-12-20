# SophiaRCR: Recursive Cognitive Refinement

**Know when to think twice.** `sophiarcr` adds a metacognitive layer to LLM applications:
it decides *whether* an answer needs more work, refines it with an explicit stopping rule,
and rolls back if refinement makes things worse. Every decision is logged.

> Status: **alpha (v0.1)**. The mechanisms are implemented and unit-tested; benchmark
> results are not published yet. Reference implementation of the paper
> *Sophia: A Recursive Metacognitive Refinement Architecture* (preprint forthcoming).

## Why

Most self-refinement code (Self-Refine, Reflexion-style loops) runs a fixed number of
critique-and-revise rounds. That wastes tokens on easy inputs, and intrinsic self-correction
can even make correct answers worse (Huang et al., ICLR 2024). `rcr` makes refinement a
*decision*:

| Component | What it does |
|---|---|
| **Gate** | Before refining, measures agreement among several drafts (semantic entropy over meaning clusters, Kuhn et al. 2023) and coherence `K`. Decides **accept**, **refine** or **ask the user to clarify**. |
| **Coherence `K`** | Fraction of claims that contradict neither each other nor the provided memory, scored with an NLI model. |
| **Distance `d`** | How much a refinement step changed the answer: embedding angle + Jaccard distance over claims matched by bidirectional entailment. |
| **Loop** | Reflect → Synthesise, stopping on convergence (`d < ε` and `K ≥ τ`), on non-contraction (`ρ = d_k / d_{k-1} ≥ 1`), when the critic finds no issues, or at the budget. Returns the most coherent visited state. |
| **Trace** | JSON record of drafts, scores, gate decision, every step, tokens and time. |
| **Sophia** | Reference architecture: Logical, Affective and Intuition agents, a bounded profile of the agent's style that weights them, consensus, gate and loop. |

## Install

```bash
pip install -e ".[nli]"     # with sentence-transformers (recommended)
pip install -e .            # no dependencies; lexical fallback, cannot detect contradictions
```

## Use

Command line (local model through [Ollama](https://ollama.com)):

```bash
ollama pull llama3.2
rcr ask "Should I learn Python or JavaScript first?" -m ollama:llama3.2 --trace runs.jsonl
```

Backends: `ollama:<model>`, `openai:<model>` (any OpenAI-compatible server via `OPENAI_BASE_URL`,
e.g. vLLM), `anthropic:<model>`. API keys come from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`.

Python:

```python
from rcr import OllamaLLM, Semantics, Sophia

sophia = Sophia(OllamaLLM("llama3.2"), Semantics.default())
result = sophia.ask("What is a bank?", memory=["The user is a geography student."])
print(result.answer)           # final answer, or a clarifying question
print(result.action)           # accept | refine | clarify
print(result.trace.to_json())  # full audit trail
```

The parts work alone too:

```python
from rcr import Semantics
sem = Semantics.default()
sem.coherence("The meeting is on Monday. The meeting is on Friday.")   # low
sem.semantic_entropy(["It is 4.", "The answer is four.", "Five."])      # (entropy, clusters)
```

## Configuration

| Parameter | Default | Meaning |
|---|---|---|
| `GateConfig.tau` | 0.75 | minimum coherence to accept without refinement |
| `GateConfig.h` | 0.4 | maximum normalised semantic entropy to accept |
| `GateConfig.h_clarify` | 0.99 | entropy at which to ask the user (`None` disables) |
| `LoopConfig.k_max` | 3 | refinement budget |
| `LoopConfig.epsilon` | 0.1 | convergence threshold on `d` |
| `Sophia(beta=…)` | 2.0 | how strongly the profile weights the agents (0 = uniform) |

Thresholds are not calibrated yet; calibrating them is part of the evaluation plan.

## Limitations (v0.1)

- Claims are approximated by sentences; LLM-based claim extraction is planned.
- Coherence is not truth: an answer can be coherent and wrong. Plug-in verifiers are planned.
- Without `[nli]`, contradiction detection is off and gate decisions are rough.
- The gate uses three agent drafts, so the minimum cost is 3 calls plus fusion.

## Experiments: does recurrence produce metacognitive access?

`rcr exp` runs Experiments 1 and 2 of the study design (`../notes/desenho-consciencia.md`).
A single agent answers; the Reflect → Synthesise loop is then applied with **forced** iterations
(gate off), so every k = 0..K is measured on the same items:

* **Exp. 1, metacognitive access:** does a monitoring signal (verbal confidence, coherence `κ`,
  stability, critic satisfied) discriminate the system's correct from incorrect answers?
  Metric: type-2 AUROC. Baseline at matched calls: semantic entropy over `n = 2k` extra samples.
* **Exp. 2, necessity of recurrence:** dose (k = 0..K) and a **lesion** at the same cost, where
  the Synthesis agent receives the critique written for another item.

```bash
pip install -e ".[exp]"                                   # neural NLI + Hugging Face datasets
rcr exp fetch triviaqa --n 300 --out items_tqa.jsonl      # freeze the sample (register it)
rcr exp run items_tqa.jsonl -m ollama:llama3.1:8b --out runs_tqa.jsonl
rcr exp report runs_tqa.jsonl --out report_tqa.md
```

`exp run` appends one JSONL record per item and phase and **resumes** if re-run with the same
`--out`. Cost per item with the defaults (`--k-max 4 --n-samples 8 --lesion-k 2`): about 22 calls.
For a quick check: `rcr exp run examples/exp_items_sample.jsonl -m ollama:llama3.2 --out smoke.jsonl --limit 5`.

The report gives accuracy and type-2 AUROC by k, the semantic-entropy baseline, the matched-calls
comparison (H1), lesion vs. intact (paired) and the dissociation ΔA(k) vs. ΔM(k) with bootstrap CIs.
Not yet implemented: accuracy-controlled meta-d′/M-ratio, the broadcast round (Exp. 3) and
reflective memory across trials (Exp. 4).

## Experiment U: a conscious agent regulated by unconscious entities

`rcr exp urun` tests *influence without access* (design, in Portuguese: `../notes/desenho-inconsciente.md`).
A conscious agent answers normally. Unconscious entities (`logic`, `knowledge`, `interpretation`),
each a Detector plus a Decider, watch its process; a single synthesis agent rewrites its working
memory and strategy, **never its answer**. The agent then retries under four conditions (`retry`,
`silent`, `feeling`, `explicit`), plus a `lesion` that uses another item's intervention.

```bash
rcr exp urun examples/exp_items_sample.jsonl -m ollama:llama3.2 --out u_pilot.jsonl --limit 12
rcr exp ureport u_pilot.jsonl --out u_pilot.md
```

Cost: 9 to 13 calls per item. For the feasibility pilot (frozen sample, go/no-go checks fixed in
advance), use `python pilot/run.py smoke`; the protocol, in Portuguese, is `../notes/piloto.md`.
"Conscious" and "unconscious" name functional roles, not inner states.

## Roadmap

- [ ] Evaluation harness: gate vs. always-refine vs. never-refine at matched token budgets
      (AmbigQA, LoCoMo, EmpatheticDialogues)
- [ ] LangGraph node and DSPy module adapters
- [ ] External verifiers (tools, process reward models) inside the coherence check
- [ ] Persistent and reflective memory
- [ ] AlmaLang: a small language to declare refinement architectures

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
