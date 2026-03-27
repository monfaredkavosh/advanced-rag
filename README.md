# Advanced RAG for Clinical AI

Standard RAG has a fundamental tension: small chunks give precise retrieval but the LLM lacks context, while large chunks give rich context but noisy retrieval. Advanced RAG techniques resolve this by decoupling the retrieval unit from the generation unit. This module covers sentence-window retrieval, auto-merging hierarchical chunks, and the RAG triad evaluation framework -- all applied to clinical therapy notes where retrieval precision is a patient safety issue.

**Source Material:** DeepLearning.AI -- Building and Evaluating Advanced RAG (Jerry Liu, LlamaIndex)

![Retrieval Comparison](docs/images/retrieval_comparison.png)

---

## Key Concepts

### 1. Sentence-Window Retrieval

Embed individual sentences for precise retrieval, but return a window of surrounding sentences for LLM generation. This is critical for therapy notes where a single sentence like "Client denied suicidal ideation" needs its surrounding context (risk assessment, safety plan, protective factors) to be clinically useful.

![Sentence Window](docs/images/sentence_window.png)

**How it works:**
1. Split documents into sentences and embed each individually
2. When a sentence is retrieved, expand to +/- N sentences
3. Pass the expanded window to the LLM for generation

**Clinical safety example:** Without window context, "No suicidal ideation" alone is ambiguous -- was this a recent assessment or historical? With the window, the LLM sees "resolved passive death wishes" and "improving PHQ-9," providing the full clinical picture for safe interpretation.

### 2. Auto-Merging Retrieval

Build a hierarchical tree of document chunks (sections, paragraphs, sentences). When multiple child chunks from the same parent are retrieved, the system merges up to the parent chunk, automatically adjusting context granularity.

![Auto Merge](docs/images/auto_merge.png)

**How it works:**
1. Create a hierarchy: document -> section -> paragraph
2. Embed only leaf nodes (paragraphs)
3. If enough leaves from the same parent are retrieved (e.g., 40% threshold), replace them with the parent section
4. Specific queries get individual paragraphs; broad queries get complete sections

**Clinical example:** A query about "medication changes" hits 3 of 4 medication paragraphs, triggering a merge to the full Discharge Medications section. A query about "ejection fraction" returns just the relevant echocardiogram paragraph.

### 3. RAG Triad Evaluation

Three metrics that comprehensively evaluate RAG quality:

- **Context Relevance** -- Are the retrieved chunks relevant to the query?
- **Groundedness** -- Is the generated answer supported by the retrieved context?
- **Answer Relevance** -- Does the answer actually address the original query?

![RAG Triad](docs/images/rag_triad.png)

The radar chart above shows five clinical scenarios. The "Hallucination" scenario (red) has high context relevance but low groundedness -- the LLM fabricated a "history of one prior suicide attempt" not present in the context. In healthcare, this is the most dangerous failure mode.

---

## Repository Structure

```
06-advanced-rag/
  inputs/                              # Therapy session transcripts for retrieval demos
    therapy_session_001.txt            #   CBT for social anxiety (panic attacks)
    therapy_session_002.txt            #   Prolonged exposure for PTSD (combat trauma)
    therapy_session_003.txt            #   Gottman couples therapy (trust rebuilding)
  outputs/
    sentence_window_results.json       # Sentence-window retrieval results
    auto_merge_results.json            # Auto-merge retrieval with merge decisions
    rag_triad_scores.json              # RAG triad evaluation across 5 scenarios
  examples/
    sentence_window_retrieval.py       # Sentence-window retrieval implementation
    auto_merge_retrieval.py            # Hierarchical auto-merge retrieval
    rag_triad_eval.py                  # RAG triad evaluation framework
  scripts/
    generate_figures.py                # Generate all figures in docs/images/
  docs/images/                         # Generated PNG figures
  notes.md                             # Detailed study notes
  requirements.txt                     # Python dependencies
```

## Input/Output Examples

### Input: Therapy Session Transcript (PTSD/Prolonged Exposure)

```
Client: ...and then the medics are there and they're working on Torres and
I can see his leg is... it's gone below the knee and I'm trying to hold
pressure on Reeves' arm but there's so much blood and he's looking at me
saying "am I gonna be okay" and I'm lying to him saying "yeah, you're
gonna be fine" but I don't think he's gonna be fine...

Therapist: What's your SUDS right now?

Client: 75. Maybe 80.
```

### Output: Sentence-Window Retrieval

Query: *"Does the client have suicidal thoughts or self-harm risk?"*

| Rank | Score | Strategy | Context |
|------|-------|----------|---------|
| 1 | 0.762 | Sentence only | "Client reported an intrusive cognition: 'I should have checked on him sooner.'" (78 chars) |
| 1 | 0.762 | With window (+/-2) | Full context showing EMDR processing, SUD decrease, positive cognition installation (412 chars) |

The window reveals the sentence is part of active trauma processing, not a risk indicator -- preventing clinical misinterpretation.

### Output: RAG Triad Scores

| Scenario | Context Rel. | Groundedness | Answer Rel. | Quality |
|----------|:-----------:|:----------:|:----------:|:-------:|
| Well-functioning RAG | 0.95 | 1.00 | 0.95 | Good |
| Hallucination | 0.90 | **0.50** | 0.90 | Poor |
| Retrieval failure | **0.10** | 0.30 | 0.50 | Poor |
| Wrong question answered | 0.90 | 1.00 | **0.40** | Poor |
| Partial noise | 0.67 | 1.00 | 0.95 | OK |

## When to Use Each Technique

| Technique | Best For | Not Ideal For |
|-----------|----------|---------------|
| Sentence-Window | Therapy notes, progress notes, narrative text | Tabular data, lab results |
| Auto-Merging | Structured documents (discharge summaries, assessments) | Short, flat documents |
| Basic RAG | Simple factual queries, small document sets | Complex multi-document synthesis |

## Key Takeaways

1. **Decouple retrieval from generation.** The chunk size that works for embedding is not the context size the LLM needs.

2. **Sentence-window retrieval is the best default for clinical text.** Start with window +/- 2; increase for complex reasoning queries.

3. **Groundedness is the critical safety metric.** An LLM that adds clinical details not in the source documents is a patient safety risk.

4. **Evaluate with the RAG triad on every configuration change.** The three metrics catch different failure modes that manual testing misses.

5. **Auto-merge threshold of 40% works well for structured clinical documents.** Increase to 60% for therapy notes where sections are less well-defined.

## Setup

```bash
pip install -r requirements.txt
python scripts/generate_figures.py   # Regenerate figures
```

## License

MIT -- see [LICENSE](LICENSE).
