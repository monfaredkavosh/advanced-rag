# Study Notes: Advanced RAG Patterns

## The Problem with Basic RAG

Basic RAG has a fundamental tension:
- **Small chunks** (100-200 tokens) give precise retrieval — the right sentence is found.
  But the LLM gets too little context to generate a good answer.
- **Large chunks** (500-1000 tokens) give the LLM rich context. But retrieval becomes noisy —
  a chunk might be retrieved because one sentence is relevant while the rest is not.

Advanced RAG techniques resolve this tension by decoupling the retrieval unit from the
generation unit.

## Sentence-Window Retrieval — Deep Dive

### Architecture

```
Document
  └── Split into sentences (retrieval units)
       └── Each sentence embedded independently
            └── On query: retrieve top-k sentences
                 └── For each retrieved sentence, expand to window of ±N sentences
                      └── Pass expanded windows to LLM for generation
```

### Implementation Details

1. **Sentence splitting:** Use NLTK or spaCy sentence tokenizer, NOT regex (clinical text
   has abbreviations like "Dr.", "q.i.d.", "pt." that break naive splitters).

2. **Window construction:** Store sentence position metadata. When sentence at position `i`
   is retrieved, fetch sentences `[i-N, i+N]` from storage.

3. **Overlap handling:** If two retrieved sentences have overlapping windows, merge them
   into a single context block.

4. **Metadata propagation:** The expanded window should carry the metadata of the original
   retrieved sentence (relevance score, source, position).

### Tuning Window Size

| Window Size | Behavior | Best For |
|-------------|----------|----------|
| ±1 (3 total) | Tight context, fast | Factual queries ("What medication?") |
| ±2 (5 total) | Moderate context | Clinical narratives, therapy notes |
| ±3 (7 total) | Broad context | Complex clinical reasoning queries |
| ±5 (11 total) | Very broad | Summarization tasks |

### Clinical Example

Query: "Does this client have suicidal ideation?"

Retrieved sentence: "Client denied active suicidal ideation."

Without window (misleading context — was this recent or historical?):
> "Client denied active suicidal ideation."

With ±2 window (full clinical picture):
> "Client's mood has deteriorated significantly over the past week. She reports
> feeling hopeless about her marriage. Client denied active suicidal ideation.
> However, she endorses passive death wishes ('I wouldn't mind if I didn't wake
> up'). Safety plan was reviewed and updated with new emergency contacts."

The window reveals critical context: passive death wishes and safety planning that
changes the clinical interpretation entirely.

## Auto-Merging Retrieval — Deep Dive

### Hierarchical Chunk Structure

```
Level 0 (Root):    Full document
Level 1 (Section): "HPI", "Assessment", "Plan", "Medications"
Level 2 (Paragraph): Individual paragraphs within sections
Level 3 (Sentence):  Individual sentences (leaf nodes)
```

### Merge Logic

1. Embed only leaf nodes (Level 3)
2. Retrieve top-k leaf nodes
3. For each parent (Level 2), count how many of its children were retrieved
4. If count >= threshold (e.g., 40% of children), replace children with parent
5. Optionally repeat upward (Level 2 -> Level 1)

### Threshold Selection

The merge threshold is the percentage of child chunks that must be retrieved to trigger
a merge:

- **Low threshold (20-30%):** Aggressive merging. Retrieves broader context. Risk of
  including irrelevant content.
- **Medium threshold (40-50%):** Balanced. Good default for clinical documents.
- **High threshold (60-70%):** Conservative merging. Keeps retrieval precise. May miss
  important surrounding context.

### When Auto-Merging Excels

**Scenario:** Query about "medication interactions" in a discharge summary.

Without auto-merging: Returns 3 individual sentences about different medications from the
medications section. The LLM gets fragments:
- "Started lisinopril 10mg daily"
- "Continue metformin 1000mg BID"
- "Potassium supplement 20mEq daily"

With auto-merging: Recognizes all 3 sentences come from the "Discharge Medications" section.
Merges up to return the complete medications list with dosing, timing, and interaction notes.

## RAG Triad Evaluation — Deep Dive

### Context Relevance

**What it measures:** Is the retrieved context relevant to the query?

**How to evaluate:**
```
For each retrieved chunk:
  Score = LLM_judge("Is this context relevant to answering: {query}?
                      Context: {chunk}
                      Score 0-10.")
```

**Clinical importance:** A retrieval system that returns therapy notes about anxiety when
asked about depression wastes LLM context window and may cause confusion.

**Common failure modes:**
- Query about "medication side effects" retrieves "medication list" (related but wrong)
- Query about "current symptoms" retrieves "historical symptoms" (temporal confusion)
- Query about "client A" retrieves notes about "client B" (metadata filtering failure)

### Groundedness

**What it measures:** Is every claim in the generated answer supported by the retrieved
context?

**How to evaluate:**
```
For each statement in the generated answer:
  Score = LLM_judge("Is this statement supported by the context?
                      Statement: {statement}
                      Context: {all_retrieved_chunks}
                      Score: supported / partially supported / not supported")
```

**Clinical importance:** This is the hallucination detector. An LLM that says "patient has
a history of diabetes" when the retrieved context mentions nothing about diabetes is
generating unsupported clinical claims. In healthcare, this is dangerous.

**Common failure modes:**
- LLM "fills in" typical clinical details not in the source (assumes standard treatment)
- LLM generalizes beyond what the note says ("likely" becomes "confirmed")
- LLM confuses negation ("denies chest pain" summarized as "chest pain")

### Answer Relevance

**What it measures:** Does the generated answer actually address the user's query?

**How to evaluate:**
```
Score = LLM_judge("Does this answer address the question: {query}?
                    Answer: {generated_answer}
                    Score 0-10.")
```

**Clinical importance:** A clinician asking "What are this patient's current risk factors?"
should get risk factors, not a general summary of the patient's history.

**Common failure modes:**
- LLM provides a comprehensive summary when a specific answer was requested
- LLM answers a related but different question
- LLM hedges so much that the answer is not actionable

### Using Triad Results to Debug

| Context Relevance | Groundedness | Answer Relevance | Problem | Fix |
|:-:|:-:|:-:|---|---|
| LOW | - | - | Bad retrieval | Fix chunking, embeddings, or query |
| HIGH | LOW | - | LLM hallucinating | Improve prompts, lower temperature |
| HIGH | HIGH | LOW | Wrong question answered | Refine prompt template |
| HIGH | HIGH | HIGH | System working well | Monitor for drift |

## Combining Techniques

In practice, these techniques compose:

1. **Sentence-window + RAG Triad:** Use sentence-window retrieval, then evaluate with the
   triad to tune window size.

2. **Auto-merge + Sentence-window:** Use auto-merge for structured sections, sentence-window
   for narrative sections. Detect document structure to choose automatically.

3. **Evaluation-driven tuning:** Use RAG triad scores to A/B test configurations:
   - Chunk size A vs. B
   - Window size 3 vs. 5
   - Merge threshold 40% vs. 60%
   - Embedding model A vs. B

## Key Takeaways for Healthcare RAG

1. **Decouple retrieval from generation.** Never assume the chunk size that works for
   embedding also works for the LLM prompt.

2. **Structure-aware retrieval is not optional for clinical documents.** Clinical documents
   have sections (HPI, Assessment, Plan) that carry semantic meaning. Use it.

3. **Evaluate relentlessly.** The RAG triad gives you three independent axes to optimize.
   A clinical RAG system that scores poorly on any axis is not production-ready.

4. **Groundedness is your safety metric.** In healthcare, an ungrounded claim is a patient
   safety risk. Optimize for groundedness before answer quality.

5. **Build evaluation into the pipeline.** Do not evaluate manually once and assume the
   system is good. Run triad evaluation on every configuration change.
