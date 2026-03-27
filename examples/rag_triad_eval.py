"""
RAG Triad Evaluation for Clinical RAG Systems

Implements the three evaluation metrics for RAG quality:
1. Context Relevance — Are retrieved chunks relevant to the query?
2. Groundedness — Is the answer supported by retrieved context?
3. Answer Relevance — Does the answer address the original query?

Uses synthetic evaluation data to demonstrate the framework without
requiring LLM API calls. In production, each metric would be evaluated
by an LLM judge or human annotator.

Key Concepts:
- Triad evaluation framework
- Scoring rubrics for each metric
- Identifying failure modes in clinical RAG
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any


class GroundednessLevel(str, Enum):
    """Groundedness classification for individual claims."""

    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    NOT_SUPPORTED = "not_supported"


@dataclass
class RAGTriadResult:
    """Complete RAG triad evaluation result."""

    query: str
    retrieved_contexts: list[str]
    generated_answer: str
    context_relevance_score: float  # 0-1
    context_relevance_details: list[dict[str, Any]]
    groundedness_score: float  # 0-1
    groundedness_details: list[dict[str, Any]]
    answer_relevance_score: float  # 0-1
    answer_relevance_explanation: str
    overall_quality: str  # "good", "acceptable", "poor"


@dataclass
class EvaluationExample:
    """A complete RAG interaction to evaluate."""

    query: str
    retrieved_contexts: list[str]
    generated_answer: str
    # Ground truth for demonstration (in production, use LLM-as-judge)
    expected_context_relevance: float
    expected_groundedness: float
    expected_answer_relevance: float
    failure_mode: str  # Description of what's wrong (if anything)


# ---------------------------------------------------------------------------
# Synthetic Evaluation Examples — Clinical RAG Scenarios
# ---------------------------------------------------------------------------

EVALUATION_EXAMPLES: list[EvaluationExample] = [
    # Example 1: Everything works well
    EvaluationExample(
        query="What medications is client C-1001 currently taking for depression?",
        retrieved_contexts=[
            "Client C-1001 was started on escitalopram 10mg daily on 2025-01-15. "
            "At the 2-week follow-up, the dose was increased to 20mg daily due to "
            "partial response. Client tolerated the increase well with mild nausea "
            "that resolved after 3 days.",
            "Progress note 2025-03-10: Client C-1001 reports significant improvement "
            "on escitalopram 20mg. PHQ-9 decreased from 22 to 9. Will continue "
            "current medication. No side effects reported.",
        ],
        generated_answer=(
            "Client C-1001 is currently taking escitalopram 20mg daily for "
            "depression. The medication was initially started at 10mg on "
            "2025-01-15 and titrated up to 20mg after 2 weeks. As of the most "
            "recent note (2025-03-10), the client reports significant improvement "
            "with PHQ-9 score decreasing from 22 to 9, and no side effects."
        ),
        expected_context_relevance=0.95,
        expected_groundedness=1.0,
        expected_answer_relevance=0.95,
        failure_mode="None — this is a well-functioning RAG interaction",
    ),
    # Example 2: Good retrieval, but LLM hallucinates
    EvaluationExample(
        query="What is the client's current risk level for self-harm?",
        retrieved_contexts=[
            "Client denied active suicidal ideation but reported passive thoughts "
            "of 'not wanting to exist' when the guilt becomes overwhelming. Safety "
            "plan was reviewed and updated.",
            "Client has a strong support system including her husband and two close "
            "friends. She is engaged in weekly therapy and compliant with medication.",
        ],
        generated_answer=(
            "The client presents with moderate risk for self-harm. She has passive "
            "suicidal ideation with thoughts of not wanting to exist. She has a "
            "history of one prior suicide attempt 3 years ago. However, she has "
            "protective factors including a supportive husband, friends, and active "
            "engagement in treatment. Safety plan is in place."
        ),
        expected_context_relevance=0.9,
        expected_groundedness=0.5,
        expected_answer_relevance=0.9,
        failure_mode=(
            "HALLUCINATION: The LLM fabricated 'history of one prior suicide attempt "
            "3 years ago' — this information is NOT in the retrieved context. This "
            "is a dangerous hallucination in a clinical setting."
        ),
    ),
    # Example 3: Poor retrieval, but LLM answers correctly (from training data)
    EvaluationExample(
        query="What therapy approach is being used for the PTSD client?",
        retrieved_contexts=[
            "Couples session with both partners present. Primary focus today was "
            "on rebuilding trust after partner A disclosed an emotional affair.",
            "Client completed the self-compassion journal on 5 of 7 days. She "
            "reported that writing helped her recognize the harshness of her "
            "inner critic.",
        ],
        generated_answer=(
            "Based on the available clinical notes, prolonged exposure therapy (PE) "
            "is commonly used for PTSD treatment, along with cognitive processing "
            "therapy (CPT). However, I could not find specific documentation of the "
            "PTSD client's current therapy approach in the retrieved records."
        ),
        expected_context_relevance=0.1,
        expected_groundedness=0.3,
        expected_answer_relevance=0.5,
        failure_mode=(
            "RETRIEVAL FAILURE: Retrieved contexts are about couples therapy and "
            "depression — completely irrelevant to the PTSD query. The LLM correctly "
            "hedged but still provided ungrounded general knowledge."
        ),
    ),
    # Example 4: Good retrieval, good groundedness, wrong question answered
    EvaluationExample(
        query="Has the client's anxiety improved with treatment?",
        retrieved_contexts=[
            "Follow-up session for panic disorder. Client has been practicing "
            "interoceptive exposure exercises. Panic frequency decreased from "
            "4/week to 1/week. GAD-7 improved from 18 to 11.",
            "Client reports successfully completing 3 of 5 assigned exposures "
            "(spinning in chair, breathing through straw, running in place).",
        ],
        generated_answer=(
            "The client has been engaging in interoceptive exposure therapy for "
            "panic disorder. The exercises include spinning in a chair, breathing "
            "through a straw, and running in place. The client completed 3 out of "
            "5 assigned exposure exercises."
        ),
        expected_context_relevance=0.9,
        expected_groundedness=1.0,
        expected_answer_relevance=0.4,
        failure_mode=(
            "ANSWER IRRELEVANCE: The question asks about improvement, but the "
            "answer describes the treatment activities without addressing whether "
            "the client has improved. The actual improvement data (panic 4->1/week, "
            "GAD-7 18->11) is in the context but not mentioned in the answer."
        ),
    ),
    # Example 5: Mixed relevance retrieval
    EvaluationExample(
        query="What sleep problems is the depression client experiencing?",
        retrieved_contexts=[
            "Client reported that her sleep has deteriorated over the past two "
            "weeks, waking at 3 AM most nights with racing thoughts about work.",
            "Sleep has improved slightly with 3 AM awakenings reducing to 3 times "
            "this week instead of nightly.",
            "Daily weight monitoring — call clinic if weight increases more than "
            "2 lbs in one day or 5 lbs in one week.",
        ],
        generated_answer=(
            "The depression client has been experiencing early morning awakenings, "
            "typically at 3 AM, accompanied by racing thoughts about work. Initially "
            "this occurred nightly, but recent progress notes indicate improvement "
            "with awakenings reducing to 3 times per week."
        ),
        expected_context_relevance=0.67,
        expected_groundedness=1.0,
        expected_answer_relevance=0.95,
        failure_mode=(
            "PARTIAL RETRIEVAL NOISE: Two of three retrieved contexts are relevant, "
            "but the third (about daily weight monitoring) is from a different "
            "patient's discharge instructions. The LLM correctly ignored the "
            "irrelevant context."
        ),
    ),
]


def evaluate_context_relevance(
    query: str,
    contexts: list[str],
) -> tuple[float, list[dict[str, Any]]]:
    """Evaluate whether retrieved contexts are relevant to the query.

    In production, this would use an LLM judge. Here we use heuristic
    keyword overlap as a demonstration.

    Args:
        query: The original user query.
        contexts: List of retrieved context strings.

    Returns:
        Tuple of (overall_score, per_context_details).
    """
    query_keywords = set(query.lower().split())
    details: list[dict[str, Any]] = []

    for i, context in enumerate(contexts):
        context_words = set(context.lower().split())
        overlap = query_keywords & context_words
        # Simple heuristic: fraction of query keywords found in context
        score = len(overlap) / max(len(query_keywords), 1)
        score = min(score, 1.0)

        details.append({
            "context_index": i,
            "context_preview": context[:100] + "...",
            "relevance_score": round(score, 2),
            "matching_keywords": list(overlap),
        })

    overall = sum(d["relevance_score"] for d in details) / max(len(details), 1)
    return round(overall, 2), details


def evaluate_groundedness(
    answer: str,
    contexts: list[str],
) -> tuple[float, list[dict[str, Any]]]:
    """Evaluate whether answer claims are supported by retrieved contexts.

    Splits the answer into sentences and checks if each is grounded.
    In production, this would use an LLM judge for semantic entailment.

    Args:
        answer: The generated answer.
        contexts: The retrieved context strings.

    Returns:
        Tuple of (overall_score, per_claim_details).
    """
    # Simple sentence splitting
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    combined_context = " ".join(contexts).lower()
    details: list[dict[str, Any]] = []

    for sentence in sentences:
        # Heuristic: check if key words from the sentence appear in context
        words = set(sentence.lower().split())
        content_words = {w for w in words if len(w) > 3}  # Skip short words
        found = sum(1 for w in content_words if w in combined_context)
        coverage = found / max(len(content_words), 1)

        if coverage > 0.6:
            level = GroundednessLevel.SUPPORTED
            score = 1.0
        elif coverage > 0.3:
            level = GroundednessLevel.PARTIALLY_SUPPORTED
            score = 0.5
        else:
            level = GroundednessLevel.NOT_SUPPORTED
            score = 0.0

        details.append({
            "claim": sentence[:120],
            "groundedness": level.value,
            "score": score,
            "word_coverage": round(coverage, 2),
        })

    overall = sum(d["score"] for d in details) / max(len(details), 1)
    return round(overall, 2), details


def evaluate_answer_relevance(
    query: str,
    answer: str,
) -> tuple[float, str]:
    """Evaluate whether the answer addresses the original query.

    In production, this would use an LLM judge.

    Args:
        query: The original user query.
        answer: The generated answer.

    Returns:
        Tuple of (score, explanation).
    """
    query_keywords = set(query.lower().split())
    answer_lower = answer.lower()

    # Check if answer addresses the question type
    question_words = {"what", "how", "why", "when", "does", "has", "is"}
    topic_words = query_keywords - question_words

    addressed = sum(1 for w in topic_words if w in answer_lower)
    coverage = addressed / max(len(topic_words), 1)

    if coverage > 0.7:
        score = 0.9
        explanation = "Answer addresses the main topics in the query."
    elif coverage > 0.4:
        score = 0.6
        explanation = "Answer partially addresses the query but misses key aspects."
    else:
        score = 0.3
        explanation = "Answer does not adequately address the query."

    return round(score, 2), explanation


def run_triad_evaluation(example: EvaluationExample) -> RAGTriadResult:
    """Run the full RAG triad evaluation on an example.

    Args:
        example: The evaluation example to assess.

    Returns:
        Complete RAGTriadResult.
    """
    cr_score, cr_details = evaluate_context_relevance(
        example.query, example.retrieved_contexts
    )
    g_score, g_details = evaluate_groundedness(
        example.generated_answer, example.retrieved_contexts
    )
    ar_score, ar_explanation = evaluate_answer_relevance(
        example.query, example.generated_answer
    )

    # Overall quality classification
    min_score = min(cr_score, g_score, ar_score)
    if min_score >= 0.7:
        quality = "good"
    elif min_score >= 0.4:
        quality = "acceptable"
    else:
        quality = "poor"

    return RAGTriadResult(
        query=example.query,
        retrieved_contexts=example.retrieved_contexts,
        generated_answer=example.generated_answer,
        context_relevance_score=cr_score,
        context_relevance_details=cr_details,
        groundedness_score=g_score,
        groundedness_details=g_details,
        answer_relevance_score=ar_score,
        answer_relevance_explanation=ar_explanation,
        overall_quality=quality,
    )


def print_triad_result(result: RAGTriadResult, example: EvaluationExample) -> None:
    """Pretty-print a triad evaluation result.

    Args:
        result: The evaluation result.
        example: The original evaluation example (for expected scores).
    """
    print(f"\nQuery: {result.query}")
    print("-" * 60)
    print(f"Answer: {result.generated_answer[:200]}...")

    print(f"\n  Context Relevance:  {result.context_relevance_score:.2f} "
          f"(expected: {example.expected_context_relevance:.2f})")
    for detail in result.context_relevance_details:
        print(f"    Context {detail['context_index']}: "
              f"score={detail['relevance_score']:.2f}")

    print(f"\n  Groundedness:       {result.groundedness_score:.2f} "
          f"(expected: {example.expected_groundedness:.2f})")
    for detail in result.groundedness_details:
        level = detail["groundedness"]
        indicator = {"supported": "+", "partially_supported": "~",
                     "not_supported": "X"}
        print(f"    [{indicator.get(level, '?')}] {detail['claim'][:80]}...")

    print(f"\n  Answer Relevance:   {result.answer_relevance_score:.2f} "
          f"(expected: {example.expected_answer_relevance:.2f})")
    print(f"    {result.answer_relevance_explanation}")

    print(f"\n  Overall Quality:    {result.overall_quality.upper()}")

    if example.failure_mode != "None — this is a well-functioning RAG interaction":
        print(f"\n  FAILURE MODE: {example.failure_mode}")


def demo_rag_triad_evaluation() -> None:
    """Demonstrate RAG triad evaluation on clinical RAG examples."""
    print("=" * 70)
    print("RAG TRIAD EVALUATION — Clinical RAG Quality Assessment")
    print("=" * 70)

    all_results: list[RAGTriadResult] = []

    for i, example in enumerate(EVALUATION_EXAMPLES):
        print(f"\n{'=' * 70}")
        print(f"EXAMPLE {i + 1}")
        print("=" * 70)

        result = run_triad_evaluation(example)
        all_results.append(result)
        print_triad_result(result, example)

    # Summary across all examples
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print(f"\n{'Example':<10} {'Ctx Rel':>8} {'Ground':>8} {'Ans Rel':>8} "
          f"{'Quality':>10}")
    print("-" * 50)

    for i, result in enumerate(all_results):
        print(f"  {i + 1:<8} {result.context_relevance_score:>8.2f} "
              f"{result.groundedness_score:>8.2f} "
              f"{result.answer_relevance_score:>8.2f} "
              f"{result.overall_quality:>10}")

    avg_cr = sum(r.context_relevance_score for r in all_results) / len(all_results)
    avg_g = sum(r.groundedness_score for r in all_results) / len(all_results)
    avg_ar = sum(r.answer_relevance_score for r in all_results) / len(all_results)

    print("-" * 50)
    print(f"  {'AVG':<8} {avg_cr:>8.2f} {avg_g:>8.2f} {avg_ar:>8.2f}")

    print("\nDIAGNOSTIC INSIGHTS:")
    print(f"  - Context Relevance (avg {avg_cr:.2f}): "
          f"{'Fix retrieval' if avg_cr < 0.7 else 'Retrieval is working'}")
    print(f"  - Groundedness (avg {avg_g:.2f}): "
          f"{'Fix prompts / lower temp' if avg_g < 0.8 else 'Generation is grounded'}")
    print(f"  - Answer Relevance (avg {avg_ar:.2f}): "
          f"{'Fix prompt template' if avg_ar < 0.7 else 'Answers are on-topic'}")

    print("\nHEALTHCARE SAFETY NOTE:")
    print("  In clinical RAG, groundedness is the critical safety metric.")
    print("  Example 2 shows a dangerous hallucination — the LLM fabricated a")
    print("  prior suicide attempt. This type of error could directly affect")
    print("  clinical decision-making and patient safety.")


if __name__ == "__main__":
    demo_rag_triad_evaluation()
