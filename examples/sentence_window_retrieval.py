"""
Sentence-Window Retrieval for Therapy Notes

Implements the sentence-window retrieval pattern: embed individual sentences
for precise retrieval, but return surrounding sentences as context for the LLM.
This is especially important for therapy notes where a single retrieved sentence
(e.g., "Client reported suicidal ideation") needs its clinical context to be
safely interpreted.

Key Concepts:
- Sentence-level embedding for precise retrieval
- Window expansion to ±N sentences for rich LLM context
- Metadata tracking for sentence position and source
"""

import re
import tempfile
from dataclasses import dataclass, field
from typing import Any

import chromadb
from chromadb.config import Settings


# ---------------------------------------------------------------------------
# Synthetic Therapy Session Transcripts
# ---------------------------------------------------------------------------

THERAPY_SESSIONS: list[dict[str, str]] = [
    {
        "session_id": "S-001",
        "client_id": "C-3001",
        "date": "2025-01-15",
        "content": (
            "Client presented today appearing fatigued with flat affect. "
            "She reported that her sleep has deteriorated over the past two weeks, "
            "waking at 3 AM most nights with racing thoughts about work. "
            "Client described feeling overwhelmed by her caseload as a nurse and "
            "expressed guilt about making a medication error last week. "
            "We explored the connection between her perfectionism and the intense "
            "shame she feels when mistakes occur. "
            "Client acknowledged that her self-worth is heavily tied to her "
            "professional performance. "
            "She denied suicidal ideation but reported passive thoughts of 'not "
            "wanting to exist' when the guilt becomes overwhelming. "
            "Safety plan was reviewed and updated. "
            "We practiced a self-compassion exercise adapted from Kristin Neff's work. "
            "Client found the exercise helpful but reported difficulty extending "
            "compassion to herself in the moment of distress. "
            "Homework assigned: daily self-compassion journal entry before bed."
        ),
    },
    {
        "session_id": "S-002",
        "client_id": "C-3001",
        "date": "2025-01-22",
        "content": (
            "Client appeared slightly more rested than last session. "
            "She reported completing the self-compassion journal on 5 of 7 days. "
            "Client stated that writing helped her recognize the harshness of her "
            "inner critic, particularly around the medication error. "
            "She disclosed that the error did not result in patient harm, but she "
            "has been unable to let go of the guilt. "
            "We used cognitive restructuring to examine the thought 'I am dangerous "
            "to my patients.' Client was able to generate the alternative thought "
            "'I made a mistake that I caught and reported, which shows "
            "responsibility, not danger.' "
            "Client's PHQ-9 score decreased from 16 to 13. "
            "Sleep has improved slightly with 3 AM awakenings reducing to 3 times "
            "this week instead of nightly. "
            "We discussed the importance of separating her identity from individual "
            "performance outcomes. "
            "Client expressed interest in exploring childhood origins of her "
            "perfectionism pattern in future sessions. "
            "No suicidal ideation reported. Passive death wishes have resolved."
        ),
    },
    {
        "session_id": "S-003",
        "client_id": "C-3002",
        "date": "2025-02-01",
        "content": (
            "Client is a 28-year-old veteran who presented for his third session. "
            "He reported increased nightmares this week, occurring 5 out of 7 nights. "
            "The nightmares involve reliving the IED explosion that killed two "
            "members of his unit. "
            "Client described hypervigilance that has worsened, particularly in "
            "crowded places like the grocery store. "
            "He reported an incident where a car backfiring caused him to drop "
            "to the ground in a parking lot. "
            "Client expressed frustration and embarrassment about the incident. "
            "We began prolonged exposure therapy with an imaginal exposure to the "
            "index trauma. "
            "Client's SUDS peaked at 85 during the exposure and decreased to 55 "
            "by the end of the 20-minute exercise. "
            "Post-exposure processing revealed significant survivor guilt — client "
            "stated 'I should have been the one who died, not them.' "
            "Client denied current suicidal ideation but endorsed that survivor "
            "guilt sometimes makes him question the value of his life. "
            "Safety plan reviewed. Client has strong protective factors including "
            "his wife and 3-year-old daughter. "
            "Between-session assignment: listen to session recording once daily."
        ),
    },
    {
        "session_id": "S-004",
        "client_id": "C-3003",
        "date": "2025-02-05",
        "content": (
            "Couples session with both partners present. "
            "Primary focus today was on rebuilding trust after partner A disclosed "
            "an emotional affair two months ago. "
            "Partner B expressed feeling betrayed and stated that trust feels "
            "'completely shattered.' "
            "Partner A acknowledged the harm caused and expressed genuine remorse. "
            "We used the Gottman Trust Revival Method framework to structure "
            "the conversation. "
            "Both partners completed the trust assessment questionnaire. "
            "Partner B scored trust at 2 out of 10; Partner A scored it at 5, "
            "indicating a perception gap. "
            "We explored what specific behaviors would help Partner B feel safer. "
            "Partner B identified transparency with phone and social media, "
            "consistent follow-through on commitments, and willingness to answer "
            "questions about the affair without defensiveness. "
            "Partner A agreed to all three conditions. "
            "We discussed that trust rebuilding is a process measured in months, "
            "not weeks, and both partners expressed commitment to the process. "
            "Homework: daily 10-minute check-in using the structured format "
            "provided."
        ),
    },
]


@dataclass
class SentenceChunk:
    """A single sentence with its positional and source metadata."""

    sentence_id: str
    text: str
    session_id: str
    client_id: str
    date: str
    position: int  # Position within the session
    total_sentences: int  # Total sentences in the session


@dataclass
class WindowResult:
    """A retrieved sentence expanded to its surrounding window."""

    center_sentence: str
    window_text: str
    window_sentences: list[str]
    center_position: int
    window_start: int
    window_end: int
    session_id: str
    client_id: str
    date: str
    similarity_score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def split_into_sentences(text: str) -> list[str]:
    """Split clinical text into sentences.

    Uses a regex-based approach that handles common clinical abbreviations.
    In production, use spaCy's sentence tokenizer with a clinical model.

    Args:
        text: The clinical text to split.

    Returns:
        List of sentences.
    """
    # Handle common clinical abbreviations to avoid false splits
    protected = text
    abbreviations = [
        "Dr.", "Mr.", "Mrs.", "Ms.", "pt.", "Pt.", "vs.", "etc.",
        "i.e.", "e.g.", "q.d.", "b.i.d.", "q.i.d.", "p.r.n.",
    ]
    placeholders: dict[str, str] = {}
    for i, abbr in enumerate(abbreviations):
        placeholder = f"__ABBR{i}__"
        placeholders[placeholder] = abbr
        protected = protected.replace(abbr, placeholder)

    # Split on sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+", protected)

    # Restore abbreviations
    restored: list[str] = []
    for sent in sentences:
        for placeholder, abbr in placeholders.items():
            sent = sent.replace(placeholder, abbr)
        sent = sent.strip()
        if sent:
            restored.append(sent)

    return restored


def create_sentence_chunks(
    sessions: list[dict[str, str]],
) -> list[SentenceChunk]:
    """Split therapy sessions into sentence-level chunks with metadata.

    Args:
        sessions: List of session dictionaries with content and metadata.

    Returns:
        List of SentenceChunk objects.
    """
    all_chunks: list[SentenceChunk] = []

    for session in sessions:
        sentences = split_into_sentences(session["content"])
        total = len(sentences)

        for i, sentence in enumerate(sentences):
            chunk = SentenceChunk(
                sentence_id=f"{session['session_id']}_sent_{i:03d}",
                text=sentence,
                session_id=session["session_id"],
                client_id=session["client_id"],
                date=session["date"],
                position=i,
                total_sentences=total,
            )
            all_chunks.append(chunk)

    return all_chunks


def build_sentence_index(
    chunks: list[SentenceChunk],
    persist_dir: str,
) -> chromadb.Collection:
    """Build a ChromaDB collection from sentence chunks.

    Args:
        chunks: List of SentenceChunk objects.
        persist_dir: Directory for ChromaDB persistence.

    Returns:
        The populated ChromaDB collection.
    """
    client = chromadb.Client(
        Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_dir,
            anonymized_telemetry=False,
        )
    )

    collection = client.get_or_create_collection(
        name="therapy_sentences",
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[c.sentence_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "session_id": c.session_id,
                "client_id": c.client_id,
                "date": c.date,
                "position": c.position,
                "total_sentences": c.total_sentences,
            }
            for c in chunks
        ],
    )

    return collection


def expand_window(
    retrieved_id: str,
    chunks: list[SentenceChunk],
    window_size: int = 2,
) -> list[SentenceChunk]:
    """Expand a retrieved sentence to its surrounding window.

    Args:
        retrieved_id: The sentence_id of the retrieved chunk.
        chunks: All sentence chunks (for window lookup).
        window_size: Number of sentences to include before and after.

    Returns:
        List of SentenceChunk objects forming the window.
    """
    # Find the retrieved chunk
    target = None
    for chunk in chunks:
        if chunk.sentence_id == retrieved_id:
            target = chunk
            break

    if target is None:
        return []

    # Get all sentences from the same session
    session_chunks = sorted(
        [c for c in chunks if c.session_id == target.session_id],
        key=lambda c: c.position,
    )

    # Calculate window boundaries
    start = max(0, target.position - window_size)
    end = min(target.total_sentences - 1, target.position + window_size)

    # Return the window
    return [c for c in session_chunks if start <= c.position <= end]


def sentence_window_search(
    query: str,
    collection: chromadb.Collection,
    all_chunks: list[SentenceChunk],
    n_results: int = 3,
    window_size: int = 2,
) -> list[WindowResult]:
    """Perform sentence-window retrieval.

    1. Retrieve top-k sentences by similarity
    2. Expand each to its surrounding window
    3. Return window results with metadata

    Args:
        query: The search query.
        collection: ChromaDB collection of sentences.
        all_chunks: All sentence chunks for window expansion.
        n_results: Number of sentences to retrieve.
        window_size: Window expansion size (±N sentences).

    Returns:
        List of WindowResult objects.
    """
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    window_results: list[WindowResult] = []

    for i in range(len(results["ids"][0])):
        sentence_id = results["ids"][0][i]
        center_text = results["documents"][0][i]
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        similarity = 1 - distance

        # Expand to window
        window_chunks = expand_window(sentence_id, all_chunks, window_size)
        window_sentences = [c.text for c in window_chunks]
        window_text = " ".join(window_sentences)

        window_start = window_chunks[0].position if window_chunks else 0
        window_end = window_chunks[-1].position if window_chunks else 0

        window_results.append(
            WindowResult(
                center_sentence=center_text,
                window_text=window_text,
                window_sentences=window_sentences,
                center_position=metadata["position"],
                window_start=window_start,
                window_end=window_end,
                session_id=metadata["session_id"],
                client_id=metadata["client_id"],
                date=metadata["date"],
                similarity_score=similarity,
                metadata=metadata,
            )
        )

    return window_results


def demo_sentence_window_retrieval() -> None:
    """Demonstrate sentence-window retrieval on therapy notes."""
    print("=" * 70)
    print("SENTENCE-WINDOW RETRIEVAL — Therapy Notes")
    print("=" * 70)

    persist_dir = tempfile.mkdtemp(prefix="sentence_window_")

    try:
        # Step 1: Create sentence chunks
        print("\n--- Step 1: Splitting sessions into sentences ---")
        chunks = create_sentence_chunks(THERAPY_SESSIONS)
        print(f"Created {len(chunks)} sentence chunks from "
              f"{len(THERAPY_SESSIONS)} sessions")

        for session in THERAPY_SESSIONS:
            session_chunks = [c for c in chunks if c.session_id == session["session_id"]]
            print(f"  {session['session_id']}: {len(session_chunks)} sentences")

        # Step 2: Build index
        print("\n--- Step 2: Building sentence-level index ---")
        collection = build_sentence_index(chunks, persist_dir)
        print(f"Indexed {collection.count()} sentences in ChromaDB")

        # Step 3: Query — Suicidal ideation (critical clinical query)
        print("\n--- Step 3: Query — Suicidal ideation risk ---")
        query = "Does the client have suicidal thoughts or self-harm risk?"

        # Compare: sentence-only vs. sentence-window
        print(f"\nQuery: '{query}'")

        # Sentence-only (what basic RAG would return)
        raw_results = collection.query(
            query_texts=[query], n_results=3,
            include=["documents", "metadatas", "distances"],
        )
        print("\n  [Sentence-Only Retrieval (Basic RAG)]")
        for i, doc in enumerate(raw_results["documents"][0]):
            sim = 1 - raw_results["distances"][0][i]
            sid = raw_results["metadatas"][0][i]["session_id"]
            print(f"  {i + 1}. ({sim:.3f}) [{sid}] {doc}")

        # Sentence-window (advanced RAG)
        window_results = sentence_window_search(
            query, collection, chunks, n_results=3, window_size=2
        )
        print("\n  [Sentence-Window Retrieval (Window=±2)]")
        for i, wr in enumerate(window_results):
            print(f"\n  Result {i + 1} (sim: {wr.similarity_score:.3f}) "
                  f"[{wr.session_id}]")
            print(f"  Center sentence: {wr.center_sentence}")
            print(f"  Window (positions {wr.window_start}-{wr.window_end}):")
            for j, sent in enumerate(wr.window_sentences):
                marker = " >>>" if sent == wr.center_sentence else "    "
                print(f"  {marker} {sent}")

        # Step 4: Query — Treatment progress
        print("\n--- Step 4: Query — Treatment progress ---")
        query2 = "Is the client improving with treatment?"
        window_results2 = sentence_window_search(
            query2, collection, chunks, n_results=2, window_size=2
        )
        print(f"\nQuery: '{query2}'")
        for i, wr in enumerate(window_results2):
            print(f"\n  Result {i + 1} (sim: {wr.similarity_score:.3f}) "
                  f"[{wr.session_id}, {wr.client_id}]")
            print(f"  Center: {wr.center_sentence}")
            print(f"  Window: {wr.window_text[:300]}...")

        # Step 5: Query — Trauma exposure
        print("\n--- Step 5: Query — Trauma and PTSD symptoms ---")
        query3 = "combat trauma nightmares hypervigilance"
        window_results3 = sentence_window_search(
            query3, collection, chunks, n_results=2, window_size=3
        )
        print(f"\nQuery: '{query3}'")
        for i, wr in enumerate(window_results3):
            print(f"\n  Result {i + 1} (sim: {wr.similarity_score:.3f}) "
                  f"[{wr.session_id}]")
            print(f"  Center: {wr.center_sentence}")
            print(f"  Window ({len(wr.window_sentences)} sentences):")
            for sent in wr.window_sentences:
                marker = " >>>" if sent == wr.center_sentence else "    "
                print(f"  {marker} {sent}")

        # Summary
        print("\n" + "=" * 70)
        print("KEY INSIGHT")
        print("=" * 70)
        print("Sentence-window retrieval retrieves on the specific relevant")
        print("sentence but delivers surrounding clinical context. For risk")
        print("assessment queries, this ensures the LLM sees protective factors,")
        print("safety plans, and qualifiers alongside the risk indicator.")

    finally:
        import shutil
        shutil.rmtree(persist_dir, ignore_errors=True)


if __name__ == "__main__":
    demo_sentence_window_retrieval()
