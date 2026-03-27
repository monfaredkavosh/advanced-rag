"""
Auto-Merging Retrieval for Hierarchical Clinical Documents

Implements hierarchical document chunking with auto-merge logic: when
multiple child chunks from the same parent section are retrieved, the system
merges up to the parent chunk for richer context.

This is especially useful for structured clinical documents like discharge
summaries and intake assessments that have natural section hierarchies.

Key Concepts:
- Hierarchical chunk tree (document -> section -> paragraph)
- Leaf-node embedding for precise retrieval
- Auto-merge logic to expand to parent when threshold is met
"""

import tempfile
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import chromadb
from chromadb.config import Settings


# ---------------------------------------------------------------------------
# Synthetic Structured Clinical Document
# ---------------------------------------------------------------------------

DISCHARGE_SUMMARY_SECTIONS: dict[str, list[str]] = {
    "CHIEF_COMPLAINT": [
        "Patient is a 52-year-old male presenting with a 3-day history of "
        "worsening shortness of breath, orthopnea, and bilateral lower "
        "extremity edema.",
        "He was last seen in the cardiology clinic 6 weeks ago at which time "
        "his heart failure was considered well-managed on current medications.",
    ],
    "HISTORY_OF_PRESENT_ILLNESS": [
        "The patient reports progressive dyspnea on exertion beginning "
        "approximately one week ago, initially only with climbing stairs but "
        "now occurring with minimal activity such as walking to the bathroom.",
        "He developed orthopnea 3 days ago requiring 3 pillows to sleep and "
        "has had paroxysmal nocturnal dyspnea on two occasions.",
        "He noticed bilateral ankle swelling 4 days ago that has progressed "
        "to involve both calves.",
        "The patient admits to dietary indiscretion over the holidays with "
        "significant sodium intake and reports running out of furosemide "
        "5 days ago and not refilling the prescription.",
        "He denies chest pain, palpitations, fever, cough, or recent illness.",
    ],
    "HOSPITAL_COURSE": [
        "Patient was admitted to the cardiac telemetry unit and started on "
        "IV furosemide 40mg BID with strict I&O monitoring.",
        "Over the first 48 hours he had a net negative fluid balance of 4.2 "
        "liters with significant improvement in dyspnea and edema.",
        "BNP decreased from 1850 pg/mL on admission to 620 pg/mL by day 3.",
        "Echocardiogram showed EF 30% (decreased from 35% on prior study "
        "6 months ago), moderate mitral regurgitation, and dilated left "
        "ventricle.",
        "Cardiology was consulted and recommended uptitration of sacubitril/"
        "valsartan and addition of dapagliflozin per latest HFrEF guidelines.",
        "Patient was transitioned to oral furosemide 60mg BID (increased from "
        "prior 40mg BID) on day 3 with continued diuresis.",
    ],
    "DISCHARGE_MEDICATIONS": [
        "Sacubitril/valsartan 49/51mg BID (uptitrated from 24/26mg).",
        "Carvedilol 12.5mg BID (unchanged).",
        "Furosemide 60mg BID (increased from 40mg BID).",
        "Spironolactone 25mg daily (unchanged).",
        "Dapagliflozin 10mg daily (NEW — SGLT2 inhibitor per HFrEF guidelines).",
        "Potassium chloride 20mEq daily (unchanged).",
        "Atorvastatin 40mg at bedtime (unchanged).",
        "Aspirin 81mg daily (unchanged).",
    ],
    "DISCHARGE_INSTRUCTIONS": [
        "Daily weight monitoring — call clinic if weight increases more than "
        "2 lbs in one day or 5 lbs in one week.",
        "Sodium restriction to less than 2 grams per day — detailed dietary "
        "handout provided.",
        "Fluid restriction to 1.5 liters per day.",
        "Do not miss or delay medication refills — set up automatic pharmacy "
        "refill for furosemide.",
        "Activity: walk 15-20 minutes daily as tolerated, avoid heavy lifting.",
        "Follow-up with cardiology in 1 week, primary care in 2 weeks.",
    ],
}


@dataclass
class HierarchicalChunk:
    """A chunk within the document hierarchy."""

    chunk_id: str
    text: str
    level: str  # "section" or "paragraph"
    section_name: str
    parent_id: Optional[str]
    children_ids: list[str] = field(default_factory=list)
    position_in_parent: int = 0


def build_hierarchy(
    sections: dict[str, list[str]],
) -> dict[str, HierarchicalChunk]:
    """Build a hierarchical chunk tree from document sections.

    Level 0: Full document (not stored, implied)
    Level 1: Sections (CHIEF_COMPLAINT, HPI, etc.)
    Level 2: Paragraphs within sections (leaf nodes for embedding)

    Args:
        sections: Dictionary mapping section names to lists of paragraphs.

    Returns:
        Dictionary mapping chunk_id to HierarchicalChunk.
    """
    chunks: dict[str, HierarchicalChunk] = {}

    for section_name, paragraphs in sections.items():
        section_id = f"section_{section_name.lower()}"
        section_text = " ".join(paragraphs)

        section_chunk = HierarchicalChunk(
            chunk_id=section_id,
            text=section_text,
            level="section",
            section_name=section_name,
            parent_id=None,
            children_ids=[],
            position_in_parent=0,
        )

        for i, paragraph in enumerate(paragraphs):
            para_id = f"para_{section_name.lower()}_{i:03d}"
            para_chunk = HierarchicalChunk(
                chunk_id=para_id,
                text=paragraph,
                level="paragraph",
                section_name=section_name,
                parent_id=section_id,
                position_in_parent=i,
            )
            chunks[para_id] = para_chunk
            section_chunk.children_ids.append(para_id)

        chunks[section_id] = section_chunk

    return chunks


def index_leaf_nodes(
    chunks: dict[str, HierarchicalChunk],
    persist_dir: str,
) -> chromadb.Collection:
    """Index only leaf nodes (paragraphs) in ChromaDB.

    Args:
        chunks: The hierarchical chunk dictionary.
        persist_dir: ChromaDB persistence directory.

    Returns:
        ChromaDB collection with indexed leaf nodes.
    """
    client = chromadb.Client(
        Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_dir,
            anonymized_telemetry=False,
        )
    )

    collection = client.get_or_create_collection(
        name="clinical_hierarchy",
        metadata={"hnsw:space": "cosine"},
    )

    # Only index leaf nodes (paragraphs)
    leaves = {k: v for k, v in chunks.items() if v.level == "paragraph"}

    collection.add(
        ids=[c.chunk_id for c in leaves.values()],
        documents=[c.text for c in leaves.values()],
        metadatas=[
            {
                "section_name": c.section_name,
                "parent_id": c.parent_id or "",
                "position_in_parent": c.position_in_parent,
                "level": c.level,
            }
            for c in leaves.values()
        ],
    )

    return collection


def auto_merge_retrieve(
    query: str,
    collection: chromadb.Collection,
    chunks: dict[str, HierarchicalChunk],
    n_results: int = 5,
    merge_threshold: float = 0.4,
) -> list[dict[str, Any]]:
    """Retrieve with auto-merging: when enough children from a parent are
    retrieved, merge up to the parent chunk.

    Args:
        query: Search query.
        collection: ChromaDB collection of leaf nodes.
        chunks: Full hierarchy for merge lookup.
        n_results: Number of leaf nodes to retrieve.
        merge_threshold: Fraction of children that triggers a merge.

    Returns:
        List of result dictionaries (either merged sections or paragraphs).
    """
    # Step 1: Retrieve leaf nodes
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_ids = results["ids"][0]
    retrieved_docs = results["documents"][0]
    retrieved_metas = results["metadatas"][0]
    retrieved_dists = results["distances"][0]

    # Step 2: Group retrieved leaves by parent
    parent_hits: dict[str, list[str]] = {}
    for rid, meta in zip(retrieved_ids, retrieved_metas):
        parent_id = meta.get("parent_id", "")
        if parent_id:
            parent_hits.setdefault(parent_id, []).append(rid)

    # Step 3: Check merge condition for each parent
    merged_parents: set[str] = set()
    final_results: list[dict[str, Any]] = []

    for parent_id, child_ids in parent_hits.items():
        parent_chunk = chunks.get(parent_id)
        if parent_chunk is None:
            continue

        total_children = len(parent_chunk.children_ids)
        retrieved_count = len(child_ids)
        fraction = retrieved_count / total_children if total_children > 0 else 0

        if fraction >= merge_threshold:
            # Merge up to parent
            merged_parents.add(parent_id)
            final_results.append({
                "type": "merged_section",
                "chunk_id": parent_id,
                "text": parent_chunk.text,
                "section_name": parent_chunk.section_name,
                "merged_from": child_ids,
                "merge_ratio": f"{retrieved_count}/{total_children} "
                               f"({fraction:.0%})",
            })

    # Step 4: Include non-merged leaf results
    for rid, doc, meta, dist in zip(
        retrieved_ids, retrieved_docs, retrieved_metas, retrieved_dists
    ):
        parent_id = meta.get("parent_id", "")
        if parent_id not in merged_parents:
            final_results.append({
                "type": "leaf_paragraph",
                "chunk_id": rid,
                "text": doc,
                "section_name": meta.get("section_name", ""),
                "similarity": 1 - dist,
            })

    return final_results


def demo_auto_merge() -> None:
    """Demonstrate auto-merging retrieval on a discharge summary."""
    print("=" * 70)
    print("AUTO-MERGING RETRIEVAL — Hierarchical Clinical Document")
    print("=" * 70)

    persist_dir = tempfile.mkdtemp(prefix="auto_merge_")

    try:
        # Step 1: Build hierarchy
        print("\n--- Step 1: Building document hierarchy ---")
        chunks = build_hierarchy(DISCHARGE_SUMMARY_SECTIONS)

        sections = {k: v for k, v in chunks.items() if v.level == "section"}
        paragraphs = {k: v for k, v in chunks.items() if v.level == "paragraph"}
        print(f"Hierarchy: {len(sections)} sections, {len(paragraphs)} paragraphs")

        for sec_id, sec in sections.items():
            print(f"  {sec.section_name}: {len(sec.children_ids)} paragraphs")

        # Step 2: Index leaf nodes
        print("\n--- Step 2: Indexing leaf nodes ---")
        collection = index_leaf_nodes(chunks, persist_dir)
        print(f"Indexed {collection.count()} paragraphs")

        # Step 3: Query that should trigger merge (medications)
        print("\n--- Step 3: Query — Medication changes ---")
        query1 = "What medications were changed during this hospitalization?"
        results1 = auto_merge_retrieve(
            query1, collection, chunks, n_results=6, merge_threshold=0.4
        )
        _print_auto_merge_results(query1, results1)

        # Step 4: Query that should trigger merge (hospital course)
        print("\n--- Step 4: Query — Hospital treatment and course ---")
        query2 = "How was the patient treated during the hospital stay?"
        results2 = auto_merge_retrieve(
            query2, collection, chunks, n_results=6, merge_threshold=0.4
        )
        _print_auto_merge_results(query2, results2)

        # Step 5: Query that should NOT trigger merge (specific question)
        print("\n--- Step 5: Query — Specific finding ---")
        query3 = "What was the ejection fraction on echocardiogram?"
        results3 = auto_merge_retrieve(
            query3, collection, chunks, n_results=3, merge_threshold=0.4
        )
        _print_auto_merge_results(query3, results3)

        # Step 6: Compare with and without merging
        print("\n--- Step 6: Impact of merge threshold ---")
        query4 = "discharge instructions and follow-up plan"
        for threshold in [0.2, 0.4, 0.6, 0.8]:
            results = auto_merge_retrieve(
                query4, collection, chunks,
                n_results=5, merge_threshold=threshold,
            )
            merged_count = sum(1 for r in results if r["type"] == "merged_section")
            leaf_count = sum(1 for r in results if r["type"] == "leaf_paragraph")
            print(f"  Threshold {threshold:.0%}: "
                  f"{merged_count} merged sections, {leaf_count} leaf paragraphs")

        print("\n" + "=" * 70)
        print("KEY INSIGHT")
        print("=" * 70)
        print("Auto-merging dynamically adjusts context granularity based on")
        print("the query. Broad queries about medications merge up to the full")
        print("medications section. Specific queries about one lab value return")
        print("just the relevant paragraph. The LLM always gets the right level")
        print("of context.")

    finally:
        import shutil
        shutil.rmtree(persist_dir, ignore_errors=True)


def _print_auto_merge_results(
    query: str,
    results: list[dict[str, Any]],
) -> None:
    """Pretty-print auto-merge retrieval results.

    Args:
        query: The original query.
        results: List of retrieval results.
    """
    print(f"\nQuery: '{query}'")
    print("-" * 60)
    for i, result in enumerate(results):
        if result["type"] == "merged_section":
            print(f"\n  Result {i + 1} [MERGED SECTION: {result['section_name']}]")
            print(f"  Merge ratio: {result['merge_ratio']}")
            print(f"  Merged from: {result['merged_from']}")
            print(f"  Full section text ({len(result['text'])} chars):")
            print(f"    {result['text'][:300]}...")
        else:
            sim = result.get("similarity", 0)
            print(f"\n  Result {i + 1} [LEAF: {result['section_name']}] "
                  f"(sim: {sim:.3f})")
            print(f"    {result['text'][:200]}...")


if __name__ == "__main__":
    demo_auto_merge()
