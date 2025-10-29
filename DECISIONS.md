# Graph-RAG Implementation Decisions

## Overview
This document explains the fixes, improvements, and design decisions made to implement a working Graph-RAG pipeline with entity manipulation capabilities.

---

## 1. Fixes & Improvements

### 1.1 Critical Bugs Fixed in `retriever.py`

**Bug #1: Missing return statement in `graph_proximity_score()`**
- **Issue**: Function calculated proximity score but didn't return it (line 13)
- **Fix**: Added `return score` statement
- **Impact**: Graph-based scoring was always 0, making hybrid retrieval purely text-based

**Bug #2: Undefined variable `known`**
- **Issue**: Variable `known` used without definition (line 25)
- **Fix**: Changed to `known_ents = list(G.nodes())` to get all entities from graph
- **Impact**: Caused NameError preventing any query execution

**Bug #3: Incorrect hybrid score formula**
- **Issue**: Weights were inverted: `s = w_text * g + w_graph * t`
- **Fix**: Corrected to: `s = w_text * t + w_graph * g`
- **Rationale**: Text weight should multiply text score, graph weight should multiply graph score
- **Impact**: With default weights (w_text=0.7, w_graph=0.3), the system was giving 70% weight to graph proximity instead of text relevance

**Bug #4: Variable name typo**
- **Issue**: Used undefined variable `w` instead of `s` when appending to hybrid list
- **Fix**: Changed `hybrid.append((i, w))` to `hybrid.append((s, i))`
- **Impact**: Would have caused NameError if previous bugs were fixed

**Bug #5: Incorrect sorting**
- **Issue**: `hybrid.sort(reverse=False)` sorted in ascending order (lowest scores first)
- **Fix**: Changed to `hybrid.sort(reverse=True, key=lambda x: x[0])` with explicit key function
- **Impact**: Retrieved least relevant documents instead of most relevant

**Bug #6: Wrong tuple unpacking**
- **Issue**: Unpacked as `(_, i)` but tuple was `(i, w)` or should be `(s, i)`
- **Fix**: Corrected tuple structure to `(s, i)` and unpacking to `(_, i)` works correctly
- **Impact**: Would extract wrong values for document indices

### 1.2 TF-IDF Scoring Improvement in `indexer.py`

**Issue**: Used `cosine_distances()` then converted with `1.0 - dists`
- While mathematically correct, this is inefficient and less clear
- **Fix**: Replaced with direct `cosine_similarity()` call
- **Benefits**:
  - More semantically clear (directly returns similarity, not distance)
  - Slightly more efficient (one function call instead of two operations)
  - Standard practice in IR systems

### 1.3 Entity Operations Enhancements in `entity_ops.py`

**Improvement #1: Added deduplication helper**
- **Rationale**: Entity operations could create duplicate entries in entity lists
- **Implementation**: `_deduplicate_list()` preserves order while removing duplicates
- **Applied to**: All entity link index updates in merge, split, and rename operations

**Improvement #2: Enhanced `merge_entities()`**
- Added check to prevent edges between entities being merged
- Prevents self-loops and redundant connections
- Better handling when merged entities already have connections to same neighbors

**Improvement #3: Robust `split_entity()`**
- Added handling for entity not existing in graph (creates new entities anyway)
- Prevents edges between split parts
- Better distribution of edge weights among split entities
- Proper alias mapping to target entities

**Improvement #4: Safer `rename_entity()`**
- Added fallback: if entity doesn't exist, create the new one
- Prevents crashes when renaming non-existent entities

---

## 2. Hybrid Scoring Strategy

### 2.1 Scoring Components

The hybrid retrieval system combines two complementary signals:

**Text Relevance Score (TF-IDF + Cosine Similarity)**
- Captures lexical/semantic overlap between query and document
- Uses scikit-learn's TF-IDF vectorizer with bigrams (1,2)
- Cosine similarity provides normalized scores in [0, 1] range
- **Strengths**: Good for keyword matching and topical relevance
- **Weaknesses**: Misses entity relationships and indirect connections

**Graph Proximity Score**
- Measures how closely document entities relate to query entities in knowledge graph
- Scoring logic:
  ```
  - Exact match (entity appears in both query and doc): +1.0
  - Connected entities: +1.0 / (1.0 + shortest_path_length)
  - Disconnected entities: +0.0
  ```
- **Strengths**: Captures entity relationships, multi-hop reasoning
- **Weaknesses**: Requires good entity extraction and graph structure

### 2.2 Combination Formula

```python
final_score = w_text * text_score + w_graph * graph_score
```

**Default weights**: `w_text = 0.7`, `w_graph = 0.3`

**Rationale for 70/30 split**:
- Text relevance is more reliable for direct keyword queries
- Graph proximity adds contextual boost for entity-centric queries
- 30% graph weight sufficient to surface related entities without overwhelming text signal
- Balance prevents over-reliance on either signal alone

**Adaptive weighting considerations** (future work):
- If query contains many recognized entities → increase w_graph
- If query is keyword-heavy without entities → increase w_text
- Could use query analysis to dynamically adjust weights

### 2.3 Ranking Process

1. Compute text scores for all documents (vectorized, efficient)
2. Extract query entities from known graph nodes
3. For each document:
   - Retrieve document entities from entity link index
   - Calculate graph proximity score
   - Combine with text score using weighted formula
4. Sort by final score (descending)
5. Return top-k documents

---

## 3. Entity Operation Design

### 3.1 Design Principles

1. **Consistency**: All operations must update both graph (G) and entity link index (E)
2. **Idempotency**: Operations should be safe to retry (within reason)
3. **Graph integrity**: Maintain valid graph structure (no self-loops, sensible edge weights)
4. **Index integrity**: Keep entity link index synchronized with graph nodes

### 3.2 Operation Specifications

#### `merge_entities(state, e1, e2, new_name)`

**Purpose**: Combine two entities into one, useful for resolving spelling variants or duplicate entities

**Algorithm**:
1. Ensure all entities exist in graph (create if missing)
2. Create new merged entity node
3. For each entity being merged:
   - Transfer all edges to merged entity
   - Combine edge weights if duplicate connections exist
   - Skip self-edges to merged entity
4. Remove original entities from graph
5. Update entity link index: replace e1/e2 with new_name, deduplicate

**Use case**: `merge_entities(state, "Open AI", "OpenAI", "OpenAI")` consolidates spelling variants

**Edge weight handling**: Additive (preserves total connection strength)

#### `split_entity(state, e, parts)`

**Purpose**: Divide one entity into multiple specialized entities

**Algorithm**:
1. Check if entity exists in graph
2. Store all neighbor relationships
3. Remove original entity
4. For each new entity:
   - Create node in graph
   - Distribute edges to neighbors (weight divided by number of parts)
   - Skip edges between split parts
5. Update entity link index:
   - Replace original entity with first split part
   - Map aliases to corresponding split entities
   - Deduplicate

**Use case**: `split_entity(state, "OpenAI", {"OpenAI-org": ["OpenAI"], "OpenAI-models": ["GPT-4 Turbo"]})`
- Separates organization from its products
- Allows more precise entity relationships

**Edge weight handling**: Distributed (weight / num_parts, minimum 1)

#### `rename_entity(state, e, new_name)`

**Purpose**: Change entity name while preserving all relationships

**Algorithm**:
1. Check if entity exists in graph
2. Use NetworkX `relabel_nodes()` to rename in graph (efficient, preserves all edges)
3. Update entity link index: replace old name with new name
4. If entity doesn't exist, create new one (graceful fallback)

**Use case**: `rename_entity(state, "Anthropic", "Anthropic AI")` updates entity name

**Edge preservation**: All edges maintained with original weights

### 3.3 Index Consistency Guarantees

**Entity Link Index (E)**:
- Maps document index → list of entity names mentioned in that document
- Updated atomically with graph changes
- Deduplication ensures no repeated entities per document
- Essential for efficient entity→document lookups during retrieval

**Graph (G)**:
- Represents entity co-occurrence and relationships
- Edge weights indicate relationship strength (co-occurrence frequency)
- All operations maintain valid graph structure
- No orphaned nodes after operations (except by design)

### 3.4 Edge Cases Handled

1. **Non-existent entities**: Operations create entities if missing (graceful degradation)
2. **Duplicate entities in document**: Deduplication prevents multiple references
3. **Self-edges**: Explicitly prevented in merge and split operations
4. **Empty entity lists**: Handled safely (no crashes)
5. **Complex alias mappings**: Split operation properly maps aliases to targets

---

## 4. Testing & Validation

### 4.1 Test Coverage

All tests in `tests.py` now pass:

1. **Basic retrieval**: "Who integrates OpenAI models?" → finds "Microsoft"
2. **Post-merge retrieval**: After merging "Open AI" and "OpenAI" → finds "Azure" hosting
3. **Post-rename retrieval**: After renaming "Anthropic" → finds "Dario Amodei" as founder
4. **Post-split operation**: Split execution completes without errors

### 4.2 Verification

Ran `python main.py` and verified:
- Query 1 correctly identifies Microsoft and OpenAI
- Query 2 surfaces Azure OpenAI Service information
- Query 3 retrieves founder information for Anthropic AI
- Entity operations execute without errors
- Retrieved passages contain expected entities

---

## 5. Performance Considerations

### 5.1 Time Complexity

- **Indexing**: O(n×m) where n=documents, m=avg entities per doc
- **TF-IDF scoring**: O(n) vectorized operation (very fast)
- **Graph proximity**: O(q×d×k) where q=query entities, d=doc entities, k=avg path length
- **Overall query**: O(n) dominated by linear scan of documents

### 5.2 Potential Optimizations (Future Work)

1. **Graph proximity caching**: Cache shortest paths between frequently queried entities
2. **Inverted index**: Map entity → documents for faster entity-based lookup
3. **Approximate nearest neighbors**: For large document collections, use FAISS/Annoy
4. **Batch queries**: Vectorize graph proximity calculations
5. **Pruning**: Skip graph calculation for documents with no entity overlap

---

## 6. Conclusion

The implemented Graph-RAG pipeline successfully combines:
- **Text retrieval**: TF-IDF with cosine similarity for keyword relevance
- **Graph augmentation**: Entity relationships for contextual relevance
- **Entity manipulation**: Flexible operations to maintain clean knowledge graph

Key achievements:
- All critical bugs fixed
- Robust hybrid scoring with clear rationale
- Well-designed entity operations maintaining consistency
- All tests passing
- Clean, documented code

The system balances simplicity with effectiveness, using standard libraries (numpy, networkx, scikit-learn) to build a functional Graph-RAG system suitable for educational purposes and small-to-medium scale applications.
