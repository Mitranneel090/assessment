# Graph-RAG Implementation Decisions

## Bugs Fixed

### 1. Missing Return Value in `graph_proximity_score` (retriever.py:17)
**Issue**: The function calculated the proximity score but had a bare `return` statement without returning the computed score.
**Fix**: Changed `return` to `return score` to properly return the accumulated proximity score.

### 2. Undefined Variable `known` (retriever.py:25)
**Issue**: The `answer_query` function called `detect_query_entities(query, known)` with an undefined variable `known`.
**Fix**: Replaced with `list(G.nodes())` to pass the graph nodes (entities) as the known entities to search in.

### 3. Reversed Weights in Hybrid Scoring (retriever.py:32)
**Issue**: The hybrid score calculation was `w_text * g + w_graph * t`, mixing up text scores (t) and graph scores (g) with their weights.
**Fix**: Corrected to `w_text * t + w_graph * g`, properly weighting text-based TF-IDF scores (0.7 weight) and graph-based proximity scores (0.3 weight).

### 4. Incorrect Variable Used in Score Tuple (retriever.py:33)
**Issue**: The line `hybrid.append((i, w))` used undefined variable `w` instead of the calculated score `s`.
**Fix**: Changed to `hybrid.append((i, s))` to append the correct hybrid score.

### 5. Incorrect Sorting Direction (retriever.py:34)
**Issue**: Used `reverse=False`, which sorts scores in ascending order. This retrieves the lowest-scoring documents.
**Fix**: Added explicit sort key and changed to `reverse=True` to sort by score in descending order, retrieving the highest-scoring documents first.

### 6. Tuple Unpacking Error (retriever.py:35)
**Issue**: Line `for _, i in hybrid[:k]` unpacked indices incorrectly. Should unpack `(index, score)` correctly.
**Fix**: Changed to `for i, _ in hybrid[:k]` to correctly extract the line index from each tuple.

## Hybrid Scoring Strategy

The retrieval system combines two complementary scoring approaches:

1. **TF-IDF Text Score (70% weight)**: Uses scikit-learn's TfidfVectorizer to compute term frequency-inverse document frequency scores, capturing semantic relevance.

2. **Graph Proximity Score (30% weight)**: Computes a graph-based score based on:
   - Exact entity matches (score +1.0)
   - Shortest path distances in the knowledge graph (score += 1.0/(1+d) for distance d)
   - This captures structural relationships between entities

The hybrid score is calculated as: `score = 0.7 * tfidf_score + 0.3 * graph_proximity_score`

## Entity Operation Design

### merge_entities
- Consolidates two entities into a new unified entity
- Combines edges from both source entities to the target
- Updates edge weights by summing them
- Updates entity link index to reflect the merge

### split_entity
- Decomposes an entity into multiple new entities (given as a dict with aliases)
- Distributes edges to new entities, proportionally dividing edge weights
- Updates entity link index to map aliases to their respective entities

### rename_entity
- Simple relabeling that preserves all structural properties
- Uses NetworkX's `relabel_nodes` for efficient graph relabeling
- Updates entity link index consistently

All operations maintain consistency across three data structures:
- The knowledge graph (G): Entity nodes and weighted relationships
- The TF-IDF index (D): Text-based document scores
- The entity link index (E): Mappings from documents to contained entities

## Test Results

All test assertions passed successfully:
- ✓ Query 1: Correctly identifies "Microsoft" integrating OpenAI models
- ✓ Query 2: After merge, surfaces "Azure" hosting information
- ✓ Query 3: After rename, retrieves founder info for renamed entity
- ✓ Entity split operations complete without errors
