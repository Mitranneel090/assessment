# Graph-RAG with Entity Manipulation

### Objective
Implement a mini Graph-RAG pipeline that builds a knowledge graph from text, supports entity operations, and answers questions using hybrid retrieval (TF-IDF + graph proximity).

### Tasks
1. Fix retrieval quality (TF-IDF scoring bug).
2. Implement entity manipulation operations:
   - merge_entities
   - split_entity
   - rename_entity
3. Improve graph proximity calculation and ensure all indices remain consistent.
4. Make `python tests.py` pass.

### ⚙️ Allowed Libraries
`numpy`, `networkx`, `regex` or `re`, `scikit-learn`

### Deliverables
- Updated code
- A short `DECISIONS.md` explaining:
  - Fixes & improvements
  - Hybrid scoring strategy
  - Entity operation design
