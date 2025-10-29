from indexer import build_index
from entity_ops import merge_entities, split_entity, rename_entity
from retriever import answer_query

if __name__ == "__main__":
    state = build_index("corpus.txt")
    print("Q1:", answer_query(state, "Who integrates OpenAI models?"))
    merge_entities(state, "OpenAI", "Open AI", new_name="OpenAI")
    print("Q2:", answer_query(state, "What services host OpenAI models?"))
    rename_entity(state, "Anthropic", "Anthropic AI")
    print("Q3:", answer_query(state, "Who co-founded Anthropic?"))
