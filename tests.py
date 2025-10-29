from indexer import build_index
from entity_ops import merge_entities, split_entity, rename_entity
from retriever import answer_query

def run():
    state = build_index("corpus.txt")
    q1 = answer_query(state, "Who integrates OpenAI models?")
    assert "Microsoft" in q1, "Should find Microsoft integrates OpenAI models"

    merge_entities(state, "Open AI", "OpenAI", "OpenAI")
    q2 = answer_query(state, "What services host OpenAI models?")
    assert "Azure" in q2, "Should surface Azure hosting"

    rename_entity(state, "Anthropic", "Anthropic AI")
    q3 = answer_query(state, "Who co-founded Anthropic?")
    assert "Dario Amodei" in q3, "Should retrieve founder info"

    split_entity(state, "OpenAI", {"OpenAI-org": ["OpenAI"], "OpenAI-models": ["GPT-4 Turbo"]})
    print("All assertions passed.")

if __name__ == "__main__":
    run()
