def synthesize(query, passages, entities):
    bullets = "\n".join(f"- {p}" for p in passages)
    ents = ", ".join(entities) if entities else "N/A"
    return f"Query: {query}\nEntities: {ents}\nEvidence:\n{bullets}\nAnswer: "            f"{passages[0] if passages else 'No evidence'}"
