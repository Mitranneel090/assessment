import numpy as np
import networkx as nx

def graph_proximity_score(G, query_ents, line_ents):
    if not query_ents: return 0.0
    score = 0.0
    for qe in query_ents:
        for le in line_ents:
            if qe == le:
                score += 1.0
            elif G.has_node(qe) and G.has_node(le):
                try:
                    d = nx.shortest_path_length(G, qe, le, weight=None)
                    score += 1.0 / (1.0 + d)
                except nx.NetworkXNoPath:
                    pass
    return score 

def detect_query_entities(query, known_ents):
    return [e for e in known_ents if e in query]

def answer_query(state, query, k=3, w_text=0.7, w_graph=0.3):
    D, E, G = state["D"], state["E"], state["G"]
    text_scores = state["tfidf"](query)
    known_ents = list(G.nodes())
    q_ents = detect_query_entities(query, known_ents)

    hybrid = []
    for i, line in enumerate(D["lines"]):
        line_ents = E[i]
        g = graph_proximity_score(G, q_ents, line_ents)
        t = text_scores[i]
        s = w_text * t + w_graph * g
        hybrid.append((s, i))
    hybrid.sort(reverse=True, key=lambda x: x[0])
    top = [D["lines"][i] for _, i in hybrid[:k]]

    from synth import synthesize
    return synthesize(query, top, q_ents)
