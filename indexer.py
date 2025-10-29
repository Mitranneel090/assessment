import re, numpy as np, networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances  

CAP = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)\b")

def extract_entities(text):
    cands = set(m.group(1).strip() for m in CAP.finditer(text))
    stop = {"Graph", "Retrieval", "Service", "Turbo", "AI"}
    return sorted([c for c in cands if c not in stop])

def extract_relations(lines, entities, window=1):
    edges = []
    for line in lines:
        present = [e for e in entities if e in line]
        for i, e1 in enumerate(present):
            for e2 in present[i+1:i+1+window]:
                if e1 != e2:
                    edges.append((e1, e2))
    return edges

def build_graph(entities, edges):
    G = nx.Graph()
    G.add_nodes_from(entities)
    for u, v in edges:
        if G.has_edge(u, v):
            G[u][v]["w"] += 1
        else:
            G.add_edge(u, v, w=1)
    return G

def build_tfidf_index(lines):
    vec = TfidfVectorizer(min_df=1, ngram_range=(1,2))
    X = vec.fit_transform(lines)
    return {"vectorizer": vec, "X": X, "lines": lines}

def build_entity_link_index(lines, entities):
    link = {}
    for i, line in enumerate(lines):
        link[i] = [e for e in entities if e in line]
    return link

def build_index(path):
    text = open(path, "r", encoding="utf-8").read()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    entities = extract_entities(text)
    edges = extract_relations(lines, entities)
    G = build_graph(entities, edges)
    D = build_tfidf_index(lines)
    E = build_entity_link_index(lines, entities)

    def tfidf_scores(query):
        q = D["vectorizer"].transform([query])
        dists = cosine_distances(q, D["X"]).ravel()
        return 1.0 - dists  

    return {"G": G, "D": D, "E": E, "tfidf": tfidf_scores}
