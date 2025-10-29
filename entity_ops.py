import networkx as nx

def _ensure_node(G, name):
    if not G.has_node(name):
        G.add_node(name)

def merge_entities(state, e1, e2, new_name):
    G = state["G"]
    _ensure_node(G, e1); _ensure_node(G, e2)
    _ensure_node(G, new_name)
    for e in (e1, e2):
        for nbr, data in list(G[e].items()):
            w = data.get("w", 1)
            if nbr == new_name: continue
            if G.has_edge(new_name, nbr):
                G[new_name][nbr]["w"] += w
            else:
                G.add_edge(new_name, nbr, w=w)
    for e in (e1, e2):
        if e != new_name and G.has_node(e):
            G.remove_node(e)
    E = state["E"]
    for i, ents in E.items():
        E[i] = [new_name if x in (e1, e2) else x for x in ents]

def split_entity(state, e, parts):
    G = state["G"]
    if not G.has_node(e): return
    neighbors = list(G[e].items())
    G.remove_node(e)
    for new_e in parts.keys():
        G.add_node(new_e)
        for nbr, data in neighbors:
            w = max(1, data.get("w",1)//len(parts))
            if G.has_edge(new_e, nbr):
                G[new_e][nbr]["w"] += w
            else:
                G.add_edge(new_e, nbr, w=w)
    E = state["E"]
    all_aliases = {a for a_list in parts.values() for a in a_list}
    for i, ents in E.items():
        replaced = []
        for x in ents:
            if x == e:
                replaced.append(list(parts.keys())[0])
            elif x in all_aliases:
                for tgt, aliases in parts.items():
                    if x in aliases:
                        replaced.append(tgt)
                        break
            else:
                replaced.append(x)
        E[i] = replaced

def rename_entity(state, e, new_name):
    G = state["G"]
    if not G.has_node(e): return
    nx.relabel_nodes(G, {e: new_name}, copy=False)
    E = state["E"]
    for i, ents in E.items():
        E[i] = [new_name if x == e else x for x in ents]
