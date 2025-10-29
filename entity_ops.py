import networkx as nx

def _ensure_node(G, name):
    if not G.has_node(name):
        G.add_node(name)

def _deduplicate_list(lst):
    """Remove duplicates while preserving order."""
    seen = set()
    result = []
    for item in lst:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result

def merge_entities(state, e1, e2, new_name):
    """Merge two entities into one, combining their graph edges and updating all references."""
    G = state["G"]
    _ensure_node(G, e1); _ensure_node(G, e2)
    _ensure_node(G, new_name)
    
    # Merge edges from both entities to the new entity
    for e in (e1, e2):
        if not G.has_node(e):
            continue
        for nbr, data in list(G[e].items()):
            w = data.get("w", 1)
            if nbr == new_name: continue
            if nbr in (e1, e2):
                # Don't create edges between merged entities
                continue
            if G.has_edge(new_name, nbr):
                G[new_name][nbr]["w"] += w
            else:
                G.add_edge(new_name, nbr, w=w)
    
    # Remove old entities from graph
    for e in (e1, e2):
        if e != new_name and G.has_node(e):
            G.remove_node(e)
    
    # Update entity link index
    E = state["E"]
    for i, ents in E.items():
        updated = [new_name if x in (e1, e2) else x for x in ents]
        E[i] = _deduplicate_list(updated)

def split_entity(state, e, parts):
    """Split one entity into multiple entities, distributing edges and updating references."""
    G = state["G"]
    if not G.has_node(e):
        # Entity doesn't exist in graph, but we should still add the new entities
        for new_e in parts.keys():
            _ensure_node(G, new_e)
    else:
        # Store neighbors before removing the node
        neighbors = list(G[e].items())
        G.remove_node(e)
        
        # Create new entities and distribute edges
        for new_e in parts.keys():
            G.add_node(new_e)
            for nbr, data in neighbors:
                if nbr in parts.keys():
                    # Don't create edges between the split parts
                    continue
                w = max(1, data.get("w", 1) // len(parts))
                if G.has_edge(new_e, nbr):
                    G[new_e][nbr]["w"] += w
                else:
                    G.add_edge(new_e, nbr, w=w)
    
    # Update entity link index
    E = state["E"]
    all_aliases = {a for a_list in parts.values() for a in a_list}
    
    for i, ents in E.items():
        replaced = []
        for x in ents:
            if x == e:
                # Replace original entity with first split part
                replaced.append(list(parts.keys())[0])
            elif x in all_aliases:
                # Replace alias with corresponding target entity
                for tgt, aliases in parts.items():
                    if x in aliases:
                        replaced.append(tgt)
                        break
            else:
                replaced.append(x)
        E[i] = _deduplicate_list(replaced)

def rename_entity(state, e, new_name):
    """Rename an entity, updating all references in graph and entity links."""
    G = state["G"]
    if not G.has_node(e):
        # If entity doesn't exist, just create the new one
        _ensure_node(G, new_name)
        return
    
    # Relabel node in graph
    nx.relabel_nodes(G, {e: new_name}, copy=False)
    
    # Update entity link index
    E = state["E"]
    for i, ents in E.items():
        E[i] = [new_name if x == e else x for x in ents]
