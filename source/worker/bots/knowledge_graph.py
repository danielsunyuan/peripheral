"""Construct a bounded graph from story-level entity annotations."""

def _merge_entities(target: dict[str, dict], entities: list[dict]) -> None:
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        name = (entity.get('name') or '').strip()
        if not name:
            continue
        key = name.lower()
        incoming_rank = entity.get('rank')
        incoming_conf = float(entity.get('confidence', 0.5) or 0.5)
        existing = target.get(key)
        if existing is None:
            row = {'name': name, 'rank': incoming_rank, 'confidence': incoming_conf, '_mentions': 1}
            target[key] = row
            continue
        existing['_mentions'] += 1
        if incoming_rank is not None and (existing.get('rank') is None or incoming_rank < existing.get('rank')):
            existing['rank'] = incoming_rank
        existing['confidence'] = max(float(existing.get('confidence', 0.5)), incoming_conf)

def _sorted_entities(entity_map: dict[str, dict]) -> list[dict]:
    ranked = sorted(entity_map.values(), key=lambda e: (e['rank'] if e.get('rank') is not None else 999, -float(e.get('confidence', 0.5)), -int(e.get('_mentions', 1)), e.get('name', '').lower()))
    for entity in ranked:
        entity.pop('_mentions', None)
    return ranked

def build_graph(items):
    people, organisations = {}, {}
    for item in items:
        entities = item.get("entity_data") or {}
        _merge_entities(people, entities.get("persons", []))
        _merge_entities(organisations, entities.get("organisations", []))
    persons = _sorted_entities(people)[:8]
    orgs = _sorted_entities(organisations)[:8]
    if not persons and not orgs:
        return None
    nodes: list[dict] = []
    node_ids: set[str] = set()
    def _add_node(ntype: str, entity: dict) -> str:
        name = entity.get('name', '').strip()
        nid = f'{ntype}:{name.lower()}'
        if nid not in node_ids:
            node: dict = {'id': nid, 'type': ntype, 'name': name}
            conf = entity.get('confidence')
            if conf is not None:
                node['confidence'] = float(conf)
            nodes.append(node)
            node_ids.add(nid)
        return nid
    person_ids = [_add_node('person', p) for p in persons]
    org_ids = [_add_node('organisation', o) for o in orgs]
    edges: list[dict] = []
    def _conf(entity: dict) -> float:
        return float(entity.get('confidence', 0.5))
    for i, pid in enumerate(person_ids):
        for j, oid in enumerate(org_ids):
            edges.append({'source': pid, 'target': oid, 'weight': round(_conf(persons[i]) * _conf(orgs[j]), 4), 'type': 'co_occurrence'})
    top_pairs = sorted(edges, key=lambda e: e['weight'], reverse=True)[:3]
    return dict(nodes=nodes, edges=edges, top_pairs=top_pairs)
