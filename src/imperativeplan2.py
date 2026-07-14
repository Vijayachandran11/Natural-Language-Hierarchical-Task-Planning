"""
IMPERATIVE PLANNING PIPELINE — Parallel/Sequential Hybrid (v3)
===============================================================

KEY CHANGES FROM v2:
  1. INPUT:  Accepts the HTT object with temporal_relations ALREADY POPULATED
             by extract_temporal_relations() from the LTL planner module.
             No re-parsing or clean HTT text needed.

  2. PARALLEL DETECTION:
             At every subtask group (siblings under a parent), we inspect the
             HTT temporal_relations to decide:

             - If sibling A has a "before B" relation  → SEQUENTIAL  (→p)
             - If no ordering exists between siblings  → PARALLEL    (∧)

             This mirrors the whiteboard image:
               Sequential : [(4→5) →p 2] → [(6→7) →p 3] →p 1
               Parallel   : [(4→5) →p 2] ∧ [(6→7) →p 3] →p 1

  3. SCHEMA GENERATION:
             build_execution_schema() produces the bracket notation tree that
             shows how subtasks compose into parent tasks, and whether
             sibling groups are connected by → (sequential) or ∧ (parallel).

  4. EXECUTION:
             run_imperative_pipeline() handles both modes:
             - Sequential  : actions execute one-by-one; state threads through
             - Parallel    : branches execute with the SAME initial state;
                             their effects are MERGED into a combined post-state

Architecture:
    LTL Planner output (HTT with temporal_relations already set)
            │
            ▼
    [Imperative Branch — pick+place NOT merged]
            │
            ├── detect_parallel_groups()   ← reads .temporal_relations
            ├── build_execution_schema()   ← bracket notation as in image
            ├── build_action_schemas()     ← pre/eff per leaf
            ├── infer_initial_state()      ← reachable(X), free(Y) only
            └── run_imperative_pipeline()  ← seq OR parallel execution
                        │
                        ▼
            compare_pipelines()  ← hybrid LTL vs Imperative summary
"""

import re
from copy import deepcopy

# ── Import from existing HTT pipeline ─────────────────────────────────────
try:
    from vijay3 import (
        HTTNode, ACTION_LIBRARY, _parse_obj_loc,
        generate_valid_htt, build_htt_from_text,
        merge_pick_place_leaves, flatten_to_3_levels,
        validate_htt, count_nodes,
        extract_temporal_relations,
        convert_to_sc_ltl,
        print_htt,
    )
    PIPELINE_AVAILABLE = True
except ImportError:
    PIPELINE_AVAILABLE = False
    print("⚠  vijay3.py not found — running in STANDALONE mode with mock HTT.")


# ═══════════════════════════════════════════════════════════════════════════
# UTILITY — Deep Copy
# ═══════════════════════════════════════════════════════════════════════════

def deep_copy_htt(node):
    """Recursively deep-copy an HTTNode tree."""
    new_node = HTTNode(node.task_id, node.description)
    new_node.temporal_relations = list(node.temporal_relations)
    for child in node.children:
        new_node.add_child(deep_copy_htt(child))
    return new_node


# ═══════════════════════════════════════════════════════════════════════════
# UTILITY — Purge stale temporal relations after merge_pick_place_leaves()
#
# WHY THIS IS NEEDED:
#   merge_pick_place_leaves() deletes "Place X" leaf nodes from the tree
#   but does NOT clean up temporal_relations that reference those deleted IDs.
#
#   Example after merge:
#     node 1.3 had relation (1.3.1 → 1.3.2)
#     After merge, 1.3.2 is deleted from the tree.
#     convert_to_sc_ltl() builds id_to_sym from LIVE nodes only.
#     Looking up '1.3.2' in id_to_sym → KeyError: '1.3.2'
#
#   Fix: call purge_stale_relations(ltl_root) AFTER merge_pick_place_leaves()
#        and BEFORE convert_to_sc_ltl().
# ═══════════════════════════════════════════════════════════════════════════

def _collect_live_ids(node, bucket=None):
    """Return the set of task_id strings for every node currently in the tree."""
    if bucket is None:
        bucket = set()
    bucket.add(node.task_id)
    for child in node.children:
        _collect_live_ids(child, bucket)
    return bucket


def purge_stale_relations(root):
    """
    Walk every node and remove temporal_relation tuples (before_id, after_id)
    where either ID no longer exists in the tree.

    Call AFTER merge_pick_place_leaves() and BEFORE convert_to_sc_ltl().
    """
    live_ids = _collect_live_ids(root)

    def _purge(node):
        before  = node.temporal_relations
        cleaned = [(a, b) for (a, b) in before
                   if a in live_ids and b in live_ids]
        dropped = [(a, b) for (a, b) in before
                   if a not in live_ids or b not in live_ids]
        if dropped:
            print(f"  [purge_stale] {node.task_id}: dropped {dropped}")
        node.temporal_relations = cleaned
        for child in node.children:
            _purge(child)

    _purge(root)


# ═══════════════════════════════════════════════════════════════════════════
# STEP A — Collect All Temporal Relations From the Entire HTT
# ═══════════════════════════════════════════════════════════════════════════

def collect_all_relations(node, bucket=None):
    """
    Recursively gather ALL (before_id, after_id) pairs from every node
    in the HTT.  These are already populated by extract_temporal_relations()
    in the LTL planner — we just read them here.
    """
    if bucket is None:
        bucket = []
    bucket.extend(node.temporal_relations)
    for child in node.children:
        collect_all_relations(child, bucket)
    return bucket


# ═══════════════════════════════════════════════════════════════════════════
# STEP A2 — Fix Reversed / Missing Pick→Place Ordering in Imperative Branch
#
# The LTL planner's temporal extractor sometimes produces reversed relations
# for pick/place pairs (e.g. place→pick instead of pick→place).
# This function enforces the physical invariant:
#   For every (pick_tid, place_tid) pair operating on the SAME object,
#   pick_tid MUST come before place_tid in all_relations.
#
# Fix applied directly to the HTT node's temporal_relations list so that
# detect_parallel_groups() and topological sort both see correct ordering.
# ═══════════════════════════════════════════════════════════════════════════

def fix_pick_place_order(imp_root, schemas):
    """
    Enforce pick-before-place ordering for every (pick, place) pair
    that shares the same held object.

    Steps:
      1. Build a map: object → {pick_tid, place_tid} from schemas.
      2. For each object that has BOTH a pick and a place leaf:
         a. Remove any relation (place_tid → pick_tid)  [reversed]
         b. Add relation (pick_tid → place_tid) if not already present.
      3. Corrections are applied to the HTT node that owns each relation
         AND to the flat all_relations list passed in.

    Returns the corrected all_relations list.
    """
    # Build object → pick/place tid maps
    obj_pick  = {}   # object_name → pick task_id
    obj_place = {}   # object_name → place task_id

    for tid, schema in schemas.items():
        atype = schema.get("action_type", "")
        if atype == "pick":
            for eff in schema.get("eff", []):
                m = re.match(r'^holding\((.+)\)$', eff.strip().lower())
                if m:
                    obj_pick[m.group(1).strip()] = tid
        elif atype == "place":
            for pre in schema.get("pre", []):
                m = re.match(r'^holding\((.+)\)$', pre.strip().lower())
                if m:
                    obj_place[m.group(1).strip()] = tid

    corrections = []   # (bad_a, bad_b, good_a, good_b)
    for obj in obj_pick:
        if obj in obj_place:
            pick_tid  = obj_pick[obj]
            place_tid = obj_place[obj]
            corrections.append((pick_tid, place_tid))

    # Apply corrections to every node in the HTT
    all_pairs = set()
    def _walk(node):
        all_pairs.update(node.temporal_relations)
        for child in node.children:
            _walk(child)
    _walk(imp_root)

    fixed = []
    removed_count = 0
    added_count   = 0

    for (pick_tid, place_tid) in corrections:
        bad = (place_tid, pick_tid)   # reversed pair
        good = (pick_tid, place_tid)  # correct pair

        if bad in all_pairs:
            # Remove the reversed relation from every node that holds it
            def _remove_bad(node):
                if bad in node.temporal_relations:
                    node.temporal_relations.remove(bad)
                for child in node.children:
                    _remove_bad(child)
            _remove_bad(imp_root)
            all_pairs.discard(bad)
            print(f"  ⚠  [fix_pick_place] Removed REVERSED relation: "
                  f"{place_tid}(“Place”) →before→ {pick_tid}(“Pick”) for object '{obj if obj in obj_pick else '?'}'")
            removed_count += 1

        if good not in all_pairs:
            # Add correct pick→place relation on the lowest common parent
            pick_node  = find_node(imp_root, pick_tid)
            place_node = find_node(imp_root, place_tid)
            # Find parent that has both as descendants or direct children
            # Simplest: add on the root (always visible to topo-sort)
            imp_root.temporal_relations.append(good)
            all_pairs.add(good)
            print(f"  ➕  [fix_pick_place] Added CORRECT relation: "
                  f"{pick_tid}(“Pick”) →before→ {place_tid}(“Place”)")
            added_count += 1

    if removed_count == 0 and added_count == 0:
        print(f"  ✔  [fix_pick_place] All pick→place orderings are correct.")

    # Rebuild flat all_relations from the now-corrected HTT
    return collect_all_relations(imp_root)




# ═══════════════════════════════════════════════════════════════════════════
# STEP B — Detect Parallel vs Sequential Groups
#
# For a list of sibling node IDs under the same parent:
#   • If ANY ordering relation exists between two siblings → SEQUENTIAL
#   • If NO ordering relation exists between any pair     → PARALLEL
#
# Mixed case (some ordered, some not) → topological sort; truly unordered
# siblings within the sort are treated as a parallel sub-group.
# ═══════════════════════════════════════════════════════════════════════════

def detect_parallel_groups(sibling_ids, all_relations):
    """
    FIXED (v5) — Component-based parallel/sequential detection.

    KEY INSIGHT:
      Old logic:  if ANY edge among siblings → treat ALL as sequential  ❌
      New logic:  find INDEPENDENT CONNECTED COMPONENTS first, then:
                  - siblings in the SAME component are sequential (they depend on each other)
                  - siblings in DIFFERENT components are PARALLEL (no dependency)

    Example — "plates, mugs, utensils in any order":
      Relations: 1.1.1→1.1.4 (pick→place plates)
                 1.1.2→1.1.5 (pick→place mugs)
                 1.1.3→1.1.6 (pick→place utensils)

      Components: {1.1.1,1.1.4}  {1.1.2,1.1.5}  {1.1.3,1.1.6}
      Result: 3 independent sequential chains → run PARALLEL across them

      Correct plan:
        [PARALLEL] pick_plates ∧ pick_mugs ∧ pick_utensils
        [PARALLEL] place_plates ∧ place_mugs ∧ place_utensils

    Algorithm:
      1. Build directed edge graph among siblings only
      2. Find undirected connected components (bi-directional BFS)
      3. Each component gets its own topo-sort (sequential within)
      4. Multiple components → caller schedules them in parallel
      5. Single component   → single sequential group (no parallelism)
      6. No edges at all    → all siblings parallel (one parallel group)
    """
    sid_set = set(sibling_ids)

    # ── Step 1: Build directed + undirected edge graph ────────────────────
    adj_fwd = {s: [] for s in sibling_ids}   # directed: for topo-sort
    adj_bwd = {s: [] for s in sibling_ids}   # reverse:  for component BFS
    in_deg  = {s: 0  for s in sibling_ids}
    seen    = set()

    for (a, b) in all_relations:
        if a in sid_set and b in sid_set and (a, b) not in seen:
            seen.add((a, b))
            adj_fwd[a].append(b)
            adj_bwd[b].append(a)
            in_deg[b] += 1

    # ── Step 2: Find connected components (undirected BFS) ────────────────
    visited    = set()
    components = []   # each entry: list of sibling_ids in that component

    for start in sibling_ids:
        if start in visited:
            continue
        comp  = []
        stack = [start]
        while stack:
            n = stack.pop()
            if n in visited:
                continue
            visited.add(n)
            comp.append(n)
            for nb in adj_fwd[n] + adj_bwd[n]:
                if nb not in visited:
                    stack.append(nb)
        # Preserve original tree order within component
        comp_sorted = [s for s in sibling_ids if s in set(comp)]
        components.append(comp_sorted)

    # ── Step 3: Handle edge cases ─────────────────────────────────────────
    if not seen:
        # No edges at all → every sibling is independent → fully parallel
        return [{"mode": "parallel", "ids": list(sibling_ids)}]

    # ── Step 4: Topo-sort within each component ───────────────────────────
    def _topo_sort(comp):
        local_indeg = {s: in_deg[s] for s in comp}
        comp_set    = set(comp)
        queue       = sorted([s for s in comp if local_indeg[s] == 0],
                             key=comp.index)
        ordered = []
        while queue:
            n = queue.pop(0)
            ordered.append(n)
            for nb in adj_fwd[n]:
                if nb in comp_set:
                    local_indeg[nb] -= 1
                    if local_indeg[nb] == 0:
                        queue.append(nb)
                        queue.sort(key=comp.index)
        if len(ordered) != len(comp):
            # Cycle detected — fall back to tree order
            print(f"  ⚠  [detect_parallel] Cycle in component — using tree order.")
            return comp
        return ordered

    groups = []
    for comp in components:
        ordered = _topo_sort(comp)
        mode    = "sequential"   # always sequential within a component
        groups.append({"mode": mode, "ids": ordered})

    # ── Step 5: Return result ─────────────────────────────────────────────
    # If only 1 component → single sequential group
    # If multiple components → caller will treat them as parallel branches
    if len(groups) == 1:
        return groups   # [{"mode": "sequential", "ids": [...all...]}]
    else:
        print(f"  ℹ  [detect_parallel] {len(groups)} independent component(s) "
              f"→ parallel across components, sequential within each")
        return groups   # multiple groups, each sequential internally


# ═══════════════════════════════════════════════════════════════════════════
# STEP C — Leaf Extraction
# ═══════════════════════════════════════════════════════════════════════════

def extract_primitives(node):
    """Return all leaf HTTNode objects in tree-traversal order."""
    if node.is_leaf():
        return [node]
    result = []
    for child in node.children:
        result.extend(extract_primitives(child))
    return result


def find_node(root, task_id):
    queue = [root]
    while queue:
        n = queue.pop(0)
        if n.task_id == task_id:
            return n
        queue.extend(n.children)
    return None


# ═══════════════════════════════════════════════════════════════════════════
# STEP D — Action Schema Inference (same as v2, pick+place separated)
# ═══════════════════════════════════════════════════════════════════════════

def _clean_obj(raw):
    s = raw.replace("_", " ").strip()
    s = re.sub(r'^(up|the|a|an|some)\s+', '', s, flags=re.IGNORECASE).strip()
    return s


def _normalize_desc(desc):
    """
    Normalize action description before schema inference.
    Converts place-verb synonyms so _parse_obj_loc reliably extracts obj+loc.
    Examples:
      "Put saucers in dishwasher"  → "Place saucers in dishwasher"
      "Load cups into upper rack"  → "Place cups into upper rack"
    """
    d = desc.strip()
    # Replace leading place-synonym verbs with "Place"
    d = re.sub(r'^(put|load|insert|add)', 'Place', d, flags=re.IGNORECASE)
    return d


def _infer_schema(desc):
    """
    Infer pre/eff from a leaf description.
    Pick-up and Place are kept SEPARATE (not merged) so that
    holding(X) must be earned by execution, not pre-seeded.

    FIX (v4): Normalize "put/load/insert" verbs to "place" BEFORE parsing,
    so _parse_obj_loc correctly identifies them as place actions.
    """
    norm  = _normalize_desc(desc)          # normalized copy for parsing
    d     = norm.lower().strip()
    words = d.split()
    verb  = words[0] if words else "act"

    # 1. Relocation: Place / Move / Put X in/on/to Y
    #    Try normalized description first; fall back to original if needed.
    obj_raw, loc_raw = (None, None)
    if PIPELINE_AVAILABLE:
        obj_raw, loc_raw = _parse_obj_loc(norm)
        if not (obj_raw and loc_raw):
            obj_raw, loc_raw = _parse_obj_loc(desc)

    if obj_raw and loc_raw:
        obj = _clean_obj(obj_raw)
        loc = _clean_obj(loc_raw)
        # Guard: obj and loc must differ (avoid "at(saucers,saucers)" artifacts)
        if obj.lower() != loc.lower():
            return {
                "action"     : desc,
                "action_type": "place",
                "pre"        : [f"holding({obj})", f"free({loc})"],
                "eff"        : [f"at({obj},{loc})", f"not_holding({obj})"],
            }

    # 2. Pick-up verbs
    if verb in ("pick", "get", "retrieve", "pickup", "grab", "take"):
        rest = " ".join(words[1:]) if len(words) > 1 else "object"
        obj  = _clean_obj(rest)
        return {
            "action"     : desc,
            "action_type": "pick",
            "pre"        : [f"reachable({obj})"],
            "eff"        : [f"holding({obj})"],
        }

    # 3. Place-verb WITHOUT location (e.g. "Put saucers in dishwasher" where
    #    _parse_obj_loc still failed) — treat as orphan place needing auto-pick.
    if verb in ("place", "put", "load", "insert", "add", "move"):
        rest = " ".join(words[1:]) if len(words) > 1 else "target"
        # Strip trailing preposition phrases to get the object
        obj_part = re.split(r'\s+(in|into|on|onto|to|at)\s+', rest)[0].strip()
        obj = _clean_obj(obj_part) if obj_part else _clean_obj(rest)
        # Use a generic destination label
        loc_match = re.search(r'\s+(in|into|on|onto|to|at)\s+(.+)$', rest, re.IGNORECASE)
        loc = _clean_obj(loc_match.group(2)) if loc_match else "destination"
        if obj.lower() != loc.lower():
            return {
                "action"     : desc,
                "action_type": "place",
                "pre"        : [f"holding({obj})", f"free({loc})"],
                "eff"        : [f"at({obj},{loc})", f"not_holding({obj})"],
            }

    # 4. ACTION_LIBRARY
    if PIPELINE_AVAILABLE and verb in ACTION_LIBRARY:
        tmpl   = ACTION_LIBRARY[verb]
        rest   = " ".join(words[1:]) if len(words) > 1 else "X"
        target = _clean_obj(rest)
        pre    = [p.replace("X", target).replace("Y", target) for p in tmpl["pre"]]
        eff    = [e.replace("X", target).replace("Y", target) for e in tmpl["eff"]]
        return {"action": desc, "action_type": verb, "pre": pre, "eff": eff}

    # 5. Generic fallback
    rest   = " ".join(words[1:]) if len(words) > 1 else "target"
    target = _clean_obj(rest)
    return {
        "action"     : desc,
        "action_type": "generic",
        "pre"        : [f"ready({target})"],
        "eff"        : [f"done({target})"],
    }


def _extract_held_obj(schema):
    """Return the object X from a holding(X) precondition, or None."""
    for p in schema.get("pre", []):
        m = re.match(r'^holding\((.+)\)$', p.strip().lower())
        if m:
            return m.group(1).strip()
    return None


def build_action_schemas(primitives):
    """
    Build pre/eff schemas for every leaf.

    Auto-inject virtual pick-up schemas:
      If a Place leaf requires holding(X) but NO sibling pick leaf
      produces holding(X), we inject a synthetic pick-up step
      immediately before that place leaf.  This handles LLM outputs
      that generate orphan "Place X" leaves without a "Pick up X" pair.

      Injected schema id  : "<tid>_auto_pick"
      Injected schema pre : [reachable(X)]
      Injected schema eff : [holding(X)]
    """
    # First pass: raw schemas for all leaves
    raw = {leaf.task_id: _infer_schema(leaf.description) for leaf in primitives}

    # Collect all holding(X) facts produced by existing pick schemas
    produced_holding = set()
    for s in raw.values():
        if s["action_type"] == "pick":
            for e in s.get("eff", []):
                m = re.match(r'^holding\((.+)\)$', e.strip().lower())
                if m:
                    produced_holding.add(m.group(1).strip())

    # Second pass: detect orphan place leaves, plan virtual pick injections
    injects = []   # (insert_before_tid, virt_id, virt_schema)
    for leaf in primitives:
        schema = raw[leaf.task_id]
        if schema["action_type"] == "place":
            obj = _extract_held_obj(schema)
            if obj and obj not in produced_holding:
                virt_id = f"{leaf.task_id}_auto_pick"
                virt_schema = {
                    "action"       : f"[AUTO] Pick up {obj}",
                    "action_type"  : "pick",
                    "pre"          : [f"reachable({obj})"],
                    "eff"          : [f"holding({obj})"],
                    "auto_injected": True,
                }
                produced_holding.add(obj)
                injects.append((leaf.task_id, virt_id, virt_schema))
                print(f"  \u2699  [auto-inject] No pick-up for '{obj}' "
                      f"(needed by [{leaf.task_id}]) \u2192 injecting [{virt_id}]")

    # Build final ordered dict: virtual pick inserted just before its place leaf
    inject_map = {before_tid: (virt_id, virt_s)
                  for (before_tid, virt_id, virt_s) in injects}
    final = {}
    for leaf in primitives:
        if leaf.task_id in inject_map:
            virt_id, virt_s = inject_map[leaf.task_id]
            final[virt_id] = virt_s
        final[leaf.task_id] = raw[leaf.task_id]

    return final, inject_map


# ═══════════════════════════════════════════════════════════════════════════
# STEP E — Build Execution Schema (Bracket Notation as in whiteboard image)
#
# Produces a nested structure mirroring:
#   Sequential : [(4→5) →p 2] → [(6→7) →p 3] →p 1
#   Parallel   : [(4→5) →p 2] ∧ [(6→7) →p 3] →p 1
# ═══════════════════════════════════════════════════════════════════════════

def build_execution_schema(node, all_relations, schemas, depth=0):
    """
    Recursively build the execution schema for an HTT node.

    FIXED (v5): Multiple groups from detect_parallel_groups() are now
    correctly treated as PARALLEL branches (independent components).

    Returns a dict:
      {
        "task_id"  : str,
        "label"    : str,
        "mode"     : "leaf" | "sequential" | "parallel",
        "groups"   : [{"mode":..., "schemas":[...]}]
      }

    When detect_parallel_groups returns N>1 groups:
      → wrap them in ONE parallel group so _topo_parallel_schedule
        can interleave their steps correctly
    """
    if node.is_leaf():
        schema = schemas.get(node.task_id, {})
        return {
            "task_id": node.task_id,
            "label"  : node.description,
            "mode"   : "leaf",
            "pre"    : schema.get("pre", []),
            "eff"    : schema.get("eff", []),
            "groups" : [],
        }

    sibling_ids   = [child.task_id for child in node.children]
    detected_groups = detect_parallel_groups(sibling_ids, all_relations)

    child_schemas = {
        child.task_id: build_execution_schema(child, all_relations, schemas, depth+1)
        for child in node.children
    }

    if len(detected_groups) == 1:
        # Single group — sequential (all siblings in one chain)
        group = detected_groups[0]
        group_schemas = [{
            "mode"   : "sequential",
            "schemas": [child_schemas[tid] for tid in group["ids"]],
        }]
        node_mode = "sequential"

    else:
        # Multiple independent components → PARALLEL across them
        # Each component is sequential internally (pick→place within object)
        # Components run concurrently with each other
        parallel_children = []
        for group in detected_groups:
            # Each component becomes a sequential sub-schema
            parallel_children.append({
                "mode"   : "sequential",
                "schemas": [child_schemas[tid] for tid in group["ids"]],
            })

        # Wrap all components in one parallel group
        group_schemas = [{
            "mode"    : "parallel",
            "schemas" : [
                {
                    "task_id": "_comp",
                    "label"  : "component",
                    "mode"   : "sequential",
                    "groups" : [{"mode": "sequential",
                                 "schemas": [child_schemas[tid] for tid in g["ids"]]}],
                }
                for g in detected_groups
            ],
        }]
        node_mode = "parallel"

    return {
        "task_id": node.task_id,
        "label"  : node.description,
        "mode"   : node_mode,
        "groups" : group_schemas,
    }


def render_schema_string(schema, indent=0):
    """
    Render the execution schema as a bracket notation string.
    Example output:
      [(4→5) →p 2] ∧ [(6→7) →p 3] →p 1      (parallel)
      [(4→5) →p 2] → [(6→7) →p 3] →p 1       (sequential)
    """
    pad = "  " * indent
    if schema["mode"] == "leaf":
        return f"{pad}[{schema['task_id']}] {schema['label']}"

    group_strs = []
    for group in schema["groups"]:
        child_strs = []
        for child_schema in group["schemas"]:
            inner = render_schema_string(child_schema, indent + 1)
            child_strs.append(inner.strip())

        if group["mode"] == "sequential":
            inner_str = " →p ".join(child_strs)
        else:
            inner_str = " ∧ ".join(child_strs)

        group_strs.append(f"[{inner_str}]")

    # Connect top-level groups
    # Groups themselves are always sequential (they represent independent
    # sibling components resolved by topological decomposition)
    connector  = " → "
    schema_str = connector.join(group_strs)
    schema_str = f"{pad}{schema_str} →p {schema['task_id']} ({schema['label']})"
    return schema_str


# ═══════════════════════════════════════════════════════════════════════════
# STEP F — Realistic Initial State
# ═══════════════════════════════════════════════════════════════════════════

def infer_initial_state(primitives, schemas):
    """
    Seed only:
      reachable(X)  — for pick-up targets (true world facts)
      free(Y)       — for place destinations (true world facts)
    NOT seeded:
      holding(X)    — must be earned by executing pick-up
    """
    initial      = set()
    all_effects  = set()

    for s in schemas.values():
        for e in s.get("eff", []):
            ne = e.strip().lower()
            if not ne.startswith("not_"):
                all_effects.add(ne)

    for primitive in primitives:
        schema = schemas.get(primitive.task_id, {})
        atype  = schema.get("action_type", "generic")

        if atype == "pick":
            for p in schema.get("pre", []):
                np = p.strip().lower()
                if np.startswith("reachable("):
                    initial.add(np)

        elif atype == "place":
            for p in schema.get("pre", []):
                np = p.strip().lower()
                if np.startswith("free("):
                    initial.add(np)

        else:
            for p in schema.get("pre", []):
                np = p.strip().lower()
                if np not in all_effects:
                    initial.add(np)

    return initial


# ═══════════════════════════════════════════════════════════════════════════
# STEP G — Resolve Full Execution Order (topology-aware, parallel-aware)
# ═══════════════════════════════════════════════════════════════════════════

def _topo_parallel_schedule(branch_steps_list, all_relations):
    """
    Dependency-aware parallel scheduler.

    Given multiple branches (each is a list of sequential steps), merge them
    into a single ordered list of steps where:

      - Actions that share the same dependency-depth across ALL branches
        are grouped into ONE parallel step.
      - Ordering within each branch (e.g. pick → place) is ALWAYS respected.

    Example (3 parallel branches, each: [pick] → [place]):
      Branch A: [pick_plates] → [place_plates]
      Branch B: [pick_cups]   → [place_cups]
      Branch C: [pick_spoons] → [place_spoons]

      Dependency-aware schedule:
        Round 0 (depth 0): pick_plates ∧ pick_cups ∧ pick_spoons   ← all free
        Round 1 (depth 1): place_plates ∧ place_cups ∧ place_spoons ← all depend on round 0

    Algorithm:
      1. Collect ALL leaf IDs from all branches into a flat pool.
      2. Build an intra-branch dependency graph (each branch's sequential
         ordering becomes directed edges: step[i] ids → step[i+1] ids).
      3. Also add cross-branch relations from all_relations if any exist.
      4. Run Kahn's topological sort; at each wave, all zero-in-degree
         nodes form one parallel step together.
    """
    # Flatten all leaf ids in order, tracking tree order for tie-breaking
    all_ids_ordered = []
    for branch in branch_steps_list:
        for step in branch:
            for tid in step["ids"]:
                if tid not in all_ids_ordered:
                    all_ids_ordered.append(tid)

    id_set = set(all_ids_ordered)

    # Build dependency graph
    adj    = {tid: [] for tid in all_ids_ordered}
    in_deg = {tid: 0  for tid in all_ids_ordered}
    seen   = set()

    def _add_edge(a, b):
        if a in id_set and b in id_set and (a, b) not in seen:
            seen.add((a, b))
            adj[a].append(b)
            in_deg[b] += 1

    # Intra-branch: sequential step ordering within each branch
    for branch in branch_steps_list:
        for i in range(len(branch) - 1):
            for prev_id in branch[i]["ids"]:
                for next_id in branch[i + 1]["ids"]:
                    _add_edge(prev_id, next_id)

    # Cross-branch: relations from HTT temporal relations
    for (a, b) in all_relations:
        _add_edge(a, b)

    # Kahn's BFS — each wave = one parallel step
    result_steps = []
    queue = sorted([tid for tid in all_ids_ordered if in_deg[tid] == 0],
                   key=all_ids_ordered.index)

    while queue:
        # All nodes in queue have in_deg == 0 → can run in parallel this round
        wave = list(queue)
        queue = []

        if len(wave) == 1:
            result_steps.append({"mode": "sequential", "ids": wave})
        else:
            result_steps.append({"mode": "parallel", "ids": wave})

        # Remove wave nodes and find next zero-in-degree nodes
        for tid in wave:
            for nb in adj[tid]:
                in_deg[nb] -= 1
                if in_deg[nb] == 0:
                    queue.append(nb)
        queue.sort(key=all_ids_ordered.index)

    # Safety: if some ids were not scheduled (cycle), append them
    scheduled = set(tid for s in result_steps for tid in s["ids"])
    leftover  = [tid for tid in all_ids_ordered if tid not in scheduled]
    for tid in leftover:
        result_steps.append({"mode": "sequential", "ids": [tid]})

    return result_steps


def resolve_execution_order(exec_schema, all_relations):
    """
    Walk the execution schema recursively to produce an ordered list of
    execution STEPS.  Each step is either:

        {"mode": "sequential", "ids": [id, id, ...]}   ← one at a time
        {"mode": "parallel",   "ids": [id, id, ...]}   ← all at once

    FIXED (v5): Correctly handles independent parallel components.

    For parallel branches (independent components):
      Branch A: [pick_plates] → [place_plates]
      Branch B: [pick_mugs]   → [place_mugs]
      Branch C: [pick_utensils] → [place_utensils]

      → _topo_parallel_schedule merges them level-by-level:
        Step 1 [PARALLEL]: pick_plates ∧ pick_mugs ∧ pick_utensils
        Step 2 [PARALLEL]: place_plates ∧ place_mugs ∧ place_utensils

    For sequential branches (all connected):
      Step 1: pick_plates
      Step 2: place_plates
      Step 3: pick_cups
      ...

    Returns a flat list of step dicts in execution order.
    """
    if exec_schema["mode"] == "leaf":
        return [{"mode": "sequential", "ids": [exec_schema["task_id"]]}]

    steps = []
    for group in exec_schema["groups"]:
        if group["mode"] == "sequential":
            # Sequential group: each child schema contributes its steps in order
            for child_schema in group["schemas"]:
                steps.extend(resolve_execution_order(child_schema, all_relations))

        else:
            # Parallel group: multiple independent branches
            # Use dependency-aware scheduler to interleave correctly:
            #   - Picks from ALL branches run together (same depth level)
            #   - Places from ALL branches run together (next depth level)
            branch_steps_list = []
            for child_schema in group["schemas"]:
                child_steps = resolve_execution_order(child_schema, all_relations)
                branch_steps_list.append(child_steps)

            scheduled = _topo_parallel_schedule(branch_steps_list, all_relations)
            steps.extend(scheduled)

    return steps


# ═══════════════════════════════════════════════════════════════════════════
# STEP H — Imperative Executor (Sequential + Parallel)
# ═══════════════════════════════════════════════════════════════════════════

def _norm(pred):
    return pred.strip().lower()


def _satisfied(pre, state):
    return all(_norm(p) in state for p in pre)


def _apply(eff, state):
    for e in eff:
        ne = _norm(e)
        if ne.startswith("not_"):
            state.discard(ne[4:])
        else:
            state.add(ne)
    return state


def execute_step(step, schemas, state):
    """
    Execute a single step (sequential or parallel).

    Sequential: actions run in order; state threads through.
    Parallel  : all actions start from the SAME current state;
                their effects are MERGED into the combined next state.

    Returns:
        successes : list of task_ids that executed OK
        failures  : list of (task_id, [missing_preds])
        new_state : world state after step
    """
    successes = []
    failures  = []

    if step["mode"] == "sequential":
        for tid in step["ids"]:
            schema = schemas.get(tid, {})
            if not schema:
                print(f"    ⚠  [{tid}] No schema — skipping.")
                continue
            pre  = schema.get("pre", [])
            eff  = schema.get("eff", [])
            atype = schema.get("action_type", "?").upper()
            if _satisfied(pre, state):
                state = _apply(eff, state)
                successes.append(tid)
                pos_eff = [e for e in eff if not e.lower().startswith("not_")]
                print(f"    ✔  [{tid}] ({atype}) {schema['action']}")
                if pos_eff:
                    print(f"           → adds: {', '.join(pos_eff)}")
            else:
                missing = [p for p in pre if _norm(p) not in state]
                failures.append((tid, missing))
                print(f"    ✘  [{tid}] ({atype}) {schema['action']}")
                print(f"           ✗ missing: {missing}")

    else:  # parallel
        print(f"    ║  [PARALLEL BLOCK] executing {len(step['ids'])} actions concurrently:")
        # Snapshot state before any parallel action runs
        snapshot   = set(state)
        merged_eff = set()

        for tid in step["ids"]:
            schema = schemas.get(tid, {})
            if not schema:
                print(f"      ⚠  [{tid}] No schema — skipping.")
                continue
            pre   = schema.get("pre", [])
            eff   = schema.get("eff", [])
            atype = schema.get("action_type", "?").upper()

            if _satisfied(pre, snapshot):
                # Collect effects from snapshot; don't mutate shared state yet
                tmp = set(snapshot)
                _apply(eff, tmp)
                # Gather only the NEW facts added/removed by this branch
                merged_eff |= (tmp - snapshot)
                # Track removals
                for e in eff:
                    ne = _norm(e)
                    if ne.startswith("not_"):
                        merged_eff.add(ne)   # we'll apply these after
                successes.append(tid)
                pos_eff = [e for e in eff if not e.lower().startswith("not_")]
                print(f"      ∥  [{tid}] ({atype}) {schema['action']}")
                if pos_eff:
                    print(f"             → adds: {', '.join(pos_eff)}")
            else:
                missing = [p for p in pre if _norm(p) not in snapshot]
                failures.append((tid, missing))
                print(f"      ✘  [{tid}] ({atype}) {schema['action']}")
                print(f"             ✗ missing: {missing}")

        # Merge all parallel effects into the shared state
        for fact in merged_eff:
            ne = fact.strip().lower()
            if ne.startswith("not_"):
                state.discard(ne[4:])
            else:
                state.add(ne)

        print(f"    ║  [PARALLEL BLOCK COMPLETE]")

    return successes, failures, state


def imperative_plan(execution_steps, schemas, initial_state):
    """
    Execute all steps in order.  Each step is seq or parallel.
    Returns:
        all_successes : flat list of executed task_ids
        final_state   : world state after all steps
        all_failures  : flat list of (task_id, [missing])
    """
    state        = set(_norm(p) for p in initial_state)
    all_successes = []
    all_failures  = []

    for i, step in enumerate(execution_steps):
        print(f"\n  Step {i+1} [{step['mode'].upper()}]:")
        succ, fail, state = execute_step(step, schemas, state)
        all_successes.extend(succ)
        all_failures.extend(fail)

    return all_successes, state, all_failures


# ═══════════════════════════════════════════════════════════════════════════
# STEP I — Full Imperative Pipeline Entry Point
#
# INPUT:  imp_root  — HTT with temporal_relations already populated by
#                     extract_temporal_relations() in the LTL planner.
#                     pick+place leaves are NOT merged.
# ═══════════════════════════════════════════════════════════════════════════

def run_imperative_pipeline(imp_root, instruction=""):
    """
    Full imperative planning pipeline.

    imp_root MUST be the HTT object that has already had
    extract_temporal_relations() called on it by the LTL planner module.
    Do NOT call merge_pick_place_leaves() on this branch.
    """
    print("\n" + "═"*65)
    print("  IMPERATIVE PLANNING PIPELINE  (Parallel/Sequential Hybrid v3)")
    print("═"*65)

    # Collect all temporal relations already embedded in the HTT
    all_relations = collect_all_relations(imp_root)
    print(f"\n📌 Temporal Relations read from HTT ({len(all_relations)} total):")
    for (a, b) in all_relations:
        print(f"   {a} →before→ {b}")

    # Primitives & schemas
    primitives = extract_primitives(imp_root)
    leaf_ids   = [p.task_id for p in primitives]

    print(f"\n📋 Primitive Actions ({len(primitives)} leaves):")
    for p in primitives:
        print(f"   [{p.task_id}] {p.description}")

    schemas, inject_map = build_action_schemas(primitives)

    # ── Fix reversed/missing pick→place orderings from LTL extractor ────────
    # Must run AFTER schemas are built (we need to know which tid is pick/place)
    # and BEFORE execution step resolution (topo-sort must see correct edges).
    print(f"\n🔧 Checking pick→place ordering integrity:")
    all_relations = fix_pick_place_order(imp_root, schemas)
    print(f"   Temporal Relations after fix ({len(all_relations)} total):")
    for (a, b) in all_relations:
        print(f"      {a} →before→ {b}")

    # Patch all_relations: for each injected virtual pick, add an ordering
    # relation  virt_id → place_tid  so the auto-pick always runs first.
    for place_tid, (virt_id, _) in inject_map.items():
        all_relations.append((virt_id, place_tid))

    # Also add virtual pick IDs to the primitives list so they appear in steps
    virt_primitives = []
    for place_tid, (virt_id, virt_s) in inject_map.items():
        class _VirtNode:
            def __init__(self, tid, desc):
                self.task_id     = tid
                self.description = desc
            def is_leaf(self): return True
        virt_primitives.append(_VirtNode(virt_id, virt_s["action"]))

    all_primitives = list(primitives) + virt_primitives   # for initial state

    print(f"\n\U0001f5c2  Action Schemas:")
    for tid, schema in schemas.items():
        tag = " \u2728auto" if schema.get("auto_injected") else ""
        print(f"   [{tid}]{tag} ({schema['action_type'].upper()}) {schema['action']}")
        print(f"          pre : {schema['pre']}")
        print(f"          eff : {schema['eff']}")

    # Build execution schema using full schema dict (includes virtual picks)
    exec_schema = build_execution_schema(imp_root, all_relations, schemas)

    print(f"\n\U0001f4d0 Execution Schema (Bracket Notation):")
    print(f"   {render_schema_string(exec_schema)}")

    # Resolve ordered execution steps
    execution_steps = resolve_execution_order(exec_schema, all_relations)

    # Collapse single-item parallel steps → sequential (no point in ∧ for 1 action)
    # and patch in virtual pick steps immediately before their place leaf
    patched_steps = []
    for step in execution_steps:
        if step["mode"] == "parallel" and len(step["ids"]) == 1:
            step = {"mode": "sequential", "ids": step["ids"]}

        # Expand: for each id in step, prepend virt pick if needed
        expanded_ids = []
        for tid in step["ids"]:
            if tid in inject_map:
                virt_id, _ = inject_map[tid]
                expanded_ids.append(virt_id)
            expanded_ids.append(tid)
        step = {"mode": step["mode"], "ids": expanded_ids}
        patched_steps.append(step)

    execution_steps = patched_steps
    total_actions   = sum(len(s["ids"]) for s in execution_steps)

    # ── FIX 4: Validate no leaf is dropped from execution steps ────────────
    all_schema_ids  = set(schemas.keys())
    used_ids        = set(tid for s in execution_steps for tid in s["ids"])
    missing_from_steps = all_schema_ids - used_ids
    if missing_from_steps:
        print(f"\n  \u26a0  [validate] These actions were NOT scheduled — appending sequentially:")
        for mid in sorted(missing_from_steps):
            print(f"      + [{mid}] {schemas[mid]['action']}")
            execution_steps.append({"mode": "sequential", "ids": [mid]})
        total_actions = sum(len(s["ids"]) for s in execution_steps)
    # ───────────────────────────────────────────────────────────────────────

    print(f"\n\U0001f4d0 Resolved Execution Steps ({len(execution_steps)} steps, {total_actions} actions):")
    for i, step in enumerate(execution_steps):
        connector = "\u2192p" if step["mode"] == "sequential" else "\u2227"
        print(f"   Step {i+1} [{step['mode'].upper()}]: {connector} {step['ids']}")

    # Infer initial state (use all_primitives so virtual picks seed reachable(X))
    initial_state = infer_initial_state(all_primitives, schemas)
    print(f"\n\U0001f331 Realistic Initial State (holding(X) NOT pre-seeded):")
    for s in sorted(initial_state):
        print(f"   \u2022 {s}")

    # Execute
    print(f"\n\U0001f680 Executing Imperative Plan:")
    plan, final_state, failures = imperative_plan(execution_steps, schemas, initial_state)

    # ── Final Executed Schema Printout ──────────────────────────────────────
    print("\n" + "\u2550"*65)
    print("  FINAL EXECUTED PLAN SCHEMA")
    print("\u2550"*65)
    print(f"\n  Bracket Notation:")
    print(f"    {render_schema_string(exec_schema)}")
    print(f"\n  Step-by-step execution (\u2713 = success, \u2717 = precondition failure):")
    fail_ids = {tid for (tid, _) in failures}
    for i, step in enumerate(execution_steps):
        connector = "\u2192p" if step["mode"] == "sequential" else "\u2227"
        icons = []
        for tid in step["ids"]:
            s = schemas.get(tid, {})
            icon = "\u2713" if tid in plan else "\u2717"
            label = s.get("action", tid)
            if s.get("auto_injected"):
                label = f"[AUTO] {label}"
            icons.append(f"{icon}[{tid}] {label}")
        sep = "  \u2227  " if step["mode"] == "parallel" else "  \u2192p  "
        print(f"    Step {i+1}: {sep.join(icons)}")
    print(f"\n  Result: {len(plan)}/{total_actions} actions executed  |  {len(failures)} failure(s)")
    if failures:
        print(f"  Failures:")
        for tid, miss in failures:
            s = schemas.get(tid, {})
            print(f"    \u2717 [{tid}] '{s.get('action','?')}' \u2192 missing: {miss}")
    # ────────────────────────────────────────────────────────────────────────

    print(f"\n\U0001f4ca Execution Summary:")
    print(f"   Executed : {len(plan)} / {total_actions} actions")
    print(f"   Failures : {len(failures)}")
    print(f"   Final state:")
    for s in sorted(final_state):
        print(f"      \u2022 {s}")

    return {
        "primitives"      : primitives,
        "schemas"         : schemas,
        "exec_schema"     : exec_schema,
        "execution_steps" : execution_steps,
        "all_relations"   : all_relations,
        "initial_state"   : initial_state,
        "plan"            : plan,
        "final_state"     : final_state,
        "failures"        : failures,
    }


# ═══════════════════════════════════════════════════════════════════════════
# HYBRID COMPARISON — LTL vs Imperative
# ═══════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════
# PLAN GENERATION FROM IMPERATIVE SCHEMA
# ══════════════════════════════════════════════════════════════════════════

def imperative_plan_summary(imp_result):
    """
    Generate a clean, readable numbered plan from the imperative pipeline result.

    Extracts the executed action sequence from execution_steps and schemas,
    grouped by step and mode (sequential / parallel).

    Returns a list of plan steps:
      [
        {"step":1, "mode":"sequential", "actions":[{"id":"1.1.1","action":"Pick up plates","success":True}]},
        {"step":2, "mode":"parallel",   "actions":[...]},
      ]
    """
    schemas        = imp_result.get("schemas", {})
    execution_steps= imp_result.get("execution_steps", [])
    plan           = imp_result.get("plan", [])
    failures       = imp_result.get("failures", [])
    failed_tids    = {tid for (tid, _) in failures}

    plan_steps = []
    for i, step in enumerate(execution_steps):
        mode    = step.get("mode", "sequential")
        tids    = step.get("ids", [])
        actions = []
        for tid in tids:
            schema  = schemas.get(tid, {})
            success = tid not in failed_tids
            actions.append({
                "id"     : tid,
                "action" : schema.get("action", tid),
                "type"   : schema.get("action_type", "generic"),
                "pre"    : schema.get("pre", []),
                "eff"    : [e for e in schema.get("eff", [])
                            if not e.lower().startswith("not_")],
                "success": success,
                "auto"   : schema.get("auto_injected", False),
            })
        plan_steps.append({
            "step"   : i + 1,
            "mode"   : mode,
            "actions": actions,
        })
    return plan_steps


def print_imperative_plan(plan_steps, imp_result, title="IMPERATIVE EXECUTION PLAN"):
    """
    Print the imperative plan in a clean readable format.

    Example output:
      ═══════════════════════════════════
        IMPERATIVE EXECUTION PLAN
      ═══════════════════════════════════
      Step 1 [SEQUENTIAL]:
        →p [1.1.1] PICK   Pick up plates         ✔  +holding(plates)

      Step 2 [PARALLEL]:
        ∧  [1.1.1] PICK   Pick up plates         ✔
        ∧  [1.2.1] PICK   Pick up cups           ✔

      ── Summary ──
      Executed: 4/4  |  Failures: 0  |  Result: ✅ SUCCESS
    """
    print()
    print("═" * 60)
    print(f"  {title}")
    print("═" * 60)

    if not plan_steps:
        print("  (No plan steps)")
        return

    for step in plan_steps:
        mode    = step["mode"]
        actions = step["actions"]
        conn    = "∧ " if mode == "parallel" else "→p"

        print(f"\n  Step {step['step']} [{mode.upper()}]:")
        for act in actions:
            icon    = "✔" if act["success"] else "✘"
            auto    = "[AUTO] " if act["auto"] else ""
            atype   = act["type"].upper()[:5].ljust(5)
            action  = act["action"][:45].ljust(45)
            eff_str = ("  +" + ", ".join(act["eff"])) if act["success"] and act["eff"] else ""
            connector = "∧ " if mode == "parallel" else "→p"
            print(f"    {connector} [{act['id']}] {atype} {auto}{action} {icon}{eff_str}")

    # Summary
    total    = sum(len(s["actions"]) for s in plan_steps)
    done     = sum(1 for s in plan_steps for a in s["actions"] if a["success"])
    failures = sum(1 for s in plan_steps for a in s["actions"] if not a["success"])
    par_s    = sum(1 for s in plan_steps if s["mode"] == "parallel")
    seq_s    = sum(1 for s in plan_steps if s["mode"] == "sequential")

    print()
    print("  " + "─" * 56)
    result_icon = "✅ SUCCESS" if failures == 0 else f"⚠ {failures} FAILURE(S)"
    print(f"  Executed: {done}/{total}  |  Failures: {failures}  |  {result_icon}")
    print(f"  Steps: {len(plan_steps)} total  ({seq_s} sequential, {par_s} parallel)")

    # Initial and final state
    initial = sorted(imp_result.get("initial_state", []))
    final   = sorted(imp_result.get("final_state",   []))
    print()
    print(f"  Initial state: {', '.join(initial)}")
    print(f"  Final state  : {', '.join(final)}")


def print_combined_plan(ltl_lines, imp_result, instruction=""):
    """
    Print both plans side by side for comparison.

    LTL plan  = ordered sequence derived from sc-LTL formula structure
    Imp plan  = actual executed steps with pre/eff state tracking

    Format:
      ╔══════════════════════════════════════════════════════╗
      ║           COMBINED PLAN COMPARISON                   ║
      ╚══════════════════════════════════════════════════════╝

        LTL PLAN (from sc-LTL schema)    IMPERATIVE PLAN (from execution)
        Step 1 [SEQ]: plates→lower       Step 1 [SEQ]: Pick plates ✔
        Step 2 [SEQ]: cups→upper         Step 2 [SEQ]: Place plates ✔
    """
    import re

    # ── Extract LTL plan ─────────────────────────────────────────────────
    pi_to_action = {}
    for line in ltl_lines:
        line = line.strip()
        if not line or "=" not in line: continue
        lhs, rhs = line.split("=", 1)
        lhs = lhs.strip()
        if not lhs.startswith("π"): continue
        m_move = re.search(r"Move\(([^,]+),([^)]+)\)", rhs)
        m_act  = re.search(r"♦Act_(\w+)\(([^)]+)\)", rhs)
        m_verb = re.search(r"♦(\w+)\(([^)]+)\)", rhs)
        if m_move:
            obj = m_move.group(1).strip()
            loc = m_move.group(2).strip().replace("_", " ")
            pi_to_action[lhs] = f"{obj} → {loc}"
        elif m_act:
            pi_to_action[lhs] = f"{m_act.group(1)}({m_act.group(2)})"
        elif m_verb:
            pi_to_action[lhs] = f"{m_verb.group(1)}({m_verb.group(2)})"
        else:
            pi_to_action[lhs] = lhs

    # Build LTL steps
    phi_to_pis = {}
    for line in ltl_lines:
        line = line.strip()
        if not line or "=" not in line: continue
        lhs, rhs = line.split("=", 1)
        lhs = lhs.strip()
        if not lhs.startswith("φ"): continue
        pis = re.findall(r"π[^\s∧∨♦□¬→()\n=]+", rhs)
        if pis:
            phi_to_pis[lhs] = pis

    l1_line = ""
    for line in ltl_lines:
        if "=" in line:
            l, r = line.split("=", 1)
            if "₁" in l and l.strip().startswith("φ"):
                l1_line = r; break

    l1_nested   = bool(re.search(r"♦\s*\([^)]*∧\s*♦", l1_line))
    l1_phi_refs = re.findall(r"φ[^\s∧∨♦□¬→()\n=]+", l1_line)

    ltl_steps = []
    if l1_nested:
        for i, phi_ref in enumerate(l1_phi_refs):
            pis = phi_to_pis.get(phi_ref, [phi_ref])
            acts = [pi_to_action.get(pi, pi) for pi in pis]
            ltl_steps.append({"step": i+1, "mode": "parallel" if len(acts)>1 else "sequential", "actions": acts})
    else:
        all_acts = []
        for phi_ref in l1_phi_refs:
            pis = phi_to_pis.get(phi_ref, [phi_ref])
            all_acts.extend([pi_to_action.get(pi, pi) for pi in pis])
        if all_acts:
            ltl_steps.append({"step": 1, "mode": "parallel" if len(all_acts)>1 else "sequential", "actions": all_acts})

    # ── Extract Imperative plan ───────────────────────────────────────────
    imp_steps = imperative_plan_summary(imp_result)

    # ── Print combined view ───────────────────────────────────────────────
    print()
    print("╔" + "═"*60 + "╗")
    print("║" + "  COMBINED PLAN COMPARISON".center(60) + "║")
    if instruction:
        short = instruction[:56]
        print("║" + f"  Task: {short}".ljust(60) + "║")
    print("╚" + "═"*60 + "╝")

    print(f"\n  {'LTL PLAN (from sc-LTL schema)':<32}  {'IMPERATIVE PLAN (from execution)'}")
    print(f"  {'─'*32}  {'─'*32}")

    max_steps = max(len(ltl_steps), len(imp_steps))
    for i in range(max_steps):
        # LTL side
        if i < len(ltl_steps):
            ls  = ltl_steps[i]
            l_mode = "PAR" if ls["mode"]=="parallel" else "SEQ"
            l_acts = " ∧ ".join(ls["actions"]) if ls["mode"]=="parallel" else " → ".join(ls["actions"])
            l_str  = f"Step {ls['step']} [{l_mode}]: {l_acts}"
        else:
            l_str = ""

        # Imperative side
        if i < len(imp_steps):
            is_ = imp_steps[i]
            i_mode = "PAR" if is_["mode"]=="parallel" else "SEQ"
            i_acts = []
            for a in is_["actions"]:
                icon = "✔" if a["success"] else "✘"
                i_acts.append(f"{icon}{a['action'][:18]}")
            i_str = f"Step {is_['step']} [{i_mode}]: {' ∧ '.join(i_acts) if is_['mode']=='parallel' else ' →p '.join(i_acts)}"
        else:
            i_str = ""

        # Print row (wrap if long)
        print(f"  {l_str[:33]:<33}  {i_str[:33]}")

    # Agreement check
    ltl_total = sum(len(s["actions"]) for s in ltl_steps)
    imp_done  = sum(1 for s in imp_steps for a in s["actions"] if a["success"])
    imp_total = sum(len(s["actions"]) for s in imp_steps)

    ltl_par = any(s["mode"]=="parallel" for s in ltl_steps)
    imp_par = any(s["mode"]=="parallel" for s in imp_steps)
    par_match = ltl_par == imp_par

    print()
    print("  " + "─"*62)
    print(f"  LTL plan    : {len(ltl_steps)} step(s), {ltl_total} action(s)")
    print(f"  Imperative  : {len(imp_steps)} step(s), {imp_done}/{imp_total} executed")
    print(f"  Structure   : LTL={'parallel' if ltl_par else 'sequential'}  "
          f"Imp={'parallel' if imp_par else 'sequential'}  "
          f"Match={'✔' if par_match else '✘'}")
    failures = sum(1 for s in imp_steps for a in s["actions"] if not a["success"])
    verdict  = "✅ STRONG AGREEMENT" if failures==0 and par_match else \
               "⚠  PARTIAL AGREEMENT" if failures==0 else "❌ EXECUTION FAILURES"
    print(f"  Verdict     : {verdict}")
    print()

def compare_pipelines(ltl_lines, imp_result):
    print("\n" + "═"*65)
    print("  HYBRID EVALUATION — LTL vs IMPERATIVE")
    print("═"*65)

    total   = sum(len(s["ids"]) for s in imp_result["execution_steps"])
    done    = len(imp_result["plan"])
    imp_ok  = len(imp_result["failures"]) == 0

    # Count parallel vs sequential steps
    par_steps = sum(1 for s in imp_result["execution_steps"] if s["mode"] == "parallel")
    seq_steps = sum(1 for s in imp_result["execution_steps"] if s["mode"] == "sequential")

    rows = [
        ("Metric",             "LTL Pipeline",           "Imperative Pipeline"),
        ("─"*22,               "─"*24,                   "─"*24),
        ("Order Correctness",  "✔ Formal (sc-LTL)",      "✔ Topo-sort + detect"),
        ("Parallel Support",   "✔ ∧ in sc-LTL φ",       f"✔ {par_steps} parallel step(s)"),
        ("Sequential Steps",   "→p connectors",           f"{seq_steps} sequential step(s)"),
        ("Executability",      "✖ Logical only",         f"{'✔' if imp_ok else '⚠'} State-checked"),
        ("State Validation",   "✖ Not tracked",          "✔ Pre/Eff per action"),
        ("Holding Earned?",    "N/A (leaves merged)",    "✔ Via Pick-up action"),
        ("Input Source",       "Clean HTT text",         "HTT w/ temporal_rels"),
        ("Schema Notation",    "sc-LTL φ/π",             "Bracket notation"),
        ("Actions Executed",   f"{total}/{total}",        f"{done}/{total}"),
        ("Failures Detected",  "N/A",                    str(len(imp_result["failures"]))),
    ]

    col_w = [24, 26, 26]
    for row in rows:
        print("  " + "  ".join(str(c).ljust(w) for c, w in zip(row, col_w)))

    print()
    if imp_ok:
        print("  ✅ Hybrid Result: AGREEMENT")
        print("     Plan formally verified (LTL) AND realistically executable (Imperative).")
        print("     holding(X) earned through Pick-up — not trivially pre-seeded.")
        if par_steps > 0:
            print(f"     {par_steps} parallel block(s) detected and executed with merged state semantics.")
    else:
        print("  ⚠  Hybrid Result: LTL verified but imperative has precondition failures:")
        for tid, missing in imp_result["failures"]:
            s = imp_result["schemas"].get(tid, {})
            print(f"     [{tid}] '{s.get('action','?')}' missing: {missing}")

    print()
    print("  💡 Contribution: Unified hybrid framework with parallel/sequential detection.")
    print("     Input: HTT with temporal_relations from LTL planner (not raw text).")
    print("     Bracket notation schema mirrors the whiteboard formulation:")
    print("       Sequential : [(4→5) →p 2] → [(6→7) →p 3] →p 1")
    print("       Parallel   : [(4→5) →p 2] ∧  [(6→7) →p 3] →p 1\n")


# ═══════════════════════════════════════════════════════════════════════════
# STANDALONE MOCK HTT  (mirrors whiteboard: nodes 1..7)
#
# Demonstrates BOTH modes:
#   - Run with parallel=False → sequential schema
#   - Run with parallel=True  → parallel schema (2 and 3 have NO ordering)
# ═══════════════════════════════════════════════════════════════════════════

def _build_mock_htt(with_parallel=False):
    """
    Tree structure (matches whiteboard):
      1 Global Mission
        2 Subtask A
          4 Pick up plates
          5 Place plates in lower rack
        3 Subtask B
          6 Pick up cups
          7 Place cups in upper rack

    Sequential mode  (default):
      Relations: 4→5, 6→7, 2→3   ← subtask 2 must complete before 3
    Parallel mode:
      Relations: 4→5, 6→7         ← no ordering between 2 and 3 → ∧
    """
    root = HTTNode("1", "Global Mission")

    n2  = HTTNode("2",   "Subtask A")
    n4  = HTTNode("4",   "Pick up plates")
    n5  = HTTNode("5",   "Place plates in lower rack")
    n2.add_child(n4); n2.add_child(n5)
    n2.add_relation("4", "5")   # leaf ordering within subtask A

    n3  = HTTNode("3",   "Subtask B")
    n6  = HTTNode("6",   "Pick up cups")
    n7  = HTTNode("7",   "Place cups in upper rack")
    n3.add_child(n6); n3.add_child(n7)
    n3.add_relation("6", "7")   # leaf ordering within subtask B

    root.add_child(n2); root.add_child(n3)

    if not with_parallel:
        # Sequential: subtask 2 must finish before subtask 3 starts
        root.add_relation("2", "3")

    # Note: with_parallel=True means NO relation between 2 and 3
    # → detect_parallel_groups() will classify them as parallel (∧)

    return root


# ═══════════════════════════════════════════════════════════════════════════
# MAIN — Hybrid Pipeline Entry
# ═══════════════════════════════════════════════════════════════════════════

def hybrid_pipeline(instruction=None, parallel_demo=False):
    """
    Main entry point.

    If PIPELINE_AVAILABLE and instruction given:
        - Runs the full LTL planner to get the HTT with temporal_relations.
        - Splits into two branches:
            LTL branch : merge_pick_place → sc-LTL
            Imp branch : NO merge, temporal_relations already set → imperative

    Otherwise (standalone):
        - Uses the mock HTT.
        - parallel_demo=True shows the parallel (∧) schema.
        - parallel_demo=False shows the sequential (→) schema.
    """
    print("\n" + "█"*65)
    print("  HYBRID HTT PLANNING FRAMEWORK  v3")
    print("  LTL  +  Imperative (Parallel/Sequential)  →  Evaluation")
    print("█"*65)

    if PIPELINE_AVAILABLE and instruction:
        print(f"\n📝 Instruction: {instruction}")

        # ── Build shared base tree ────────────────────────────────────────
        htt_text  = generate_valid_htt(instruction)
        base_root = build_htt_from_text(htt_text)
        flatten_to_3_levels(base_root)

        errors = validate_htt(base_root)
        if errors:
            print(f"⚠ HTT errors: {errors}")
            if base_root is None:
                return
        print(f"✅ HTT valid: {count_nodes(base_root)} nodes")

        # ── Populate temporal relations on base_root FIRST ───────────────
        # Both branches deep-copy from base_root, so relations must be set
        # before the copies are made — otherwise imp_root has no relations.
        extract_temporal_relations(base_root, instruction)

        # ── LTL branch — merged leaves ────────────────────────────────────
        ltl_root = deep_copy_htt(base_root)          # carries relations over
        merge_pick_place_leaves(ltl_root)
        # merge_pick_place_leaves() deletes "Place X" nodes but leaves their
        # IDs dangling in temporal_relations → purge them before sc-LTL.
        purge_stale_relations(ltl_root)

        # ── Imperative branch — NO merge; relations already inherited ─────
        imp_root = deep_copy_htt(base_root)          # carries relations over
        # DO NOT call merge_pick_place_leaves() — pick+place must stay split
        # so holding(X) is earned by execution, not pre-seeded.

    else:
        mode_label = "PARALLEL" if parallel_demo else "SEQUENTIAL"
        instruction = (instruction or
            "Pick up plates and place them in the lower rack. "
            "Then pick up cups and place them in the upper rack.")
        print(f"\n📝 Instruction: {instruction}")
        print(f"[Standalone mode — using mock HTT ({mode_label})]\n")

        ltl_root = _build_mock_htt(with_parallel=parallel_demo)
        merge_pick_place_leaves(ltl_root)
        purge_stale_relations(ltl_root)   # clean up any dangling relation IDs

        imp_root = _build_mock_htt(with_parallel=parallel_demo)
        # temporal_relations already set by _build_mock_htt; no merge applied

    # ── Display both trees ───────────────────────────────────────────────
    print("\n===== LTL BRANCH — HTT (merged pick+place) =====")
    print_htt(ltl_root)

    print("\n===== IMPERATIVE BRANCH — HTT (pick+place separate) =====")
    print_htt(imp_root)

    # ── LTL pipeline ─────────────────────────────────────────────────────
    print("\n===== LTL PIPELINE (sc-LTL) =====")
    ltl_lines = convert_to_sc_ltl(ltl_root)
    for line in ltl_lines:
        print(line)

    # ── Imperative pipeline ───────────────────────────────────────────────
    # imp_root already has temporal_relations populated — pass directly
    imp_result = run_imperative_pipeline(imp_root, instruction)

    # ── Hybrid comparison ─────────────────────────────────────────────────
    compare_pipelines(ltl_lines, imp_result)

    # ── Plan generation from schema ───────────────────────────────────────
    # LTL plan: derived from sc-LTL formula structure
    print("\n" + "═"*65)
    print("  PLAN FROM LTL SCHEMA")
    print("═"*65)
    ltl_plan_steps = []
    import re as _re
    pi_to_action = {}
    for line in ltl_lines:
        line = line.strip()
        if not line or "=" not in line: continue
        lhs, rhs = line.split("=", 1)
        lhs = lhs.strip()
        if not lhs.startswith("π"): continue
        m_move = _re.search(r"Move\(([^,]+),([^)]+)\)", rhs)
        m_act  = _re.search(r"♦Act_(\w+)\(([^)]+)\)", rhs)
        if m_move:
            obj = m_move.group(1).strip()
            loc = m_move.group(2).strip().replace("_"," ")
            pi_to_action[lhs] = f"Pick {obj} → Place in {loc}"
        elif m_act:
            pi_to_action[lhs] = f"{m_act.group(1)}({m_act.group(2)})"
        else:
            pi_to_action[lhs] = lhs

    phi_to_pis = {}
    for line in ltl_lines:
        line = line.strip()
        if not line or "=" not in line: continue
        lhs, rhs = line.split("=", 1)
        lhs = lhs.strip()
        if not lhs.startswith("φ"): continue
        pis = _re.findall(r"π[^\s∧∨♦□¬→()\n=]+", rhs)
        if pis: phi_to_pis[lhs] = pis

    l1_rhs = ""
    for line in ltl_lines:
        if "=" in line:
            l, r = line.split("=", 1)
            if "₁" in l and l.strip().startswith("φ"):
                l1_rhs = r; break

    l1_nested   = bool(_re.search(r"♦\s*\([^)]*∧\s*♦", l1_rhs))
    l1_phi_refs = _re.findall(r"φ[^\s∧∨♦□¬→()\n=]+", l1_rhs)

    if l1_nested:
        for idx, phi_ref in enumerate(l1_phi_refs):
            pis  = phi_to_pis.get(phi_ref, [phi_ref])
            acts = [pi_to_action.get(pi, pi) for pi in pis]
            mode = "parallel" if len(acts) > 1 else "sequential"
            ltl_plan_steps.append({"step": idx+1, "mode": mode, "actions": acts})
    else:
        all_acts = []
        for phi_ref in l1_phi_refs:
            pis = phi_to_pis.get(phi_ref, [phi_ref])
            all_acts.extend([pi_to_action.get(pi, pi) for pi in pis])
        if all_acts:
            ltl_plan_steps.append({"step": 1,
                "mode": "parallel" if len(all_acts) > 1 else "sequential",
                "actions": all_acts})

    for step in ltl_plan_steps:
        mode = step["mode"]
        print(f"\n  Step {step['step']} [{mode.upper()}]:")
        for act in step["actions"]:
            conn = "∧" if mode == "parallel" else "→p"
            print(f"    {conn}  {act}")

    # Imperative plan: clean summary from execution
    print("\n" + "═"*65)
    print("  PLAN FROM IMPERATIVE SCHEMA")
    print("═"*65)
    imp_plan_steps = imperative_plan_summary(imp_result)
    print_imperative_plan(imp_plan_steps, imp_result)

    # Combined comparison
    print_combined_plan(ltl_lines, imp_result, instruction=instruction)

    return {"ltl": ltl_lines, "imperative": imp_result,
            "ltl_plan": ltl_plan_steps, "imp_plan": imp_plan_steps}


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if PIPELINE_AVAILABLE:
        instruction = input("Enter Task Instruction:\n> ").strip()
        hybrid_pipeline(instruction)
    else:
        print("\n" + "="*65)
        print("  DEMO 1 of 2 — Sequential Schema (no parallel actions)")
        print("="*65)
        hybrid_pipeline(parallel_demo=False)

        print("\n\n" + "="*65)
        print("  DEMO 2 of 2 — Parallel Schema (subtasks A and B concurrent)")
        print("="*65)
        hybrid_pipeline(parallel_demo=True)