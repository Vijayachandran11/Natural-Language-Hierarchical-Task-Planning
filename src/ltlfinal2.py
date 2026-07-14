"""
HTT PIPELINE v8 - True Partial-Order Hierarchical LTL Constructor
==================================================================
Changes from v6:

FIX 1 — Root partial ordering (not full chain):
         "First A. Then B and C." → A→B, A→C  (NOT A→B→C)
         Only first child is forced before the rest.

FIX 2 — Any-order scope: sentence-level matching with strict word
         boundaries. Root is NEVER overridden by "any order" unless
         the root sentence itself says so.

FIX 3 — Full partial-order graph preserved:
         order_map now uses adjacency LIST → setdefault(a,[]).append(b)
         Multiple successors per node are kept, not overwritten.

FIX 4 — Branching sc-LTL construction:
         If A→B and A→C (branching), formula is ♦(φA ∧ ♦φB ∧ ♦φC)
         Only strict linear chains use nested ♦(φA ∧ ♦(φB ∧ ♦φC)).

FIX 5 — merge_pick_place_leaves() still runs first (preserved).

FIX 6 — ltl_plan_from_schema() rewritten:
         Now correctly walks the LTL formula tree recursively,
         detecting sequential ordering inside φ formulas at ALL levels
         (including π-level ordering inside L2 φ formulas).
         Previously, Step 2 always showed PARALLEL even when the
         formula ♦(πA ∧ ♦πB) encoded a sequential dependency.
"""

import subprocess, tempfile, os, re, json

LLAMA_CLI_PATH = r"build\bin\Release\llama-cli.exe"
MODEL_PATH     = r"models\mistral-7b-instruct-v0.2.Q3_K_M.gguf"

# ── HTT Node ──────────────────────────────────────────────────────────────
class HTTNode:
    def __init__(self, task_id, description):
        self.task_id            = task_id
        self.description        = description.strip()
        self.children           = []
        self.temporal_relations = []   # list of (before_id, after_id)

    def add_child(self, c):       self.children.append(c)
    def add_relation(self, a, b): self.temporal_relations.append((a, b))
    def is_leaf(self):            return len(self.children) == 0
    def depth(self):              return self.task_id.count(".")

# ── Action Library ────────────────────────────────────────────────────────
ACTION_LIBRARY = {
    "pick"    : {"pre": ["at(X,Y)"],      "eff": ["holding(X)"]},
    "pickup"  : {"pre": ["at(X,Y)"],      "eff": ["holding(X)"]},
    "retrieve": {"pre": ["at(X,Y)"],      "eff": ["holding(X)"]},
    "get"     : {"pre": ["at(X,Y)"],      "eff": ["holding(X)"]},
    "place"   : {"pre": ["holding(X)"],   "eff": ["at(X,Y)"]},
    "put"     : {"pre": ["holding(X)"],   "eff": ["at(X,Y)"]},
    "open"    : {"pre": ["closed(X)"],    "eff": ["open(X)"]},
    "close"   : {"pre": ["open(X)"],      "eff": ["closed(X)"]},
    "turn"    : {"pre": ["off(X)"],       "eff": ["on(X)"]},
    "move"    : {"pre": ["at(agent,X)"],  "eff": ["at(agent,Y)"]},
}

# ── Prompts ───────────────────────────────────────────────────────────────
HTT_DECOMPOSITION_PROMPT = """[INST]
You are a Hierarchical Task Tree (HTT) generator for multi-robot planning.
Decompose the instruction into a 3-level tree:
  Level 1: single root "1 Global Mission"
  Level 2: one branch per logical sub-task group (1.1, 1.2, 1.3)
  Level 3: atomic leaf actions (1.1.1, 1.1.2)
RULES:
- Root is always "1 Global Mission"
- Level-2 nodes group by object or location
- Level-3 leaves: one action on ONE object only
- If object needs Pick-up AND Place, make two separate leaves
- Use EXACTLY 2 spaces indentation per level
- Output ONLY the numbered tree, zero extra text.
EXAMPLE:
1 Global Mission
  1.1 Load lower rack
    1.1.1 Pick up plates
    1.1.2 Place plates in lower rack
  1.2 Load upper rack
    1.2.1 Pick up cups
    1.2.2 Place cups in upper rack
Instruction: {instruction}
[/INST]"""

TEMPORAL_RELATION_PROMPT = """[INST]
Determine temporal ordering of sibling robot tasks.
Parent task: {parent_id}
Child tasks:
{tasks}
Instruction: "{instruction}"
Rules:
- Tasks can be done in any sequence -> "any order"
- One must finish before another -> "X.X must be done before Y.Y"
- Strict sequence -> "first X.X, then Y.Y, then Z.Z"
Return ONLY valid flat JSON:
{{
  "parent_task_id": "{parent_id}",
  "child_task_condition": "condition using IDs {child_ids}"
}}
[/INST]"""

# ── LLM Interface ─────────────────────────────────────────────────────────
def query_llm(prompt, max_tokens=600, temperature=0.2):
    with tempfile.NamedTemporaryFile(mode="w", delete=False,
                                     suffix=".txt", encoding="utf-8") as f:
        f.write(prompt.strip()); pf = f.name
    cmd = [LLAMA_CLI_PATH, "-m", MODEL_PATH, "-f", pf,
           "-n", str(max_tokens), "--temp", str(temperature),
           "--no-display-prompt", "--single-turn"]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, encoding="utf-8", errors="ignore")
        return (r.stdout or "").strip()
    finally:
        os.remove(pf)

# ── Sanitize / Repair / Build ─────────────────────────────────────────────
def sanitize_htt_output(raw):
    lines = raw.splitlines(); start = None
    for i, line in enumerate(lines):
        s = line.strip()
        if re.match(r'^1\.?\s+(Global|global)', s): start = i; break
    if start is None:
        for i, line in enumerate(lines):
            if re.match(r'^\d+\.?\s+[A-Za-z]', line.strip()): start = i; break
    if start is None: return ""
    bad = ["must be","group logical","each node should","use the format",
           "do not","output only","atomic action","subgroup","description",
           "instruction:","example","rule","prompt","you are"]
    clean = []
    for line in lines[start:]:
        s = line.strip()
        if not s: continue
        if not re.match(r'^\d+(\.\d+)*\.?\s+\S', s): continue
        if any(k in s.lower() for k in bad): continue
        clean.append(line)
    return "\n".join(clean)

def repair_htt_numbering(text):
    counters, result = {}, []
    for raw in text.splitlines():
        if not raw.strip(): continue
        stripped = raw.lstrip()
        depth    = (len(raw) - len(stripped)) // 2
        desc = re.sub(r'^\d+(\.\d+)*\.?\s+', '', stripped).strip()
        if not desc: continue
        for k in list(counters):
            if k > depth: del counters[k]
        counters[depth] = counters.get(depth, 0) + 1
        nid = ".".join(str(counters[d]) for d in sorted(counters))
        result.append(f"{'  '*depth}{nid} {desc}")
    return "\n".join(result)

def build_htt_from_text(text):
    nodes = {}
    for line in text.splitlines():
        s = line.strip()
        if not s: continue
        parts = s.split(" ", 1)
        if len(parts) < 2: continue
        tid = parts[0].rstrip("."); desc = parts[1].strip()
        if not re.match(r'^\d+(\.\d+)*$', tid): continue
        nodes[tid] = HTTNode(tid, desc)
    root = None
    for tid, node in nodes.items():
        if "." not in tid: root = node
        else:
            pid = tid.rsplit(".", 1)[0]
            if pid in nodes: nodes[pid].add_child(node)
            elif root:       root.add_child(node)
    return root

# ── Parse obj/loc ─────────────────────────────────────────────────────────
def _parse_obj_loc(desc):
    d = desc.lower()
    m = re.search(
        r'(?:pick up|place|put|move|retrieve|relocate)\s+'
        r'(?:the\s+|a set of\s+|a\s+)?(.+?)'
        r'(?:\s+(?:on|in|into|to|onto)\s+(?:the\s+)?(.+))?$', d)
    if m:
        obj = m.group(1).strip().replace(" ","_") if m.group(1) else None
        loc = m.group(2).strip().replace(" ","_") if m.group(2) else None
        return obj, loc
    return None, None

# ── Merge pick+place leaves ───────────────────────────────────────────────
def _renumber_children(parent):
    for i, c in enumerate(parent.children, 1):
        c.task_id = f"{parent.task_id}.{i}"

def merge_pick_place_leaves(node):
    """FIX 5: Merge pick+place pairs → single 'Move X to Y' leaf (preserved)."""
    if node.is_leaf(): return
    new_ch, skip = [], set()
    for i, child in enumerate(node.children):
        if i in skip: continue
        desc   = child.description.lower()
        m_pick = re.match(r'(pick up|get|retrieve)\s+(.+)', desc)
        if m_pick and i+1 < len(node.children):
            nxt  = node.children[i+1]
            d2   = nxt.description.lower()
            m_pl = re.match(
                r'(place|put|move)\s+(.+?)\s+(?:on|in|into|to|onto)\s+(.+)', d2)
            if m_pl and m_pick.group(2).strip() == m_pl.group(2).strip():
                merged = HTTNode(child.task_id,
                                 f"Move {m_pick.group(2).strip()} to {m_pl.group(3).strip()}")
                new_ch.append(merged); skip.add(i+1); continue
        new_ch.append(child)
    node.children = new_ch

    # Remove bare "Move X" leaves when a sibling already covers X with location
    complete = []
    for child in node.children:
        if child.is_leaf():
            obj, loc = _parse_obj_loc(child.description)
            if obj and not loc:
                covered = any(
                    _parse_obj_loc(s.description)[0] == obj and
                    _parse_obj_loc(s.description)[1] is not None
                    for s in node.children if s is not child and s.is_leaf()
                )
                if covered:
                    print(f"    🗑  Removed redundant: {child.task_id}) {child.description}")
                    continue
        complete.append(child)
    node.children = complete
    _renumber_children(node)
    for c in node.children: merge_pick_place_leaves(c)

# ── Flatten over-deep tree to max 3 levels ────────────────────────────────
def flatten_to_3_levels(node, current_depth=0):
    if node.is_leaf():
        return

    new_children = []
    for child in node.children:
        flatten_to_3_levels(child, current_depth + 1)

        if current_depth == 1 and not child.is_leaf():
            grandchildren = child.children
            if len(grandchildren) == 1 and grandchildren[0].is_leaf():
                gc = grandchildren[0]
                _, gc_loc = _parse_obj_loc(gc.description)
                if gc_loc:
                    promoted = HTTNode(child.task_id, gc.description)
                    print(f"    📐 Flattened: '{child.description}' → '{gc.description}'")
                    new_children.append(promoted)
                    continue

            elif all(gc.is_leaf() for gc in grandchildren) and len(grandchildren) > 1:
                print(f"    📐 Flattened group '{child.description}' → "
                      f"{len(grandchildren)} leaves promoted to L2")
                for gc in grandchildren:
                    promoted = HTTNode(child.task_id, gc.description)
                    new_children.append(promoted)
                continue

        new_children.append(child)

    node.children = new_children
    _renumber_children(node)

# ── Validate / count ──────────────────────────────────────────────────────
def validate_htt(root):
    if root is None: return ["Root is None"]
    errors = []
    if root.is_leaf(): errors.append("Root has no children")
    def chk(n, d=0):
        if d > 10: errors.append(f"Too deep at {n.task_id}"); return
        if not n.description: errors.append(f"Empty at {n.task_id}")
        for c in n.children: chk(c, d+1)
    chk(root); return errors

def count_nodes(node):
    return 1 + sum(count_nodes(c) for c in node.children)

# ── FIX 2: Sentence-scoped any-order detection ────────────────────────────
def _split_sentences(instr):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', instr.strip()) if s.strip()]

def _node_obj_words(node):
    stop = {"move","place","put","pick","up","retrieve","get","the","a","an",
            "on","in","to","into","and","of","set","objects","items","tasks",
            "global","mission","first","then","after","load","retrieve",
            "order","any","bed","rack","table","floor","chair"}
    def collect(n):
        ws = set(re.findall(r'[a-z]+', n.description.lower()))
        for c in n.children: ws |= collect(c)
        return ws
    return {w for w in (collect(node) - stop) if len(w) > 2}

def _sentence_any_order_matches_node(node, instruction):
    if not re.search(r'\bany\s+order\b', instruction.lower()):
        return False
    sentences = _split_sentences(instruction)
    keys      = _node_obj_words(node)
    if not keys:
        return False
    best_sent, best_score = "", 0
    for sent in sentences:
        sl    = sent.lower()
        score = sum(1 for k in keys if re.search(r'\b' + re.escape(k) + r'\b', sl))
        if score > best_score:
            best_score, best_sent = score, sent
    return bool(re.search(r'\bany\s+order\b', best_sent.lower())) if best_score > 0 else False

# ── Temporal output sanitizer ─────────────────────────────────────────────
def _sanitize_temporal_output(raw):
    m = re.search(
        r'\{\s*"parent_task_id"\s*:\s*"[^"]*"\s*,\s*'
        r'"child_task_condition"\s*:\s*"([^"]*)"\s*\}', raw, re.DOTALL)
    if m: return m.group()
    s, e = raw.find('{'), raw.rfind('}')
    if s != -1 and e > s: return raw[s:e+1]
    clean = []
    for line in raw.splitlines():
        s2 = line.strip()
        if not s2: continue
        if any(x in s2 for x in ["██","▄▄","▀▀"]): continue
        if s2.lower().startswith(("loading","build","model","modalities",
                                   "available","/exit","/regen","/clear",">")):
            continue
        clean.append(s2)
    return " ".join(clean)

# ── Smart root-ordering detector ──────────────────────────────────────────
_SEQ_CONNECTORS = ["then", "after that", "after this", "followed by",
                   "subsequently", "next", "afterwards", "finally",
                   "after putting", "after loading", "once", "when done",
                   "having done"]

def _node_keys_broad(desc):
    stop = {"the","a","an","of","and","or","to","in","on","at","for",
            "by","from","into","onto","with","up","this","that","it"}
    return {w for w in set(re.findall(r'[a-z]+', desc.lower())) - stop if len(w) > 2}

def _detect_root_order_from_instruction(instruction, children):
    sentences = [s.strip()
                 for s in re.split(r'(?<=[.!?])\s+', instruction.strip()) if s.strip()]
    child_ids = [c.task_id for c in children]
    instr_low = instruction.lower()

    sent_to_child = {}
    for i, sent in enumerate(sentences):
        sl = sent.lower()
        best_child, best_score = None, 0
        for child in children:
            keys = _node_keys_broad(child.description)
            score = sum(1 for k in keys
                        if re.search(r'\b' + re.escape(k) + r'\b', sl))
            if score > best_score:
                best_score, best_child = score, child
        if best_child is not None and best_score > 0:
            sent_to_child[i] = best_child.task_id

    relations, added = [], set()

    for i, sent in enumerate(sentences):
        sl = sent.lower()

        conn_pos = None
        for c in _SEQ_CONNECTORS:
            m = re.search(r'\b' + re.escape(c.split()[0]) + r'\b', sl)
            if m:
                conn_pos = m.start(); break

        if conn_pos is None:
            continue

        before_part = sl[:conn_pos]
        after_part  = sl[conn_pos:]
        before_child = after_child = None
        best_b = best_a = 0
        for child in children:
            keys = _node_keys_broad(child.description)
            sb = sum(1 for k in keys
                     if re.search(r'\b' + re.escape(k) + r'\b', before_part))
            sa = sum(1 for k in keys
                     if re.search(r'\b' + re.escape(k) + r'\b', after_part))
            if sb > best_b: best_b, before_child = sb, child.task_id
            if sa > best_a: best_a, after_child  = sa, child.task_id

        if before_child and after_child and before_child != after_child:
            key = (before_child, after_child)
            if key not in added:
                relations.append(key); added.add(key)
            continue

        if i > 0:
            curr = sent_to_child.get(i)
            for back in range(i - 1, -1, -1):
                prev = sent_to_child.get(back)
                if prev and curr and prev != curr:
                    key = (prev, curr)
                    if key not in added:
                        relations.append(key); added.add(key)
                    break

    if re.search(r'\bfirst\b', instr_low):
        covered_as_succ = {b for _, b in relations}
        for cid in child_ids[1:]:
            if cid not in covered_as_succ:
                has_pred = any(b == cid for _, b in relations)
                if not has_pred:
                    key = (child_ids[0], cid)
                    if key not in added:
                        relations.append(key); added.add(key)

    return relations

# ── Temporal relation extraction ──────────────────────────────────────────
def _apply_temporal(node, response, child_ids, instruction):
    resp_low = response.lower()

    if node.task_id == "1":
        rels = _detect_root_order_from_instruction(instruction, node.children)
        for a, b in rels:
            node.add_relation(a, b)
        if rels:
            print(f"    → [ROOT ORDER] {rels}")
        else:
            print(f"    → [ROOT] No ordering — parallel")
        return

    if _sentence_any_order_matches_node(node, instruction):
        node.temporal_relations = []
        print(f"    → [ANY ORDER] Sentence-scoped override for {node.task_id}")
        return

    if re.search(r'\bany\s+order\b', resp_low) or "no ordering" in resp_low \
            or "parallel" in resp_low:
        node.temporal_relations = []
        return

    try:
        cj = re.sub(r':\s*\{[^}]*\}', ': "sequential"', response)
        cj = re.sub(r':\s*\[[^\]]*\]', ': "sequential"', cj)
        m  = re.search(r'\{.*?\}', cj, re.DOTALL)
        if m:
            data = json.loads(m.group())
            cond = data.get("child_task_condition","").lower()
            if re.search(r'\bany\s+order\b', cond) or "no ordering" in cond:
                node.temporal_relations = []; return
            ids   = re.findall(r'\d+(?:\.\d+)+', cond)
            valid = list(dict.fromkeys(i for i in ids if i in child_ids))
            if len(valid) >= 2:
                for i in range(len(valid)-1):
                    node.add_relation(valid[i], valid[i+1])
                return
    except: pass

    pairs = re.findall(
        r'(\d+(?:\.\d+)+)\s+(?:must be done\s+)?before\s+(\d+(?:\.\d+)+)',
        resp_low)
    added = False
    for a, b in pairs:
        if a in child_ids and b in child_ids:
            node.add_relation(a, b); added = True
    if added: return

    if any(kw in resp_low for kw in ["before","then","sequence","first"]):
        for i in range(len(child_ids)-1):
            node.add_relation(child_ids[i], child_ids[i+1])


def extract_temporal_relations(node, instruction):
    if node.is_leaf(): return
    child_ids = [c.task_id for c in node.children]
    tasks_s   = "\n".join(f"{c.task_id}: {c.description}" for c in node.children)
    prompt = TEMPORAL_RELATION_PROMPT.format(
        parent_id=node.task_id, tasks=tasks_s, instruction=instruction,
        child_ids=", ".join(child_ids))
    raw     = query_llm(prompt, max_tokens=200, temperature=0.0)
    cleaned = _sanitize_temporal_output(raw)
    print(f"  [Temporal {node.task_id}] {cleaned[:150]}")
    _apply_temporal(node, cleaned, child_ids, instruction)
    for c in node.children: extract_temporal_relations(c, instruction)

# ── sc-LTL symbol helpers ─────────────────────────────────────────────────
_SUP = ['⁰','¹','²','³','⁴','⁵','⁶','⁷','⁸','⁹']
_SUB = ['₀','₁','₂','₃','₄','₅','₆','₇','⁸','₉']
def _sup(n): return ''.join(_SUP[int(d)] for d in str(n))
def _sub(n): return ''.join(_SUB[int(d)] for d in str(n))

def _phi_symbol(node):
    lvl = node.depth() + 1
    idx = int(node.task_id.split(".")[-1]) if "." in node.task_id else 1
    return f"φ{_sup(idx)}{_sub(lvl)}"

def _pi_symbol(node):
    obj, loc = _parse_obj_loc(node.description)
    if obj and loc:
        return f"π_{obj.replace('_','')}_{loc}"
    desc  = node.description.lower()
    words = re.findall(r'[a-z]+', desc)
    stop  = {"the","a","an","on","in","to","into","of","up","and","or","from"}
    nouns = [w for w in words[1:] if w not in stop and len(w) > 2]
    verb  = words[0] if words else "act"
    noun  = nouns[0] if nouns else node.task_id.replace(".","_")
    return f"π_{verb}_{noun}"

def _action_expansion(desc):
    d     = desc.lower()
    words = d.split()
    verb  = words[0] if words else ""
    stop  = {"the","a","an","on","in","to","into","of","up","and","or","from","until"}
    nouns = [w for w in words[1:] if w not in stop and len(w) > 2]
    obj   = nouns[0] if nouns else "obj"

    verb_map = {
        "turn"  : lambda o: f"♦TurnOn({o})",
        "boil"  : lambda o: f"♦Boil({o})",
        "heat"  : lambda o: f"♦Heat({o})",
        "cook"  : lambda o: f"♦Cook({o})",
        "stir"  : lambda o: f"♦Stir({o})",
        "drain" : lambda o: f"♦Drain({o})",
        "remove": lambda o: f"♦Remove({o})",
        "open"  : lambda o: f"♦Open({o})",
        "close" : lambda o: f"♦Close({o})",
        "add"   : lambda o: f"♦Add({o})",
        "wash"  : lambda o: f"♦Wash({o})",
        "carry" : lambda o: f"♦Carry({o})",
        "press" : lambda o: f"♦Press({o})",
        "lift"  : lambda o: f"♦Lift({o})",
        "pour"  : lambda o: f"♦Pour({o})",
        "cut"   : lambda o: f"♦Cut({o})",
    }
    if verb in verb_map:
        return verb_map[verb](obj)
    return f"♦Act_{verb}({obj})"

# ── sc-LTL generator ──────────────────────────────────────────────────────
def convert_to_sc_ltl(root):
    fbl, used_pi = {}, {}

    def visit(node):
        lvl = node.depth() + 1

        if node.is_leaf():
            pi = _pi_symbol(node)
            if pi in used_pi: used_pi[pi] += 1; pi = f"{pi}_{used_pi[pi]}"
            else:             used_pi[pi]  = 0

            obj, loc = _parse_obj_loc(node.description)
            if obj and loc:
                od  = obj.replace("_", " ")
                exp = f"♦(Pickup({od}) ∧ ♦Move({od},{loc}))"
            else:
                exp = _action_expansion(node.description)

            if node.depth() == 1:
                phi = _phi_symbol(node)
                fbl.setdefault(3, []).append(f"{pi} = {exp}")
                fbl.setdefault(2, []).append(f"{phi} = ♦{pi}")
                return phi

            fbl.setdefault(lvl, []).append(f"{pi} = {exp}")
            return pi

        child_syms = [visit(c) for c in node.children]
        sym        = _phi_symbol(node)
        id_to_sym  = {c.task_id: s for c, s in zip(node.children, child_syms)}

        if not node.temporal_relations:
            formula = f"{sym} = {' ∧ '.join(f'♦{s}' for s in child_syms)}"

        else:
            order_map = {}
            for a, b in node.temporal_relations:
                order_map.setdefault(a, []).append(b)

            after_set = {b for _, b in node.temporal_relations}
            starts    = [c.task_id for c in node.children
                         if c.task_id not in after_set]
            start_id  = starts[0] if starts else node.children[0].task_id

            def build_formula(tid, visited=None):
                if visited is None: visited = set()
                if tid in visited:  return f"♦{id_to_sym[tid]}"
                visited.add(tid)
                sym_t = id_to_sym[tid]
                succs = order_map.get(tid, [])

                if not succs:
                    return f"♦{sym_t}"

                succ_formulas = []
                for s in succs:
                    if order_map.get(s):
                        succ_formulas.append(build_formula(s, set(visited)))
                    else:
                        succ_formulas.append(f"♦{id_to_sym[s]}")

                if len(succ_formulas) == 1:
                    return f"♦({sym_t} ∧ {succ_formulas[0]})"
                else:
                    return f"♦({sym_t} ∧ {' ∧ '.join(succ_formulas)})"

            formula = f"{sym} = {build_formula(start_id)}"

        fbl.setdefault(lvl, []).append(formula)
        return sym

    visit(root)

    def _sort_key(f):
        sym = f.split(" = ")[0].strip()
        if sym.startswith("φ"):
            sub_map = {"₀":"0","₁":"1","₂":"2","₃":"3","₄":"4",
                       "₅":"5","₆":"6","₇":"7","₈":"8","₉":"9"}
            sup_map = {"⁰":"0","¹":"1","²":"2","³":"3","⁴":"4",
                       "⁵":"5","⁶":"6","⁷":"7","⁸":"8","⁹":"9"}
            sub_n = int("".join(sub_map.get(c,"0") for c in sym if c in sub_map) or "99")
            sup_n = int("".join(sup_map.get(c,"0") for c in sym if c in sup_map) or "99")
            return (0, sub_n, sup_n)
        return (1, 0, 0)

    lines = []
    for lvl in sorted(fbl):
        lines.append(f"\nL{lvl} :")
        for f in sorted(fbl[lvl], key=_sort_key):
            lines.append(f"  {f}")
    return lines

# ── Atomic predicate grounding ────────────────────────────────────────────
def ground_atomic_predicates(root):
    grounding = {}
    def visit(node):
        if node.is_leaf():
            desc  = node.description.lower()
            words = desc.split(); verb = words[0] if words else ""
            obj, loc = _parse_obj_loc(desc)
            if verb == "move" and obj and loc:
                od = obj.replace("_"," "); ld = loc.replace("_"," ")
                grounding[node.task_id] = {
                    "action": node.description,
                    "pre": [f"holding({od})"],
                    "eff": [f"at({od},{ld})"],
                }
            elif verb in ACTION_LIBRARY:
                grounding[node.task_id] = {
                    "action": node.description,
                    "pre": ACTION_LIBRARY[verb]["pre"],
                    "eff": ACTION_LIBRARY[verb]["eff"],
                }
        for c in node.children: visit(c)
    visit(root)
    return grounding

# ── Pretty-print HTT ──────────────────────────────────────────────────────
def print_htt(node, indent=0):
    pad = "  " * indent
    print(f"{pad}{node.task_id}) {node.description}")
    for a, b in node.temporal_relations:
        print(f"{pad}    ↳ [ORDER] {a} → {b}")
    for c in node.children: print_htt(c, indent+1)

# ── HTT generation pipeline ───────────────────────────────────────────────
def generate_valid_htt(instruction):
    print("\n🔁 Querying LLM for HTT structure...")
    raw = query_llm(HTT_DECOMPOSITION_PROMPT.format(instruction=instruction),
                    max_tokens=700, temperature=0.3)
    print(f"\n--- Raw LLM Output ---\n{raw}\n----------------------")
    clean    = sanitize_htt_output(raw)
    print(f"\n--- After Sanitize ---\n{clean}\n----------------------")
    repaired = repair_htt_numbering(clean)
    print(f"\n--- After Repair ---\n{repaired}\n----------------------")
    return repaired


# ══════════════════════════════════════════════════════════════════════════
# PLAN GENERATION FROM LTL SCHEMA  (FIX 6 — full rewrite)
# ══════════════════════════════════════════════════════════════════════════

def ltl_plan_from_schema(ltl_lines, root):
    """
    FIX 6: Correctly walk the LTL formula tree to build an ordered action plan.

    Key fix: The old code only checked the L1 formula for sequential vs parallel,
    so every φ group was rendered as PARALLEL even when its own formula was
    ♦(πA ∧ ♦πB) — which is sequential at the π level.

    New approach:
      1. Parse ALL formula definitions into a symbol→formula dict.
      2. Recursively walk from the L1 root symbol.
      3. At each φ node, detect nesting (sequential) vs flat ∧ (parallel)
         and emit plan steps accordingly — at EVERY level, not just L1.
      4. π leaf nodes are resolved to human-readable action strings.

    Result: sequential groups correctly show [SEQUENTIAL] with →p connectors,
    parallel groups show [PARALLEL] with ∧ connectors.
    """

    # ── 1. Parse all symbol definitions ──────────────────────────────────
    # sym_defs: symbol_string → rhs_string
    sym_defs = {}
    for line in ltl_lines:
        line = line.strip()
        if not line or "=" not in line or line.startswith("L"):
            continue
        lhs, rhs = line.split("=", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
        if lhs.startswith(("φ", "π")):
            sym_defs[lhs] = rhs

    # ── 2. Build π → human-readable action map ───────────────────────────
    pi_to_action = {}
    for sym, rhs in sym_defs.items():
        if not sym.startswith("π"):
            continue
        m_move   = re.search(r"Move\(([^,]+),([^)]+)\)", rhs)
        m_pickup = re.search(r"Pickup\(([^)]+)\)", rhs)
        m_act    = re.search(r"♦Act_(\w+)\(([^)]+)\)", rhs)
        m_verb   = re.search(r"♦(\w+)\(([^)]+)\)", rhs)

        if m_move and m_pickup:
            obj = m_move.group(1).strip()
            loc = m_move.group(2).strip().replace("_", " ")
            pi_to_action[sym] = f"Pick up {obj} → Place {obj} in {loc}"
        elif m_act:
            pi_to_action[sym] = f"{m_act.group(1).capitalize()} {m_act.group(2)}"
        elif m_verb:
            pi_to_action[sym] = f"{m_verb.group(1).capitalize()} {m_verb.group(2)}"
        else:
            pi_to_action[sym] = sym  # fallback

    # ── 3. Helper: extract ordered symbol references from an RHS string ──
    def _parse_rhs(rhs):
        """
        Returns (is_sequential, ordered_list_of_symbols).

        is_sequential=True  → ♦(A ∧ ♦B ∧ ♦C ...)  nested structure
        is_sequential=False → ♦A ∧ ♦B ∧ ♦C ...     flat conjunction

        Detection rule:
          If the RHS contains  ♦(  ...  ∧ ♦  inside the parens → sequential.
          Otherwise → parallel (flat conjunction of ♦ terms).

        Symbol extraction: find all φ/π tokens in left-to-right order.
        """
        # Sequential: at least one ♦( ... ∧ ♦ pattern
        is_seq = bool(re.search(r'♦\s*\([^)]*∧\s*♦', rhs))
        # Extract all symbol names in order (φ or π tokens)
        syms = re.findall(r'[φπ][^\s∧∨♦□¬→()=\n]+', rhs)
        return is_seq, syms

    # ── 4. Recursive walk: build flat list of plan steps ─────────────────
    plan_steps = []
    step_counter = [1]   # mutable counter shared across recursion

    def _walk(sym, parent_sequential=False):
        """
        Recursively emit plan steps from a symbol.

        φ symbols: inspect formula, then recurse into children.
        π symbols: emit a single leaf action step.
        """
        if sym not in sym_defs:
            # Unknown symbol — emit as-is
            action = pi_to_action.get(sym, sym)
            plan_steps.append({
                "step"   : step_counter[0],
                "mode"   : "sequential",
                "symbol" : sym,
                "actions": [action],
            })
            step_counter[0] += 1
            return

        rhs = sym_defs[sym]

        # ── π leaf: single action ─────────────────────────────────────
        if sym.startswith("π"):
            action = pi_to_action.get(sym, sym)
            plan_steps.append({
                "step"   : step_counter[0],
                "mode"   : "sequential",
                "symbol" : sym,
                "actions": [action],
            })
            step_counter[0] += 1
            return

        # ── φ node: parse ordering of children ───────────────────────
        is_seq, child_syms = _parse_rhs(rhs)

        if not child_syms:
            return  # empty formula — skip

        if is_seq:
            # Sequential: each child gets its own step (or group of steps)
            # Walk children left-to-right; each emits its own steps
            for child_sym in child_syms:
                _walk(child_sym, parent_sequential=True)
        else:
            # Parallel: ALL children are executed together in one step
            # Collect all leaf actions beneath this φ node
            def _collect_actions(s):
                """Recursively collect all π actions under symbol s."""
                if s not in sym_defs:
                    return [pi_to_action.get(s, s)]
                r = sym_defs[s]
                if s.startswith("π"):
                    return [pi_to_action.get(s, s)]
                _, children = _parse_rhs(r)
                actions = []
                for c in children:
                    actions.extend(_collect_actions(c))
                return actions

            all_actions = _collect_actions(sym)
            if all_actions:
                mode = "parallel" if len(all_actions) > 1 else "sequential"
                plan_steps.append({
                    "step"   : step_counter[0],
                    "mode"   : mode,
                    "symbol" : sym,
                    "actions": all_actions,
                })
                step_counter[0] += 1

    # ── 5. Find L1 root symbol and start walk ────────────────────────────
    # The L1 root symbol has subscript ₁ and superscript ¹ → "φ¹₁"
    root_sym = None
    for sym in sym_defs:
        if sym.startswith("φ") and "₁" in sym:
            root_sym = sym
            break

    if root_sym is None:
        # Fallback: pick the first φ symbol
        for sym in sym_defs:
            if sym.startswith("φ"):
                root_sym = sym
                break

    if root_sym:
        _walk(root_sym)

    return plan_steps, pi_to_action


def print_ltl_plan(plan_steps, title="LTL-DERIVED ACTION PLAN"):
    """
    Print the plan in a clean, readable format.

    Sequential steps use →p connector.
    Parallel steps use ∧ connector.
    """
    print()
    print("═" * 55)
    print(f"  {title}")
    print("═" * 55)

    if not plan_steps:
        print("  (No plan steps generated)")
        return

    for step in plan_steps:
        mode    = step["mode"]
        actions = step["actions"]
        sym     = step.get("symbol", "")

        print(f"\n  Step {step['step']} [{mode.upper()}]  {sym}")
        if mode == "parallel":
            for action in actions:
                print(f"    ∧  {action}")
        else:
            for action in actions:
                print(f"    →p {action}")

    print()
    print(f"  Total steps: {len(plan_steps)}")
    total_actions = sum(len(s["actions"]) for s in plan_steps)
    print(f"  Total actions: {total_actions}")
    par_steps = sum(1 for s in plan_steps if s["mode"] == "parallel")
    seq_steps = sum(1 for s in plan_steps if s["mode"] == "sequential")
    print(f"  Sequential steps: {seq_steps}  |  Parallel steps: {par_steps}")


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    instruction = input("Enter Task Instruction:\n> ").strip()
    print(f"\n📝 Instruction: {instruction}\n")

    # 1. Generate HTT text via LLM
    htt_text = generate_valid_htt(instruction)
    print("\n===== CLEAN HTT TEXT ====="); print(htt_text)

    # 2. Build tree
    root = build_htt_from_text(htt_text)

    # 3. Merge pick+place pairs → single π node, then flatten to 3 levels
    merge_pick_place_leaves(root)
    flatten_to_3_levels(root)
    print("\n===== HTT AFTER LEAF MERGE + FLATTEN ====="); print_htt(root)

    errors = validate_htt(root)
    if errors:
        print("\n⚠ Errors:"); [print(f"  - {e}") for e in errors]
        if root is None: return
    else:
        print(f"\n✅ HTT Valid: {count_nodes(root)} nodes")

    # 4. Extract temporal relations
    print("\n🔁 Extracting temporal relations...")
    extract_temporal_relations(root, instruction)

    # 5. Generate sc-LTL
    print("\n===== SC-LTL SPECIFICATIONS (paper notation) =====")
    ltl_lines = convert_to_sc_ltl(root)
    for line in ltl_lines: print(line)

    # 5b. Generate readable plan from LTL schema
    plan_steps, pi_map = ltl_plan_from_schema(ltl_lines, root)
    print_ltl_plan(plan_steps, title="PLAN DERIVED FROM LTL SCHEMA")

    # 6. Ground atomic predicates
    grounded = ground_atomic_predicates(root)
    print("\n===== ATOMIC PREDICATE GROUNDING =====")
    for tid, info in grounded.items():
        print(f"\n  Task {tid}: {info['action']}")
        print(f"    Pre: {info['pre']}")
        print(f"    Eff: {info['eff']}")

    # 7. Final HTT
    print("\n===== HIERARCHICAL TASK TREE (HTT) =====")
    print_htt(root)

if __name__ == "__main__":
    main()