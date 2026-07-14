"""
Flask backend + UI  —  HTT Hybrid Planning System
==================================================
Updated with:
  - Radar Chart  (6 metrics spider)
  - Bar Chart    (LTL vs Imperative per metric)
  - Gauge Chart  (Agreement Score arc)
  - Step Timeline (Gantt-style parallel/sequential)
  - Extra metrics: task_complexity, parallelism_ratio,
                   state_validity, formula_depth,
                   htt_balance, redundancy_flags

Place this file in the SAME directory as ltlfinal1.py + imperativeplan1.py.

    pip install flask flask-cors
    python app.py
    open  http://localhost:5000
"""
import os, sys, re, time, json, importlib.util, traceback
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ═══ Load pipeline ═══════════════════════════════════════
_dir = os.path.dirname(os.path.abspath(__file__))

def _load(alias, *fnames):
    for fname in fnames:
        p = os.path.join(_dir, fname)
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location(alias, p)
            mod  = importlib.util.module_from_spec(spec)
            sys.modules[alias] = mod
            spec.loader.exec_module(mod)
            print(f"✅  Loaded {fname} as '{alias}'")
            return mod
    raise FileNotFoundError(f"None of {fnames} found in {_dir}")

try:
    ltl = _load("ltl_mod",        "ltlfinal2.py", "ltlfinal2.py")
    imp = _load("imperativeplan2", "imperativeplan2.py")

    generate_valid_htt         = ltl.generate_valid_htt
    build_htt_from_text        = ltl.build_htt_from_text
    merge_pick_place_leaves    = ltl.merge_pick_place_leaves
    flatten_to_3_levels        = ltl.flatten_to_3_levels
    validate_htt               = ltl.validate_htt
    extract_temporal_relations = ltl.extract_temporal_relations
    convert_to_sc_ltl          = ltl.convert_to_sc_ltl
    count_nodes                = ltl.count_nodes
    ltl_plan_from_schema       = ltl.ltl_plan_from_schema

    deep_copy_htt              = imp.deep_copy_htt
    purge_stale_relations      = imp.purge_stale_relations
    run_imperative_pipeline    = imp.run_imperative_pipeline
    imperative_plan_summary    = imp.imperative_plan_summary

    PIPELINE_OK = True
    print("✅  HTT pipeline ready.")
except Exception as e:
    PIPELINE_OK = False
    print(f"⚠   Pipeline load failed: {e}")
    traceback.print_exc()


# ═══ Metric helpers ═══════════════════════════════════════

def _classify_structure(ltl_lines):
    combined = " ".join(l.split("=",1)[1] if "=" in l else l for l in ltl_lines)
    if re.search(r"♦\s*\([^)]*∧\s*♦", combined): return "sequential"
    if "∧" in combined and "♦" in combined:        return "parallel"
    return "single"

def _formula_depth(ltl_lines):
    """Count nesting depth of ♦( in L1 formula."""
    for line in ltl_lines:
        if "¹₁" in line and "=" in line:
            rhs = line.split("=",1)[1]
            return rhs.count("♦(")
    return 0

def _extract_ltl_objects(ltl_lines):
    objects, actions = set(), []
    for line in ltl_lines:
        line = line.strip()
        if not (line.startswith("π") and "=" in line): continue
        rhs = line.split("=",1)[1]
        for m in re.finditer(r"Move\(([^,]+),([^)]+)\)", rhs):
            obj = m.group(1).strip(); loc = m.group(2).strip().replace("_"," ")
            objects.add(obj.lower()); actions.append(f"{obj} → {loc}")
        for m in re.finditer(r"Pickup\(([^)]+)\)", rhs):
            objects.add(m.group(1).strip().lower())
    return objects, actions

def _extract_imp_objects(imp_steps):
    objects, actions = set(), []
    for step in imp_steps:
        for act in step["actions"]:
            if not act.get("success", True): continue
            action = act.get("action","")
            m = re.search(r"(?:Place|Move|Put)\s+(\w+)\s+(?:in|into|on|to|onto)\s+(.+)", action, re.I)
            if m:
                obj=m.group(1).strip().lower(); loc=m.group(2).strip().lower()
                objects.add(obj); actions.append(f"{obj} → {loc}")
            else:
                m2 = re.search(r"(?:Pick up|Grab|Take)\s+(\w+)", action, re.I)
                if m2: objects.add(m2.group(1).strip().lower())
    return objects, actions

def _compute_coverage(ltl_lines, imp_steps):
    ltl_objs, ltl_acts = _extract_ltl_objects(ltl_lines)
    imp_objs, imp_acts = _extract_imp_objects(imp_steps)
    imp_objs_n = {o.lower().strip() for o in imp_objs}
    imp_acts_n = {a.lower().strip() for a in imp_acts}
    obj_cov = round(100*sum(1 for o in ltl_objs if o in imp_objs_n)/len(ltl_objs)) if ltl_objs else 100
    act_cov = round(100*sum(1 for a in ltl_acts if a.lower().strip() in imp_acts_n)/len(ltl_acts)) if ltl_acts else 100
    miss_o  = sorted(o for o in ltl_objs if o not in imp_objs_n)
    miss_a  = [a for a in ltl_acts if a.lower().strip() not in imp_acts_n]
    return {"ltl_objects":sorted(ltl_objs),"imp_objects":sorted(imp_objs),
            "ltl_actions":ltl_acts,"imp_actions_done":imp_acts,
            "object_coverage":obj_cov,"action_coverage":act_cov,
            "overall_coverage":round((obj_cov+act_cov)/2) if (ltl_objs or ltl_acts) else 100,
            "missing_objects":miss_o,"missing_actions":miss_a}

def _compute_ordering(ltl_plan_steps, imp_steps):
    ltl_seq=[]
    for step in ltl_plan_steps:
        if step.get("mode")=="sequential":
            for action in step.get("actions",[]):
                obj=action.split("→")[0].strip().lower()
                m=re.match(r"(?:pick\s+)?(\w+)",obj,re.I)
                if m:
                    t=m.group(1).lower()
                    if t not in ("pick","place","move","put") and t not in ltl_seq:
                        ltl_seq.append(t)
    imp_seq=[]
    for step in imp_steps:
        for act in step.get("actions",[]):
            if not act.get("success",True): continue
            m=re.search(r"(?:Place|Move|Put)\s+(\w+)",act.get("action",""),re.I)
            if m:
                obj=m.group(1).lower()
                if obj not in imp_seq: imp_seq.append(obj)
    if len(ltl_seq)<2:
        return {"score":100,"ltl_seq":ltl_seq,"imp_seq":imp_seq,
                "concordant":0,"discordant":0,
                "detail":"No sequential constraints (parallel or single-object plan)."}
    concordant=discordant=0
    for i in range(len(ltl_seq)):
        for j in range(i+1,len(ltl_seq)):
            try:
                pa=imp_seq.index(ltl_seq[i]); pb=imp_seq.index(ltl_seq[j])
                if pa<pb: concordant+=1
                else:      discordant+=1
            except ValueError: pass
    total=concordant+discordant
    score=round(100*concordant/total) if total else 100
    detail=(f"{concordant}/{total} pairs correct ({score}%). "
            f"LTL: {' → '.join(ltl_seq)}. Imp: {' → '.join(imp_seq) or '(none)'}.")
    return {"score":score,"ltl_seq":ltl_seq,"imp_seq":imp_seq,
            "concordant":concordant,"discordant":discordant,"detail":detail}

def _compute_state_validity(imp_steps, schemas):
    """% of actions where ALL preconditions were in state before execution."""
    total=satisfied=0
    for step in imp_steps:
        for act in step["actions"]:
            total+=1
            if act.get("success",False): satisfied+=1
    return round(100*satisfied/total) if total else 100

def _compute_parallelism_ratio(imp_steps):
    """parallel_steps / total_steps × 100"""
    if not imp_steps: return 0
    par=sum(1 for s in imp_steps if s.get("mode")=="parallel")
    return round(100*par/len(imp_steps))

def _compute_task_complexity(ltl_lines, htt_nodes):
    """Composite: #objects × structure_weight + tree_depth"""
    objs,_=_extract_ltl_objects(ltl_lines)
    struct=_classify_structure(ltl_lines)
    struct_w={"parallel":1.5,"sequential":1.2,"single":1.0}.get(struct,1.0)
    depth=max((n["level"] for n in htt_nodes),default=1)
    return round(len(objs)*struct_w*depth, 1)

def _detect_redundancy(imp_steps):
    """Count duplicate (object,action_type) pairs."""
    seen={}; dups=[]
    for step in imp_steps:
        for act in step["actions"]:
            key=(act.get("type",""),act.get("action","")[:20])
            seen[key]=seen.get(key,0)+1
            if seen[key]==2: dups.append(act.get("action",""))
    return dups

def _compute_htt_balance(htt_nodes):
    """How evenly distributed nodes are across levels (0=unbalanced, 100=perfect)."""
    from collections import Counter
    levels=Counter(n["level"] for n in htt_nodes)
    if len(levels)<=1: return 100
    counts=list(levels.values())
    mx,mn=max(counts),min(counts)
    if mx==0: return 100
    return round(100*(1-(mx-mn)/mx))

# ═══ Serialise ════════════════════════════════════════════

def _htt_nodes_relations(root, nodes=None, rels=None, level=1):
    if nodes is None: nodes,rels=[],[]
    nodes.append({"id":root.task_id,"label":root.description,"level":level})
    for (a,b) in root.temporal_relations: rels.append({"from":a,"to":b})
    for c in root.children: _htt_nodes_relations(c,nodes,rels,level+1)
    return nodes,rels

def _serialise_imperative(imp_result, ltl_lines, ltl_plan_steps, htt_nodes):
    schemas         = imp_result.get("schemas",{})
    execution_steps = imp_result.get("execution_steps",[])
    failures_list   = imp_result.get("failures",[])
    initial_state   = imp_result.get("initial_state",set())
    final_state     = imp_result.get("final_state",set())
    par_groups      = [s for s in execution_steps if s.get("mode")=="parallel"]

    raw_steps = imperative_plan_summary(imp_result)
    steps=[]
    for s in raw_steps:
        actions=[]
        for a in s["actions"]:
            actions.append({"id":a["id"],"action":a["action"],
                            "type":a.get("type","generic"),
                            "pre":a.get("pre",[]),"eff":a.get("eff",[]),
                            "success":a["success"],"auto":a.get("auto",False),
                            "adds":a.get("eff",[])})
        steps.append({"step":s["step"],"mode":s["mode"],"actions":actions})

    total        = sum(len(s["actions"]) for s in steps)
    done         = sum(1 for s in steps for a in s["actions"] if a["success"])
    success_rate = round(100*done/total) if total else 100

    cov  = _compute_coverage(ltl_lines, steps)
    ord_ = _compute_ordering(ltl_plan_steps, steps)

    ltl_struct = _classify_structure(ltl_lines)
    has_par    = len(par_groups)>0
    par_agree  = (ltl_struct=="parallel")==has_par
    ltl_atoms  = sum(1 for l in ltl_lines if l.strip().startswith("π"))

    # Extra metrics
    state_validity    = _compute_state_validity(steps, schemas)
    parallelism_ratio = _compute_parallelism_ratio(steps)
    task_complexity   = _compute_task_complexity(ltl_lines, htt_nodes)
    redundancy_flags  = _detect_redundancy(steps)
    htt_balance       = _compute_htt_balance(htt_nodes)
    formula_depth     = _formula_depth(ltl_lines)
    htt_leaf_count    = sum(1 for n in htt_nodes if n["level"]==3)

    raw_score = (
        ord_["score"]/100*0.30 +
        cov["overall_coverage"]/100*0.30 +
        success_rate/100*0.20 +
        (1.0 if par_agree else 0.0)*0.15 +
        state_validity/100*0.05
    )
    verdict = "STRONG" if raw_score>=0.85 else "PARTIAL" if raw_score>=0.55 else "WEAK"

    return {
        "initial_state":sorted(initial_state),
        "steps":steps,
        "final_state":sorted(final_state),
        "executed":done,"total":total,
        "failures":len(failures_list),
        "failure_list":[{"id":tid,"missing":miss} for tid,miss in failures_list],
        "_comp":{
            "ltl_structure":ltl_struct,"ltl_atoms":ltl_atoms,
            "imp_actions":total,"parallel_agree":par_agree,
            "ltl_parallel":ltl_struct=="parallel","imp_parallel":has_par,
            "success_rate":success_rate,"failures":len(failures_list),
            "score":round(raw_score,3),"verdict":verdict,
            # coverage
            "object_coverage":cov["object_coverage"],
            "action_coverage":cov["action_coverage"],
            "overall_coverage":cov["overall_coverage"],
            "ltl_objects":cov["ltl_objects"],"imp_objects":cov["imp_objects"],
            "missing_objects":cov["missing_objects"],"missing_actions":cov["missing_actions"],
            # ordering
            "ordering_consistency":ord_["score"],"ordering_detail":ord_["detail"],
            "ordering_ltl_seq":ord_["ltl_seq"],"ordering_imp_seq":ord_["imp_seq"],
            "ordering_concordant":ord_["concordant"],"ordering_discordant":ord_["discordant"],
            # extra metrics
            "state_validity":state_validity,
            "parallelism_ratio":parallelism_ratio,
            "task_complexity":task_complexity,
            "redundancy_flags":redundancy_flags,
            "htt_balance":htt_balance,
            "formula_depth":formula_depth,
            "htt_leaf_count":htt_leaf_count,
            "htt_node_count":len(htt_nodes),
        }
    }

# ═══ Routes ═══════════════════════════════════════════════

@app.route("/api/health")
def health(): return jsonify({"ok":PIPELINE_OK})

@app.route("/favicon.ico")
def favicon(): return "",204

@app.route("/api/plan",methods=["POST"])
def plan():
    if not PIPELINE_OK:
        return jsonify({"error":"Pipeline not loaded — check server console."}),503
    data        = request.get_json(force=True)
    instruction = (data.get("instruction") or "").strip()
    if not instruction:
        return jsonify({"error":"No instruction provided."}),400
    try:
        t0=time.perf_counter()
        htt_text  = generate_valid_htt(instruction)
        base_root = build_htt_from_text(htt_text)
        if base_root is None:
            return jsonify({"error":"LLM returned empty output. Check MODEL_PATH."}),500
        flatten_to_3_levels(base_root)
        errs=validate_htt(base_root)
        if errs: print(f"HTT warnings: {errs}")
        extract_temporal_relations(base_root,instruction)
        ltl_root=deep_copy_htt(base_root)
        merge_pick_place_leaves(ltl_root)
        purge_stale_relations(ltl_root)
        ltl_lines=convert_to_sc_ltl(ltl_root)
        ltl_plan_steps,pi_to_action=ltl_plan_from_schema(ltl_lines,ltl_root)
        imp_root=deep_copy_htt(base_root)
        imp_result=run_imperative_pipeline(imp_root,instruction)
        elapsed=round(time.perf_counter()-t0,2)
        htt_nodes,htt_rels=_htt_nodes_relations(base_root)
        ltl_struct=_classify_structure(ltl_lines)
        imp_json=_serialise_imperative(imp_result,ltl_lines,ltl_plan_steps,htt_nodes)
        comp=imp_json.pop("_comp")
        ltl_plan_out=[{"step":s["step"],"mode":s["mode"],
                       "symbol":s.get("symbol",""),"actions":s["actions"]}
                      for s in ltl_plan_steps]
        return jsonify({
            "htt":{"nodes":htt_nodes,"relations":htt_rels},
            "ltl":{"structure":ltl_struct,"raw_lines":ltl_lines,"plan":ltl_plan_out},
            "imperative":imp_json,
            "comparison":comp,
            "elapsed_sec":elapsed,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error":str(e)}),500

@app.route("/")
def index(): return _HTML,200,{"Content-Type":"text/html; charset=utf-8"}
_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>HTT Hybrid Planning System</title>
<script src="https://unpkg.com/react@18/umd/react.development.js"></script>
<script src="https://unpkg.com/react-dom@18/umd/react-dom.development.js"></script>
<script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=Syne:wght@700;800&display=swap" rel="stylesheet"/>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#060b14;color:#c8d6f0;font-family:'IBM Plex Mono',monospace;min-height:100vh}
::-webkit-scrollbar{width:4px;height:4px}
::-webkit-scrollbar-track{background:#060b14}
::-webkit-scrollbar-thumb{background:#1a3050;border-radius:2px}

.card{background:#0b1220;border:1px solid #162440;border-radius:10px;overflow:hidden}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.three-col{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.four-col{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.six-col{display:grid;grid-template-columns:repeat(6,1fr);gap:10px}
@media(max-width:900px){.two-col,.three-col,.four-col,.six-col{grid-template-columns:1fr!important}}

.hglow{text-shadow:0 0 40px rgba(0,229,160,.5),0 0 80px rgba(0,229,160,.15)}

.tab-btn{background:transparent;border:none;color:#4a6a8a;padding:10px 16px;cursor:pointer;
  font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:1.2px;text-transform:uppercase;
  border-bottom:2px solid transparent;transition:all .2s;white-space:nowrap}
.tab-btn:hover{color:#c8d6f0}
.tab-btn.active{color:#00e5a0;border-bottom:2px solid #00e5a0}

.run-btn{background:linear-gradient(135deg,#00e5a0,#00aaff);border:none;color:#060b14;
  padding:13px 38px;border-radius:8px;cursor:pointer;font-family:'IBM Plex Mono',monospace;
  font-weight:600;font-size:12px;letter-spacing:1.5px;transition:all .3s;text-transform:uppercase}
.run-btn:hover:not(:disabled){transform:translateY(-2px);box-shadow:0 10px 30px rgba(0,229,160,.35)}
.run-btn:disabled{opacity:.4;cursor:not-allowed}
.ex-btn{background:#0b1220;border:1px solid #162440;color:#4a6a8a;padding:5px 10px;
  border-radius:5px;cursor:pointer;font-family:'IBM Plex Mono',monospace;font-size:10px;
  transition:all .2s;text-align:left}
.ex-btn:hover{border-color:#00e5a0;color:#00e5a0}

.mc{background:#060b14;border:1px solid #162440;border-radius:8px;padding:16px;text-align:center;position:relative;overflow:hidden}
.mc::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,var(--accent,#00e5a0),transparent)}

.hs{animation:fsi .35s ease forwards;opacity:0}
@keyframes fsi{from{opacity:0;transform:translateX(-10px)}to{opacity:1;transform:translateX(0)}}
.pulse{animation:pu 1.5s ease-in-out infinite}
@keyframes pu{0%,100%{opacity:1}50%{opacity:.3}}
.spin{animation:sp 1s linear infinite;display:inline-block}
@keyframes sp{from{transform:rotate(0)}to{transform:rotate(360deg)}}

.nl1{color:#00e5a0;font-weight:600}
.nl2{color:#00aaff}
.nl3{color:#c8d6f0}
.fop{color:#ff6b9d}
.fphi{color:#ffaa44}
.fpi{color:#00e5a0}

.ss{border-left:2px solid #00aaff;padding-left:10px}
.sp2{border-left:2px solid #ffaa44;padding-left:10px}

.badge{font-size:9px;padding:2px 7px;border-radius:4px;text-transform:uppercase;letter-spacing:.8px;font-weight:600}
.b-pick{background:rgba(0,170,255,.12);color:#00aaff}
.b-place{background:rgba(0,229,160,.12);color:#00e5a0}
.b-auto{background:rgba(255,170,68,.12);color:#ffaa44}
.b-gen{background:rgba(200,214,240,.06);color:#7090b0}
.b-seq{background:rgba(0,170,255,.08);color:#00aaff;border:1px solid rgba(0,170,255,.2)}
.b-par{background:rgba(255,170,68,.08);color:#ffaa44;border:1px solid rgba(255,170,68,.2)}
.b-strong{background:rgba(0,229,160,.12);color:#00e5a0;border:1px solid rgba(0,229,160,.25)}
.b-partial{background:rgba(255,209,102,.12);color:#ffd166;border:1px solid rgba(255,209,102,.25)}
.b-weak{background:rgba(255,107,107,.12);color:#ff6b6b;border:1px solid rgba(255,107,107,.25)}

.stag{display:inline-block;font-size:10px;padding:2px 8px;border-radius:4px;margin:2px}
.si{background:rgba(0,170,255,.08);border:1px solid rgba(0,170,255,.2);color:#4ab0ff}
.sf{background:rgba(0,229,160,.08);border:1px solid rgba(0,229,160,.2);color:#00e5a0}
.sm{background:rgba(255,107,107,.08);border:1px solid rgba(255,107,107,.2);color:#ff6b6b}
.so{background:rgba(200,214,240,.05);border:1px solid rgba(200,214,240,.12);color:#7090b0}

.rb{display:inline-flex;align-items:center;gap:6px;background:rgba(0,170,255,.06);
  border:1px solid rgba(0,170,255,.18);padding:3px 10px;border-radius:4px;font-size:11px;color:#5090c0;margin:2px}

textarea{background:#0b1220!important;border:1px solid #162440!important;color:#c8d6f0!important;
  font-family:'IBM Plex Mono',monospace!important;font-size:13px!important;border-radius:8px!important;
  resize:vertical!important;outline:none!important;padding:14px!important;width:100%!important;
  transition:border-color .2s!important;line-height:1.6!important}
textarea:focus{border-color:#00e5a0!important;box-shadow:0 0 0 2px rgba(0,229,160,.08)!important}

.divider{height:1px;background:#162440;margin:14px 0}
.err-banner{background:rgba(255,107,107,.07);border:1px solid rgba(255,107,107,.25);
  border-radius:8px;padding:14px;color:#ff6b6b;font-size:12px}

.cov-track{height:7px;border-radius:4px;background:#162440;overflow:hidden;flex:1}
.cov-fill{height:100%;border-radius:4px;transition:width .6s cubic-bezier(.16,1,.3,1)}

.grid-label{font-size:9px;color:#3a5a7a;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px}
</style>
</head>
<body>
<div id="root"></div>
<script type="text/babel">
const {useState,useEffect,useRef,useCallback} = React;

const EXAMPLES=[
  "Place plates in the lower rack. Then place cups in the upper rack.",
  "Pick up plates and cups and spoons simultaneously and place them in their racks.",
  "Pick up the book and place it on the shelf.",
  "Put plates, mugs and utensils into the lower rack in any order. After that, first put saucers then put cups into the upper rack.",
];

const vc=v=>v==="STRONG"?"#00e5a0":v==="PARTIAL"?"#ffd166":"#ff6b6b";
const vi=v=>v==="STRONG"?"✅":v==="PARTIAL"?"⚠️":"❌";
const pct=v=>v+"%";
const clr=(v,lo=50,hi=80)=>v>=hi?"#00e5a0":v>=lo?"#ffd166":"#ff6b6b";

/* ── Canvas Radar Chart ─────────────────────────────────────── */
function RadarChart({metrics}){
  const canvasRef=useRef(null);
  useEffect(()=>{
    const canvas=canvasRef.current; if(!canvas)return;
    const ctx=canvas.getContext("2d");
    const W=canvas.width=260,H=canvas.height=260;
    ctx.clearRect(0,0,W,H);
    const cx=W/2,cy=H/2,R=90;
    const labels=["Ordering","Coverage","Execution","Parallel","State Valid","HTT Balance"];
    const vals=[
      metrics.ordering_consistency/100,
      metrics.overall_coverage/100,
      metrics.success_rate/100,
      metrics.parallel_agree?1:0,
      metrics.state_validity/100,
      metrics.htt_balance/100,
    ];
    const N=labels.length;
    const angle=(i)=>(-Math.PI/2)+(2*Math.PI*i/N);

    // Draw web
    [0.2,0.4,0.6,0.8,1.0].forEach(r=>{
      ctx.beginPath();
      for(let i=0;i<N;i++){
        const a=angle(i),x=cx+R*r*Math.cos(a),y=cy+R*r*Math.sin(a);
        i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
      }
      ctx.closePath();
      ctx.strokeStyle=`rgba(22,36,64,${r===1?0.9:0.5})`;
      ctx.lineWidth=r===1?1.5:0.8;
      ctx.stroke();
    });

    // Axes
    for(let i=0;i<N;i++){
      const a=angle(i);
      ctx.beginPath();
      ctx.moveTo(cx,cy);
      ctx.lineTo(cx+R*Math.cos(a),cy+R*Math.sin(a));
      ctx.strokeStyle="rgba(22,36,64,0.6)";
      ctx.lineWidth=0.8;
      ctx.stroke();
    }

    // Data polygon
    ctx.beginPath();
    for(let i=0;i<N;i++){
      const a=angle(i),v=vals[i];
      const x=cx+R*v*Math.cos(a),y=cy+R*v*Math.sin(a);
      i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);
    }
    ctx.closePath();
    const grad=ctx.createRadialGradient(cx,cy,0,cx,cy,R);
    grad.addColorStop(0,"rgba(0,229,160,0.35)");
    grad.addColorStop(1,"rgba(0,170,255,0.10)");
    ctx.fillStyle=grad;
    ctx.fill();
    ctx.strokeStyle="#00e5a0";
    ctx.lineWidth=2;
    ctx.stroke();

    // Dots
    for(let i=0;i<N;i++){
      const a=angle(i),v=vals[i];
      const x=cx+R*v*Math.cos(a),y=cy+R*v*Math.sin(a);
      ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);
      ctx.fillStyle="#00e5a0";ctx.fill();
      ctx.strokeStyle="#060b14";ctx.lineWidth=1.5;ctx.stroke();
    }

    // Labels
    ctx.font="bold 9px IBM Plex Mono";
    ctx.textAlign="center";ctx.textBaseline="middle";
    for(let i=0;i<N;i++){
      const a=angle(i),r2=R+22;
      const x=cx+r2*Math.cos(a),y=cy+r2*Math.sin(a);
      ctx.fillStyle="#7090b0";
      ctx.fillText(labels[i],x,y);
    }

    // Center score
    const sc=metrics.score;
    ctx.font="bold 22px Syne";ctx.textAlign="center";ctx.textBaseline="middle";
    ctx.fillStyle=vc(metrics.verdict);
    ctx.fillText((sc*100).toFixed(0)+"%",cx,cy-8);
    ctx.font="9px IBM Plex Mono";ctx.fillStyle="#4a6a8a";
    ctx.fillText("SCORE",cx,cy+12);
  },[metrics]);
  return <canvas ref={canvasRef} style={{display:"block",margin:"0 auto"}}/>;
}

/* ── Gauge Chart ─────────────────────────────────────────────── */
function GaugeChart({value, label, color}){
  const canvasRef=useRef(null);
  useEffect(()=>{
    const canvas=canvasRef.current; if(!canvas)return;
    const ctx=canvas.getContext("2d");
    const W=canvas.width=160,H=canvas.height=100;
    ctx.clearRect(0,0,W,H);
    const cx=W/2,cy=H-8,R=68,startA=Math.PI,endA=2*Math.PI;
    // Track
    ctx.beginPath();
    ctx.arc(cx,cy,R,startA,endA);
    ctx.strokeStyle="#162440";ctx.lineWidth=12;ctx.lineCap="round";ctx.stroke();
    // Value arc
    const sweepA=startA+(endA-startA)*(value/100);
    ctx.beginPath();
    ctx.arc(cx,cy,R,startA,sweepA);
    ctx.strokeStyle=color||clr(value);ctx.lineWidth=12;ctx.lineCap="round";ctx.stroke();
    // Text
    ctx.font="bold 20px Syne";ctx.textAlign="center";ctx.textBaseline="middle";
    ctx.fillStyle=color||clr(value);
    ctx.fillText(value+"%",cx,cy-12);
    ctx.font="8px IBM Plex Mono";ctx.fillStyle="#4a6a8a";
    ctx.fillText(label,cx,cy+6);
  },[value,label,color]);
  return <canvas ref={canvasRef} style={{display:"block",margin:"0 auto"}}/>;
}

/* ── Bar Chart ───────────────────────────────────────────────── */
function BarChart({data}){
  const canvasRef=useRef(null);
  useEffect(()=>{
    const canvas=canvasRef.current; if(!canvas)return;
    const ctx=canvas.getContext("2d");
    const W=canvas.width=canvas.offsetWidth||460,H=canvas.height=220;
    ctx.clearRect(0,0,W,H);
    const PAD={l:0,r:10,t:20,b:70};
    const innerW=W-PAD.l-PAD.r,innerH=H-PAD.t-PAD.b;
    const n=data.length,barW=Math.floor(innerW/n*0.45),gap=Math.floor(innerW/n);

    // Gridlines
    [0,25,50,75,100].forEach(v=>{
      const y=PAD.t+innerH*(1-v/100);
      ctx.beginPath();ctx.moveTo(PAD.l,y);ctx.lineTo(W-PAD.r,y);
      ctx.strokeStyle=v===0?"#162440":"rgba(22,36,64,0.5)";
      ctx.lineWidth=v===0?1.5:0.6;ctx.stroke();
      if(v>0){
        ctx.font="8px IBM Plex Mono";ctx.fillStyle="#2a4060";
        ctx.textAlign="right";ctx.fillText(v,PAD.l+22,y+3);
      }
    });

    data.forEach((d,i)=>{
      const x=PAD.l+gap*i+gap*0.28;
      const h=innerH*(d.value/100);
      const y=PAD.t+innerH-h;
      // Bar
      const grad=ctx.createLinearGradient(0,y,0,y+h);
      const c=d.color||clr(d.value);
      grad.addColorStop(0,c);
      grad.addColorStop(1,c+"44");
      ctx.fillStyle=grad;
      ctx.beginPath();
      ctx.roundRect(x,y,barW,h,3);
      ctx.fill();
      // Value
      ctx.font="bold 11px IBM Plex Mono";ctx.textAlign="center";
      ctx.fillStyle=c;ctx.fillText(d.value+"%",x+barW/2,y-7);
      // Label (multiline)
      ctx.font="8.5px IBM Plex Mono";ctx.fillStyle="#4a6a8a";
      const words=d.label.split(" ");
      words.forEach((w,wi)=>{
        ctx.fillText(w,x+barW/2,PAD.t+innerH+14+wi*13);
      });
    });
  },[data]);
  return <canvas ref={canvasRef} style={{display:"block",width:"100%",height:220}}/>;
}

/* ── Step Timeline ───────────────────────────────────────────── */
function StepTimeline({steps}){
  if(!steps||!steps.length) return <div style={{fontSize:11,color:"#3a5a7a"}}>No steps.</div>;
  const allActs=steps.flatMap(s=>s.actions);
  const total=allActs.length;
  return(
    <div>
      <div className="grid-label" style={{marginBottom:12}}>EXECUTION TIMELINE</div>
      {steps.map((step,si)=>{
        const ispar=step.mode==="parallel";
        const w=Math.max(8,Math.round(step.actions.length/total*100));
        return(
          <div key={si} style={{display:"flex",alignItems:"stretch",gap:8,marginBottom:8}}>
            <div style={{width:52,flexShrink:0,fontSize:9,color:"#3a5a7a",paddingTop:6,textAlign:"right"}}>
              S{step.step} <span className={`badge ${ispar?"b-par":"b-seq"}`}>{ispar?"∥":"→"}</span>
            </div>
            <div style={{flex:1}}>
              {step.actions.map((act,ai)=>(
                <div key={ai} style={{
                  display:"inline-block",
                  width:`${Math.max(30,Math.floor(100/step.actions.length)-2)}%`,
                  background:act.success
                    ?(ispar?"rgba(255,170,68,.12)":"rgba(0,170,255,.10)")
                    :"rgba(255,107,107,.12)",
                  border:`1px solid ${act.success?(ispar?"rgba(255,170,68,.3)":"rgba(0,170,255,.25)"):"rgba(255,107,107,.3)"}`,
                  borderRadius:5,padding:"4px 6px",marginRight:3,marginBottom:3,
                  verticalAlign:"top",
                }}>
                  <div style={{fontSize:9,color:act.success?(ispar?"#ffaa44":"#00aaff"):"#ff6b6b",fontWeight:600}}>
                    {act.success?"✔":"✘"} {act.type?.toUpperCase()}
                  </div>
                  <div style={{fontSize:9,color:"#8090a0",marginTop:2,overflow:"hidden",textOverflow:"ellipsis",whiteSpace:"nowrap",maxWidth:90}}>
                    {act.action?.split(" ").slice(2,4).join(" ")||act.action?.slice(0,12)}
                  </div>
                </div>
              ))}
            </div>
          </div>
        );
      })}
      <div style={{fontSize:9,color:"#3a5a7a",marginTop:8,borderTop:"1px solid #162440",paddingTop:8}}>
        {steps.filter(s=>s.mode==="parallel").length} parallel steps · {steps.filter(s=>s.mode==="sequential").length} sequential steps · {total} total actions
      </div>
    </div>
  );
}

/* ── Extra Metrics Grid ─────────────────────────────────────── */
function ExtraMetrics({C}){
  const items=[
    {label:"Task Complexity",    val:C.task_complexity,       note:"objects × struct_weight × depth",    unit:""},
    {label:"Parallelism Ratio",  val:C.parallelism_ratio+"%", note:"parallel steps / total steps",       unit:""},
    {label:"State Validity",     val:C.state_validity+"%",    note:"pre/eff satisfied per action",       unit:""},
    {label:"Formula Depth",      val:C.formula_depth,         note:"♦( nesting levels in sc-LTL L1",   unit:""},
    {label:"HTT Balance",        val:C.htt_balance+"%",       note:"node distribution across levels",    unit:""},
    {label:"HTT Nodes",          val:C.htt_node_count,        note:`${C.htt_leaf_count} leaf actions`,  unit:""},
  ];
  return(
    <div>
      <div className="grid-label">EXTRA EVALUATION METRICS</div>
      <div className="three-col" style={{marginBottom:16}}>
        {items.map(m=>(
          <div key={m.label} className="mc" style={{"--accent":"#7060ff"}}>
            <div style={{fontFamily:"Syne,sans-serif",fontSize:22,fontWeight:700,
              color:typeof m.val==="number"?"#aa90ff":
                    (m.val+"").includes("%")?clr(parseInt(m.val)):"#c8d6f0",
              marginBottom:4}}>{m.val}</div>
            <div style={{fontSize:10,color:"#c8d6f0",marginBottom:3}}>{m.label}</div>
            <div style={{fontSize:9,color:"#3a5a7a"}}>{m.note}</div>
          </div>
        ))}
      </div>
      {C.redundancy_flags&&C.redundancy_flags.length>0&&(
        <div style={{padding:"10px 14px",background:"rgba(255,170,68,.06)",
          border:"1px solid rgba(255,170,68,.2)",borderRadius:6,marginBottom:12}}>
          <div style={{fontSize:10,color:"#ffaa44",letterSpacing:1,marginBottom:6}}>⚠ REDUNDANT ACTIONS DETECTED</div>
          {C.redundancy_flags.map((a,i)=>(
            <div key={i} style={{fontSize:11,color:"#ffaa44"}}>• {a}</div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ── Small helpers ──────────────────────────────────────────── */
function SectionHeader({color="#00e5a0",label,badge}){
  return(
    <div style={{padding:"13px 18px",borderBottom:"1px solid #162440",display:"flex",alignItems:"center",gap:10}}>
      <div style={{width:7,height:7,borderRadius:"50%",background:color}}/>
      <span style={{fontSize:10,letterSpacing:1.2,color}}>{label}</span>
      {badge&&<span style={{marginLeft:"auto",fontSize:9,background:`${color}15`,color,padding:"2px 8px",borderRadius:3,letterSpacing:1}}>{badge}</span>}
    </div>
  );
}
function TabBar({tabs,active,onSelect}){
  return(
    <div style={{borderBottom:"1px solid #162440",padding:"0 10px",display:"flex",overflowX:"auto"}}>
      {tabs.map(t=><button key={t.key} className={`tab-btn ${active===t.key?"active":""}`} onClick={()=>onSelect(t.key)}>{t.label}</button>)}
    </div>
  );
}
function CovRow({label,pct2,color}){
  const c=color||clr(pct2);
  return(
    <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:7}}>
      <div style={{fontSize:10,color:"#5a7a9a",minWidth:110}}>{label}</div>
      <div className="cov-track"><div className="cov-fill" style={{width:pct2+"%",background:c}}/></div>
      <div style={{fontSize:11,color:c,minWidth:34,textAlign:"right"}}>{pct2}%</div>
    </div>
  );
}
function FormulaLine({line}){
  const eq=line.indexOf("=");
  if(eq===-1)return <div style={{fontSize:11,color:"#3a5a7a",padding:"2px 0"}}>{line}</div>;
  const lhs=line.slice(0,eq).trim(),rhs=line.slice(eq+1).trim();
  const parts=rhs.split(/(♦|∧|\(|\))/g);
  return(
    <div style={{fontSize:12,padding:"4px 0",borderBottom:"1px solid #0b1220",lineHeight:1.7}}>
      <span className={lhs.startsWith("φ")?"fphi":"fpi"}>{lhs}</span>
      <span style={{color:"#2a4060"}}> = </span>
      {parts.map((p,i)=>["♦","∧","(",")"].includes(p)
        ?<span key={i} className="fop">{p}</span>
        :<span key={i} style={{color:"#c8d6f0"}}>{p}</span>)}
    </div>
  );
}

/* ── HTT Tree ───────────────────────────────────────────────── */
function HTTTree({nodes,relations}){
  return(<div>
    <div className="grid-label">HIERARCHICAL TASK TREE</div>
    {nodes.map((n,i)=>(
      <div key={n.id} className="hs" style={{animationDelay:i*30+"ms",paddingLeft:(n.level-1)*18,marginBottom:5,display:"flex",alignItems:"center",gap:8}}>
        <span style={{fontSize:9,color:"#2a4060",minWidth:34,textAlign:"right",flexShrink:0}}>{n.id}</span>
        <span style={{fontSize:10,color:"#1a3050"}}>{"─".repeat(n.level)}</span>
        <span className={`nl${n.level}`} style={{fontSize:12}}>{n.label}</span>
      </div>
    ))}
    {relations.length>0&&(<div style={{marginTop:14}}>
      <div className="grid-label">TEMPORAL RELATIONS</div>
      <div>{relations.map((r,i)=><div key={i} className="rb"><span>{r.from}</span><span style={{color:"#2a4060"}}>→</span><span>{r.to}</span></div>)}</div>
    </div>)}
  </div>);
}

/* ── LTL Formula panel ─────────────────────────────────────── */
function LTLPanel({ltl}){
  const sections=[]; let cur=null;
  for(const raw of ltl.raw_lines){
    const line=raw.trim(); if(!line)continue;
    if(/^L\d/.test(line)){cur={header:line,lines:[]};sections.push(cur);}
    else if(cur)cur.lines.push(line);
    else{cur={header:"",lines:[line]};sections.push(cur);}
  }
  return(<div>
    <div className="grid-label">SC-LTL SPECIFICATION</div>
    {sections.map((sec,si)=>(
      <div key={si} style={{marginBottom:14}}>
        {sec.header&&<div style={{fontSize:10,color:"#2a4060",letterSpacing:2,marginBottom:5,borderBottom:"1px solid #162440",paddingBottom:3}}>{sec.header}</div>}
        {sec.lines.map((l,li)=><FormulaLine key={li} line={l}/>)}
      </div>
    ))}
    <div style={{marginTop:8,padding:"8px 12px",background:"rgba(255,170,68,.06)",border:"1px solid rgba(255,170,68,.2)",borderRadius:5,fontSize:11,color:"#ffaa44"}}>
      Structure: {ltl.structure.toUpperCase()}
    </div>
  </div>);
}

/* ── LTL Plan panel ─────────────────────────────────────────── */
function LTLPlanPanel({plan}){
  if(!plan||!plan.length)return <div style={{fontSize:11,color:"#3a5a7a"}}>No plan steps.</div>;
  return(<div>
    <div className="grid-label">PLAN FROM SC-LTL SCHEMA</div>
    {plan.map((step,i)=>(
      <div key={i} className={`hs ${step.mode==="parallel"?"sp2":"ss"}`} style={{animationDelay:i*50+"ms",marginBottom:10,paddingTop:8,paddingBottom:8}}>
        <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:6}}>
          <span className={`badge ${step.mode==="parallel"?"b-par":"b-seq"}`}>{step.mode}</span>
          <span style={{fontSize:9,color:"#2a4060"}}>{step.symbol}</span>
        </div>
        {step.actions.map((act,j)=>(
          <div key={j} style={{fontSize:12,color:"#c8d6f0",padding:"2px 0",display:"flex",alignItems:"center",gap:6}}>
            <span style={{color:step.mode==="parallel"?"#ffaa44":"#00aaff",minWidth:18}}>{step.mode==="parallel"?"∧":"→p"}</span>
            <span>{act}</span>
          </div>
        ))}
      </div>
    ))}
    <div style={{marginTop:6,fontSize:9,color:"#3a5a7a"}}>{plan.length} step(s) · {plan.filter(s=>s.mode==="parallel").length} ∥ · {plan.filter(s=>s.mode==="sequential").length} →p</div>
  </div>);
}

/* ── Imp execution panel ───────────────────────────────────── */
function ImpStepsPanel({imp}){
  return(<div>
    <div className="grid-label">INITIAL STATE</div>
    <div style={{marginBottom:12}}>{imp.initial_state.map((s,i)=><span key={i} className="stag si">{s}</span>)}</div>
    <div className="divider"/>
    <div className="grid-label">EXECUTION PLAN</div>
    {imp.steps.map((step,i)=>{
      const ispar=step.mode==="parallel";
      return(
        <div key={i} className={`hs ${ispar?"sp2":"ss"}`} style={{animationDelay:i*50+"ms",marginBottom:10,paddingTop:8,paddingBottom:8}}>
          <div style={{display:"flex",alignItems:"center",gap:8,marginBottom:6}}>
            <span className={`badge ${ispar?"b-par":"b-seq"}`}>{step.mode}</span>
            <span style={{fontSize:9,color:"#2a4060"}}>STEP {step.step}  {ispar?"∧":"→p"}</span>
          </div>
          {step.actions.map((act,j)=>{
            const tc=act.type==="pick"?"b-pick":act.type==="place"?"b-place":act.auto?"b-auto":"b-gen";
            return(
              <div key={j} style={{display:"flex",alignItems:"flex-start",gap:8,marginBottom:4}}>
                <span style={{fontSize:14,lineHeight:1.4}}>{act.success?"✔":"✘"}</span>
                <div>
                  <div style={{display:"flex",alignItems:"center",gap:6,marginBottom:2,flexWrap:"wrap"}}>
                    <span style={{fontSize:9,color:"#2a4060"}}>[{act.id}]</span>
                    {act.auto&&<span className="badge b-auto">AUTO</span>}
                    <span className={`badge ${tc}`}>{act.type}</span>
                    <span style={{fontSize:12,color:act.success?"#c8d6f0":"#ff6b6b"}}>{act.action}</span>
                  </div>
                  {act.success&&act.adds?.length>0&&<div style={{fontSize:10,color:"#2a6a4a"}}>+ {act.adds.join(", ")}</div>}
                  {!act.success&&act.pre&&<div style={{fontSize:10,color:"#ff6b6b"}}>✗ missing: {act.pre.join(", ")}</div>}
                </div>
              </div>
            );
          })}
        </div>
      );
    })}
    <div style={{marginTop:10,padding:"10px 14px",
      background:imp.failures===0?"rgba(0,229,160,.05)":"rgba(255,107,107,.05)",
      border:`1px solid ${imp.failures===0?"rgba(0,229,160,.18)":"rgba(255,107,107,.18)"}`,
      borderRadius:6,display:"flex",alignItems:"center",gap:12}}>
      <span style={{fontSize:18,fontWeight:700,color:imp.failures===0?"#00e5a0":"#ff6b6b"}}>{imp.executed}/{imp.total}</span>
      <div>
        <div style={{fontSize:11,color:"#c8d6f0"}}>Actions executed</div>
        <div style={{fontSize:10,color:"#3a5a7a"}}>{imp.failures} failure(s)</div>
      </div>
    </div>
  </div>);
}

/* ── Imp state panel ────────────────────────────────────────── */
function ImpStatePanel({imp,C}){
  return(<div>
    <div className="grid-label">INITIAL STATE</div>
    <div style={{marginBottom:10}}>{imp.initial_state.map((s,i)=><span key={i} className="stag si">{s}</span>)}</div>
    <div className="divider"/>
    <div className="grid-label">FINAL WORLD STATE</div>
    <div style={{marginBottom:10}}>{imp.final_state.map((s,i)=><span key={i} className="stag sf">{s}</span>)}</div>
    {imp.failure_list&&imp.failure_list.length>0&&(<><div className="divider"/>
      <div className="grid-label" style={{color:"#ff6b6b"}}>FAILURES</div>
      {imp.failure_list.map((f,i)=><div key={i} style={{fontSize:11,color:"#ff6b6b",marginBottom:4}}>✘ [{f.id}] missing: {f.missing?.join(", ")}</div>)}
    </>)}
    <div className="divider"/>
    {[["Executed",`${imp.executed}/${imp.total}`],["Failures",imp.failures],["Success rate",C.success_rate+"%"]].map(([l,v])=>(
      <div key={l} style={{display:"flex",justifyContent:"space-between",padding:"7px 0",borderBottom:"1px solid #162440",fontSize:11}}>
        <span style={{color:"#4a6a8a"}}>{l}</span><span style={{color:"#c8d6f0"}}>{v}</span>
      </div>
    ))}
  </div>);
}

/* ── Comparison panel with graphs ──────────────────────────── */
function ComparisonPanel({C,imp}){
  const barData=[
    {label:"Ordering Consistency",value:C.ordering_consistency,color:clr(C.ordering_consistency)},
    {label:"Object Coverage",value:C.object_coverage,color:clr(C.object_coverage)},
    {label:"Action Coverage",value:C.action_coverage,color:clr(C.action_coverage)},
    {label:"Success Rate",value:C.success_rate,color:C.success_rate===100?"#00e5a0":"#ff6b6b"},
    {label:"State Validity",value:C.state_validity,color:clr(C.state_validity)},
    {label:"HTT Balance",value:C.htt_balance,color:clr(C.htt_balance)},
  ];
  return(<div style={{padding:24}}>
    {/* Metric cards row */}
    <div className="six-col" style={{marginBottom:24}}>
      {[
        {l:"Ordering",v:C.ordering_consistency+"%",c:clr(C.ordering_consistency),d:C.ordering_concordant+"c/"+C.ordering_discordant+"d"},
        {l:"Coverage",v:C.overall_coverage+"%",c:clr(C.overall_coverage),d:"obj+act overlap"},
        {l:"Execution",v:C.success_rate+"%",c:C.success_rate===100?"#00e5a0":"#ff6b6b",d:`${imp.executed}/${imp.total}`},
        {l:"Parallel",v:C.parallel_agree?"✔":"✘",c:C.parallel_agree?"#00e5a0":"#ff6b6b",d:`LTL:${C.ltl_parallel?"∥":"→"} Imp:${C.imp_parallel?"∥":"→"}`},
        {l:"State",v:C.state_validity+"%",c:clr(C.state_validity),d:"pre/eff valid"},
        {l:"Score",v:(C.score*100).toFixed(0)+"%",c:vc(C.verdict),d:C.verdict},
      ].map(m=>(
        <div key={m.l} className="mc" style={{"--accent":m.c}}>
          <div style={{fontFamily:"Syne,sans-serif",fontSize:22,fontWeight:700,color:m.c,marginBottom:4}}>{m.v}</div>
          <div style={{fontSize:10,color:"#c8d6f0",marginBottom:3}}>{m.l}</div>
          <div style={{fontSize:9,color:"#3a5a7a"}}>{m.d}</div>
        </div>
      ))}
    </div>

    {/* Two charts: Radar + Bar */}
    <div className="two-col" style={{marginBottom:20}}>
      <div style={{background:"#060b14",border:"1px solid #162440",borderRadius:8,padding:20}}>
        <div className="grid-label">RADAR — 6 METRICS</div>
        <RadarChart metrics={C}/>
      </div>
      <div style={{background:"#060b14",border:"1px solid #162440",borderRadius:8,padding:20}}>
        <div className="grid-label">BAR — METRIC BREAKDOWN</div>
        <BarChart data={barData}/>
      </div>
    </div>

    {/* Three gauges */}
    <div className="three-col" style={{marginBottom:20}}>
      <div style={{background:"#060b14",border:"1px solid #162440",borderRadius:8,padding:16}}>
        <div className="grid-label" style={{textAlign:"center"}}>ORDERING</div>
        <GaugeChart value={C.ordering_consistency} label="Kendall Concordance" color={clr(C.ordering_consistency)}/>
      </div>
      <div style={{background:"#060b14",border:"1px solid #162440",borderRadius:8,padding:16}}>
        <div className="grid-label" style={{textAlign:"center"}}>COVERAGE</div>
        <GaugeChart value={C.overall_coverage} label="Object+Action" color={clr(C.overall_coverage)}/>
      </div>
      <div style={{background:"#060b14",border:"1px solid #162440",borderRadius:8,padding:16}}>
        <div className="grid-label" style={{textAlign:"center"}}>AGREEMENT SCORE</div>
        <GaugeChart value={Math.round(C.score*100)} label={C.verdict} color={vc(C.verdict)}/>
      </div>
    </div>

    {/* Ordering detail */}
    <div style={{marginBottom:16,padding:"14px 16px",background:"rgba(0,170,255,.04)",border:"1px solid rgba(0,170,255,.14)",borderRadius:8}}>
      <div className="grid-label">ORDERING ANALYSIS (KENDALL CONCORDANCE)</div>
      <div style={{fontSize:11,color:"#c8d6f0",marginBottom:8}}>{C.ordering_detail||"—"}</div>
      <div className="two-col">
        <div>
          <div className="grid-label">LTL SEQUENCE</div>
          {(C.ordering_ltl_seq||[]).length
            ?(C.ordering_ltl_seq||[]).map((o,i)=><span key={i}><span style={{fontSize:11,color:"#ffaa44"}}>{o}</span>{i<C.ordering_ltl_seq.length-1&&<span style={{color:"#2a4060"}}> → </span>}</span>)
            :<span style={{fontSize:11,color:"#3a5a7a"}}>parallel — no fixed order</span>}
        </div>
        <div>
          <div className="grid-label">IMPERATIVE SEQUENCE</div>
          {(C.ordering_imp_seq||[]).length
            ?(C.ordering_imp_seq||[]).map((o,i)=><span key={i}><span style={{fontSize:11,color:"#00e5a0"}}>{o}</span>{i<C.ordering_imp_seq.length-1&&<span style={{color:"#2a4060"}}> → </span>}</span>)
            :<span style={{fontSize:11,color:"#3a5a7a"}}>none detected</span>}
        </div>
      </div>
    </div>

    {/* Coverage detail */}
    <div style={{marginBottom:16,padding:"14px 16px",background:"rgba(0,229,160,.04)",border:"1px solid rgba(0,229,160,.14)",borderRadius:8}}>
      <div className="grid-label">COVERAGE ANALYSIS</div>
      <CovRow label="Object Coverage" pct2={C.object_coverage}/>
      <CovRow label="Action Coverage" pct2={C.action_coverage}/>
      <CovRow label="Overall Coverage" pct2={C.overall_coverage}/>
      <div className="two-col" style={{marginTop:12}}>
        <div>
          <div className="grid-label">LTL OBJECTS</div>
          {(C.ltl_objects||[]).map((o,i)=><span key={i} className="stag so">{o}</span>)}
        </div>
        <div>
          <div className="grid-label">IMPERATIVE OBJECTS</div>
          {(C.imp_objects||[]).map((o,i)=><span key={i} className="stag sf">{o}</span>)}
          {(C.missing_objects||[]).length>0&&(
            <div style={{marginTop:6}}>
              <div className="grid-label" style={{color:"#ff6b6b"}}>MISSING</div>
              {C.missing_objects.map((o,i)=><span key={i} className="stag sm">{o}</span>)}
            </div>
          )}
        </div>
      </div>
    </div>

    {/* Verdict */}
    <div style={{padding:"14px 20px",background:`linear-gradient(90deg,${vc(C.verdict)}0d,transparent)`,border:`1px solid ${vc(C.verdict)}28`,borderRadius:8,display:"flex",alignItems:"center",gap:14}}>
      <span style={{fontSize:26}}>{vi(C.verdict)}</span>
      <div>
        <div style={{fontSize:13,fontWeight:700,color:vc(C.verdict),fontFamily:"Syne,sans-serif"}}>
          {C.verdict==="STRONG"?"Both pipelines in strong agreement — plan formally verified and executable."
          :C.verdict==="PARTIAL"?"Partial agreement — minor execution or coverage gaps detected."
          :"Disagreement detected — check structure or ordering mismatch."}
        </div>
        <div style={{fontSize:10,color:"#3a5a7a",marginTop:4}}>score=ordering×0.30+coverage×0.30+success×0.20+parallel×0.15+state×0.05</div>
      </div>
    </div>
  </div>);
}

/* ── Timeline + Extra metrics tab ──────────────────────────── */
function TimelinePanel({imp,C}){
  return(<div style={{padding:24}}>
    <StepTimeline steps={imp.steps}/>
    <div className="divider"/>
    <ExtraMetrics C={C}/>
  </div>);
}

/* ── Side-by-side plan ─────────────────────────────────────── */
function CombinedPlan({ltl,imp}){
  const lp=ltl.plan||[],ip=imp.steps||[];
  const rows=Array.from({length:Math.max(lp.length,ip.length)},(_,i)=>({ls:lp[i],is:ip[i]}));
  return(<div style={{padding:24}}>
    <div className="two-col" style={{marginBottom:10}}>
      <div style={{fontSize:10,color:"#ffaa44",letterSpacing:1}}>◉ LTL PLAN</div>
      <div style={{fontSize:10,color:"#00e5a0",letterSpacing:1}}>◉ IMPERATIVE PLAN</div>
    </div>
    {rows.map(({ls,is},i)=>(
      <div key={i} className="two-col" style={{marginBottom:8,padding:"10px 0",borderBottom:"1px solid #162440"}}>
        <div style={{paddingRight:12}}>
          {ls?(<>
            <div style={{display:"flex",alignItems:"center",gap:6,marginBottom:4}}>
              <span className={`badge ${ls.mode==="parallel"?"b-par":"b-seq"}`}>{ls.mode}</span>
              <span style={{fontSize:10,color:"#ffaa44"}}>Step {ls.step}</span>
            </div>
            {ls.actions.map((a,j)=><div key={j} style={{fontSize:11,color:"#c8d6f0",padding:"1px 0",display:"flex",gap:6}}>
              <span style={{color:ls.mode==="parallel"?"#ffaa44":"#00aaff",minWidth:14}}>{ls.mode==="parallel"?"∧":"→p"}</span><span>{a}</span></div>)}
          </>):<span style={{fontSize:11,color:"#2a4060"}}>—</span>}
        </div>
        <div style={{borderLeft:"1px solid #162440",paddingLeft:12}}>
          {is?(<>
            <div style={{display:"flex",alignItems:"center",gap:6,marginBottom:4}}>
              <span className={`badge ${is.mode==="parallel"?"b-par":"b-seq"}`}>{is.mode}</span>
              <span style={{fontSize:10,color:"#00e5a0"}}>Step {is.step}</span>
            </div>
            {is.actions.map((a,j)=><div key={j} style={{fontSize:11,color:a.success?"#c8d6f0":"#ff6b6b",padding:"1px 0",display:"flex",gap:6,alignItems:"center"}}>
              <span style={{minWidth:14}}>{a.success?"✔":"✘"}</span><span>{a.action}</span>
              {a.auto&&<span className="badge b-auto" style={{marginLeft:4}}>AUTO</span>}
            </div>)}
          </>):<span style={{fontSize:11,color:"#2a4060"}}>—</span>}
        </div>
      </div>
    ))}
    <div style={{marginTop:8,fontSize:9,color:"#3a5a7a"}}>LTL: {lp.length} step(s)  ·  Imperative: {ip.length} step(s)</div>
  </div>);
}

/* ── Full eval metrics table ───────────────────────────────── */
function EvalPanel({C,imp,elapsed}){
  const rows=[
    {label:"Ordering Consistency",val:C.ordering_consistency+"%",note:"Kendall concordance on sequential pairs"},
    {label:"Object Coverage",val:C.object_coverage+"%",note:"LTL objects found in imperative"},
    {label:"Action Coverage",val:C.action_coverage+"%",note:`Missing: ${(C.missing_actions||[]).join("; ")||"none"}`},
    {label:"Overall Coverage",val:C.overall_coverage+"%",note:"Mean of object+action"},
    {label:"Execution Success",val:C.success_rate+"%",note:`${imp.executed}/${imp.total} actions succeeded`},
    {label:"Parallel Agreement",val:C.parallel_agree?"✔ YES":"✘ NO",note:`LTL:${C.ltl_parallel?"∥":"→"} Imp:${C.imp_parallel?"∥":"→"}`},
    {label:"State Validity",val:C.state_validity+"%",note:"pre/eff constraints satisfied"},
    {label:"Agreement Score",val:C.score,note:"ordering×0.30+coverage×0.30+success×0.20+parallel×0.15+state×0.05"},
    {label:"Verdict",val:C.verdict,note:"STRONG≥0.85 PARTIAL≥0.55 else WEAK"},
    {label:"LTL Structure",val:C.ltl_structure.toUpperCase(),note:"sequential=nested ♦(φ∧♦φ)"},
    {label:"LTL π-atoms",val:C.ltl_atoms,note:"Primitive action leaves"},
    {label:"Task Complexity",val:C.task_complexity,note:"objects×struct_weight×depth"},
    {label:"Parallelism Ratio",val:C.parallelism_ratio+"%",note:"parallel steps / total steps"},
    {label:"Formula Depth",val:C.formula_depth,note:"♦( nesting levels in L1"},
    {label:"HTT Balance",val:C.htt_balance+"%",note:"node distribution across levels"},
    {label:"HTT Nodes/Leaves",val:`${C.htt_node_count}/${C.htt_leaf_count}`,note:"total/leaf actions"},
    {label:"Failures",val:imp.failures,note:"precondition violations"},
    {label:"Elapsed (s)",val:elapsed,note:"Mistral 7B + sc-LTL + imperative"},
  ];
  return(<div style={{padding:24}}>
    <div className="grid-label">FULL EVALUATION METRICS</div>
    {rows.map(m=>(
      <div key={m.label} style={{display:"flex",justifyContent:"space-between",alignItems:"center",padding:"8px 0",borderBottom:"1px solid #162440",gap:16}}>
        <div style={{flex:1}}>
          <div style={{fontSize:12,color:"#c8d6f0"}}>{m.label}</div>
          <div style={{fontSize:9,color:"#3a5a7a",marginTop:1}}>{m.note}</div>
        </div>
        <span style={{fontSize:14,fontWeight:700,flexShrink:0,
          color:m.label==="Verdict"?vc(String(m.val))
            :m.label.includes("Coverage")||m.label.includes("Success")||m.label.includes("Ordering")||m.label.includes("State Validity")||m.label.includes("HTT Balance")||m.label.includes("Parallelism")
              ?(isNaN(parseInt(m.val))?clr(80):clr(parseInt(m.val)))
            :m.label==="Agreement Score"?(Number(m.val)>=0.85?"#00e5a0":Number(m.val)>=0.55?"#ffd166":"#ff6b6b")
            :"#c8d6f0"}}>{String(m.val)}</span>
      </div>
    ))}
  </div>);
}

/* ═══ MAIN APP ═══════════════════════════════════════════════ */
function App(){
  const [instr,setInstr]=useState("");
  const [loading,setLoading]=useState(false);
  const [result,setResult]=useState(null);
  const [error,setError]=useState(null);
  const [leftTab,setLeftTab]=useState("htt");
  const [rightTab,setRightTab]=useState("imp_steps");
  const [bottomTab,setBottomTab]=useState("comparison");

  async function run(){
    if(!instr.trim())return;
    setLoading(true);setResult(null);setError(null);
    try{
      const r=await fetch("/api/plan",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({instruction:instr})});
      const d=await r.json();
      if(!r.ok||d.error)throw new Error(d.error||"Server error "+r.status);
      setResult(d);setLeftTab("htt");setRightTab("imp_steps");setBottomTab("comparison");
    }catch(e){setError(e.message);}
    finally{setLoading(false);}
  }

  const C=result?.comparison;
  return(
  <div style={{background:"#060b14",minHeight:"100vh",color:"#c8d6f0",fontFamily:"'IBM Plex Mono',monospace"}}>

    {/* HEADER */}
    <div style={{background:"linear-gradient(180deg,#0a1428 0%,#060b14 100%)",borderBottom:"1px solid #162440",padding:"22px 36px"}}>
      <div style={{maxWidth:1340,margin:"0 auto",display:"flex",alignItems:"center",gap:14}}>
        <div style={{width:40,height:40,background:"linear-gradient(135deg,#00e5a0,#00aaff)",borderRadius:12,display:"flex",alignItems:"center",justifyContent:"center",fontSize:20,boxShadow:"0 0 20px rgba(0,229,160,.3)"}}>🤖</div>
        <div style={{flex:1}}>
          <h1 className="hglow" style={{fontFamily:"Syne,sans-serif",fontSize:20,fontWeight:800,color:"#fff",letterSpacing:"-0.3px"}}>HTT Hybrid Planning System</h1>
          <div style={{fontSize:10,color:"#2a4060",letterSpacing:1.5}}>LTL FORMAL VERIFICATION · IMPERATIVE EXECUTION · GRAPHS + EVALUATION</div>
        </div>
        <div style={{display:"inline-flex",alignItems:"center",gap:6,fontSize:10,padding:"5px 14px",borderRadius:20,background:"rgba(0,229,160,.07)",border:"1px solid rgba(0,229,160,.22)",color:"#00e5a0"}}>
          <span style={{width:7,height:7,borderRadius:"50%",background:"#00e5a0",display:"inline-block",boxShadow:"0 0 6px #00e5a0"}}/>LOCAL · Mistral 7B
        </div>
      </div>
    </div>

    <div style={{maxWidth:1340,margin:"0 auto",padding:"24px 36px"}}>

      {/* INPUT */}
      <div className="card" style={{marginBottom:18,padding:22}}>
        <div style={{fontSize:10,color:"#2a4060",letterSpacing:2,marginBottom:10}}>TASK INSTRUCTION</div>
        <textarea rows={3} placeholder="e.g. Pick up plates and place them in the lower rack. Then pick up cups and place them in the upper rack."
          value={instr} onChange={e=>setInstr(e.target.value)}
          onKeyDown={e=>{if(e.key==="Enter"&&e.ctrlKey)run()}}/>
        <div style={{marginTop:10,marginBottom:14}}>
          <div style={{fontSize:9,color:"#2a4060",letterSpacing:1.5,marginBottom:6}}>QUICK EXAMPLES:</div>
          <div style={{display:"flex",flexWrap:"wrap",gap:5}}>
            {EXAMPLES.map((ex,i)=><button key={i} className="ex-btn" onClick={()=>setInstr(ex)}>{ex.length>62?ex.slice(0,62)+"…":ex}</button>)}
          </div>
        </div>
        <div style={{display:"flex",alignItems:"center",gap:14}}>
          <button className="run-btn" disabled={loading||!instr.trim()} onClick={run}>
            {loading?<span style={{display:"flex",alignItems:"center",gap:8}}><span className="spin">⟳</span> Running…</span>:"▶ Run Both Pipelines"}
          </button>
          <span style={{fontSize:10,color:"#2a4060"}}>Ctrl+Enter</span>
          {loading&&<span className="pulse" style={{fontSize:10,color:"#00e5a0"}}>Mistral 7B → HTT → sc-LTL + Imperative…</span>}
          {result&&<span style={{fontSize:10,color:"#3a5a7a"}}>Completed in {result.elapsed_sec}s</span>}
        </div>
      </div>

      {error&&<div className="err-banner" style={{marginBottom:16}}>⚠ {error}</div>}

      {result&&(<>
        {/* VERDICT BAR */}
        <div style={{background:"linear-gradient(90deg,#0a1428,#0b1220)",border:`1px solid ${vc(C.verdict)}35`,borderRadius:10,padding:"16px 24px",marginBottom:18,display:"flex",alignItems:"center",gap:24,flexWrap:"wrap"}}>
          <div style={{display:"flex",alignItems:"center",gap:12}}>
            <span style={{fontSize:28}}>{vi(C.verdict)}</span>
            <div>
              <div style={{fontFamily:"Syne,sans-serif",fontSize:18,fontWeight:800,color:vc(C.verdict)}}>{C.verdict} AGREEMENT</div>
              <div style={{fontSize:10,color:"#2a4060"}}>LTL ↔ Imperative · {result.elapsed_sec}s</div>
            </div>
          </div>
          <div style={{display:"flex",gap:20,marginLeft:"auto",flexWrap:"wrap"}}>
            {[["Ordering",C.ordering_consistency+"%"],["Coverage",C.overall_coverage+"%"],["Execution",C.success_rate+"%"],["State",C.state_validity+"%"],["Score",(C.score*100).toFixed(0)+"%"],["Structure",C.ltl_structure.toUpperCase()],["Parallel",C.parallel_agree?"✔":"✘"]].map(([l,v])=>(
              <div key={l} style={{textAlign:"center"}}>
                <div style={{fontSize:17,fontWeight:700,color:"#c8d6f0",fontFamily:"Syne,sans-serif"}}>{v}</div>
                <div style={{fontSize:9,color:"#2a4060",letterSpacing:1.2}}>{l}</div>
              </div>
            ))}
          </div>
        </div>

        {/* TWO COLUMNS */}
        <div className="two-col" style={{marginBottom:18}}>
          <div className="card">
            <SectionHeader color="#ffaa44" label="LTL PIPELINE" badge="FORMAL VERIFICATION"/>
            <TabBar tabs={[{key:"htt",label:"HTT Tree"},{key:"ltl",label:"sc-LTL"},{key:"ltl_plan",label:"LTL Plan"}]} active={leftTab} onSelect={setLeftTab}/>
            <div style={{padding:18,minHeight:340,maxHeight:500,overflowY:"auto"}}>
              {leftTab==="htt"&&<HTTTree nodes={result.htt.nodes} relations={result.htt.relations}/>}
              {leftTab==="ltl"&&<LTLPanel ltl={result.ltl}/>}
              {leftTab==="ltl_plan"&&<LTLPlanPanel plan={result.ltl.plan}/>}
            </div>
          </div>
          <div className="card">
            <SectionHeader color="#00e5a0" label="IMPERATIVE PIPELINE" badge="STATE EXECUTION"/>
            <TabBar tabs={[{key:"imp_steps",label:"Execution Steps"},{key:"imp_state",label:"World State"}]} active={rightTab} onSelect={setRightTab}/>
            <div style={{padding:18,minHeight:340,maxHeight:500,overflowY:"auto"}}>
              {rightTab==="imp_steps"&&<ImpStepsPanel imp={result.imperative}/>}
              {rightTab==="imp_state"&&<ImpStatePanel imp={result.imperative} C={C}/>}
            </div>
          </div>
        </div>

        {/* BOTTOM ANALYSIS */}
        <div className="card">
          <SectionHeader color="#aa70ff" label="ANALYSIS · GRAPHS · EVALUATION" badge="HYBRID FRAMEWORK"/>
          <TabBar tabs={[
            {key:"comparison",label:"Comparison + Graphs"},
            {key:"timeline",label:"Timeline + Extra Metrics"},
            {key:"combined",label:"Side-by-Side Plan"},
            {key:"evaluation",label:"Full Metrics Table"},
          ]} active={bottomTab} onSelect={setBottomTab}/>
          <div style={{maxHeight:700,overflowY:"auto"}}>
            {bottomTab==="comparison"&&<ComparisonPanel C={C} imp={result.imperative}/>}
            {bottomTab==="timeline"&&<TimelinePanel imp={result.imperative} C={C}/>}
            {bottomTab==="combined"&&<CombinedPlan ltl={result.ltl} imp={result.imperative}/>}
            {bottomTab==="evaluation"&&<EvalPanel C={C} imp={result.imperative} elapsed={result.elapsed_sec}/>}
          </div>
        </div>
      </>)}

      <div style={{marginTop:18,paddingTop:12,borderTop:"1px solid #162440",fontSize:9,color:"#2a4060",display:"flex",justifyContent:"space-between",flexWrap:"wrap",gap:6}}>
        <span>HTT HYBRID PLANNING FRAMEWORK · ltlfinal1 v8 + imperativeplan1 v3 · Flask</span>
        <span>sc-LTL: ♦ finally · ∧ and · φ subtask · π primitive</span>
      </div>
    </div>
  </div>);
}

ReactDOM.createRoot(document.getElementById("root")).render(<App/>);
</script></body></html>"""


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  HTT Hybrid Planning — Flask Server")
    print("  Open  http://localhost:5000  in your browser")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=True)