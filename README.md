# Field Maintenance Agent

An AI agent that watches oil & gas field equipment sensors, detects abnormal behaviour, looks up likely causes in the equipment manuals, and drafts a maintenance work order in a (mock) SAP Plant Maintenance system. **A human engineer approves every work order before it is submitted.**

[![tests](https://github.com/SarahGit345/field-maintenance-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/SarahGit345/field-maintenance-agent/actions/workflows/tests.yml)

> **Demo:** _add a GIF or 2-minute video link here_ (record `demo.ps1` + the dashboard).

## The problem

Field equipment such as pumps, compressors and separators degrades slowly before it fails. Engineers have too many signals to watch, and turning an alarm into a good work order (which fault? how urgent? what to do?) takes time and experience. This project automates the first draft of that work order while keeping the engineer in control.

## Architecture

```mermaid
flowchart LR
    S[Sensor stream<br/>C-MAPSS replay] --> D[Anomaly detector<br/>IsolationForest]
    D -->|anomaly event| A[LangGraph agent]
    A -->|tool| H[Equipment + history<br/>Mock SAP OData]
    A -->|tool| R[RAG over manuals<br/>Chroma + MiniLM]
    A --> W[Draft work order<br/>LLM structured output]
    W --> V[Rule-based validation<br/>retry once]
    V --> HA{Engineer approval<br/>LangGraph interrupt}
    HA -->|approve| P[POST WorkOrder + Approve<br/>Mock SAP]
    HA -->|reject| L[logs/rejections.jsonl]
```

## What is real and what is simulated

| Part | Status |
|---|---|
| Anomaly detector (IsolationForest, unit-wise split, threshold tuning, metrics) | **Real method on real data**, but the data is NASA's simulated turbofan engines, not field equipment |
| Engine unit to equipment (units 1-33 = `PUMP-101`, ...) | **Invented** for the demo |
| Engine sensor to field measurement (`agent/sensor_map.py`) | **Invented**: same physical kind (temperature to temperature, etc.), not a physical link |
| Maintenance manuals | **Synthetic**, written for this project |
| SAP | **Mock** with SAP-style OData v2 endpoints |
| Retrieval, LLM drafting, validation, approval, OData calls | **Real**, and independent of the data source |

The consequence: in the live demo (detector to agent), the fault the agent names is not caused by the engine data. The detector and the agent are evaluated separately for this reason. The agent's evaluation does not use C-MAPSS. Each scenario is a field-named sensor pattern built from a manual's symptom list (e.g. *falling suction pressure, falling discharge pressure* for cavitation), so the agent's reasoning is tested on physically consistent inputs. With real equipment data, the detector would be retrained on the plant's own sensor tags and `sensor_map.py` would be replaced by the real tag list. The agent would not change.

## Results

**Anomaly detector** (20 held-out test units, never used for training or threshold choice):

| Precision | Recall | F1 | Units warned before failure | Average warning | Early false first alarm |
|---|---|---|---|---|---|
| 0.817 | 0.887 | **0.851** | 20 / 20 | 35 cycles before failure | 1 / 20 units |

**Agent** (40 fixed scenarios in `data/eval/scenarios.json`: 37 with a known fault and 3 *weak evidence* cases whose sensor pattern matches no fault in the manual; approval skipped; laptop CPU via Ollama). Ranges are 95% confidence intervals.

| Metric | `qwen2.5:3b` | `qwen3:8b` |
|---|---|---|
| Priority accuracy, final (after validation + one retry) | 100% | 100% |
| Priority accuracy, LLM's first try | 62% (47-76%) | **78%** (62-88%) |
| Correct manual section retrieved in top 4 | 100% (37/37) | 100% (37/37) |
| Correct manual section ranked first by retrieval | 62% (23/37) | 62% (23/37) |
| Correct manual section cited by the LLM | 65% (49-78%) | 70% (54-82%) |
| Probable cause contains the fault keyword | 70% (54-82%) | 76% (60-87%) |
| Weak evidence flagged (confidence not "high") | 2/3 | 1/3 |
| Validation passed on first try / after one retry | 62% / 100% | 78% / 100% |
| Median / p95 latency per run | 37 s / 61 s | 68 s / 98 s |

**What the numbers say**

- **Retrieval is not the problem, ranking is.** The right manual section is always in the top 4, but ranked first only 62% of the time. In *every* scenario where an LLM cited the wrong section (13/13 for the 3B model, 11/11 for the 8B model), it cited the excerpt ranked first. Both models mostly trust the ranking; the bigger model overrides a wrong first excerpt slightly more often (3 times vs 1). The next improvement is therefore a re-ranking step, not a bigger model.
- **The 8B model follows the priority rules better** (78% vs 62% on the first try) at about twice the latency. Its cause accuracy is only slightly higher and the confidence intervals overlap, so that difference is not proven with 37 scenarios.
- **Weak evidence is not reliably admitted.** With only 3 such scenarios this is anecdotal, but neither model consistently lowers its confidence when no fault fits. This is a reason for the human approval step.
- The final 100% priority accuracy is guaranteed by design (the validator rejects a wrong priority and the LLM retries). The first-try number is the honest measure of the model.

**Earlier development runs** (20 scenarios, `qwen2.5:3b`, the first half of the current set; files in `eval/results/`):

| Run | Change | Cause keyword | Valid first try | Median latency |
|---|---|---|---|---|
| `baseline` | — | 60% | 40% | 33.1 s |
| `no_overview` | Stop indexing each manual's generic "Overview" section, which matched every query and took a top-4 slot in 15/20 runs | 80% | 45% | 26.6 s |
| `prompt_v2` | Code computes the score band and tells the LLM; prompt says *probable_cause starts with one fault-mode heading*; output length cap + repeat penalty (a run had looped for 75 min) | 65% | 55% | 26.9 s |
| `prompt_v3` | Removed the example heading from the prompt: the 3B model had copied it ("Bearing wear…") onto compressor faults | 75% | 65% | 24.6 s |

With 20 scenarios one scenario is 5 percentage points, so these small differences are mostly noise; this is why the set was later doubled and confidence intervals were added. Latency differs between the 20- and 40-scenario runs partly because the laptop had less free memory during the later runs.

## How it works

### 1. Anomaly detector (`detector/`)
- **Data:** NASA C-MAPSS FD001: 100 simulated turbofan engines run to failure. Used as a **stand-in** for field sensors, because real oil & gas sensor data with failure labels is not public. Units 1-33 are shown as `PUMP-101`, 34-66 as `COMP-201` and 67-100 as `SEP-301` (a simulation).
- **Labels:** a cycle is anomalous if the unit fails within 30 cycles (RUL <= 30). Seven near-constant sensors are dropped; 14 are kept.
- **Features:** 10-cycle rolling mean and std per sensor. The first 9 cycles of a unit are a warm-up and are not scored (with fewer readings the std looks abnormal and caused false alarms on every unit).
- **Model:** split **by unit** 60/20/20 (train/val/test). `IsolationForest` is trained only on clearly healthy rows (RUL > 60), so it learns what normal looks like. Score = the original IsolationForest anomaly score in (0, 1]. The threshold maximising F1 is chosen on the validation units; metrics are reported on the test units.
- **Output:** `AnomalyEvent` with the equipment ID, score and the 3 sensors furthest from their healthy baseline (z-scores).

### 2. RAG over equipment manuals (`rag/`, `data/manuals/`)
- Three **synthetic** troubleshooting guides written for this project (centrifugal pump, reciprocating compressor, three-phase separator), one section per fault mode with symptoms, causes, actions and urgency.
- Each section is one chunk (under ~180 words, because `all-MiniLM-L6-v2` only reads the first 256 word-pieces), embedded locally and stored in a persistent Chroma DB with `equipment_type` and `section` metadata.
- `search(query, equipment_type, k)` returns the k chunks with the highest cosine similarity, filtered to the equipment's type.

### 3. LangGraph agent (`agent/`)

| Node | What it does |
|---|---|
| `load_context` | `get_equipment` and `get_history` call the SAP OData API with httpx |
| `retrieve_evidence` | Turns sensor deviations into field terms (`sensor_4` +2.8 on a pump becomes *rising non-drive-end bearing temperature*; mapping in `agent/sensor_map.py`, a simulation) and searches the manuals |
| `draft_work_order` | LLM with **structured output** into `WorkOrderDraft` (priority, probable cause, action, evidence refs, confidence). Use only the evidence; if it is weak, say so and set confidence low |
| `validate` | Deterministic checks: equipment exists, priority matches the rule table, cause and action present, evidence labels valid. Errors go back to the LLM once, then the run stops |
| `human_approval` | `interrupt()` pauses the graph; its state is saved by a checkpointer. The engineer resumes it with approve / reject + comment |
| `submit` | Approve: `POST /odata/WorkOrderSet`, then `/Approve` with the reviewer. Reject: log the reason |

**Priority rule table** (`agent/rules.py`; score bands from the detector's alarm scores: threshold 0.58, max 0.69):

| Anomaly score | Criticality A | Criticality B | Criticality C |
|---|---|---|---|
| severe (>= 0.63) | 1-Emergency | 2-High | 3-Medium |
| moderate (0.60 to 0.63) | 2-High | 3-Medium | 4-Low |
| mild (< 0.60) | 3-Medium | 4-Low | 4-Low |

Every run is logged to `logs/runs.jsonl` (event, retrieval query, tool calls with timings, draft, all validation attempts, decision, latency).

### 4. Mock SAP PM (`mock_sap/`)
A FastAPI service with SAP-style OData v2 endpoints and `{"d": ...}` responses: `EquipmentSet`, `MaintenanceHistory`, `WorkOrderSet` (create with status `PENDING_APPROVAL`) and `/Approve` / `/Reject` actions.

### 5. Approval dashboard (`app/dashboard.py`)
A Streamlit page: pick a unit, and the detector and agent produce a draft. Pending drafts are listed with the cause, priority, cited evidence (expandable), a chart of the deviating sensors and the maintenance history. Approve / Reject with a comment resumes the paused graph. A panel shows the work orders now in SAP.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env            # choose the LLM; no keys needed for Ollama
```

1. Download NASA C-MAPSS ("Turbofan Engine Degradation Simulation Data Set") and put `train_FD001.txt` in `data/raw/`.
2. Install [Ollama](https://ollama.com) and run `ollama pull qwen2.5:3b` (needs ~2.5 GB free RAM; `qwen3:8b` or `llama3.1:8b` give better drafts with ~6 GB). Or set `LLM_PROVIDER=openai` / `anthropic` and an API key in `.env`.

```powershell
python -m detector.train                         # ~1 s, prints detector metrics
python -m rag.ingest                             # builds rag/chroma/
powershell -ExecutionPolicy Bypass -File demo.ps1 -Unit 12   # ONE-COMMAND DEMO
```

Or step by step:

```powershell
python -m uvicorn mock_sap.api:app --reload      # terminal 1, API docs at http://127.0.0.1:8000/docs
python -m agent.run --unit 12                    # terminal 2: approve/reject in the terminal
python -m streamlit run app/dashboard.py         # or approve in the browser
python -m detector.simulator --unit 12           # detector only
python -m eval.evaluate --tag mytest             # 40-scenario evaluation (~25 min with qwen2.5:3b, no server needed)
python -m pytest -q                              # 30 tests; no data file, Ollama or server needed
```

## Project structure

```
mock_sap/api.py        mock SAP PM OData service
detector/              data_loader, features, train, detect, simulator
rag/                   ingest (chunk + embed into Chroma), retriever (search)
agent/                 config (LLM factory), schemas, sensor_map, rules, tools, graph, run
app/dashboard.py       Streamlit approval dashboard
data/manuals/          synthetic troubleshooting guides
data/eval/             40 evaluation scenarios
eval/                  evaluate.py + results/ of each run
tests/                 pytest (detector, RAG, agent with fake LLM, dashboard, mock SAP)
demo.ps1               one-command demo
```

## Limitations (honest)

- **Proxy data:** C-MAPSS is simulated jet-engine data, not oil & gas equipment. The unit-to-equipment and sensor-to-measurement mappings are invented for the demo, so the "fault" the agent names is not physically caused by the engine data.
- **Synthetic manuals:** written for this project, short and clean. Real manuals are long PDFs with tables and diagrams.
- **Mock SAP:** in-memory, no authentication, and resets on restart. Real SAP OData needs OAuth/CSRF tokens, `$filter`/`$select` and SAP's own field names.
- **Small LLMs:** both models nearly always cite the excerpt that retrieval ranked first, even when another excerpt fits the sensors better (correct section cited 65-70%). The validator catches format and priority errors, not a wrong cause; that is why a human approves every order.
- **Small evaluation:** 40 hand-written scenarios (3 with weak evidence); the confidence intervals are wide (about ±15 points), so only large differences are meaningful.
- **Detector:** row-level F1 on one C-MAPSS subset (FD001, one operating condition); one of 20 test units alarmed early.

## Future work

- Connect to a real SAP S/4HANA system through SAP BTP (Destination service, OAuth) and the standard `API_MAINTNOTIFICATION` / `API_MAINTENANCEORDER` OData services.
- Host the LLM and embeddings on SAP AI Core / Generative AI Hub.
- Use a persistent checkpointer (SQLite/Postgres) so pending approvals survive restarts and can be shared by a team.
- Re-rank the retrieved excerpts by how well their symptom lists match the sensor pattern (the evaluation shows ranking is the main source of wrong causes), and add real equipment manuals (PDF parsing).
- Learn from rejection comments (`logs/rejections.jsonl`) to improve prompts and rules.
