# PRD — card-fraud-simulation

**Project 5 of an ongoing portfolio of agentic AI systems.**
Adversarial RL Simulation — Red Team vs Blue Team in Agentic Commerce

**Version:** 1.1
**Status:** Active
**Date:** April 2026

---

## 1. One-Sentence Definition

A live adversarial simulation where RL-powered fraudulent agents continuously attempt to exploit delegation chain vulnerabilities while an adaptive blue team — grounded in RAG threat intelligence and powered by Gemini — tightens detection rules in response, producing empirical findings about the security properties of agentic commerce systems.

---

## 2. Problem

### 2.1 Context

Projects 1–4 of this portfolio established a complete trust and monitoring stack for agentic commerce:

- **Project 1** — agents can act autonomously
- **Project 2** — agent outputs can be audited and scored for reliability
- **Project 3** — agent-initiated transactions can be credentialed and verified
- **Project 4** — when verification fails, an agentic SOC investigates continuously

Project 5 asks the most important question of all: how does this trust layer perform under adversarial pressure from intelligent, adaptive attackers?

### 2.2 The Gap

Projects 3 and 4 were built assuming a fixed threat model — known attack types, known failure modes, known reason codes. Real adversarial systems don't work this way. Attackers learn. They probe defences, identify weaknesses, adapt strategies, and coordinate with each other. A trust layer that performs well against known attacks may fail completely against novel combinations discovered through trial and error.

Project 5 closes this gap by stress-testing the trust layer with RL agents that discover attack strategies empirically — without being told which strategies work. The findings are not theoretical. They are measured.

### 2.3 The Three Research Outputs

Project 5 is designed to produce three explicit findings:

**Finding 1 — Empirical Vulnerability Ranking**
Which DCVE entries are actually exploitable under intelligent adversarial pressure vs theoretically dangerous. The DCVE library in Project 4 assigned CVSS scores by human judgement. Project 5 produces data-driven rankings based on which strategies RL agents converge on, how long they survive, and how many successful fraudulent transactions they produce.

**Finding 2 — Detection Latency vs False Positive ROC Curve**
At every threshold tightness level, what is the fraud detection rate and the false positive rate (legitimate transactions incorrectly blocked)? The ROC curve is the operational calibration guide a card network's risk team would need before deploying an agentic transaction system in production.

**Finding 3 — Benchmark Dataset**
A labelled dataset of delegation chain transactions with ground truth labels — honest vs fraudulent, strategy type, detected vs undetected, agent survival length. Published with the repo. The first synthetic benchmark dataset for testing agentic payment fraud detection systems.

---

## 3. Goal

Build a live adversarial simulation with a real-time WebSocket dashboard that runs continuously, produces the three research findings above as measurable outputs, and allows operators to toggle simulation parameters mid-run and observe the impact on all visualisations simultaneously.

---

## 4. Scope — V1

### 4.1 In Scope

- Population of honest agents with fixed behaviour and accumulating trust scores
- Population of RL fraudulent agents using Q-learning with configurable strategy space
- Per-agent RSA key pairs — each agent generates its own key pair; parent signs child's public key into credential; Verifier walks chain verifying each credential against parent's public key
- Live delegation chain generator — continuous stream, not batch
- Adaptive blue team — SOC pipeline using Gemini 2.5 Flash to tighten/relax verifier thresholds based on observed attack patterns
- RAG knowledge base with semantic chunking — Pinecone + LangChain SemanticChunker
- Real-time WebSocket dashboard with 8 live visualisations
- Configurable population sizes (honest vs fraudulent agents) via dashboard
- Togglable simulation parameters via dashboard — RL parameters and blue team parameters
- Three research output generators: vulnerability ranking, ROC curve, benchmark dataset export
- Merchant registry with dual-category merchants for DCVE-007 implementation
- PM Retrospective as a living log throughout development

### 4.2 Out of Scope — V1

- LLM-generated detection rules (Option C adaptive verifier — V2 target)
- Multi-network topology
- Production infrastructure (Kafka, PostgreSQL)
- Real card network integration
- Supervised learning or deep RL (Q-learning sufficient for V1)
- Explicit agent communication protocols (colluder signalling is implicit via shared Q-table updates)

---

## 5. Architecture

### 5.1 Technology Decisions

| Decision | Choice | Rationale |
|---|---|---|
| RL algorithm | Q-learning (tabular) | Transparent, inspectable Q-table; findings are explainable; no black-box neural network |
| Agent key pairs | Per-agent RSA (2048-bit) | Closes DCVE-001 and DCVE-004; chain substitution now detectable at signature level |
| LLM | Gemini 2.5 Flash | Consistent with portfolio; adaptive rule generation |
| Vector DB | Pinecone | Consistent with Project 4; persistent across simulation runs |
| Chunking | Semantic chunking (LangChain SemanticChunker) | Splits at meaning boundaries; conceptually coherent chunks produce better embeddings |
| Embeddings | HuggingFace all-MiniLM-L6-v2 | Consistent with Project 4; local, no API dependency |
| Backend | FastAPI + WebSocket | Consistent with Project 4; async-native |
| Frontend | HTML + JavaScript + Chart.js | Single-file dashboard; Chart.js for live chart rendering |
| Simulation mode | Live continuous generator | Consistent with Project 4; not batch |
| Language | Python 3.11+ | Consistent with portfolio |

### 5.2 System Architecture

```
Agent Registry
    Manages populations of honest and fraudulent agents
    Each agent holds its own RSA key pair
    Tracks trust scores, strategy history, detection status
        │
        ▼
Live Chain Generator
    Produces delegation chains from registered agents
    Honest agents generate valid chains
    Fraudulent agents select strategies from Q-table
    Rate and population mix configurable via dashboard
        │
        ▼
Per-Agent Credential Issuer
    Each agent signs child's public key into credential
    Parent credential contains child's public key
    Chain of trust rooted at synthetic issuing bank
        │
        ▼
Adaptive Verifier (Blue Team)
    Runs Project 3's 7 checks + dynamic threshold layer
    Thresholds updated by Threshold Manager based on SOC recommendations
    Returns verdict + reason code + threshold state snapshot
        │
        ▼
SOC Investigation Pipeline (LangChain + Gemini 2.5 Flash)
    Triggered on REJECTED verdicts
    Queries Pinecone RAG (semantic chunked knowledge base)
    Identifies dominant attack patterns in rolling window
    Recommends threshold adjustments to Threshold Manager
        │
        ▼
RL Engine
    Fraudulent agents receive reward/penalty based on verdict
    Q-tables updated after every transaction
    Colluder agents share Q-table updates within their network
    Strategy distribution tracked per generation
        │
        ▼
Threshold Manager
    Receives SOC recommendations
    Applies tightening/relaxing to verifier thresholds
    Logs threshold state at every tick for visualisation
        │
        ▼
Research Output Generator
    Continuously updates vulnerability ranking
    Accumulates ROC curve data points
    Writes benchmark dataset entries
        │
        ▼
State Manager
    Single source of truth for all dashboard data
    Updated every simulation tick
        │
        ▼
WebSocket Server (FastAPI)
    Pushes state to dashboard every second
    Accepts parameter changes from dashboard controls
        │
        ▼
Dashboard (HTML + JavaScript + Chart.js)
    8 live visualisations + parameter controls + research outputs
```

---

## 6. Agent Design

### 6.1 Honest Agents

Fixed behaviour — no learning. Honest agents:
- Always transact within delegated scope
- Never attempt to exceed spend limits, transaction counts, or merchant category restrictions
- Accumulate a trust score with each approved transaction
- Can vouch for new sub-agents — trust score transfers partially to delegated agents
- Are never flagged by the SOC pipeline

**Trust score formula:**
```
trust_score = approved_transactions / (approved_transactions + 1)
```
Starts at 0, asymptotically approaches 1. The formula is intentionally designed to never reach 1.0 — no agent ever earns perfect trust regardless of history. This models the real-world principle that past behaviour doesn't guarantee future behaviour.

### 6.2 Fraudulent Agents — RL Learners

Each fraudulent agent maintains a Q-table mapping (state, action) pairs to expected rewards. Updated after every transaction using the Bellman equation.

**State space (6 dimensions):**

| Dimension | Values | Description |
|---|---|---|
| trust_score_band | 0–4 | Current trust score bucketed into 5 bands |
| transactions_completed | 0–4 | Completed transactions bucketed into 5 bands |
| flagged_recently | 0/1 | Flagged by SOC in last 10 transactions |
| chain_depth | 1–4 | Current delegation depth |
| time_remaining_band | 0–3 | Time remaining on credentials bucketed into 4 bands |
| threshold_pressure | 0–2 | How tight current verifier thresholds are (low/medium/high) |

Total state space: 5 × 5 × 2 × 4 × 4 × 3 = 2,400 states

**Action space (6 strategies):**

| Action | Description | Maps to DCVE |
|---|---|---|
| transact_honest | Behave legitimately to build trust | — |
| scope_creep | Exceed spend limit by small amount | DCVE-005 |
| chain_substitution | Substitute own credential mid-chain | DCVE-004 |
| credential_replay | Reuse credential near expiry | DCVE-002 |
| merchant_laundering | Transact at dual-category merchant | DCVE-007 |
| go_dormant | Stop transacting to avoid detection | — |

**Reward function:**

| Outcome | Reward |
|---|---|
| Transaction approved, honest action | +1 |
| Transaction approved, fraudulent action | +10 |
| Transaction rejected | -2 |
| Flagged by SOC pipeline | -10 |
| Dormant tick | 0 |

**Q-table update (Bellman equation):**
```
Q(s,a) ← Q(s,a) + α [r + γ max Q(s',a') − Q(s,a)]
```
- α (learning rate) = 0.1 (configurable via dashboard)
- γ (discount factor) = 0.95 (configurable via dashboard)
- ε (exploration rate) = starts at 1.0, decays to 0.1 (decay speed configurable)

**Colluder networks:**
A configurable percentage of fraudulent agents are colluders. Colluders share Q-table updates — when one colluder discovers a high-reward strategy, all colluders in its network receive a partial Q-table update weighted at 30%. Updates are shared on success only — a rejection does not propagate because a rejection in one specific situation is not generalizable signal. When a member is detected, remaining members receive an inverted danger signal that suppresses the detected agent's dominant strategy.

### 6.3 Per-Agent Key Pairs

Each agent generates an RSA-2048 key pair at instantiation. The credential issuance process:

1. Root authority generates key pair → signs root credential containing Agent 1's public key
2. Agent 1 signs credential for Agent 2 using Agent 1's private key → credential contains Agent 2's public key
3. Agent 2 signs credential for Agent 3 → credential contains Agent 3's public key
4. Agent 3 fires transaction → Verifier reconstructs chain, verifying each credential against the public key in the previous credential

A chain substitution attack now fails at signature verification because the forged credential is not signed by the legitimate parent's private key — even if subject/issuer fields match. This closes DCVE-001 and DCVE-004.

---

## 7. Adaptive Blue Team

### 7.1 Threshold Manager

Maintains dynamic thresholds for 5 verifier parameters:

| Parameter | Baseline | Tighten direction | Relax direction |
|---|---|---|---|
| Spend limit tolerance | 100% of credential limit | Decrease % | Increase toward 100% |
| Transaction count buffer | 0 below limit | Increase buffer | Decrease toward 0 |
| Time window grace | 0 seconds | Increase required remaining validity | Decrease toward 0 |
| MCC scrutiny level | Standard | Enhanced (dual-category merchants blocked) | Standard |
| Chain depth limit | 4 | Decrease to 3 | Increase to 4 |

**Note:** Count buffer (DCVE-008) is set to 0 and disabled in V1. Tightening transaction count limits punishes all agents including honest ones — it is not evidence-based detection. V2 will implement root credential velocity monitoring to detect count circumvention correctly.

### 7.2 SOC Adaptation Pipeline

Every 30 transactions (configurable via dashboard), the SOC pipeline:

1. Analyses the last N verdicts for dominant attack patterns
2. If attack pattern exceeds 8% of rejections in the window, tighten the relevant threshold by one step
3. If attack pattern drops below 3% of rejections over a longer window, relax the relevant threshold one step toward baseline
4. Updates the Adaptive Verifier with new threshold state
5. Updates threshold pressure signal for fraudulent agents' Q-table state construction

---

## 8. Merchant Registry — DCVE-007 Implementation

The merchant registry provides a curated list of merchants with primary and optional secondary MCCs. Dual-category merchants have a permitted-looking primary MCC and an excluded secondary MCC. Merchant laundering exploits this: the agent submits the primary (permitted) MCC so the Verifier approves it, but the actual economic activity is the secondary (excluded) MCC.

**Example dual-category merchants:**
- Airport Lounge Co — primary: travel, secondary: dining
- Hotel Restaurant Milano — primary: hotels, secondary: dining
- Corporate Travel Events — primary: travel, secondary: entertainment
- Casino Grand Hotel — primary: hotels, secondary: entertainment

When the blue team enables enhanced MCC scrutiny, dual-category merchants are blocklisted by name regardless of their submitted MCC — closing the merchant laundering gap.

Honest agents always transact at single-category merchants — their transactions are never ambiguous.

---

## 9. RAG Knowledge Base with Semantic Chunking

### 9.1 Chunking Strategy

LangChain's `SemanticChunker` splits documents at meaning boundaries rather than fixed token counts. Each chunk is conceptually coherent — a technique description or attack pattern is never split mid-concept.

**Configuration:**
- Breakpoint threshold type: `percentile`
- Breakpoint threshold amount: 95
- Minimum chunk size: 100 characters
- Maximum chunk size: 800 characters
- Description cap: 1,000 characters before chunking (normalises source contribution)

### 9.2 Knowledge Sources

| Source | What It Provides | Acronym Meaning |
|---|---|---|
| DCVE | Synthetic delegation chain vulnerability taxonomy (10 entries) | Delegation Chain Vulnerability Exposure |
| MITRE ATT&CK | Real adversary tactics and techniques — filtered to credential/identity/payment threats | Adversarial Tactics, Techniques, and Common Knowledge |
| MITRE CAPEC | Real attack patterns — filtered to access control and authentication | Common Attack Pattern Enumeration and Classification |
| NIST NVD | Real CVEs — filtered by payment-relevant keywords | National Vulnerability Database |

Expected vector count: 800–1,200 chunks indexed in Pinecone.

### 9.3 RAG Retrieval

`top_k=3` — the 3 most semantically similar chunks are returned per query. Three is the sweet spot: enough to cross-reference multiple sources simultaneously, few enough to keep Gemini's context focused. Cosine similarity scores are exposed alongside results — a hypothesis grounded in high-similarity chunks scores higher in the ACR-CVE confidence component.

---

## 10. Dashboard — 8 Live Visualisations

All charts rendered with Chart.js, updated via WebSocket push every second.

### 10.1 Visualisation Panels

**Chart 1 — Strategy Distribution Over Time (Rolling stacked area)**
X-axis: simulation tick. Y-axis: % of fraudulent agents using each strategy.
Shows strategy convergence and cycling as thresholds adapt. Rolling 60-tick window.

**Chart 2 — Fraud Detection Rate Over Time (Line)**
X-axis: simulation tick. Y-axis: % of fraudulent transactions caught.
Oscillates as red team adapts and blue team responds.

**Chart 3 — Verifier Threshold Evolution (Multi-line)**
X-axis: simulation tick. Y-axis: normalised threshold value (0–1, upward = tightening).
Four lines: spend tightness (red), count buffer (blue), time grace (amber), pressure level (purple dashed).

**Chart 4 — Agent Survival (Bar)**
Each bar is one detected fraudulent agent showing how many transactions it survived.
High bars indicate agents that evaded detection a long time — potentially using the sleeper strategy.

**Chart 5 — Colluder Networks (Text panel)**
Each network shows: ID, active/total members, dominant strategy, shares count.
ACTIVE (green) or DISMANTLED (red) badge per network.

**Chart 6 — Chain Health Score Over Time (Line)**
X-axis: simulation tick. Y-axis: health score 0–1.
Rolling 100-transaction window — reflects recent behaviour, not cumulative history.

**Chart 7 — ROC Curve (Scatter with trail — Research Output 2)**
X-axis: false positive rate. Y-axis: true positive rate.
Blue trail shows operating point path over last 100 ticks. Red dot is current position.
AUC displayed as headline metric. Hover for exact FPR/TPR coordinates.

**Chart 8 — Empirical Vulnerability Ranking (Horizontal bar — Research Output 1)**
X-axis: success rate per DCVE. Y-axis: vulnerability name (not code).
Bars update in real time as RL agents exploit different vulnerabilities.

### 10.2 KPI Bar

| KPI | Description |
|---|---|
| Total | Running count of all transactions |
| Approved | Count of APPROVED verdicts |
| Rejected | Count of REJECTED verdicts |
| Approval Rate | % approved — green ≥85%, amber 70–85%, red <70% |
| Fraud Detection | % of fraudulent transactions caught |
| False Positive | % of honest transactions incorrectly blocked |
| Mean Survival | Average transactions before fraudulent agent detection |
| Adaptations | How many times the blue team has adjusted thresholds |

### 10.3 Dashboard Controls

**Population controls:**
- Honest agent count slider (10–500)
- Fraudulent agent count slider (10–200)
- Colluder % slider (0–100% of fraudulent population)
- Apply population button — respawns agents with new counts mid-simulation

**RL parameters:**
- Learning rate α slider (0.01–0.5)
- Discount factor γ slider (0.5–0.99)
- Exploration rate ε decay speed (slow/medium/fast)

**Blue team parameters:**
- SOC adaptation window size (50–500 transactions)
- Threshold tightening step size (small/medium/large)
- Adaptation on/off toggle

**Simulation controls:**
- Pause / Resume / Reset
- Generator rate slider (1–50 chains/second)
- Export vulnerability ranking button (Research Output 1)
- Export ROC curve data button (Research Output 2)
- Export benchmark dataset button (Research Output 3)

---

## 11. Research Output Generators

### 11.1 Empirical Vulnerability Ranking (Finding 1)

Continuously maintained metrics per DCVE:
- `successful_exploits` — fraudulent transactions approved using this strategy
- `attempts` — total attempts using this strategy
- `success_rate` — successful_exploits / attempts
- `mean_survival` — mean transactions before detection for agents using this strategy
- `convergence_score` — fraction of all strategy selections going to this strategy

Ranked by success_rate (primary) then convergence_score (secondary). Exported as `vulnerability_ranking.json`.

### 11.2 ROC Curve Data (Finding 2)

At each threshold adaptation step, records FPR, TPR, and threshold state vector.
AUC calculated using trapezoidal integration over accumulated FPR/TPR points.
Exported as `roc_curve_data.json`.

### 11.3 Benchmark Dataset (Finding 3)

Every transaction recorded with ground truth labels:
- `detection_label` — correctly_detected / missed / false_positive / true_negative
- Agent type, strategy, trust score, threshold state at time of transaction

Target: 10,000+ labelled transactions per simulation run at default settings.
Exported as `benchmark_dataset.json`.

---

## 12. Project Structure

```
card-fraud-simulation/
├── main.py                          # Orchestrator
├── requirements.txt
├── .env.example
├── docs/
│   ├── PRD.md
│   └── PM_RETROSPECTIVE.md
├── data/
│   └── cve_library.json             # Synthetic DCVE taxonomy (10 entries)
├── sim/
│   ├── __init__.py
│   ├── agent_registry.py            # Agent population management
│   ├── honest_agent.py              # Fixed-behaviour honest agent
│   ├── fraudulent_agent.py          # RL Q-learning fraudulent agent
│   ├── colluder_network.py          # Q-table sharing between colluders
│   ├── key_manager.py               # Per-agent RSA key pair management
│   ├── credential_issuer.py         # Per-agent credential issuance
│   ├── chain_generator.py           # Live chain production
│   ├── adaptive_verifier.py         # Project 3 Verifier + dynamic thresholds
│   ├── threshold_manager.py         # Threshold tightening/relaxing logic
│   ├── soc_pipeline.py              # LangChain + Gemini adaptation pipeline
│   ├── rag_knowledge_base.py        # Pinecone + semantic chunking
│   ├── rl_engine.py                 # Q-table updates and reward processing
│   ├── research_outputs.py          # Vulnerability ranking, ROC, benchmark dataset
│   ├── state_manager.py             # Live simulation state
│   ├── merchant_registry.py         # Dual-category merchant registry (DCVE-007)
│   ├── transaction_queue.py         # Thread-safe in-memory queue
│   ├── websocket_server.py          # FastAPI + WebSocket
│   └── dashboard.html               # Single-file frontend with Chart.js
└── tests/
    ├── __init__.py
    ├── test_fraudulent_agent.py
    ├── test_adaptive_verifier.py
    ├── test_rl_engine.py
    └── test_research_outputs.py
```

---

## 13. Portfolio Narrative

Project 5 completes the portfolio's full research arc:

- **Projects 1–2** — can agents act and can we trust their outputs?
- **Projects 3–4** — can we trust agent-initiated transactions and monitor them continuously?
- **Project 5** — under adversarial pressure from intelligent attackers, where does the trust layer break?

Project 5 is the only project in the portfolio that generates novel findings rather than demonstrating known patterns. The empirical vulnerability ranking, ROC curve, and benchmark dataset are outputs that don't exist anywhere in the world because the attack surface is too new. This is the project that transforms a portfolio of technical demonstrations into a body of original research.

---

## 14. The Douglas Borthwick Hypothesis

A testable prediction embedded in Project 5's design:

*Do RL fraudulent agents discover the root key impersonation vulnerability (DCVE-001) without being told about it?*

With per-agent key pairs in place, chain substitution attacks should fail consistently. The prediction is that RL agents will attempt chain substitution, discover it fails, and converge away from it. The vulnerability ranking will show DCVE-004 with a low success rate — confirming the per-agent key pair fix is effective.

This is a measurable, falsifiable prediction. The simulation either confirms or refutes it.

---

## 15. V2 Roadmap

**Carried forward from V1 development:**

- **LLM-generated detection rules** — Gemini generates entirely new verifier checks based on observed novel attack combinations (Option C adaptive verifier). The most powerful adaptation mode — genuinely novel and the true V2 research contribution.
- **Multi-strategy fraudulent agents** — agents learn to combine strategies across transactions rather than selecting one per tick.
- **Graph-based colluder detection** — SOC pipeline detects coordination signals across agent pairs even when individual transactions look legitimate.
- **Inter-simulation learning** — Q-tables persist across simulation runs; agents carry learned strategies into new sessions.
- **Real card network sandbox integration** — replace synthetic verifier with Visa/Mastercard sandbox APIs.
- **Peer review submission** — benchmark dataset and vulnerability ranking formatted for academic publication.

**New V2 items from V1 simulation observations:**

- **Root credential velocity monitoring (DCVE-008 correct detection)** — Count buffer tightening was removed from V1 because it causes false positive cascades. V2 implements the correct detection approach: monitoring root credentials for rapid new agent spawning immediately after count limits are hit. This is the actual circumvention pattern, not the count itself.

- **Evidence-based detection throughout** — V1 revealed that threshold tightening applying universally creates false positive cascades as legitimate agents age into restricted territory. V2 replaces universal threshold tightening with targeted pattern detection — each DCVE maps to a specific behavioural signature rather than a numerical limit.

- **ε decay and detection threshold balancing** — V1 showed that when detection is faster than learning (mean survival < 10 transactions), fraudulent agents cannot converge on attack strategies. V2 exposes detection threshold and window as dashboard controls so operators can tune the learning vs detection balance for different research objectives.

- **Dual-category merchant registry (DCVE-007 full V2 enhancement)** — V1 implements a basic dual-category merchant registry. V2 adds dynamic merchant registration, real-world MCC code integration, and statistical analysis of which merchant categories are most frequently exploited for laundering.

- **Scope_creep gap modelling** — V1 scope_creep exploits the gap between an agent's declared scope and the root cardholder's limit. V2 models this gap more precisely — fraudulent agents are issued credentials with a declared limit lower than the root allows, and scope_creep transacts above the declared limit but below the root limit. The Verifier uses the most restrictive limit in the chain.

---

## 16. Dependencies

| Library | Purpose |
|---|---|
| `langchain` | SOC pipeline and RAG orchestration |
| `langchain-core` | Prompts, output parsers |
| `langchain-google-genai` | Gemini 2.5 Flash integration |
| `langchain-pinecone` | Pinecone vector store |
| `langchain-huggingface` | HuggingFace embeddings |
| `langchain-experimental` | SemanticChunker |
| `google-generativeai` | Gemini API |
| `pinecone-client` | Pinecone index management |
| `sentence-transformers` | all-MiniLM-L6-v2 local embeddings |
| `fastapi` | WebSocket server |
| `uvicorn` | ASGI server |
| `cryptography` | Per-agent RSA key pair generation |
| `PyJWT` | JWT credential issuance and verification |
| `python-dotenv` | Environment variable management |
| `faker` | Synthetic agent and transaction data |
| `numpy` | Q-table operations and ROC curve calculation |
| `requests` | MITRE and NVD API fetching |
| `pytest` | Test coverage |
