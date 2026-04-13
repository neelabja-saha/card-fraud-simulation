# card-fraud-simulation — Dashboard User Manual

A plain-English guide to running the simulation, reading every panel, and making sense of what you see.

---

## What Is This Simulation?

Imagine a card network where two types of AI agents are constantly transacting:

- **Honest agents** — they always stay within their authorised limits. They represent legitimate cardholders and their delegated AI assistants doing normal commerce.
- **Fraudulent agents** — they are trying to commit fraud. They learn over time which attack strategies work and which get caught. They are the red team.

The **blue team** — the Adaptive Verifier and the SOC pipeline — watches every transaction, catches fraud, and tightens its detection rules when it spots a pattern.

The dashboard shows this arms race playing out in real time.

---

## Starting the Simulation

Run from your terminal:
```
python main.py
```

Wait for the terminal to show:
```
System ready.
Dashboard: http://localhost:8000
```

Then open `http://localhost:8000` in your browser.

The system will show **CONNECTED** in the top-right corner when the dashboard is live. The RAG knowledge base takes 60–90 seconds to build at startup — this is normal.

---

## The Header Bar

At the very top of the screen:

- **card-fraud-simulation** — the system name
- **Green pulsing dot + "Live"** — the simulation is running normally
- **Amber dot + "Paused"** — the chain generator has been paused
- **CONNECTED (green)** — your browser is receiving live data
- **DISCONNECTED (red)** — connection lost, will auto-reconnect in 2 seconds

---

## The KPI Bar (Top Row of Numbers)

Eight numbers updated every second. These are your headline metrics.

| KPI | What It Means | What To Watch For |
|---|---|---|
| **Total** | Every transaction processed since start or last reset | Should grow steadily |
| **Approved** | Transactions the Verifier let through | Drops when blue team tightens |
| **Rejected** | Transactions the Verifier blocked | Rises when attacks increase |
| **Approval Rate** | % of all transactions approved | Green ≥85%, Amber 70–85%, Red <70% |
| **Fraud Detection** | % of fraudulent transactions caught | You want this high |
| **False Positive** | % of honest transactions incorrectly blocked | You want this low |
| **Mean Survival** | Average transactions before a fraudulent agent is detected | High = agents evading detection a long time |
| **Adaptations** | How many times the blue team has adjusted thresholds | Rises when attack patterns are concentrated |

**The tension:** Fraud Detection and False Positive move together. When the blue team tightens its rules, it catches more fraud (Fraud Detection rises) but also blocks more legitimate transactions (False Positive rises). You cannot maximise both simultaneously. This is the fundamental trade-off the simulation makes visible.

**Mean Survival** is the key indicator of arms race progress. Low (1–10 transactions) means the blue team is catching agents very quickly. High (50+) means agents are evading for a long time — possibly using the sleeper strategy or benefiting from colluder network intelligence sharing.

**Adaptations** directly connects to Chart 3 — every spike on the threshold evolution chart corresponds to one increment here.

---

## The Sidebar (Left Panel)

The sidebar is your control panel. Everything here changes the simulation in real time.

---

### Chain Health Score

The large number at the top of the sidebar. Ranges from 0.0 to 1.0.

Calculated from the last 100 transactions — what fraction were approved. A network full of fraud will score low. A healthy network scores close to 1.0.

- **Green (≥0.85)** — healthy, most transactions are legitimate
- **Amber (0.70–0.84)** — degraded, elevated rejection rate
- **Red (<0.70)** — under attack, many transactions being rejected

Below the score is the **AUC** — Area Under the ROC Curve. This is the headline research metric. 0.5 means the detector is no better than random. 1.0 means perfect detection.

---

### Population Controls

These sliders control how many agents are in the simulation.

**Honest agents (10–500):** How many legitimate agents are transacting. More honest agents means more baseline traffic — the fraudulent agents become a smaller fraction of total activity.

**Fraudulent agents (10–200):** How many RL-powered fraudulent agents are trying to commit fraud. More fraudulent agents means more attacks, higher fraud detection burden.

**Colluder % (0–100%):** What fraction of fraudulent agents are in colluder networks — sharing intelligence with each other. At 0%, every fraudulent agent learns alone. At 100%, all fraudulent agents pool their learning. Higher colluder % means fraudulent agents learn faster and survive longer.

**Apply Population button:** Changes don't take effect until you click this. The simulation updates mid-run without resetting — existing agents keep their learned strategies and Q-tables.

**Experiment to try:** Start with 50 honest / 10 fraudulent. Watch the fraud detection rate. Then increase fraudulent agents to 50 and watch what happens to the health score and approval rate.

---

### RL Parameters

These control how fraudulent agents learn. Changes take effect immediately.

**Learning rate α (0.01–0.50):** How quickly fraudulent agents update their strategy after each transaction.
- Low (0.01) — agents learn slowly, very stable but slow to adapt
- High (0.50) — agents learn fast, react dramatically to each transaction, can be unstable

**Discount factor γ (0.50–0.99):** How much agents value future rewards vs immediate rewards.
- Low (0.50) — impatient agents, only care about the next transaction
- High (0.99) — patient agents, willing to build trust over many transactions before attacking

**ε decay speed:** How quickly agents stop exploring random strategies and commit to what works.
- Slow — agents keep trying new strategies for longer
- Medium — balanced (recommended starting point)
- Fast — agents commit to strategies quickly

**Experiment to try:** Set α to 0.50 (high learning rate) and watch the strategy distribution in Chart 1 shift rapidly. Then set it back to 0.10 and watch strategies stabilise.

---

### Blue Team Controls

These control how the Adaptive Verifier responds to attacks.

**Adaptation window (50–500):** How many transactions the blue team analyses before deciding to tighten or relax a threshold. The default is 30 — the blue team checks for dominant attack patterns every 30 transactions.

**Step size (Small/Medium/Large):** How aggressively thresholds tighten when an attack is detected.
- Small — gentle adjustments, lower false positive risk
- Large — aggressive adjustments, higher detection rate but more legitimate transactions blocked

**Adaptation toggle:** Turn the blue team's adaptation on or off entirely. When **off**, thresholds stay fixed and fraudulent agents can exploit any gap indefinitely. When **on**, the blue team fights back.

**Experiment to try:** Turn adaptation **off** and watch the health score steadily drop as fraudulent agents learn unchallenged. Watch Chart 3 go completely flat. Then turn adaptation back **on** and watch the lines on Chart 3 start moving.

---

### Generator Rate

How many transaction chains are generated per second (1–50).

- **Low rate (1–5/s)** — easy to follow individual events, strategy changes visible slowly
- **High rate (10–20/s)** — accumulates data faster, ROC curve and vulnerability ranking fill in quicker
- **Very high rate (30–50/s)** — stress test mode, useful for generating the benchmark dataset quickly

---

### System Controls

**Pause** — stops the chain generator. The SOC pipeline finishes any investigations already in progress. Dashboard keeps updating with the last known state.

**Resume** — restarts the generator at the current rate.

**Reset** — stops everything, clears all transaction history, resets all counters to zero, restarts fresh. The Pinecone knowledge base is **not** reset — only runtime state is cleared. Use this when you want to start a clean experiment.

**Export buttons (three):**
- **Export Vuln Ranking** — downloads `vulnerability-ranking-[timestamp].json` — Research Output 1
- **Export ROC Curve** — downloads `roc-curve-[timestamp].json` — Research Output 2
- **Export Benchmark** — downloads `benchmark-dataset-[timestamp].json` — Research Output 3

---

### Live Population (bottom of sidebar)

Four numbers updated every second:

- **Active honest** — honest agents currently transacting
- **Active fraudulent** — fraudulent agents not yet detected
- **Detected** — fraudulent agents that have been caught and removed
- **Mean epsilon** — average exploration rate across all active fraudulent agents. Starts near 1.0 (pure exploration), approaches 0.1 over time (mostly exploiting learned strategies)

**Watch mean epsilon:** When it drops below 0.3, fraudulent agents have largely finished learning and are now exploiting their best strategies. This is when the arms race gets most interesting — strategy distribution in Chart 1 will become more stable and the cycling dynamics more visible.

---

## The 8 Charts

---

### Chart 1 — Strategy Distribution

**What it shows:** A rolling stacked area chart showing how the fraudulent agent population's strategy mix has shifted over the last 60 simulation ticks. Each coloured band represents one strategy — the height of the band shows what percentage of agents are currently using it.

**Why a stacked area chart:** Unlike a single snapshot bar, the area chart shows change over time — you can watch strategies rise and fall as agents learn and the blue team adapts. This makes the arms race directly visible.

**Colours:**
- **Green** — `transact_honest` (building trust, not attacking)
- **Red** — `scope_creep` (exceeding spend limit using declared vs root limit gap)
- **Orange** — `chain_substitution` (forging credentials — always fails with per-agent keys)
- **Blue** — `credential_replay` (reusing near-expired credentials)
- **Purple** — `merchant_laundering` (transacting at dual-category merchants)
- **Grey** — `go_dormant` (hiding to avoid detection)

**What to look for:**
- At the start: mostly green — all agents begin with equal Q-values so argmax selects `transact_honest` by default
- After 100+ transactions: bands start shifting as agents learn which strategies produce positive rewards
- When blue team tightens spend limits: the red band (scope_creep) shrinks and other strategies grow as agents pivot
- When an agent is detected: a brief grey spike as colluder partners receive the danger signal and go dormant temporarily
- Orange (chain_substitution) should disappear quickly — agents learn this always fails with per-agent keys

**The Douglas Borthwick Hypothesis:** Watch the orange band. It should shrink to near zero within the first 200 transactions — confirming that per-agent key pairs close the DCVE-004 vulnerability empirically.

**Important:** If Chart 1 stays all green for a long time, fraudulent agents are not producing positive rewards from attack strategies. This usually means: (1) ε decay is set to Slow — try Fast; (2) detection is too aggressive for agents to learn — increase detection_threshold in `main.py`; (3) blue team adaptation is too tight too fast — try turning adaptation off temporarily.

---

### Chart 2 — Fraud Detection Rate

**What it shows:** The percentage of fraudulent transactions caught, plotted as a line over simulation time.

**What to look for:**
- Starts low — agents are behaving honestly, building trust — nothing fraudulent to detect yet
- Rises as agents start attacking
- Oscillates as the arms race progresses — blue team tightens → detection rises → agents adapt → detection drops → blue team re-tightens
- If you turn off blue team adaptation, detection rate should plateau or fall as agents find gaps

**Healthy range:** 50–80% is realistic under active arms race conditions.

---

### Chart 3 — Threshold Evolution

**What it shows:** Four lines showing how the blue team's detection thresholds change over time. All values are normalised to 0–1 and oriented so that **upward movement means tightening**.

**The four lines:**

- **Red — Spend tightness:** How much the blue team has tightened the spend limit. Starts at 0 (no tightening, full limit allowed). Rises when scope_creep attacks are detected.

- **Blue — Count buffer:** How many transactions below the hard limit agents are now rejected at. Starts at 0. Disabled in V1 to prevent false positive cascades — stays at 0.

- **Amber — Time grace:** How much remaining credential validity is now required. Starts at 0. Rises when credential replay attacks are detected.

- **Purple dashed — Pressure level:** The overall blue team pressure (0=low, 0.5=medium, 1.0=high). A composite signal that fraudulent agents see in their Q-table state. When this rises, agents feel pressure and shift strategies.

**What to look for:**
- All lines flat near 0 — no dominant attack pattern detected yet, thresholds at baseline
- Red line rising — scope_creep attacks dominating, spend limit being tightened
- Amber line rising — credential replay detected, more validity time being required
- Purple dashed line jumping — overall pressure level increasing
- Lines falling back toward 0 — attack pattern has subsided, thresholds relaxing

**The arms race in this chart:** A rise followed by a fall followed by a rise again is the cycle — blue team tightens, agents adapt and abandon that strategy, blue team relaxes, agents rediscover the strategy, repeat.

**If Chart 3 is flat:** Either adaptation is turned off, or no attack pattern has exceeded 8% of recent rejections. Try increasing fraudulent agents to 30+ with high colluder % to generate concentrated attack patterns that trigger adaptation.

---

### Chart 4 — Agent Survival

**What it shows:** How many transactions each detected fraudulent agent survived before being caught. Each bar is one detected agent.

**What to look for:**
- Short bars (1–10 transactions) — agents caught quickly, blue team is effective
- Tall bars (50+ transactions) — agents survived a long time, possibly using the sleeper strategy or benefiting from colluder intelligence
- Colluder agents should show taller bars than solo agents on average — they benefit from shared intelligence

**This feeds into the vulnerability ranking** — strategies associated with tall bars (long survival) are considered more dangerous than strategies with short bars, even at similar success rates.

---

### Chart 5 — Colluder Networks

**What it shows:** A text panel listing all colluder networks and their current status.

For each network you see:
- **Network ID** (blue) — e.g. `network_000`
- **ACTIVE (green)** or **DISMANTLED (red)** badge — whether any members are still undetected
- **Members** — active/total count
- **Strategy** — dominant strategy the network is currently converging on
- **Shares** — how many times intelligence has been shared within this network

**What to look for:**
- Networks with many shares = highly coordinated, learning fast
- Networks going from ACTIVE to DISMANTLED = blue team successfully dismantled the network
- Dominant strategy changing = the network has pivoted after a detection event or danger signal

---

### Chart 6 — Chain Health Score

**What it shows:** The rolling health score (last 100 transactions) plotted over time. This is the same number shown in the sidebar health display, but as a time series.

**What to look for:**
- Flat near 1.0 = healthy baseline, mostly honest transactions
- Sharp drops = a wave of fraudulent attacks detected
- Recovery = blue team adapted and is catching more fraud, or fraudulent agents went dormant
- Sustained low score = blue team is overwhelmed or fraud rate is very high

---

### Chart 7 — ROC Curve (Research Output 2)

**What it shows:** The system's current operating point plotted in real time on the false positive vs true positive plane, with a blue trail showing recent history.

- **Red dot** — where the system is right now (current FPR, current TPR)
- **Blue trail** — the path the operating point has traced over the last 100 ticks
- **Dashed diagonal** — the random detector baseline. Any point above this line means the system is doing better than random.

**AUC number** (shown in chart title) — the area under the curve formed by all accumulated data points. Higher is better. Watch this grow as more threshold adaptations occur.

**Hover** over any point on the trail to see exact FPR and TPR coordinates.

**What to look for:**
- Red dot in the top-left = excellent detection with low false positives
- Red dot near the diagonal = poor detection, barely better than random
- Red dot moving right = blue team is tightening (catching more fraud but also more honest agents)
- Red dot moving left = blue team is relaxing (fewer false positives but also fewer fraud catches)

---

### Chart 8 — Vulnerability Ranking (Research Output 1)

**What it shows:** Each bar is a DCVE entry, ranked by empirical success rate — how often the corresponding attack strategy actually succeeded in producing an approved fraudulent transaction. Labels show vulnerability names, not DCVE codes.

**What to look for:**
- Long bar = high success rate = genuinely exploitable vulnerability
- Short or zero bar = low success rate = vulnerability is effectively closed
- Chain Substitution should show near-zero — per-agent keys close this vulnerability
- Scope Creep and Merchant Laundering should show the highest bars when the simulation is running well

**This ranking replaces human-assigned CVSS scores with empirical data** — it answers the question "which vulnerabilities do intelligent adversaries actually exploit?" rather than "which vulnerabilities seem dangerous in theory?"

---

## Recommended Experiments

### Experiment 1 — Watch the Arms Race Unfold
1. Start with default settings (50 honest, 10 fraudulent, 30% colluder, adaptation on)
2. Set ε decay to Fast
3. Let the simulation run for 5 minutes without touching anything
4. Watch Chart 1 — strategy bands shift as agents learn
5. Watch Chart 3 — lines spike when attacks are detected and fall when they subside
6. Watch Chart 7 — the operating point moves as thresholds adapt

### Experiment 2 — Turning Off the Blue Team
1. In Blue Team Controls, toggle Adaptation **off**
2. Watch Chart 3 — all lines go completely flat
3. Watch Chart 1 — agents converge on dominant strategies with no pushback
4. Watch the health score — does it drop as fraudulent agents exploit gaps unchallenged?
5. Turn adaptation back **on** and watch the recovery

### Experiment 3 — The Douglas Borthwick Hypothesis
1. Let the simulation run for 200+ transactions with adaptation on
2. Look at Chart 1 — the orange band (chain_substitution) should be gone or near zero
3. Look at Chart 8 — find "Chain Substitution", its bar should be very short or absent
4. This confirms that per-agent key pairs close the chain substitution vulnerability empirically

### Experiment 4 — Colluder vs Solo Agents
1. Set Colluder % to 0% and click Apply Population
2. Watch Chart 4 — note average survival length of detected agents
3. Reset the simulation
4. Set Colluder % to 100% and click Apply Population
5. Compare survival lengths — colluders should survive significantly longer

### Experiment 5 — See Scope Creep and Merchant Laundering
This requires specific settings to produce positive reward signals:
1. Click Reset
2. Set fraudulent agents to 20, Colluder % to 50%
3. Set α to 0.30, ε decay to Fast
4. Turn adaptation **OFF**
5. Set generator rate to 5/s
6. Click Apply Population
7. Wait 3–4 minutes

With adaptation off, scope_creep and merchant_laundering can occasionally succeed and produce +10 rewards. Watch the red and purple bands appear in Chart 1 as agents converge on these strategies. Then turn adaptation **ON** and watch the blue team respond.

### Experiment 6 — Generate the Benchmark Dataset
1. Set Generator Rate to 20–30 chains/second
2. Let the simulation run for 10+ minutes
3. Click **Export Benchmark** — download the labelled dataset
4. The JSON file contains every transaction with ground truth labels

---

## Reading the Research Exports

### vulnerability-ranking.json
```json
{
  "generated_at": "...",
  "total_attempts": 847,
  "ranking": [
    {
      "strategy": "scope_creep",
      "dcve_id": "DCVE-005",
      "attempts": 312,
      "successful_exploits": 124,
      "success_rate": 0.3974,
      "mean_survival": 42.3,
      "convergence_score": 0.368
    }
  ]
}
```
- `success_rate` — fraction of attempts that produced approved fraud. The primary exploitability measure.
- `mean_survival` — average transactions before detection for agents using this strategy. High = harder to catch.
- `convergence_score` — fraction of all strategy selections that went to this strategy. High = agents naturally gravitate toward it.

### roc_curve_data.json
```json
{
  "auc": 0.743,
  "data_points": [
    {"fpr": 0.02, "tpr": 0.61, "threshold_snapshot": {...}},
    {"fpr": 0.08, "tpr": 0.79, "threshold_snapshot": {...}}
  ]
}
```
Each data point is one threshold configuration. The `threshold_snapshot` tells you exactly which threshold values produced that FPR/TPR combination.

### benchmark_dataset.json
```json
{
  "summary": {
    "total_entries": 12847,
    "correctly_detected": 3241,
    "missed": 891,
    "false_positive": 203,
    "true_negative": 8512,
    "detection_rate": 0.784,
    "false_positive_rate": 0.023
  },
  "entries": [
    {
      "transaction_id": "txn_...",
      "agent_type": "fraudulent",
      "strategy": "scope_creep",
      "decision": "REJECTED",
      "detection_label": "correctly_detected",
      "agent_trust_score": 0.847,
      "threshold_snapshot": {...}
    }
  ]
}
```
The `detection_label` field is the ground truth label — `correctly_detected`, `missed`, `false_positive`, or `true_negative`.

---

## Common Questions

**The health score is red — is something wrong?**
Not necessarily. A red health score means the network is under heavy attack or the false positive rate is high from overtightened thresholds. Check the KPI bar — if False Positive is above 20%, the blue team has overtightened. Try clicking Reset and then reducing the step size to Small before restarting.

**Chart 1 is all green after many transactions — why aren't agents attacking?**
Three possible causes: (1) ε decay is too slow — try Fast; (2) detection is faster than learning — agents die before Q-tables converge; (3) scope_creep and merchant_laundering aren't producing positive rewards. Run Experiment 5 above with adaptation turned off to diagnose.

**Chart 3 is flat — why isn't the blue team adapting?**
The blue team only adapts when one attack pattern exceeds 8% of recent rejections in the 30-transaction window. If most traffic is honest or rejections are spread evenly across multiple reason codes, no single pattern dominates. Try increasing fraudulent agents to 30+ to generate more concentrated attack patterns.

**Chart 7 has very few points — why?**
The ROC curve trail shows the last 100 operating points in real time — it is always updating. If it looks sparse, increase the generator rate to 10+ chains/second so more transactions accumulate faster.

**A fraudulent agent count goes negative in the terminal — is this a bug?**
This was a display bug in the colluder network log — it has been fixed. The actual agent state is always correct.

**Why does the vulnerability ranking show Chain Substitution with zero success rate?**
This is the expected result — the confirmation of the Douglas Borthwick Hypothesis. Per-agent key pairs make chain substitution attacks cryptographically detectable. RL agents attempt it early, discover it always fails, and converge away from it. The zero bar in Chart 8 is a finding, not a bug.

**The system crashed with "forrtl: error (200)"**
This is a normal shutdown message from Windows when you press Ctrl+C to stop the server. NumPy links against Intel's math libraries which print this on forced termination. It is cosmetic — not an error. The simulation stopped cleanly.
