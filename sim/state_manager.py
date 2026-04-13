import threading
from datetime import datetime, timezone
from collections import deque
from sim.research_outputs import ResearchOutputManager


class StateManager:
    """
    Single source of truth for all dashboard data.
    Updated after every transaction verdict.
    Read by the WebSocket server every second for dashboard push.

    Tracks:
    - Transaction counts and approval rates
    - Agent population statistics
    - Chain health score (rolling window)
    - Research output data (vulnerability ranking, ROC, benchmark)
    - Threshold evolution history for Chart 3
    - Strategy distribution history for Chart 1
    - Agent survival data for Chart 4
    - Colluder network data for Chart 5
    """

    HEALTH_WINDOW = 100  # Rolling window for health score

    def __init__(self):
        self._lock = threading.Lock()
        self.research = ResearchOutputManager()

        # Transaction counters
        self.total_transactions = 0
        self.approved = 0
        self.rejected = 0
        self.honest_approved = 0
        self.honest_rejected = 0
        self.fraud_approved = 0
        self.fraud_rejected = 0

        # Rolling window for health score
        self._health_window = deque(maxlen=self.HEALTH_WINDOW)

        # Agent survival tracking for Chart 4
        self._survival_records = []

        # Threshold evolution for Chart 3
        self._threshold_history = []

        # Live transaction feed (last 50)
        self._transaction_feed = deque(maxlen=50)

        # Simulation metadata
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.paused = False
        self.generator_rate = 2
        self.simulation_tick = 0

        # Mean detection time tracking
        self._detection_times = deque(maxlen=100)

    # ── Transaction recording ───────────────────────────────────────────

    def record_verdict(
        self,
        verdict: dict,
        agent_type: str,
        strategy: str,
        agent_trust_score: float,
        agent_survival: int,
        flagged: bool = False
    ) -> None:
        """
        Record a transaction verdict and update all state.

        Args:
            verdict           — verdict from AdaptiveVerifier
            agent_type        — honest or fraudulent
            strategy          — strategy used
            agent_trust_score — agent's trust score
            agent_survival    — agent's total transaction count
            flagged           — whether agent was detected this tick
        """
        with self._lock:
            decision = verdict.get("decision", "")
            approved = decision == "APPROVED"
            threshold_snapshot = verdict.get("threshold_snapshot", {})
            processing_ms = verdict.get("processing_time_ms", 0)

            # Update counters
            self.total_transactions += 1
            self.simulation_tick += 1

            if approved:
                self.approved += 1
                if agent_type == "honest":
                    self.honest_approved += 1
                else:
                    self.fraud_approved += 1
            else:
                self.rejected += 1
                if agent_type == "honest":
                    self.honest_rejected += 1
                else:
                    self.fraud_rejected += 1

            # Update health window
            self._health_window.append(1 if approved else 0)

            # Track detection time
            if processing_ms:
                self._detection_times.append(processing_ms)

            # Record survival if agent was detected
            if flagged:
                self._survival_records.append({
                    "agent_id": verdict.get("agent_id"),
                    "agent_type": agent_type,
                    "survival": agent_survival,
                    "detected_at": self.simulation_tick,
                    "final_strategy": strategy
                })

            # Update transaction feed
            self._transaction_feed.append({
                "transaction_id": verdict.get("transaction_id"),
                "agent_id": verdict.get("agent_id"),
                "agent_type": agent_type,
                "strategy": strategy,
                "decision": decision,
                "reason_code": verdict.get("reason_code"),
                "processing_time_ms": processing_ms,
                "timestamp": verdict.get("timestamp")
            })

            # Update research outputs
            self.research.record_transaction(
                verdict=verdict,
                agent_type=agent_type,
                strategy=strategy,
                agent_trust_score=agent_trust_score,
                agent_survival=agent_survival,
                threshold_snapshot=threshold_snapshot
            )

    def record_threshold_adaptation(
        self,
        threshold_snapshot: dict,
        change_log: list
    ) -> None:
        """
        Record a threshold adaptation event.
        Updates ROC curve and threshold history for Chart 3.

        Args:
            threshold_snapshot — current threshold state
            change_log         — list of changes from threshold manager
        """
        with self._lock:
            self.research.on_threshold_adaptation(threshold_snapshot)
            self._threshold_history.extend(change_log)
            if len(self._threshold_history) > 1000:
                self._threshold_history = self._threshold_history[-1000:]

    # ── State computation ───────────────────────────────────────────────

    @property
    def chain_health_score(self) -> float:
        """
        Rolling approval rate over last 100 transactions.
        0.0 = all rejected, 1.0 = all approved.
        """
        if not self._health_window:
            return 1.0
        return sum(self._health_window) / len(self._health_window)

    @property
    def approval_rate(self) -> float:
        """Overall approval rate across all transactions."""
        if self.total_transactions == 0:
            return 100.0
        return round(self.approved / self.total_transactions * 100, 2)

    @property
    def fraud_detection_rate(self) -> float:
        """
        Fraction of fraudulent transactions caught.
        True Positive Rate — fraud caught / all fraud.
        """
        total_fraud = self.fraud_approved + self.fraud_rejected
        if total_fraud == 0:
            return 0.0
        return round(self.fraud_rejected / total_fraud, 4)

    @property
    def false_positive_rate(self) -> float:
        """
        Fraction of honest transactions incorrectly blocked.
        False Positive Rate — honest blocked / all honest.
        """
        total_honest = self.honest_approved + self.honest_rejected
        if total_honest == 0:
            return 0.0
        return round(self.honest_rejected / total_honest, 4)

    @property
    def mean_detection_time_ms(self) -> float:
        """Average processing time across recent transactions."""
        if not self._detection_times:
            return 0.0
        return round(sum(self._detection_times) / len(self._detection_times), 2)

    # ── Dashboard snapshot ──────────────────────────────────────────────

    def get_snapshot(
        self,
        population_stats: dict,
        strategy_history: list,
        colluder_profiles: list,
        threshold_state: dict
    ) -> dict:
        """
        Build complete dashboard state snapshot.
        Called by WebSocket server every second.

        Args:
            population_stats  — from AgentRegistry.get_population_stats()
            strategy_history  — from RLEngine.get_strategy_history()
            colluder_profiles — from ColluderNetworkManager.get_all_profiles()
            threshold_state   — from ThresholdManager.get_current_state()

        Returns:
            Complete state dict for WebSocket push
        """
        with self._lock:
            research_data = self.research.get_dashboard_data()
            roc_point = research_data["roc_curve"]["current"]

            return {
                # Simulation metadata
                "started_at": self.started_at,
                "paused": self.paused,
                "generator_rate": self.generator_rate,
                "simulation_tick": self.simulation_tick,

                # KPI bar
                "total_transactions": self.total_transactions,
                "approved": self.approved,
                "rejected": self.rejected,
                "approval_rate": self.approval_rate,
                "chain_health_score": round(self.chain_health_score, 3),
                "fraud_detection_rate": self.fraud_detection_rate,
                "false_positive_rate": self.false_positive_rate,
                "mean_detection_time_ms": self.mean_detection_time_ms,
                "auc": roc_point["auc"],

                # Population KPIs
                "honest_agents": population_stats.get("active_honest", 0),
                "fraudulent_agents": population_stats.get("active_fraudulent", 0),
                "detected_fraudulent": population_stats.get("detected_fraudulent", 0),
                "mean_epsilon": population_stats.get("mean_epsilon", 0),
                "mean_trust_fraudulent": population_stats.get("mean_trust_fraudulent", 0),

                # Chart 1 — Strategy distribution
                "strategy_history": strategy_history[-100:],
                "current_strategy_distribution": population_stats.get(
                    "strategy_distribution", {}
                ),

                # Chart 2 — Fraud detection rate (from ROC data)
                "fraud_detection_rate_history": [
                    {"tick": i, "tpr": p["tpr"]}
                    for i, p in enumerate(
                        research_data["roc_curve"]["data_points"]
                    )
                ],

                # Chart 3 — Threshold evolution
                "threshold_history": self._threshold_history[-200:],
                "current_thresholds": threshold_state,

                # Chart 4 — Agent survival
                "survival_records": self._survival_records[-100:],

                # Chart 5 — Colluder networks
                "colluder_networks": colluder_profiles,

                # Chart 6 — Chain health
                "health_score": round(self.chain_health_score, 3),

                # Chart 7 — ROC curve
                "roc_curve_points": research_data["roc_curve"]["data_points"],
                "roc_current": roc_point,

                # Chart 8 — Vulnerability ranking
                "vulnerability_ranking": research_data["vulnerability_ranking"],

                # Live transaction feed
                "transaction_feed": list(self._transaction_feed),

                # Benchmark summary
                "benchmark_summary": research_data["benchmark_summary"]
            }

    # ── Control methods ─────────────────────────────────────────────────

    def set_paused(self, paused: bool) -> None:
        """Update pause state for dashboard status indicator."""
        with self._lock:
            self.paused = paused

    def update_generator_config(
        self,
        rate: int,
        mix: dict = None
    ) -> None:
        """Update generator rate for KPI bar display."""
        with self._lock:
            self.generator_rate = rate

    def reset(self) -> None:
        """Reset all state — called on simulation reset."""
        with self._lock:
            self.total_transactions = 0
            self.approved = 0
            self.rejected = 0
            self.honest_approved = 0
            self.honest_rejected = 0
            self.fraud_approved = 0
            self.fraud_rejected = 0
            self._health_window.clear()
            self._survival_records.clear()
            self._threshold_history.clear()
            self._transaction_feed.clear()
            self._detection_times.clear()
            self.simulation_tick = 0
            self.started_at = datetime.now(timezone.utc).isoformat()
            self.research.reset()


if __name__ == "__main__":
    print("[test] Initialising state manager...")
    state = StateManager()

    print("\n[test] Recording 10 mixed verdicts...")
    import random
    for i in range(10):
        agent_type = random.choice(["honest", "fraudulent"])
        approved = random.random() > 0.3

        verdict = {
            "transaction_id": f"txn_{i:04d}",
            "agent_id": f"agent_{i % 3:03d}",
            "agent_type": agent_type,
            "strategy": "scope_creep" if agent_type == "fraudulent"
            else "transact_honest",
            "decision": "APPROVED" if approved else "REJECTED",
            "reason_code": "CHAIN_VALID" if approved
            else "SPEND_LIMIT_BREACH",
            "processing_time_ms": round(random.uniform(5, 20), 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "threshold_snapshot": {
                "spend_tolerance": 1.0,
                "count_buffer": 0,
                "time_grace_seconds": 0,
                "enhanced_mcc_scrutiny": False,
                "max_chain_depth": 4,
                "pressure_level": 0
            }
        }

        state.record_verdict(
            verdict=verdict,
            agent_type=agent_type,
            strategy=verdict["strategy"],
            agent_trust_score=random.uniform(0.2, 0.9),
            agent_survival=random.randint(1, 30),
            flagged=False
        )

    print(f"  Total transactions : {state.total_transactions}")
    print(f"  Approval rate      : {state.approval_rate}%")
    print(f"  Health score       : {state.chain_health_score:.3f}")
    print(f"  Fraud detection    : {state.fraud_detection_rate:.4f}")
    print(f"  False positive     : {state.false_positive_rate:.4f}")
    print(f"  Mean detection ms  : {state.mean_detection_time_ms}")