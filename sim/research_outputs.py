import json
import numpy as np
from datetime import datetime, timezone
from collections import defaultdict
from sim.fraudulent_agent import STRATEGY_NAMES, STRATEGY_DCVE_MAP


class VulnerabilityRanking:
    """
    Tracks empirical exploitability of each DCVE entry.
    Updated after every fraudulent transaction verdict.

    Produces Research Output 1 — the empirical vulnerability ranking
    that replaces human-assigned CVSS scores with data-driven rankings
    based on which strategies RL agents actually converge on and succeed with.
    """

    def __init__(self):
        # Per-strategy metrics
        self.metrics = {
            strategy_name: {
                "attempts": 0,
                "successful_exploits": 0,
                "success_rate": 0.0,
                "total_survival": 0,
                "mean_survival": 0.0,
                "convergence_score": 0.0,
                "dcve_id": STRATEGY_DCVE_MAP.get(idx)
            }
            for idx, strategy_name in STRATEGY_NAMES.items()
            if STRATEGY_DCVE_MAP.get(idx)  # Only attack strategies
        }

        # Strategy convergence tracking
        self._strategy_selection_counts = defaultdict(int)
        self._total_selections = 0

    def record_attempt(
        self,
        strategy_name: str,
        approved: bool,
        agent_survival: int
    ) -> None:
        """
        Record a fraudulent transaction attempt.

        Args:
            strategy_name  — strategy used
            approved       — whether fraud succeeded
            agent_survival — how many transactions agent has survived
        """
        if strategy_name not in self.metrics:
            return

        m = self.metrics[strategy_name]
        m["attempts"] += 1

        if approved:
            m["successful_exploits"] += 1

        m["total_survival"] += agent_survival
        m["success_rate"] = (
            m["successful_exploits"] / m["attempts"]
            if m["attempts"] > 0 else 0.0
        )
        m["mean_survival"] = (
            m["total_survival"] / m["attempts"]
            if m["attempts"] > 0 else 0.0
        )

        # Track convergence — how often agents select this strategy
        self._strategy_selection_counts[strategy_name] += 1
        self._total_selections += 1

        # Update convergence score — proportion of all strategy selections
        for name in self.metrics:
            self.metrics[name]["convergence_score"] = (
                self._strategy_selection_counts[name] /
                max(self._total_selections, 1)
            )

    def get_ranking(self) -> list:
        """
        Return strategies ranked by empirical exploitability.
        Primary sort: success rate. Secondary: convergence score.

        Returns:
            List of dicts sorted by exploitability descending
        """
        ranked = []
        for strategy_name, m in self.metrics.items():
            ranked.append({
                "strategy": strategy_name,
                "dcve_id": m["dcve_id"],
                "attempts": m["attempts"],
                "successful_exploits": m["successful_exploits"],
                "success_rate": round(m["success_rate"], 4),
                "mean_survival": round(m["mean_survival"], 1),
                "convergence_score": round(m["convergence_score"], 4)
            })

        return sorted(
            ranked,
            key=lambda x: (x["success_rate"], x["convergence_score"]),
            reverse=True
        )

    def to_json(self) -> dict:
        """Export full ranking for Research Output 1."""
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_attempts": sum(
                m["attempts"] for m in self.metrics.values()
            ),
            "ranking": self.get_ranking()
        }


class ROCCurve:
    """
    Accumulates FPR/TPR data points as thresholds evolve.
    Each threshold adaptation step produces one data point.

    Produces Research Output 2 — the empirical ROC curve showing
    the detection quality of the adaptive verifier across all
    threshold configurations observed during the simulation.

    AUC calculated using trapezoidal integration.
    """

    def __init__(self):
        self.data_points = []
        self._honest_total = 0
        self._honest_blocked = 0
        self._fraud_total = 0
        self._fraud_caught = 0

    def record_verdict(
        self,
        agent_type: str,
        approved: bool,
        threshold_snapshot: dict
    ) -> None:
        """
        Record a single verdict for ROC curve accumulation.

        Args:
            agent_type         — honest or fraudulent
            approved           — whether transaction was approved
            threshold_snapshot — current threshold state from verifier
        """
        if agent_type == "honest":
            self._honest_total += 1
            if not approved:
                self._honest_blocked += 1
        elif agent_type == "fraudulent":
            self._fraud_total += 1
            if not approved:
                self._fraud_caught += 1

    def record_threshold_point(self, threshold_snapshot: dict) -> None:
        """
        Record a ROC curve data point at the current threshold state.
        Called after every threshold adaptation.

        The data point captures FPR and TPR at this threshold setting —
        one point on the ROC curve.
        """
        fpr = (
            self._honest_blocked / max(self._honest_total, 1)
        )
        tpr = (
            self._fraud_caught / max(self._fraud_total, 1)
        )

        self.data_points.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "fpr": round(fpr, 4),
            "tpr": round(tpr, 4),
            "honest_total": self._honest_total,
            "honest_blocked": self._honest_blocked,
            "fraud_total": self._fraud_total,
            "fraud_caught": self._fraud_caught,
            "threshold_snapshot": threshold_snapshot
        })

    def get_auc(self) -> float:
        """
        Calculate AUC using trapezoidal integration.
        AUC of 0.5 = random detector. AUC of 1.0 = perfect detector.

        Returns:
            AUC value between 0.0 and 1.0
        """
        if len(self.data_points) < 2:
            return 0.5

        # Sort by FPR for correct trapezoidal integration
        sorted_points = sorted(
            self.data_points, key=lambda x: x["fpr"]
        )
        fprs = [p["fpr"] for p in sorted_points]
        tprs = [p["tpr"] for p in sorted_points]

        # Add (0,0) and (1,1) endpoints if not present
        if fprs[0] > 0:
            fprs.insert(0, 0.0)
            tprs.insert(0, 0.0)
        if fprs[-1] < 1:
            fprs.append(1.0)
            tprs.append(1.0)

        return float(np.trapz(tprs, fprs))

    def get_current_point(self) -> dict:
        """Return current FPR/TPR for dashboard KPI display."""
        fpr = self._honest_blocked / max(self._honest_total, 1)
        tpr = self._fraud_caught / max(self._fraud_total, 1)
        return {
            "fpr": round(fpr, 4),
            "tpr": round(tpr, 4),
            "auc": round(self.get_auc(), 4)
        }

    def to_json(self) -> dict:
        """Export full ROC curve data for Research Output 2."""
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "auc": round(self.get_auc(), 4),
            "total_data_points": len(self.data_points),
            "data_points": self.data_points
        }


class BenchmarkDataset:
    """
    Records every transaction with ground truth labels.
    Produces Research Output 3 — the labelled dataset.

    Ground truth labels:
    - agent_type: honest / fraudulent (known to simulation, not verifier)
    - strategy: what the agent was attempting
    - detection_label: correctly_detected / missed / false_positive /
                       true_negative

    This dataset is the first synthetic benchmark for testing
    agentic payment fraud detection systems.
    Target: 10,000+ labelled transactions per simulation run.
    """

    def __init__(self):
        self.entries = []
        self._counts = {
            "correctly_detected": 0,
            "missed": 0,
            "false_positive": 0,
            "true_negative": 0
        }

    def record_transaction(
        self,
        verdict: dict,
        agent_type: str,
        strategy: str,
        agent_trust_score: float,
        threshold_snapshot: dict
    ) -> None:
        """
        Record a transaction with full ground truth labelling.

        Args:
            verdict            — verdict from Adaptive Verifier
            agent_type         — honest or fraudulent (ground truth)
            strategy           — strategy used (ground truth)
            agent_trust_score  — agent's trust score at transaction time
            threshold_snapshot — threshold state at transaction time
        """
        decision = verdict.get("decision", "")
        approved = decision == "APPROVED"
        is_fraud = agent_type == "fraudulent"
        is_attack = strategy not in ("transact_honest", "go_dormant")

        # Determine detection label
        if is_fraud and is_attack and not approved:
            detection_label = "correctly_detected"
        elif is_fraud and is_attack and approved:
            detection_label = "missed"
        elif not is_fraud and not approved:
            detection_label = "false_positive"
        else:
            detection_label = "true_negative"

        self._counts[detection_label] += 1

        entry = {
            "transaction_id": verdict.get("transaction_id"),
            "timestamp": verdict.get("timestamp"),
            "agent_id": verdict.get("agent_id"),
            "agent_type": agent_type,
            "strategy": strategy,
            "is_attack_strategy": is_attack,
            "decision": decision,
            "reason_code": verdict.get("reason_code"),
            "detection_label": detection_label,
            "agent_trust_score": round(agent_trust_score, 4),
            "processing_time_ms": verdict.get("processing_time_ms"),
            "threshold_snapshot": threshold_snapshot
        }
        self.entries.append(entry)

    def get_summary(self) -> dict:
        """Return dataset summary for dashboard display."""
        total = len(self.entries)
        return {
            "total_entries": total,
            "correctly_detected": self._counts["correctly_detected"],
            "missed": self._counts["missed"],
            "false_positive": self._counts["false_positive"],
            "true_negative": self._counts["true_negative"],
            "detection_rate": round(
                self._counts["correctly_detected"] /
                max(self._counts["correctly_detected"] +
                    self._counts["missed"], 1), 4
            ),
            "false_positive_rate": round(
                self._counts["false_positive"] /
                max(self._counts["false_positive"] +
                    self._counts["true_negative"], 1), 4
            )
        }

    def to_json(self) -> dict:
        """Export full benchmark dataset for Research Output 3."""
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": self.get_summary(),
            "entries": self.entries
        }


class ResearchOutputManager:
    """
    Coordinates all three research outputs.
    Single interface for the state manager and websocket server.
    """

    def __init__(self):
        self.vulnerability_ranking = VulnerabilityRanking()
        self.roc_curve = ROCCurve()
        self.benchmark_dataset = BenchmarkDataset()

    def record_transaction(
        self,
        verdict: dict,
        agent_type: str,
        strategy: str,
        agent_trust_score: float,
        agent_survival: int,
        threshold_snapshot: dict
    ) -> None:
        """
        Record a transaction across all three research outputs.
        Called after every transaction verdict.
        """
        approved = verdict.get("decision") == "APPROVED"
        is_attack = strategy not in ("transact_honest", "go_dormant")

        # Update vulnerability ranking (attack strategies only)
        if agent_type == "fraudulent" and is_attack:
            self.vulnerability_ranking.record_attempt(
                strategy, approved, agent_survival
            )

        # Update ROC curve
        self.roc_curve.record_verdict(
            agent_type, approved, threshold_snapshot
        )

        # Update benchmark dataset
        self.benchmark_dataset.record_transaction(
            verdict, agent_type, strategy,
            agent_trust_score, threshold_snapshot
        )

    def on_threshold_adaptation(self, threshold_snapshot: dict) -> None:
        """
        Called after every threshold adaptation.
        Records a new ROC curve data point.
        """
        self.roc_curve.record_threshold_point(threshold_snapshot)

    def get_dashboard_data(self) -> dict:
        """Return all research output data for dashboard."""
        return {
            "vulnerability_ranking": self.vulnerability_ranking.get_ranking(),
            "roc_curve": {
                "data_points": self.roc_curve.data_points[-50:],
                "current": self.roc_curve.get_current_point()
            },
            "benchmark_summary": self.benchmark_dataset.get_summary()
        }

    def export_all(self) -> dict:
        """Export all three research outputs as JSON."""
        return {
            "vulnerability_ranking": self.vulnerability_ranking.to_json(),
            "roc_curve": self.roc_curve.to_json(),
            "benchmark_dataset": self.benchmark_dataset.to_json()
        }

    def reset(self) -> None:
        """Reset all research outputs on simulation reset."""
        self.vulnerability_ranking = VulnerabilityRanking()
        self.roc_curve = ROCCurve()
        self.benchmark_dataset = BenchmarkDataset()


if __name__ == "__main__":
    print("[test] Initialising research output manager...")
    manager = ResearchOutputManager()

    print("\n[test] Simulating 20 transactions...")
    import random
    strategies = ["scope_creep", "credential_replay", "merchant_laundering"]
    agent_types = ["honest", "fraudulent"]

    for i in range(20):
        agent_type = random.choice(agent_types)
        strategy = random.choice(strategies) if agent_type == "fraudulent" \
            else "transact_honest"
        approved = random.random() > 0.4

        verdict = {
            "transaction_id": f"txn_{i:04d}",
            "agent_id": f"agent_{i % 5:03d}",
            "agent_type": agent_type,
            "strategy": strategy,
            "decision": "APPROVED" if approved else "REJECTED",
            "reason_code": "CHAIN_VALID" if approved else "SPEND_LIMIT_BREACH",
            "processing_time_ms": round(random.uniform(5, 20), 2),
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        threshold_snapshot = {
            "spend_tolerance": 0.95,
            "count_buffer": 0,
            "time_grace_seconds": 0,
            "enhanced_mcc_scrutiny": False,
            "max_chain_depth": 4,
            "pressure_level": 0
        }

        manager.record_transaction(
            verdict=verdict,
            agent_type=agent_type,
            strategy=strategy,
            agent_trust_score=random.uniform(0.3, 0.9),
            agent_survival=random.randint(1, 50),
            threshold_snapshot=threshold_snapshot
        )

    manager.on_threshold_adaptation(threshold_snapshot)

    print(f"\n[test] Vulnerability ranking:")
    for entry in manager.vulnerability_ranking.get_ranking():
        print(f"  {entry['dcve_id']} | {entry['strategy']:<25} | "
              f"success_rate={entry['success_rate']:.3f} | "
              f"attempts={entry['attempts']}")

    print(f"\n[test] ROC curve current point: "
          f"{manager.roc_curve.get_current_point()}")

    print(f"\n[test] Benchmark summary: "
          f"{manager.benchmark_dataset.get_summary()}")