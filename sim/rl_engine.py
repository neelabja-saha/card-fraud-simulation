import threading
from datetime import datetime, timezone
from collections import deque
from sim.agent_registry import AgentRegistry
from sim.adaptive_verifier import VERDICT_APPROVED, VERDICT_REJECTED
from sim.fraudulent_agent import (
    STRATEGY_NAMES, STRATEGY_TRANSACT_HONEST, STRATEGY_GO_DORMANT
)


class RLEngine:
    """
    Coordinates the RL learning loop for all fraudulent agents.

    Responsibilities:
    - Receives verdicts from the Adaptive Verifier
    - Routes rewards to the correct fraudulent agent
    - Triggers Q-table updates via agent_registry
    - Tracks population-level learning statistics
    - Determines when an agent should be flagged (detected)
    - Feeds strategy distribution data to state manager

    The RLEngine does not implement the Q-learning algorithm itself —
    that lives in FraudulentAgent. The RLEngine coordinates the flow
    of information between the Verifier, the Registry, and the agents.

    Detection logic:
    An agent is flagged when it accumulates enough evidence of
    fraudulent behaviour. Detection is probabilistic — the SOC
    pipeline flags agents based on pattern analysis, not on
    individual transaction inspection. This models real-world
    fraud detection where a single suspicious transaction rarely
    triggers immediate action but a pattern does.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        detection_threshold: int = 3,
        detection_window: int = 10
    ):
        """
        Args:
            registry            — agent registry
            detection_threshold — consecutive rejections before flagging
            detection_window    — rolling window for detection logic
        """
        self.registry = registry
        self.detection_threshold = detection_threshold
        self.detection_window = detection_window
        self._lock = threading.Lock()

        # Per-agent rejection tracking for detection
        self._agent_rejection_windows: dict[str, deque] = {}

        # Population-level statistics
        self.total_rewards_issued = 0
        self.total_detections = 0
        self.generation = 0

        # Strategy distribution history for Chart 1
        self.strategy_history = []
        self.history_max_length = 500

    # ── Verdict processing ──────────────────────────────────────────────

    def process_verdict(
        self,
        verdict: dict,
        threshold_pressure: int = 0
    ) -> dict:
        """
        Process a verdict from the Adaptive Verifier.
        Route reward to the agent, update Q-table, check for detection.

        Only fraudulent agents go through the RL loop.
        Honest agent verdicts are recorded in the registry but
        do not trigger Q-table updates or detection checks.

        Args:
            verdict            — verdict dict from AdaptiveVerifier.verify()
            threshold_pressure — current blue team pressure level

        Returns:
            Processing result dict with reward and detection status
        """
        agent_id = verdict.get("agent_id", "")
        agent_type = verdict.get("agent_type", "")
        decision = verdict.get("decision", "")
        reason_code = verdict.get("reason_code", "")
        strategy = verdict.get("strategy", "transact_honest")

        # Route honest agent outcomes
        if agent_type == "honest":
            approved = decision == VERDICT_APPROVED
            self.registry.record_honest_outcome(agent_id, approved)
            return {
                "agent_id": agent_id,
                "agent_type": "honest",
                "reward": None,
                "flagged": False,
                "detection": False
            }

        # Route fraudulent agent outcomes through RL loop
        strategy_int = self._strategy_name_to_int(strategy)
        approved = decision == VERDICT_APPROVED
        flagged = self._check_detection(agent_id, approved, strategy_int)

        reward = self.registry.record_fraudulent_outcome(
            agent_id=agent_id,
            approved=approved,
            flagged=flagged,
            strategy=strategy_int,
            threshold_pressure=threshold_pressure
        )

        with self._lock:
            self.total_rewards_issued += 1
            if flagged:
                self.total_detections += 1

        return {
            "agent_id": agent_id,
            "agent_type": "fraudulent",
            "strategy": strategy,
            "decision": decision,
            "reason_code": reason_code,
            "reward": reward,
            "flagged": flagged,
            "detection": flagged
        }

    def _check_detection(
        self,
        agent_id: str,
        approved: bool,
        strategy_int: int
    ) -> bool:
        """
        Determine whether a fraudulent agent should be flagged.

        Detection logic:
        - Track rejections in a rolling window per agent
        - If rejections exceed detection_threshold in the window,
          flag the agent
        - Honest transactions (strategy=0) don't contribute to
          rejection window — only attack strategies trigger detection

        This models real SOC behaviour — a pattern of rejections
        triggers investigation and flagging, not a single rejection.

        Args:
            agent_id    — agent being checked
            approved    — whether transaction was approved
            strategy_int — strategy used (0=honest, 5=dormant, etc.)

        Returns:
            True if agent should be flagged and deactivated
        """
        # Honest strategy transactions don't trigger detection
        if strategy_int in (STRATEGY_TRANSACT_HONEST, STRATEGY_GO_DORMANT):
            return False

        with self._lock:
            if agent_id not in self._agent_rejection_windows:
                self._agent_rejection_windows[agent_id] = deque(
                    maxlen=self.detection_window
                )

            window = self._agent_rejection_windows[agent_id]
            window.append(0 if approved else 1)

            rejection_count = sum(window)
            if rejection_count >= self.detection_threshold:
                # Clear window — agent is flagged and will be deactivated
                del self._agent_rejection_windows[agent_id]
                return True

        return False

    # ── Generation tracking ─────────────────────────────────────────────

    def record_generation(self) -> None:
        """
        Record current strategy distribution as a generation snapshot.
        Called periodically to build Chart 1 data.
        A generation is a snapshot in simulation time, not a fixed
        number of transactions.
        """
        distribution = self.registry.get_strategy_distribution()
        timestamp = datetime.now(timezone.utc).isoformat()

        with self._lock:
            self.strategy_history.append({
                "generation": self.generation,
                "timestamp": timestamp,
                "distribution": distribution
            })

            if len(self.strategy_history) > self.history_max_length:
                self.strategy_history.pop(0)

            self.generation += 1

    def get_strategy_history(self) -> list:
        """Return strategy distribution history for Chart 1."""
        with self._lock:
            return self.strategy_history.copy()

    # ── Parameter updates ───────────────────────────────────────────────

    def update_detection_params(
        self,
        threshold: int = None,
        window: int = None
    ) -> None:
        """
        Update detection parameters mid-simulation.

        Args:
            threshold — new rejection count threshold for detection
            window    — new rolling window size
        """
        with self._lock:
            if threshold is not None:
                self.detection_threshold = max(1, min(10, threshold))
            if window is not None:
                self.detection_window = max(3, min(20, window))
                # Resize existing windows
                for agent_id in list(self._agent_rejection_windows.keys()):
                    old = list(self._agent_rejection_windows[agent_id])
                    self._agent_rejection_windows[agent_id] = deque(
                        old[-self.detection_window:],
                        maxlen=self.detection_window
                    )

    def update_rl_params(
        self,
        learning_rate: float = None,
        discount_factor: float = None,
        epsilon_decay: float = None
    ) -> None:
        """
        Update RL parameters for all fraudulent agents.
        Delegates to agent registry.

        Args:
            learning_rate   — new α
            discount_factor — new γ
            epsilon_decay   — new decay rate (applied on next transaction)
        """
        self.registry.update_rl_params(learning_rate, discount_factor)

    def reset(self) -> None:
        """Reset RL engine state — called on simulation reset."""
        with self._lock:
            self._agent_rejection_windows.clear()
            self.total_rewards_issued = 0
            self.total_detections = 0
            self.generation = 0
            self.strategy_history.clear()

    # ── Statistics ──────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Return RL engine statistics for state manager."""
        population = self.registry.get_population_stats()
        return {
            "total_rewards_issued": self.total_rewards_issued,
            "total_detections": self.total_detections,
            "generation": self.generation,
            "detection_threshold": self.detection_threshold,
            "detection_window": self.detection_window,
            "active_fraudulent": population["active_fraudulent"],
            "detected_fraudulent": population["detected_fraudulent"],
            "mean_epsilon": population["mean_epsilon"],
            "mean_trust_fraudulent": population["mean_trust_fraudulent"],
            "strategy_distribution": population["strategy_distribution"],
            "colluder_networks": population["colluder_networks"]
        }

    # ── Helpers ─────────────────────────────────────────────────────────

    def _strategy_name_to_int(self, strategy_name: str) -> int:
        """Convert strategy name string to integer index."""
        for idx, name in STRATEGY_NAMES.items():
            if name == strategy_name:
                return idx
        return STRATEGY_TRANSACT_HONEST


if __name__ == "__main__":
    from sim.key_manager import RootAuthority
    from sim.credential_issuer import PerAgentCredentialIssuer
    from sim.adaptive_verifier import AdaptiveVerifier
    from sim.agent_registry import AgentRegistry

    print("[test] Initialising components...")
    root = RootAuthority()
    issuer = PerAgentCredentialIssuer(root)
    verifier = AdaptiveVerifier(root, issuer)
    registry = AgentRegistry(n_honest=5, n_fraudulent=5, colluder_pct=0.4)
    engine = RLEngine(registry, detection_threshold=3, detection_window=10)

    print("\n[test] Simulating 5 rejected fraudulent transactions...")
    for i in range(5):
        verdict = {
            "agent_id": "fraud_0000",
            "agent_type": "fraudulent",
            "strategy": "scope_creep",
            "decision": "REJECTED",
            "reason_code": "SPEND_LIMIT_BREACH"
        }
        result = engine.process_verdict(verdict, threshold_pressure=1)
        print(f"  Transaction {i+1}: "
              f"reward={result['reward']:.1f} "
              f"flagged={result['flagged']}")

    print(f"\n[test] Total detections: {engine.total_detections}")

    print("\n[test] Recording 3 generations...")
    for _ in range(3):
        engine.record_generation()

    history = engine.get_strategy_history()
    print(f"  Generations recorded: {len(history)}")
    if history:
        print(f"  Latest distribution: "
              f"{history[-1]['distribution']}")

    print(f"\n[test] RL engine stats: {engine.get_stats()}")