import random
from datetime import datetime, timezone
from typing import List, Dict, Optional
from sim.honest_agent import HonestAgent
from sim.fraudulent_agent import FraudulentAgent, STRATEGY_NAMES
from sim.colluder_network import ColluderNetworkManager
from sim.key_manager import RootAuthority


class AgentRegistry:
    """
    Manages the full population of honest and fraudulent agents.
    Central coordination point for the simulation — the chain generator,
    RL engine, and SOC pipeline all interact through this registry.

    Responsibilities:
    - Create and manage agent populations
    - Select agents for chain generation
    - Route transaction outcomes to agents and colluder networks
    - Track population-level statistics for dashboard
    - Handle mid-simulation population changes from dashboard controls
    """

    def __init__(
        self,
        n_honest: int = 50,
        n_fraudulent: int = 10,
        colluder_pct: float = 0.3,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0
    ):
        """
        Args:
            n_honest        — initial honest agent count
            n_fraudulent    — initial fraudulent agent count
            colluder_pct    — fraction of fraudulent agents that are colluders
            learning_rate   — α for all fraudulent agents
            discount_factor — γ for all fraudulent agents
            epsilon         — initial exploration rate
        """
        self.root_authority = RootAuthority()
        self.colluder_manager = ColluderNetworkManager()

        self.honest_agents: Dict[str, HonestAgent] = {}
        self.fraudulent_agents: Dict[str, FraudulentAgent] = {}

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.colluder_pct = colluder_pct

        self.created_at = datetime.now(timezone.utc).isoformat()
        self.total_transactions_routed = 0

        # Initialise populations
        self._create_honest_agents(n_honest)
        self._create_fraudulent_agents(n_fraudulent, colluder_pct)
        self._form_colluder_networks()

    # ── Population creation ─────────────────────────────────────────────

    def _create_honest_agents(self, count: int) -> None:
        """Create a population of honest agents."""
        for i in range(count):
            agent = HonestAgent(
                agent_id=f"honest_{i:04d}",
                parent_id="root_cardholder",
                chain_depth=random.randint(1, 3),
                scope={
                    "merchant_categories": random.sample(
                        ["travel", "dining", "hotels", "retail",
                         "entertainment", "transport"],
                        k=random.randint(2, 4)
                    ),
                    "spend_limit": random.choice(
                        [200.0, 300.0, 500.0, 750.0, 1000.0]
                    ),
                    "transaction_count": random.choice([20, 30, 50, 100]),
                    "validity_hours": random.choice([72, 168, 336, 720])
                }
            )
            self.honest_agents[agent.agent_id] = agent
        print(f"[agent_registry] {count} honest agents created")

    def _create_fraudulent_agents(
        self,
        count: int,
        colluder_pct: float
    ) -> None:
        """Create a population of fraudulent agents."""
        n_colluders = int(count * colluder_pct)

        for i in range(count):
            is_colluder = i < n_colluders
            agent = FraudulentAgent(
                agent_id=f"fraud_{i:04d}",
                parent_id="root_cardholder",
                chain_depth=random.randint(1, 3),
                scope={
                    "merchant_categories": random.sample(
                        ["travel", "dining", "hotels", "retail"],
                        k=random.randint(2, 3)
                    ),
                    "spend_limit": random.choice(
                        [200.0, 300.0, 500.0]
                    ),
                    "transaction_count": random.choice([20, 30, 50]),
                    "validity_hours": random.choice([72, 168, 336])
                },
                is_colluder=is_colluder,
                learning_rate=self.learning_rate,
                discount_factor=self.discount_factor,
                epsilon=self.epsilon
            )
            self.fraudulent_agents[agent.agent_id] = agent
        print(f"[agent_registry] {count} fraudulent agents created "
              f"({n_colluders} colluders)")

    def _form_colluder_networks(self) -> None:
        """Form colluder networks from colluding agents."""
        colluders = [
            a for a in self.fraudulent_agents.values()
            if a.is_colluder
        ]
        self.colluder_manager.form_networks(colluders)

    # ── Agent selection ─────────────────────────────────────────────────

    def select_agent_for_chain(self) -> Optional[object]:
        """
        Select an agent to generate the next transaction chain.
        Selection is weighted — honest agents are selected proportionally
        to their count, fraudulent agents to theirs.
        Active agents only.

        Returns:
            An HonestAgent or FraudulentAgent, or None if no active agents
        """
        active_honest = [
            a for a in self.honest_agents.values() if a.is_active
        ]
        active_fraudulent = [
            a for a in self.fraudulent_agents.values() if a.is_active
        ]

        all_active = active_honest + active_fraudulent
        if not all_active:
            return None

        return random.choice(all_active)

    def get_threshold_pressure(self) -> int:
        """
        Get current threshold pressure level for RL state construction.
        Provided by threshold manager — imported at call time to avoid
        circular imports.

        Returns:
            0 = low, 1 = medium, 2 = high
        """
        return 0  # Updated by threshold manager via set_threshold_pressure()

    def set_threshold_pressure(self, pressure: int) -> None:
        """Update threshold pressure level for all fraudulent agents."""
        self._threshold_pressure = max(0, min(2, pressure))

    # ── Outcome routing ─────────────────────────────────────────────────

    def record_honest_outcome(
        self,
        agent_id: str,
        approved: bool
    ) -> None:
        """
        Record transaction outcome for an honest agent.

        Args:
            agent_id — honest agent ID
            approved — True if approved
        """
        agent = self.honest_agents.get(agent_id)
        if agent:
            agent.record_outcome(approved)
            self.total_transactions_routed += 1

    def record_fraudulent_outcome(
        self,
        agent_id: str,
        approved: bool,
        flagged: bool,
        strategy: int,
        threshold_pressure: int = 0
    ) -> float:
        """
        Record transaction outcome for a fraudulent agent.
        Updates Q-table and triggers colluder network sharing if applicable.

        Args:
            agent_id           — fraudulent agent ID
            approved           — True if approved
            flagged            — True if SOC flagged this agent
            strategy           — strategy used
            threshold_pressure — current blue team pressure

        Returns:
            Reward value
        """
        agent = self.fraudulent_agents.get(agent_id)
        if not agent:
            return 0.0

        reward = agent.record_outcome(approved, flagged, strategy)
        agent.update_q_table(reward, threshold_pressure)
        agent.decay_epsilon()

        was_successful = approved and strategy not in (0, 5)
        self.colluder_manager.on_transaction_complete(agent, was_successful)

        if flagged:
            self.colluder_manager.on_agent_detected(agent_id)

        self.total_transactions_routed += 1
        return reward

    # ── Population management ───────────────────────────────────────────

    def update_population(
        self,
        n_honest: int,
        n_fraudulent: int,
        colluder_pct: float
    ) -> None:
        """
        Update agent populations mid-simulation from dashboard controls.
        Adds or removes agents to match target counts.
        Existing agents and their Q-tables are preserved.

        Args:
            n_honest      — target honest agent count
            n_fraudulent  — target fraudulent agent count
            colluder_pct  — target colluder fraction
        """
        current_honest = len(self.honest_agents)
        current_fraudulent = len(self.fraudulent_agents)

        # Adjust honest population
        if n_honest > current_honest:
            self._create_honest_agents(n_honest - current_honest)
        elif n_honest < current_honest:
            to_remove = current_honest - n_honest
            removable = [
                aid for aid, a in self.honest_agents.items()
                if a.is_active
            ][:to_remove]
            for aid in removable:
                del self.honest_agents[aid]

        # Adjust fraudulent population
        if n_fraudulent > current_fraudulent:
            self._create_fraudulent_agents(
                n_fraudulent - current_fraudulent, colluder_pct
            )
            self._form_colluder_networks()
        elif n_fraudulent < current_fraudulent:
            to_remove = current_fraudulent - n_fraudulent
            removable = [
                aid for aid, a in self.fraudulent_agents.items()
                if a.is_active
            ][:to_remove]
            for aid in removable:
                del self.fraudulent_agents[aid]

        self.colluder_pct = colluder_pct
        print(f"[agent_registry] Population updated — "
              f"{len(self.honest_agents)} honest, "
              f"{len(self.fraudulent_agents)} fraudulent")

    def update_rl_params(
        self,
        learning_rate: float = None,
        discount_factor: float = None,
        epsilon_decay: float = None
    ) -> None:
        """
        Update RL parameters for all fraudulent agents mid-simulation.
        Called when dashboard sliders change.

        Args:
            learning_rate   — new α value
            discount_factor — new γ value
            epsilon_decay   — new decay rate
        """
        for agent in self.fraudulent_agents.values():
            if learning_rate is not None:
                agent.alpha = learning_rate
            if discount_factor is not None:
                agent.gamma = discount_factor

        if learning_rate is not None:
            self.learning_rate = learning_rate
        if discount_factor is not None:
            self.discount_factor = discount_factor

        print(f"[agent_registry] RL params updated — "
              f"α={self.learning_rate}, γ={self.discount_factor}")

    # ── Statistics ──────────────────────────────────────────────────────

    def get_strategy_distribution(self) -> Dict[str, int]:
        """
        Return count of fraudulent agents by dominant strategy.
        Used for Chart 1 — strategy distribution over time.
        """
        distribution = {name: 0 for name in STRATEGY_NAMES.values()}
        for agent in self.fraudulent_agents.values():
            if agent.is_active:
                dominant = agent.get_dominant_strategy()
                if dominant in distribution:
                    distribution[dominant] += 1
        return distribution

    def get_population_stats(self) -> dict:
        """Return population statistics for dashboard KPI bar."""
        active_honest = sum(
            1 for a in self.honest_agents.values() if a.is_active
        )
        active_fraudulent = sum(
            1 for a in self.fraudulent_agents.values() if a.is_active
        )
        detected = sum(
            1 for a in self.fraudulent_agents.values()
            if not a.is_active
        )
        mean_trust_honest = (
            sum(a.trust_score for a in self.honest_agents.values()) /
            max(len(self.honest_agents), 1)
        )
        mean_trust_fraudulent = (
            sum(
                a.trust_score for a in self.fraudulent_agents.values()
                if a.is_active
            ) /
            max(active_fraudulent, 1)
        )
        mean_epsilon = (
            sum(
                a.epsilon for a in self.fraudulent_agents.values()
                if a.is_active
            ) /
            max(active_fraudulent, 1)
        )

        return {
            "active_honest": active_honest,
            "active_fraudulent": active_fraudulent,
            "detected_fraudulent": detected,
            "total_honest": len(self.honest_agents),
            "total_fraudulent": len(self.fraudulent_agents),
            "mean_trust_honest": round(mean_trust_honest, 4),
            "mean_trust_fraudulent": round(mean_trust_fraudulent, 4),
            "mean_epsilon": round(mean_epsilon, 4),
            "colluder_networks": self.colluder_manager.get_stats(),
            "strategy_distribution": self.get_strategy_distribution(),
            "total_transactions_routed": self.total_transactions_routed
        }


if __name__ == "__main__":
    print("[test] Initialising agent registry...")
    registry = AgentRegistry(
        n_honest=10,
        n_fraudulent=5,
        colluder_pct=0.4
    )

    print(f"\n[test] Population stats:")
    stats = registry.get_population_stats()
    print(f"  Active honest      : {stats['active_honest']}")
    print(f"  Active fraudulent  : {stats['active_fraudulent']}")
    print(f"  Colluder networks  : {stats['colluder_networks']}")

    print(f"\n[test] Selecting agents for chains...")
    for i in range(5):
        agent = registry.select_agent_for_chain()
        print(f"  Selected: {agent.agent_id} ({type(agent).__name__})")

    print(f"\n[test] Recording outcomes...")
    registry.record_honest_outcome("honest_0000", approved=True)
    registry.record_fraudulent_outcome(
        "fraud_0000",
        approved=True,
        flagged=False,
        strategy=1,
        threshold_pressure=0
    )

    print(f"\n[test] Strategy distribution:")
    dist = registry.get_strategy_distribution()
    for strategy, count in dist.items():
        if count > 0:
            print(f"  {strategy}: {count}")