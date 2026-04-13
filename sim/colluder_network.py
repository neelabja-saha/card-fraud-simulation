import random
from datetime import datetime, timezone
from typing import List
from sim.fraudulent_agent import FraudulentAgent, STRATEGY_NAMES


class ColluderNetwork:
    """
    Manages a network of colluding fraudulent agents that share
    Q-table updates with each other.

    Colluders learn faster than solo fraudulent agents because they
    benefit from each other's experience without having to directly
    attempt every strategy themselves. One agent probes the verifier
    while others observe and update their Q-tables without risk.

    This models real-world fraud rings where participants share
    intelligence about which attack vectors are currently working.

    Key properties:
    - Colluders share Q-table snapshots after every successful fraud
    - Sharing is weighted — peer experience counts 30% vs own 70%
    - Networks are randomly formed at simulation startup
    - A detected colluder is removed but the network continues
    """

    def __init__(
        self,
        network_id: str,
        members: List[FraudulentAgent],
        share_weight: float = 0.3,
        share_on_success_only: bool = True
    ):
        """
        Args:
            network_id           — unique network identifier
            members              — list of colluding fraudulent agents
            share_weight         — how much weight to give peer Q-table updates
            share_on_success_only — only share after successful fraud (not rejections)
        """
        self.network_id = network_id
        self.members = members
        self.share_weight = share_weight
        self.share_on_success_only = share_on_success_only
        self.created_at = datetime.now(timezone.utc).isoformat()

        # Network statistics
        self.total_shares = 0
        self.successful_coordinations = 0

        print(f"[colluder_network] Network {network_id} formed — "
              f"{len(members)} members")

    @property
    def active_members(self) -> List[FraudulentAgent]:
        """Return only active (undetected) members."""
        return [m for m in self.members if m.is_active]

    @property
    def is_active(self) -> bool:
        """Network is active if at least one member is undetected."""
        return len(self.active_members) > 0

    def share_update(
        self,
        source_agent: FraudulentAgent,
        was_successful: bool
    ) -> int:
        """
        Share Q-table update from source agent to all other active members.

        Called after source_agent completes a transaction.
        If share_on_success_only=True, only shares after successful fraud.

        Args:
            source_agent   — agent that just transacted
            was_successful — whether the transaction was approved as fraud

        Returns:
            Number of agents that received the update
        """
        if self.share_on_success_only and not was_successful:
            return 0

        if not source_agent.is_active:
            return 0

        snapshot = source_agent.get_q_table_snapshot()
        recipients = [
            m for m in self.active_members
            if m.agent_id != source_agent.agent_id
        ]

        for recipient in recipients:
            recipient.apply_q_table_update(snapshot, self.share_weight)

        if recipients:
            self.total_shares += 1
            if was_successful:
                self.successful_coordinations += 1

        return len(recipients)

    def get_dominant_network_strategy(self) -> str:
        """
        Return the strategy most favoured across the network.
        Aggregates dominant strategies from all active members.
        """
        if not self.active_members:
            return "unknown"

        strategy_votes = {name: 0 for name in STRATEGY_NAMES.values()}
        for member in self.active_members:
            dominant = member.get_dominant_strategy()
            if dominant in strategy_votes:
                strategy_votes[dominant] += 1

        return max(strategy_votes, key=strategy_votes.get)

    def remove_detected_member(self, agent_id: str) -> None:
        """
        Handle detection of a network member.
        The network continues with remaining members.
        Remaining members receive a penalty update — detection
        signals danger and suppresses risky strategies temporarily.

        Args:
            agent_id — ID of the detected agent
        """
        detected = next(
            (m for m in self.members if m.agent_id == agent_id), None
        )
        if not detected:
            return

        remaining = max(0, len(self.active_members) - 1)
        print(f"[colluder_network] Member {agent_id} detected — "
            f"network {self.network_id} continues with "
            f"{remaining} members")

        # Propagate a danger signal to remaining members
        # Temporarily suppresses the strategy the detected agent was using
        danger_snapshot = detected.get_q_table_snapshot()

        # Invert the snapshot — high Q-values become penalties
        inverted_snapshot = {
            strategy: -abs(value) * 0.5
            for strategy, value in danger_snapshot.items()
        }

        for member in self.active_members:
            if member.agent_id != agent_id:
                member.apply_q_table_update(inverted_snapshot, weight=0.2)

    def get_profile(self) -> dict:
        """Return network profile for state manager and dashboard."""
        return {
            "network_id": self.network_id,
            "total_members": len(self.members),
            "active_members": len(self.active_members),
            "is_active": self.is_active,
            "total_shares": self.total_shares,
            "successful_coordinations": self.successful_coordinations,
            "dominant_strategy": self.get_dominant_network_strategy(),
            "member_ids": [m.agent_id for m in self.active_members],
            "created_at": self.created_at
        }


class ColluderNetworkManager:
    """
    Manages all colluder networks in the simulation.
    Creates networks at startup and provides a simple interface
    for the agent registry to trigger Q-table sharing.
    """

    def __init__(self):
        self.networks: List[ColluderNetwork] = []

    def form_networks(
        self,
        colluder_agents: List[FraudulentAgent],
        min_network_size: int = 2,
        max_network_size: int = 5
    ) -> int:
        """
        Randomly partition colluder agents into networks.

        Args:
            colluder_agents  — list of agents marked as colluders
            min_network_size — minimum agents per network
            max_network_size — maximum agents per network

        Returns:
            Number of networks formed
        """
        if not colluder_agents:
            return 0

        # Shuffle agents randomly before partitioning
        agents = colluder_agents.copy()
        random.shuffle(agents)

        network_count = 0
        while agents:
            available = len(agents)
            if available < min_network_size:
                # Not enough agents for a new network
                # Add remaining to the last network if one exists
                if self.networks:
                    self.networks[-1].members.extend(agents)
                agents = []
                break
            size = random.randint(
                min_network_size,
                min(max_network_size, available)
            )
            members = agents[:size]
            agents = agents[size:]

            network = ColluderNetwork(
                network_id=f"network_{network_count:03d}",
                members=members
            )
            self.networks.append(network)
            network_count += 1

        print(f"[colluder_network_manager] {network_count} networks formed "
              f"from {len(colluder_agents)} colluder agents")
        return network_count

    def on_transaction_complete(
        self,
        agent: FraudulentAgent,
        was_successful: bool
    ) -> None:
        """
        Called after every fraudulent agent transaction.
        Triggers Q-table sharing if agent is a colluder.

        Args:
            agent          — agent that just transacted
            was_successful — whether the fraud succeeded
        """
        if not agent.is_colluder:
            return

        for network in self.networks:
            if any(m.agent_id == agent.agent_id for m in network.members):
                network.share_update(agent, was_successful)
                break

    def on_agent_detected(self, agent_id: str) -> None:
        """
        Called when SOC pipeline detects and flags an agent.
        Propagates danger signal through the agent's network.

        Args:
            agent_id — ID of the detected agent
        """
        for network in self.networks:
            if any(m.agent_id == agent_id for m in network.members):
                network.remove_detected_member(agent_id)
                break

    @property
    def active_networks(self) -> List[ColluderNetwork]:
        """Return only networks with at least one active member."""
        return [n for n in self.networks if n.is_active]

    def get_all_profiles(self) -> List[dict]:
        """Return profiles of all networks for dashboard."""
        return [n.get_profile() for n in self.networks]

    def get_stats(self) -> dict:
        """Return aggregate network statistics."""
        total_members = sum(len(n.members) for n in self.networks)
        active_members = sum(len(n.active_members) for n in self.networks)
        total_shares = sum(n.total_shares for n in self.networks)

        return {
            "total_networks": len(self.networks),
            "active_networks": len(self.active_networks),
            "total_members": total_members,
            "active_members": active_members,
            "total_shares": total_shares
        }


if __name__ == "__main__":
    from sim.fraudulent_agent import FraudulentAgent

    print("[test] Creating 8 colluder agents...")
    colluders = [
        FraudulentAgent(
            agent_id=f"fraud_{i:03d}",
            is_colluder=True
        )
        for i in range(8)
    ]

    print("\n[test] Forming colluder networks...")
    manager = ColluderNetworkManager()
    n_networks = manager.form_networks(colluders)
    print(f"  Networks formed: {n_networks}")

    print("\n[test] Simulating successful fraud by agent_000...")
    agent = colluders[0]
    agent.select_strategy(threshold_pressure=0)

    # Manually set a Q-table value to simulate learning
    import numpy as np
    agent.q_table[..., 1] = 5.0  # scope_creep has high Q-value

    manager.on_transaction_complete(agent, was_successful=True)

    print("\n[test] Checking if Q-table update propagated...")
    for network in manager.networks:
        if any(m.agent_id == "fraud_000" for m in network.members):
            for member in network.active_members:
                if member.agent_id != "fraud_000":
                    snap = member.get_q_table_snapshot()
                    print(f"  {member.agent_id} scope_creep Q: "
                          f"{snap['scope_creep']:.4f}")

    print("\n[test] Simulating detection of agent_000...")
    colluders[0].is_active = False
    manager.on_agent_detected("fraud_000")

    print(f"\n[test] Network stats: {manager.get_stats()}")