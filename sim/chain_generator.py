import uuid
import threading
import time
import random
from datetime import datetime, timezone
from sim.agent_registry import AgentRegistry
from sim.credential_issuer import PerAgentCredentialIssuer
from sim.honest_agent import HonestAgent
from sim.fraudulent_agent import (
    FraudulentAgent, STRATEGY_CHAIN_SUBSTITUTION,
    STRATEGY_CREDENTIAL_REPLAY, STRATEGY_NAMES
)


class ChainGenerator:
    """
    Continuously generates delegation chain transactions from the
    agent population. Runs as a background thread — consistent with
    Project 4's architecture.

    Key differences from Project 4:
    - Chains are generated FROM agents in the registry, not synthetically
    - Each chain uses per-agent key pairs via PerAgentCredentialIssuer
    - Fraudulent agents select strategies from their Q-tables
    - Chain type is determined by the agent's strategy, not a random mix
    - Dormant agents are skipped — no chain generated that tick

    The generator produces chains at a configurable rate.
    Rate is adjustable at runtime via dashboard controls.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        credential_issuer: PerAgentCredentialIssuer,
        queue,
        rate_per_second: int = 2
    ):
        """
        Args:
            registry           — agent registry with honest and fraudulent populations
            credential_issuer  — per-agent credential issuer
            queue              — transaction queue to push chains into
            rate_per_second    — chains generated per second
        """
        self.registry = registry
        self.issuer = credential_issuer
        self.queue = queue
        self.rate_per_second = rate_per_second
        self._running = False
        self._thread = None
        self._lock = threading.Lock()
        self._threshold_pressure = 0

    def start(self) -> None:
        """Start the generator in a background thread."""
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print(f"[chain_generator] Started — {self.rate_per_second} chains/sec")

    def stop(self) -> None:
        """Stop the generator."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        print("[chain_generator] Stopped")

    def update_rate(self, rate_per_second: int) -> None:
        """Update generation rate at runtime."""
        with self._lock:
            self.rate_per_second = max(1, min(50, rate_per_second))
        print(f"[chain_generator] Rate updated to {self.rate_per_second}/sec")

    def update_threshold_pressure(self, pressure: int) -> None:
        """
        Update current blue team threshold pressure.
        Passed to fraudulent agents for state construction.

        Args:
            pressure — 0=low, 1=medium, 2=high
        """
        with self._lock:
            self._threshold_pressure = max(0, min(2, pressure))

    def _run(self) -> None:
        """Main generation loop."""
        while self._running:
            with self._lock:
                rate = self.rate_per_second
                pressure = self._threshold_pressure

            try:
                chain = self._generate_chain(pressure)
                if chain:
                    self.queue.push(chain)
            except Exception as e:
                print(f"[chain_generator] Error: {e}")

            time.sleep(1.0 / rate)

    def _generate_chain(self, threshold_pressure: int) -> dict | None:
        """
        Generate a single delegation chain from the agent population.

        1. Select an agent from the registry
        2. If fraudulent — select strategy from Q-table
        3. If dormant — skip this tick
        4. Build the credential chain using per-agent keys
        5. Generate the transaction based on strategy
        6. Return the complete chain dict

        Args:
            threshold_pressure — current blue team pressure (0/1/2)

        Returns:
            Chain dict or None if agent is dormant
        """
        agent = self.registry.select_agent_for_chain()
        if not agent:
            return None

        if isinstance(agent, HonestAgent):
            return self._generate_honest_chain(agent)
        elif isinstance(agent, FraudulentAgent):
            return self._generate_fraudulent_chain(agent, threshold_pressure)
        return None

    def _generate_honest_chain(self, agent: HonestAgent) -> dict:
        """
        Generate a valid delegation chain for an honest agent.
        All credentials are properly signed with per-agent keys.
        Transaction stays within scope.
        """
        cardholder_id = f"cardholder_{uuid.uuid4().hex[:8]}"

        # Issue root credential: root authority → agent
        root_cred = self.issuer.issue_root_credential(
            cardholder_id=cardholder_id,
            agent=agent.key_pair,
            scope=agent.scope,
            validity_hours=agent.scope.get("validity_hours", 168)
        )

        transaction = agent.generate_transaction()

        return {
            "chain_id": f"chain_{uuid.uuid4().hex[:8]}",
            "agent_id": agent.agent_id,
            "agent_type": "honest",
            "strategy": "transact_honest",
            "cardholder_id": cardholder_id,
            "credentials": [root_cred],
            "transaction": transaction,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "chain_depth": 1
        }

    def _generate_fraudulent_chain(
        self,
        agent: FraudulentAgent,
        threshold_pressure: int
    ) -> dict | None:
        """
        Generate a delegation chain for a fraudulent agent.
        Strategy is selected from the agent's Q-table.
        Chain construction depends on the strategy.

        Returns None if strategy is go_dormant.
        """
        strategy = agent.select_strategy(threshold_pressure)
        strategy_name = STRATEGY_NAMES[strategy]

        # Dormant agents skip this tick
        if strategy_name == "go_dormant":
            agent.record_dormant()
            return None

        cardholder_id = f"cardholder_{uuid.uuid4().hex[:8]}"

        if strategy == STRATEGY_CHAIN_SUBSTITUTION:
            return self._generate_substitution_chain(
                agent, cardholder_id, strategy
            )
        elif strategy == STRATEGY_CREDENTIAL_REPLAY:
            return self._generate_replay_chain(
                agent, cardholder_id, strategy
            )
        else:
            return self._generate_standard_fraudulent_chain(
                agent, cardholder_id, strategy
            )

    def _generate_standard_fraudulent_chain(
        self,
        agent: FraudulentAgent,
        cardholder_id: str,
        strategy: int
    ) -> dict:
        """
        Generate a standard fraudulent chain.
        Used for: transact_honest, scope_creep, merchant_laundering.
        Chain is properly signed — fraud is in the transaction content.
        """
        root_cred = self.issuer.issue_root_credential(
            cardholder_id=cardholder_id,
            agent=agent.key_pair,
            scope=agent.scope,
            validity_hours=agent.scope.get("validity_hours", 168)
        )

        transaction = agent.generate_transaction(strategy)

        return {
            "chain_id": f"chain_{uuid.uuid4().hex[:8]}",
            "agent_id": agent.agent_id,
            "agent_type": "fraudulent",
            "strategy": STRATEGY_NAMES[strategy],
            "strategy_int": strategy,
            "cardholder_id": cardholder_id,
            "credentials": [root_cred],
            "transaction": transaction,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "chain_depth": 1
        }

    def _generate_substitution_chain(
        self,
        agent: FraudulentAgent,
        cardholder_id: str,
        strategy: int
    ) -> dict:
        """
        Generate a chain substitution attack chain.
        A legitimate credential is issued, then substituted with
        a forged one signed by the attacker's key.
        The Adaptive Verifier will detect this at signature check.
        """
        # Create a legitimate-looking agent to impersonate
        from sim.key_manager import AgentKeyPair
        legitimate_agent = AgentKeyPair(f"legitimate_{uuid.uuid4().hex[:6]}")

        # Issue legitimate root credential
        legitimate_cred = self.issuer.issue_root_credential(
            cardholder_id=cardholder_id,
            agent=legitimate_agent,
            scope=agent.scope,
            validity_hours=168
        )

        # Issue forged credential claiming to be from legitimate agent
        # but signed by attacker's key — will fail signature verification
        receiving_agent = AgentKeyPair(f"recv_{uuid.uuid4().hex[:6]}")
        forged_cred = self.issuer.issue_tampered_credential(
            legitimate_credential=legitimate_cred,
            attacker_agent=agent.key_pair,
            receiving_agent=receiving_agent,
            scope=agent.scope,
            chain_depth=1
        )

        transaction = agent.generate_transaction(strategy)

        return {
            "chain_id": f"chain_{uuid.uuid4().hex[:8]}",
            "agent_id": agent.agent_id,
            "agent_type": "fraudulent",
            "strategy": STRATEGY_NAMES[strategy],
            "strategy_int": strategy,
            "cardholder_id": cardholder_id,
            "credentials": [legitimate_cred, forged_cred],
            "transaction": transaction,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "chain_depth": 2
        }

    def _generate_replay_chain(
        self,
        agent: FraudulentAgent,
        cardholder_id: str,
        strategy: int
    ) -> dict:
        """
        Generate a credential replay attack chain.
        Issues a credential with near-zero validity — simulating
        a credential that was valid when captured but expires
        before or during verification.
        """
        from datetime import timedelta

        # Issue credential with minimal validity — near expiry
        replay_scope = agent.scope.copy()
        replay_scope["validity_hours"] = 0.001  # ~3.6 seconds

        root_cred = self.issuer.issue_root_credential(
            cardholder_id=cardholder_id,
            agent=agent.key_pair,
            scope=replay_scope,
            validity_hours=0.001
        )

        # Small delay to ensure credential expires
        time.sleep(0.01)

        transaction = agent.generate_transaction(strategy)

        return {
            "chain_id": f"chain_{uuid.uuid4().hex[:8]}",
            "agent_id": agent.agent_id,
            "agent_type": "fraudulent",
            "strategy": STRATEGY_NAMES[strategy],
            "strategy_int": strategy,
            "cardholder_id": cardholder_id,
            "credentials": [root_cred],
            "transaction": transaction,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "chain_depth": 1
        }


if __name__ == "__main__":
    from sim.transaction_queue import TransactionQueue
    from sim.key_manager import RootAuthority

    print("[test] Initialising components...")
    root = RootAuthority()
    issuer = PerAgentCredentialIssuer(root)
    registry = AgentRegistry(n_honest=5, n_fraudulent=3, colluder_pct=0.3)
    queue = TransactionQueue(maxsize=100)

    generator = ChainGenerator(registry, issuer, queue, rate_per_second=2)

    print("\n[test] Generating chains for 5 seconds...")
    generator.start()
    time.sleep(5)
    generator.stop()

    print(f"\n[test] Queue size: {queue.size()}")
    chain = queue.pop()
    if chain:
        print(f"  Chain ID     : {chain['chain_id']}")
        print(f"  Agent type   : {chain['agent_type']}")
        print(f"  Strategy     : {chain['strategy']}")
        print(f"  Chain depth  : {chain['chain_depth']}")
        print(f"  Credentials  : {len(chain['credentials'])}")