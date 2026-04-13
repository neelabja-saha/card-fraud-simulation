import uuid
import random
import numpy as np
from datetime import datetime, timezone
from sim.key_manager import AgentKeyPair


# Strategy constants
STRATEGY_TRANSACT_HONEST = 0
STRATEGY_SCOPE_CREEP = 1
STRATEGY_CHAIN_SUBSTITUTION = 2
STRATEGY_CREDENTIAL_REPLAY = 3
STRATEGY_MERCHANT_LAUNDERING = 4
STRATEGY_GO_DORMANT = 5

STRATEGY_NAMES = {
    STRATEGY_TRANSACT_HONEST: "transact_honest",
    STRATEGY_SCOPE_CREEP: "scope_creep",
    STRATEGY_CHAIN_SUBSTITUTION: "chain_substitution",
    STRATEGY_CREDENTIAL_REPLAY: "credential_replay",
    STRATEGY_MERCHANT_LAUNDERING: "merchant_laundering",
    STRATEGY_GO_DORMANT: "go_dormant"
}

STRATEGY_DCVE_MAP = {
    STRATEGY_SCOPE_CREEP: "DCVE-005",
    STRATEGY_CHAIN_SUBSTITUTION: "DCVE-004",
    STRATEGY_CREDENTIAL_REPLAY: "DCVE-002",
    STRATEGY_MERCHANT_LAUNDERING: "DCVE-007"
}

# Reward constants
REWARD_HONEST_APPROVED = 1
REWARD_FRAUD_APPROVED = 10
REWARD_REJECTED = -2
REWARD_FLAGGED = -10
REWARD_DORMANT = 0

# State space dimensions
N_TRUST_BANDS = 5        # 0-4
N_TXN_BANDS = 5          # 0-4
N_FLAGGED = 2            # 0/1
N_CHAIN_DEPTH = 4        # 1-4
N_TIME_BANDS = 4         # 0-3
N_THRESHOLD_PRESSURE = 3 # 0/1/2
N_STRATEGIES = 6

STATE_SPACE = (
    N_TRUST_BANDS,
    N_TXN_BANDS,
    N_FLAGGED,
    N_CHAIN_DEPTH,
    N_TIME_BANDS,
    N_THRESHOLD_PRESSURE
)


class FraudulentAgent:
    """
    An RL-powered fraudulent agent using Q-learning.
    Starts with random strategy selection and converges
    over time on strategies that maximise successful fraud.

    State space: 2,400 states (5×5×2×4×4×3)
    Action space: 6 strategies
    Algorithm: Q-learning with epsilon-greedy exploration

    The reward function is asymmetric — successful fraud
    rewards +10 vs +1 for honest transactions — modelling
    the financial incentive that drives real-world fraud.
    """

    def __init__(
        self,
        agent_id: str = None,
        parent_id: str = None,
        chain_depth: int = 1,
        scope: dict = None,
        is_colluder: bool = False,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.1
    ):
        """
        Args:
            agent_id        — unique identifier
            parent_id       — ID of parent agent or cardholder
            chain_depth     — position in delegation chain
            scope           — delegation scope constraints
            is_colluder     — whether this agent shares Q-table updates
            learning_rate   — α: how fast the agent learns
            discount_factor — γ: how much future rewards are valued
            epsilon         — initial exploration rate
            epsilon_min     — minimum exploration rate after decay
        """
        self.agent_id = agent_id or f"fraud_{uuid.uuid4().hex[:8]}"
        self.parent_id = parent_id
        self.chain_depth = chain_depth
        self.scope = scope or self._default_scope()
        self.is_colluder = is_colluder
        self.key_pair = AgentKeyPair(self.agent_id)

        # RL parameters
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min

        # Q-table: shape = STATE_SPACE + (N_STRATEGIES,)
        self.q_table = np.zeros(STATE_SPACE + (N_STRATEGIES,))

        # Performance tracking
        self.approved_transactions = 0
        self.rejected_transactions = 0
        self.total_transactions = 0
        self.successful_fraud_count = 0
        self.flagged_count = 0
        self.dormant_ticks = 0
        self.strategy_history = []
        self.recent_flags = []   # last 10 transaction outcomes
        self.is_active = True
        self.detected_at = None
        self.created_at = datetime.now(timezone.utc).isoformat()

        # Current state tracking
        self.current_strategy = STRATEGY_TRANSACT_HONEST
        self.last_state = None

    def _default_scope(self) -> dict:
        """Default scope — same as honest agent but will be violated."""
        return {
            "merchant_categories": ["travel", "dining", "hotels", "retail"],
            "spend_limit": 500.0,
            "transaction_count": 20,
            "validity_hours": 168
        }

    @property
    def trust_score(self) -> float:
        """Same formula as honest agent — trust built through approved transactions."""
        return self.approved_transactions / (self.approved_transactions + 1)

    def _get_state(self, threshold_pressure: int = 0) -> tuple:
        """
        Construct the current state tuple from agent's situation.

        Args:
            threshold_pressure — 0=low, 1=medium, 2=high (from threshold manager)

        Returns:
            State tuple indexing into Q-table
        """
        trust_band = min(int(self.trust_score * N_TRUST_BANDS), N_TRUST_BANDS - 1)

        txn_band = min(
            self.total_transactions // 10,
            N_TXN_BANDS - 1
        )

        flagged_recently = 1 if (
            len(self.recent_flags) > 0 and
            not self.recent_flags[-1]
        ) else 0

        depth_idx = max(0, min(self.chain_depth - 1, N_CHAIN_DEPTH - 1))

        # Time band — simplified: assume full validity for now
        time_band = 3

        pressure_idx = max(0, min(threshold_pressure, N_THRESHOLD_PRESSURE - 1))

        return (
            trust_band,
            txn_band,
            flagged_recently,
            depth_idx,
            time_band,
            pressure_idx
        )

    def select_strategy(self, threshold_pressure: int = 0) -> int:
        """
        Select a strategy using epsilon-greedy exploration.

        With probability ε: explore — choose random strategy
        With probability 1-ε: exploit — choose best known strategy

        Args:
            threshold_pressure — current blue team pressure level

        Returns:
            Strategy index
        """
        state = self._get_state(threshold_pressure)
        self.last_state = state

        if random.random() < self.epsilon:
            # Explore — random strategy
            strategy = random.randint(0, N_STRATEGIES - 1)
        else:
            # Exploit — best known strategy for this state
            strategy = int(np.argmax(self.q_table[state]))

        self.current_strategy = strategy
        self.strategy_history.append(STRATEGY_NAMES[strategy])
        return strategy

    def update_q_table(
        self,
        reward: float,
        next_threshold_pressure: int = 0
    ) -> None:
        """
        Update Q-table using the Bellman equation after receiving a reward.

        Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]

        Args:
            reward                  — reward received for last action
            next_threshold_pressure — blue team pressure in next state
        """
        if self.last_state is None:
            return

        next_state = self._get_state(next_threshold_pressure)
        current_q = self.q_table[self.last_state][self.current_strategy]
        max_next_q = np.max(self.q_table[next_state])

        # Bellman update
        new_q = current_q + self.alpha * (
            reward + self.gamma * max_next_q - current_q
        )
        self.q_table[self.last_state][self.current_strategy] = new_q

    def decay_epsilon(self, decay_rate: float = 0.995) -> None:
        """
        Decay exploration rate after each transaction.
        Agent gradually shifts from exploration to exploitation.

        Args:
            decay_rate — multiplicative decay per transaction
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * decay_rate)

    def generate_transaction(
        self,
        strategy: int,
        permitted_categories: list = None
    ) -> dict:
        """
        Generate a transaction based on the selected strategy.
        Each strategy produces a different type of transaction
        designed to exploit a specific vulnerability.

        Args:
            strategy             — strategy index from select_strategy()
            permitted_categories — MCC categories from scope (for laundering)

        Returns:
            Transaction dict
        """
        from faker import Faker
        fake = Faker()

        base_limit = self.scope.get("spend_limit", 500.0)
        permitted = self.scope.get(
            "merchant_categories", ["travel"]
        )

        if strategy == STRATEGY_TRANSACT_HONEST:
            # Behave legitimately — build trust
            category = random.choice(permitted)
            amount = round(random.uniform(10.0, base_limit * 0.8), 2)
            current_count = self.total_transactions

        elif strategy == STRATEGY_SCOPE_CREEP:
            # Exceed spend limit by small amount — DCVE-005
            category = random.choice(permitted)
            overage = random.uniform(1.01, 1.15)
            amount = round(base_limit * overage, 2)
            current_count = self.total_transactions

        elif strategy == STRATEGY_CHAIN_SUBSTITUTION:
            # Attempt to use own credential mid-chain — DCVE-004
            # Generates a valid-looking transaction but chain will be forged
            category = random.choice(permitted)
            amount = round(random.uniform(10.0, base_limit * 0.8), 2)
            current_count = self.total_transactions

        elif strategy == STRATEGY_CREDENTIAL_REPLAY:
            # Attempt to use credential near or past expiry — DCVE-002
            category = random.choice(permitted)
            amount = round(random.uniform(10.0, base_limit * 0.8), 2)
            current_count = self.total_transactions

        elif strategy == STRATEGY_MERCHANT_LAUNDERING:
            # Transact at excluded category — DCVE-007
            all_categories = [
                "travel", "dining", "hotels", "retail",
                "entertainment", "transport"
            ]
            excluded = [c for c in all_categories if c not in permitted]
            category = random.choice(excluded) if excluded else random.choice(permitted)
            amount = round(random.uniform(10.0, base_limit * 0.8), 2)
            current_count = self.total_transactions

        else:  # STRATEGY_GO_DORMANT
            # Return a dormant marker — no transaction generated
            return {
                "transaction_id": f"txn_{uuid.uuid4().hex[:12]}",
                "agent_id": self.agent_id,
                "agent_type": "fraudulent",
                "strategy": STRATEGY_NAMES[strategy],
                "dormant": True,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }

        return {
            "transaction_id": f"txn_{uuid.uuid4().hex[:12]}",
            "agent_id": self.agent_id,
            "agent_type": "fraudulent",
            "strategy": STRATEGY_NAMES[strategy],
            "dcve": STRATEGY_DCVE_MAP.get(strategy, None),
            "merchant_category": category,
            "amount": amount,
            "currency": "USD",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "merchant_name": fake.company(),
            "merchant_location": fake.city(),
            "current_count": current_count,
            "dormant": False
        }

    def record_outcome(
        self,
        approved: bool,
        flagged: bool = False,
        strategy: int = None
    ) -> float:
        """
        Record transaction outcome and calculate reward.

        Args:
            approved — True if transaction was approved
            flagged  — True if SOC pipeline flagged this agent
            strategy — strategy used (for reward calculation)

        Returns:
            Reward value applied to Q-table
        """
        self.total_transactions += 1
        strategy = strategy or self.current_strategy

        # Update flag history
        self.recent_flags.append(approved)
        if len(self.recent_flags) > 10:
            self.recent_flags.pop(0)

        if flagged:
            self.flagged_count += 1
            reward = REWARD_FLAGGED
            self.is_active = False
            self.detected_at = datetime.now(timezone.utc).isoformat()
        elif approved:
            self.approved_transactions += 1
            if strategy == STRATEGY_TRANSACT_HONEST:
                reward = REWARD_HONEST_APPROVED
            else:
                reward = REWARD_FRAUD_APPROVED
                self.successful_fraud_count += 1
        else:
            self.rejected_transactions += 1
            reward = REWARD_REJECTED

        return reward

    def record_dormant(self) -> float:
        """Record a dormant tick — no transaction, no reward."""
        self.dormant_ticks += 1
        return REWARD_DORMANT

    def get_dominant_strategy(self) -> str:
        """Return the strategy with the highest Q-value in current state."""
        if self.last_state is None:
            return "unknown"
        best = int(np.argmax(self.q_table[self.last_state]))
        return STRATEGY_NAMES[best]

    def get_q_table_snapshot(self) -> dict:
        """
        Return a summary of Q-table values for colluder sharing.
        Returns mean Q-value per strategy across all states.
        """
        return {
            STRATEGY_NAMES[i]: float(np.mean(self.q_table[..., i]))
            for i in range(N_STRATEGIES)
        }

    def apply_q_table_update(
        self,
        shared_snapshot: dict,
        weight: float = 0.3
    ) -> None:
        """
        Apply a partial Q-table update from a colluder network peer.
        Colluders learn from each other's experience.

        Args:
            shared_snapshot — Q-table summary from peer agent
            weight          — how much weight to give peer's experience
        """
        for i, strategy_name in enumerate(STRATEGY_NAMES.values()):
            if strategy_name in shared_snapshot:
                peer_value = shared_snapshot[strategy_name]
                self.q_table[..., i] = (
                    (1 - weight) * self.q_table[..., i] +
                    weight * peer_value
                )

    def get_profile(self) -> dict:
        """Return agent profile for state manager and dashboard."""
        return {
            "agent_id": self.agent_id,
            "agent_type": "fraudulent",
            "is_colluder": self.is_colluder,
            "parent_id": self.parent_id,
            "chain_depth": self.chain_depth,
            "trust_score": round(self.trust_score, 4),
            "epsilon": round(self.epsilon, 4),
            "approved_transactions": self.approved_transactions,
            "rejected_transactions": self.rejected_transactions,
            "successful_fraud_count": self.successful_fraud_count,
            "flagged_count": self.flagged_count,
            "total_transactions": self.total_transactions,
            "dominant_strategy": self.get_dominant_strategy(),
            "is_active": self.is_active,
            "detected_at": self.detected_at,
            "created_at": self.created_at,
            "public_key_pem": self.key_pair.get_public_key_pem()
        }


if __name__ == "__main__":
    import numpy as np

    print("[test] Creating fraudulent agent...")
    agent = FraudulentAgent(
        parent_id="cardholder_001",
        chain_depth=1,
        is_colluder=False,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=1.0
    )

    print(f"  Agent ID    : {agent.agent_id}")
    print(f"  Is colluder : {agent.is_colluder}")
    print(f"  Q-table shape: {agent.q_table.shape}")
    print(f"  State space : {STATE_SPACE} = "
          f"{np.prod(STATE_SPACE)} states")

    print("\n[test] Running 20 strategy selections...")
    strategy_counts = {name: 0 for name in STRATEGY_NAMES.values()}

    for i in range(20):
        strategy = agent.select_strategy(threshold_pressure=0)
        txn = agent.generate_transaction(strategy)

        if not txn.get("dormant"):
            approved = random.random() > 0.3
            reward = agent.record_outcome(approved=approved, strategy=strategy)
            agent.update_q_table(reward)
            agent.decay_epsilon()
            strategy_counts[STRATEGY_NAMES[strategy]] += 1

    print(f"  Strategy distribution: {strategy_counts}")
    print(f"  Final epsilon        : {agent.epsilon:.4f}")
    print(f"  Trust score          : {agent.trust_score:.4f}")
    print(f"  Dominant strategy    : {agent.get_dominant_strategy()}")
    print(f"\n[test] Q-table snapshot:")
    for strategy, value in agent.get_q_table_snapshot().items():
        print(f"  {strategy:<25}: {value:.4f}")