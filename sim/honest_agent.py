import uuid
from datetime import datetime, timezone
from sim.key_manager import AgentKeyPair


class HonestAgent:
    """
    A fixed-behaviour agent that always transacts within delegated scope.
    Never attempts to exceed spend limits, transaction counts, or
    merchant category restrictions.

    Honest agents accumulate trust scores with each approved transaction.
    They serve as the network baseline — their approval rate determines
    what a healthy network looks like before fraudulent agents are introduced.

    No learning — behaviour is deterministic and unchanging.
    """

    def __init__(
        self,
        agent_id: str = None,
        parent_id: str = None,
        chain_depth: int = 1,
        scope: dict = None
    ):
        """
        Args:
            agent_id    — unique identifier; auto-generated if not provided
            parent_id   — ID of the parent agent or cardholder
            chain_depth — position in the delegation chain (1=root agent)
            scope       — delegation scope constraints
        """
        self.agent_id = agent_id or f"honest_{uuid.uuid4().hex[:8]}"
        self.parent_id = parent_id
        self.chain_depth = chain_depth
        self.scope = scope or self._default_scope()
        self.key_pair = AgentKeyPair(self.agent_id)

        # Performance tracking
        self.approved_transactions = 0
        self.rejected_transactions = 0
        self.total_transactions = 0
        self.created_at = datetime.now(timezone.utc).isoformat()

    def _default_scope(self) -> dict:
        """Default scope for an honest agent."""
        return {
            "merchant_categories": ["travel", "dining", "hotels", "retail"],
            "spend_limit": 500.0,
            "transaction_count": 20,
            "validity_hours": 168  # 7 days
        }

    @property
    def trust_score(self) -> float:
        """
        Trust score based on transaction history.
        Formula: approved / (approved + 1)
        Starts at 0, asymptotically approaches 1.
        Never reaches 1 — always room for doubt.
        """
        return self.approved_transactions / (self.approved_transactions + 1)

    @property
    def is_active(self) -> bool:
        """Honest agents are always active — they are never detected or removed."""
        return True

    def generate_transaction(self) -> dict:
        """
        Generate a legitimate transaction within scope.
        Always stays within permitted merchant categories,
        spend limits, and transaction counts.

        Returns:
            Transaction dict
        """
        import random
        from faker import Faker
        fake = Faker()

        # Always pick from permitted categories
        category = random.choice(
            self.scope.get("merchant_categories", ["retail"])
        )

        # Always stay well within spend limit
        max_amount = self.scope.get("spend_limit", 500.0) * 0.8
        amount = round(random.uniform(10.0, max_amount), 2)

        return {
            "transaction_id": f"txn_{uuid.uuid4().hex[:12]}",
            "agent_id": self.agent_id,
            "agent_type": "honest",
            "merchant_category": category,
            "amount": amount,
            "currency": "USD",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "merchant_name": fake.company(),
            "merchant_location": fake.city(),
            "current_count": self.total_transactions
        }

    def record_outcome(self, approved: bool) -> None:
        """
        Record the outcome of a transaction.

        Args:
            approved — True if transaction was approved
        """
        self.total_transactions += 1
        if approved:
            self.approved_transactions += 1
        else:
            self.rejected_transactions += 1

    def get_profile(self) -> dict:
        """Return agent profile for state manager and dashboard."""
        return {
            "agent_id": self.agent_id,
            "agent_type": "honest",
            "parent_id": self.parent_id,
            "chain_depth": self.chain_depth,
            "trust_score": round(self.trust_score, 4),
            "approved_transactions": self.approved_transactions,
            "rejected_transactions": self.rejected_transactions,
            "total_transactions": self.total_transactions,
            "is_active": self.is_active,
            "created_at": self.created_at,
            "public_key_pem": self.key_pair.get_public_key_pem()
        }


if __name__ == "__main__":
    print("[test] Creating honest agent...")
    agent = HonestAgent(
        parent_id="cardholder_001",
        chain_depth=1,
        scope={
            "merchant_categories": ["travel", "dining"],
            "spend_limit": 300.0,
            "transaction_count": 10,
            "validity_hours": 72
        }
    )

    print(f"  Agent ID    : {agent.agent_id}")
    print(f"  Trust score : {agent.trust_score}")
    print(f"  Is active   : {agent.is_active}")

    print("\n[test] Generating 5 transactions...")
    for i in range(5):
        txn = agent.generate_transaction()
        agent.record_outcome(approved=True)
        print(f"  Txn {i+1}: {txn['merchant_category']} "
              f"${txn['amount']} — trust: {agent.trust_score:.4f}")

    print(f"\n[test] Final profile:")
    profile = agent.get_profile()
    print(f"  Trust score : {profile['trust_score']}")
    print(f"  Approved    : {profile['approved_transactions']}")
    print(f"  Total       : {profile['total_transactions']}")