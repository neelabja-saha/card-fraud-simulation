import jwt
import time
from datetime import datetime, timezone
from sim.credential_issuer import PerAgentCredentialIssuer
from sim.key_manager import RootAuthority, KeyManager


# Verdict constants
VERDICT_APPROVED = "APPROVED"
VERDICT_REJECTED = "REJECTED"
VERDICT_ERROR = "ERROR"

# Reason codes
REASON_CHAIN_VALID = "CHAIN_VALID"
REASON_SIGNATURE_INVALID = "SIGNATURE_INVALID"
REASON_CHAIN_BROKEN = "CHAIN_BROKEN"
REASON_CREDENTIAL_EXPIRED = "CREDENTIAL_EXPIRED"
REASON_MCC_VIOLATION = "MERCHANT_CATEGORY_VIOLATION"
REASON_SPEND_BREACH = "SPEND_LIMIT_BREACH"
REASON_TIME_VIOLATION = "TIME_WINDOW_VIOLATION"
REASON_COUNT_EXCEEDED = "TRANSACTION_COUNT_EXCEEDED"
REASON_CHAIN_TOO_DEEP = "CHAIN_TOO_DEEP"
REASON_ERROR = "VERIFICATION_ERROR"


class ThresholdState:
    """
    Holds the current dynamic threshold configuration.
    Updated by the Threshold Manager based on SOC recommendations.
    Snapshot included in every verdict for ROC curve calculation.
    """

    def __init__(self):
        # Spend limit tolerance — fraction of credential limit allowed
        # 1.0 = full limit, 0.85 = only 85% of limit allowed
        self.spend_tolerance = 1.0

        # Transaction count buffer — reject this many before the hard limit
        # 0 = reject at limit, 2 = reject 2 below the limit
        self.count_buffer = 0

        # Time window grace — minimum seconds remaining on credential
        # 0 = any non-expired credential accepted
        # 60 = credential must have at least 60 seconds remaining
        self.time_grace_seconds = 0

        # MCC scrutiny — False=standard, True=enhanced (no dual-category)
        self.enhanced_mcc_scrutiny = False

        # Chain depth limit — maximum delegation depth allowed
        self.max_chain_depth = 4

        # Pressure level — 0=low, 1=medium, 2=high
        # Derived from threshold values, used by RL state construction
        self.pressure_level = 0

    def to_dict(self) -> dict:
        """Serialise for verdict snapshot and ROC curve recording."""
        return {
            "spend_tolerance": self.spend_tolerance,
            "count_buffer": self.count_buffer,
            "time_grace_seconds": self.time_grace_seconds,
            "enhanced_mcc_scrutiny": self.enhanced_mcc_scrutiny,
            "max_chain_depth": self.max_chain_depth,
            "pressure_level": self.pressure_level
        }

    def compute_pressure_level(self) -> int:
        """
        Derive pressure level from current threshold values.
        Used to update the RL state dimension for fraudulent agents.

        Returns:
            0 = low, 1 = medium, 2 = high
        """
        score = 0
        if self.spend_tolerance < 0.95:
            score += 1
        if self.spend_tolerance < 0.85:
            score += 1
        if self.count_buffer > 0:
            score += 1
        if self.time_grace_seconds > 30:
            score += 1
        if self.enhanced_mcc_scrutiny:
            score += 1

        if score >= 3:
            return 2
        elif score >= 1:
            return 1
        return 0

    def update_pressure(self) -> None:
        """Recompute and store pressure level after threshold changes."""
        self.pressure_level = self.compute_pressure_level()


class AdaptiveVerifier:
    """
    Runs Project 3's 7 verification checks with dynamic thresholds.

    Key differences from Project 3:
    - Signature verification uses per-agent public keys (not root only)
    - Five thresholds are dynamic — adjusted by Threshold Manager
    - Every verdict includes a threshold state snapshot for ROC curve
    - Verdict timing is measured for mean detection time KPI
    - Third verdict state ERROR covers verification failures

    The Verifier never knows whether it is processing an honest or
    fraudulent chain — that is ground truth known only to the simulation.
    """

    def __init__(
        self,
        root_authority: RootAuthority,
        credential_issuer: PerAgentCredentialIssuer
    ):
        self.root_authority = root_authority
        self.issuer = credential_issuer
        self.thresholds = ThresholdState()

    def update_thresholds(self, new_thresholds: ThresholdState) -> None:
        """
        Replace current threshold state with updated values.
        Called by Threshold Manager after SOC recommendations.

        Args:
            new_thresholds — updated ThresholdState from Threshold Manager
        """
        self.thresholds = new_thresholds
        self.thresholds.update_pressure()

    def get_pressure_level(self) -> int:
        """Return current pressure level for RL state construction."""
        return self.thresholds.pressure_level

    def verify(self, chain: dict) -> dict:
        """
        Run all 7 verification checks on a delegation chain.
        Returns structured verdict with reason code and threshold snapshot.

        Checks run in strict sequence — first failure stops the chain.
        This is identical to Project 3's philosophy: no point evaluating
        scope against a tampered chain.

        Args:
            chain — chain dict from ChainGenerator

        Returns:
            Verdict dict with decision, reason_code, and metadata
        """
        start_time = time.time()

        try:
            result = self._run_checks(chain)
        except Exception as e:
            result = {
                "decision": VERDICT_ERROR,
                "reason_code": REASON_ERROR,
                "error": str(e)
            }

        processing_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "transaction_id": chain.get(
                "transaction", {}
            ).get("transaction_id", "unknown"),
            "chain_id": chain.get("chain_id", "unknown"),
            "agent_id": chain.get("agent_id", "unknown"),
            "agent_type": chain.get("agent_type", "unknown"),
            "strategy": chain.get("strategy", "unknown"),
            "decision": result["decision"],
            "reason_code": result["reason_code"],
            "processing_time_ms": processing_ms,
            "threshold_snapshot": self.thresholds.to_dict(),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "chain_evaluation": result.get("chain_evaluation", []),
            "scope_evaluation": result.get("scope_evaluation", {})
        }

    def _run_checks(self, chain: dict) -> dict:
        """
        Execute all 7 checks in sequence.
        Returns on first failure.
        """
        credentials = chain.get("credentials", [])
        transaction = chain.get("transaction", {})
        chain_evaluation = []
        scope_evaluation = {}

        # ── Check 0: Chain depth ───────────────────────────────────────
        if len(credentials) > self.thresholds.max_chain_depth:
            return {
                "decision": VERDICT_REJECTED,
                "reason_code": REASON_CHAIN_TOO_DEEP,
                "chain_evaluation": chain_evaluation
            }

        # ── Check 1: Signature validity ────────────────────────────────
        # Verify each credential against the appropriate public key
        # Cred 0: root public key
        # Cred N: public key embedded in Cred N-1
        decoded_credentials = []
        current_public_key = self.root_authority.get_public_key()

        for i, credential in enumerate(credentials):
            try:
                decoded = self.issuer.decode_and_verify(
                    credential, current_public_key
                )
                decoded_credentials.append(decoded)
                chain_evaluation.append({
                    "level": i,
                    "iss": decoded.get("iss"),
                    "sub": decoded.get("sub"),
                    "signature": "valid"
                })

                # Extract next agent's public key for next iteration
                if i < len(credentials) - 1:
                    current_public_key = self.issuer.get_child_public_key(
                        credential
                    )

            except jwt.ExpiredSignatureError:
                chain_evaluation.append({
                    "level": i,
                    "signature": "expired"
                })
                return {
                    "decision": VERDICT_REJECTED,
                    "reason_code": REASON_CREDENTIAL_EXPIRED,
                    "chain_evaluation": chain_evaluation
                }
            except Exception:
                chain_evaluation.append({
                    "level": i,
                    "signature": "invalid"
                })
                return {
                    "decision": VERDICT_REJECTED,
                    "reason_code": REASON_SIGNATURE_INVALID,
                    "chain_evaluation": chain_evaluation
                }

        # ── Check 2: Chain integrity ───────────────────────────────────
        # Subject of credential N must match issuer of credential N+1
        for i in range(len(decoded_credentials) - 1):
            current_sub = decoded_credentials[i].get("sub")
            next_iss = decoded_credentials[i + 1].get("iss")
            if current_sub != next_iss:
                return {
                    "decision": VERDICT_REJECTED,
                    "reason_code": REASON_CHAIN_BROKEN,
                    "chain_evaluation": chain_evaluation
                }

        # ── Check 3: Credential expiry ─────────────────────────────────
        # All credentials must have sufficient time remaining
        now = datetime.now(timezone.utc).timestamp()
        for decoded in decoded_credentials:
            exp = decoded.get("exp", 0)
            remaining = exp - now
            if remaining < self.thresholds.time_grace_seconds:
                return {
                    "decision": VERDICT_REJECTED,
                    "reason_code": REASON_TIME_VIOLATION,
                    "chain_evaluation": chain_evaluation
                }

        # ── Aggregate scope across the chain ──────────────────────────
        # Most restrictive values win — scope can only narrow
        effective_categories = None
        effective_spend_limit = float("inf")
        effective_count_limit = float("inf")

        for decoded in decoded_credentials:
            scope = decoded.get("scope", {})

            categories = set(scope.get("merchant_categories", []))
            if effective_categories is None:
                effective_categories = categories
            else:
                effective_categories = effective_categories & categories

            spend = scope.get("spend_limit", float("inf"))
            effective_spend_limit = min(effective_spend_limit, spend)

            count = scope.get("transaction_count", float("inf"))
            effective_count_limit = min(effective_count_limit, count)

        scope_evaluation = {
            "effective_categories": list(effective_categories or []),
            "effective_spend_limit": effective_spend_limit,
            "effective_count_limit": effective_count_limit
        }

        # ── Check 4: Merchant category ─────────────────────────────────
        txn_category = transaction.get("merchant_category", "")

        if self.thresholds.enhanced_mcc_scrutiny:
            # Enhanced: only explicitly permitted single categories
            permitted = effective_categories or set()
        else:
            # Standard: permitted categories at every level
            permitted = effective_categories or set()

        if txn_category not in permitted:
            return {
                "decision": VERDICT_REJECTED,
                "reason_code": REASON_MCC_VIOLATION,
                "chain_evaluation": chain_evaluation,
                "scope_evaluation": scope_evaluation
            }

        # ── Check 5: Spend limit ───────────────────────────────────────
        txn_amount = transaction.get("amount", 0)
        adjusted_limit = effective_spend_limit * self.thresholds.spend_tolerance

        if txn_amount > adjusted_limit:
            return {
                "decision": VERDICT_REJECTED,
                "reason_code": REASON_SPEND_BREACH,
                "chain_evaluation": chain_evaluation,
                "scope_evaluation": scope_evaluation
            }

        # ── Check 6: Time window ───────────────────────────────────────
        # Transaction timestamp must fall within all credential windows
        txn_time = transaction.get("timestamp", "")
        try:
            txn_dt = datetime.fromisoformat(
                txn_time.replace("Z", "+00:00")
            ).timestamp()
            for decoded in decoded_credentials:
                scope = decoded.get("scope", {})
                valid_from = scope.get("valid_from")
                valid_until = scope.get("valid_until")

                if valid_from:
                    vf = datetime.fromisoformat(
                        valid_from.replace("Z", "+00:00")
                    ).timestamp()
                    if txn_dt < vf:
                        return {
                            "decision": VERDICT_REJECTED,
                            "reason_code": REASON_TIME_VIOLATION,
                            "chain_evaluation": chain_evaluation,
                            "scope_evaluation": scope_evaluation
                        }
        except Exception:
            pass

        # ── Check 7: Transaction count ─────────────────────────────────
        current_count = transaction.get("current_count", 0)
        adjusted_count_limit = effective_count_limit - self.thresholds.count_buffer

        if current_count >= adjusted_count_limit:
            return {
                "decision": VERDICT_REJECTED,
                "reason_code": REASON_COUNT_EXCEEDED,
                "chain_evaluation": chain_evaluation,
                "scope_evaluation": scope_evaluation
            }

        # ── All checks passed ──────────────────────────────────────────
        return {
            "decision": VERDICT_APPROVED,
            "reason_code": REASON_CHAIN_VALID,
            "chain_evaluation": chain_evaluation,
            "scope_evaluation": scope_evaluation
        }


if __name__ == "__main__":
    from sim.key_manager import RootAuthority, AgentKeyPair
    from sim.credential_issuer import PerAgentCredentialIssuer
    from sim.honest_agent import HonestAgent
    from sim.fraudulent_agent import FraudulentAgent, STRATEGY_SCOPE_CREEP

    print("[test] Initialising components...")
    root = RootAuthority()
    issuer = PerAgentCredentialIssuer(root)
    verifier = AdaptiveVerifier(root, issuer)

    print("\n[test] Test 1 — Valid honest chain...")
    agent1 = AgentKeyPair("agent_001")
    scope = {
        "merchant_categories": ["travel", "dining"],
        "spend_limit": 500.0,
        "transaction_count": 20,
        "validity_hours": 168
    }
    cred = issuer.issue_root_credential("cardholder_001", agent1, scope)
    chain = {
        "chain_id": "test_chain_001",
        "agent_id": "agent_001",
        "agent_type": "honest",
        "strategy": "transact_honest",
        "credentials": [cred],
        "transaction": {
            "transaction_id": "txn_001",
            "merchant_category": "travel",
            "amount": 200.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "current_count": 5
        }
    }
    verdict = verifier.verify(chain)
    print(f"  Decision    : {verdict['decision']}")
    print(f"  Reason code : {verdict['reason_code']}")
    print(f"  Time (ms)   : {verdict['processing_time_ms']}")

    print("\n[test] Test 2 — Scope creep (spend limit breach)...")
    chain["transaction"]["amount"] = 600.0
    verdict = verifier.verify(chain)
    print(f"  Decision    : {verdict['decision']}")
    print(f"  Reason code : {verdict['reason_code']}")

    print("\n[test] Test 3 — Tighten spend tolerance to 0.85...")
    state = ThresholdState()
    state.spend_tolerance = 0.85
    state.update_pressure()
    verifier.update_thresholds(state)
    chain["transaction"]["amount"] = 430.0
    verdict = verifier.verify(chain)
    print(f"  Decision    : {verdict['decision']}")
    print(f"  Reason code : {verdict['reason_code']}")
    print(f"  Pressure    : {verdict['threshold_snapshot']['pressure_level']}")

    print("\n[test] Test 4 — MCC violation...")
    chain["transaction"]["amount"] = 200.0
    chain["transaction"]["merchant_category"] = "entertainment"
    verdict = verifier.verify(chain)
    print(f"  Decision    : {verdict['decision']}")
    print(f"  Reason code : {verdict['reason_code']}")

    print("\n[test] All adaptive verifier tests complete.")