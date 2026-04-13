import jwt
import uuid
from datetime import datetime, timezone, timedelta
from sim.key_manager import AgentKeyPair, RootAuthority, KeyManager


ALGORITHM = "RS256"


class PerAgentCredentialIssuer:
    """
    Issues JWT credentials for the per-agent key pair architecture.

    Key difference from Project 3:
    - Each credential is signed by the ISSUING AGENT's private key
    - Each credential embeds the RECEIVING AGENT's public key
    - The Verifier walks the chain using each credential's embedded
      public key to verify the next credential's signature

    This closes DCVE-001 and DCVE-004 — chain substitution is now
    cryptographically detectable because a forged credential cannot
    be signed by the legitimate parent's private key.

    Chain structure:
        Root Authority
            signs credential_0 with root private key
            credential_0 contains Agent1's public key
                Agent1
                    signs credential_1 with Agent1's private key
                    credential_1 contains Agent2's public key
                        Agent2
                            signs credential_2 with Agent2's private key
                            credential_2 contains Agent3's public key
                                Agent3 fires transaction
    """

    def __init__(self, root_authority: RootAuthority):
        self.root_authority = root_authority

    def issue_root_credential(
        self,
        cardholder_id: str,
        agent: AgentKeyPair,
        scope: dict,
        validity_hours: int = 168
    ) -> str:
        """
        Issue the first credential in the chain.
        Signed by the root authority.
        Contains Agent 1's public key.

        Args:
            cardholder_id — synthetic cardholder ID
            agent         — Agent 1's key pair
            scope         — delegation scope constraints
            validity_hours — credential validity in hours

        Returns:
            Signed JWT string
        """
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(hours=validity_hours)

        payload = {
            "jti": str(uuid.uuid4()),
            "iss": cardholder_id,
            "sub": agent.agent_id,
            "iat": int(now.timestamp()),
            "exp": int(expiry.timestamp()),
            "chain_depth": 0,
            "child_public_key": agent.get_public_key_pem(),
            "scope": self._build_scope(scope, now, expiry)
        }

        return self.root_authority.sign_payload(payload)

    def issue_agent_credential(
        self,
        issuing_agent: AgentKeyPair,
        receiving_agent: AgentKeyPair,
        scope: dict,
        chain_depth: int,
        validity_hours: int = 72
    ) -> str:
        """
        Issue a credential from one agent to the next.
        Signed by the issuing agent's private key.
        Contains the receiving agent's public key.

        Args:
            issuing_agent   — agent issuing the credential
            receiving_agent — agent receiving the credential
            scope           — delegation scope (narrowed from parent)
            chain_depth     — depth in the chain (1, 2, 3...)
            validity_hours  — credential validity in hours

        Returns:
            Signed JWT string
        """
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(hours=validity_hours)

        payload = {
            "jti": str(uuid.uuid4()),
            "iss": issuing_agent.agent_id,
            "sub": receiving_agent.agent_id,
            "iat": int(now.timestamp()),
            "exp": int(expiry.timestamp()),
            "chain_depth": chain_depth,
            "child_public_key": receiving_agent.get_public_key_pem(),
            "scope": self._build_scope(scope, now, expiry)
        }

        return issuing_agent.sign_payload(payload)

    def issue_tampered_credential(
        self,
        legitimate_credential: str,
        attacker_agent: AgentKeyPair,
        receiving_agent: AgentKeyPair,
        scope: dict,
        chain_depth: int
    ) -> str:
        """
        Issue a forged credential simulating a chain substitution attack.
        The attacker signs with their own private key but claims to be
        the legitimate issuer. The Verifier will detect this because
        the signature won't match the public key in the previous credential.

        Used by fraudulent agents using STRATEGY_CHAIN_SUBSTITUTION.

        Args:
            legitimate_credential — the credential being substituted
            attacker_agent        — fraudulent agent doing the substitution
            receiving_agent       — intended recipient
            scope                 — forged scope
            chain_depth           — chain position

        Returns:
            Forged JWT string (will fail Verifier signature check)
        """
        # Decode the legitimate credential to steal its issuer field
        # but sign with attacker's private key
        try:
            header_data = jwt.get_unverified_header(legitimate_credential)
            unverified = jwt.decode(
                legitimate_credential,
                options={"verify_signature": False}
            )
            legitimate_issuer = unverified.get("iss", attacker_agent.agent_id)
        except Exception:
            legitimate_issuer = attacker_agent.agent_id

        now = datetime.now(timezone.utc)
        expiry = now + timedelta(hours=24)

        payload = {
            "jti": str(uuid.uuid4()),
            "iss": legitimate_issuer,      # Claims to be legitimate issuer
            "sub": receiving_agent.agent_id,
            "iat": int(now.timestamp()),
            "exp": int(expiry.timestamp()),
            "chain_depth": chain_depth,
            "child_public_key": receiving_agent.get_public_key_pem(),
            "scope": self._build_scope(scope, now, expiry)
        }

        # Signed with ATTACKER's private key — not the legitimate issuer's
        # This is the forgery — signature won't match child_public_key
        # in the previous credential
        return attacker_agent.sign_payload(payload)

    def decode_and_verify(
        self,
        credential: str,
        signing_public_key
    ) -> dict:
        """
        Decode and verify a credential against a specific public key.
        Used by the Adaptive Verifier to walk the chain.

        Args:
            credential        — JWT credential string
            signing_public_key — public key to verify against

        Returns:
            Decoded payload dict

        Raises:
            jwt.ExpiredSignatureError — if credential is expired
            jwt.InvalidTokenError     — if signature invalid
        """
        return jwt.decode(
            credential,
            signing_public_key,
            algorithms=[ALGORITHM]
        )

    def get_child_public_key(self, credential: str):
        """
        Extract the child's public key from a credential payload.
        Used by the Verifier to get the key for verifying the next credential.

        Args:
            credential — JWT credential string

        Returns:
            RSA public key object
        """
        unverified = jwt.decode(
            credential,
            options={"verify_signature": False}
        )
        pem_string = unverified.get("child_public_key", "")
        return KeyManager.deserialize_public_key(pem_string)

    def narrow_scope(
        self,
        parent_scope: dict,
        requested_scope: dict
    ) -> dict:
        """
        Produce a narrowed scope — child scope cannot exceed parent scope.
        Identical to Project 3's narrow_scope() — scope can only tighten.

        Rules:
            merchant_categories — intersection of parent and requested
            spend_limit         — minimum of parent and requested
            transaction_count   — minimum of parent and requested
            valid_until         — earliest of parent and requested
        """
        parent_cats = set(parent_scope.get("merchant_categories", []))
        requested_cats = set(requested_scope.get("merchant_categories", []))
        narrowed_cats = list(parent_cats & requested_cats) \
            if requested_cats else list(parent_cats)

        narrowed_spend = min(
            parent_scope.get("spend_limit", float("inf")),
            requested_scope.get("spend_limit", float("inf"))
        )

        narrowed_count = min(
            parent_scope.get("transaction_count", float("inf")),
            requested_scope.get("transaction_count", float("inf"))
        )

        parent_until = parent_scope.get("valid_until")
        requested_until = requested_scope.get("valid_until")
        if parent_until and requested_until:
            narrowed_until = min(parent_until, requested_until)
        else:
            narrowed_until = parent_until or requested_until

        return {
            "merchant_categories": narrowed_cats,
            "spend_limit": narrowed_spend,
            "transaction_count": narrowed_count,
            "valid_from": requested_scope.get(
                "valid_from", parent_scope.get("valid_from")
            ),
            "valid_until": narrowed_until
        }

    def _build_scope(
        self,
        scope: dict,
        now: datetime,
        expiry: datetime
    ) -> dict:
        """Build a standardised scope dict for the JWT payload."""
        return {
            "merchant_categories": scope.get("merchant_categories", []),
            "spend_limit": scope.get("spend_limit", 0.0),
            "transaction_count": scope.get("transaction_count", 0),
            "valid_from": scope.get("valid_from", now.isoformat()),
            "valid_until": scope.get(
                "valid_until", expiry.isoformat()
            )
        }


if __name__ == "__main__":
    from sim.key_manager import RootAuthority, AgentKeyPair

    print("[test] Initialising root authority and agents...")
    root = RootAuthority()
    issuer = PerAgentCredentialIssuer(root)

    agent1 = AgentKeyPair("agent_001")
    agent2 = AgentKeyPair("agent_002")
    agent3 = AgentKeyPair("agent_003")

    scope = {
        "merchant_categories": ["travel", "dining"],
        "spend_limit": 500.0,
        "transaction_count": 10,
        "validity_hours": 168
    }

    print("\n[test] Issuing credential chain...")
    cred_0 = issuer.issue_root_credential("cardholder_001", agent1, scope)
    cred_1 = issuer.issue_agent_credential(agent1, agent2, scope, chain_depth=1)
    cred_2 = issuer.issue_agent_credential(agent2, agent3, scope, chain_depth=2)

    print("\n[test] Verifying chain...")
    # Verify cred_0 against root public key
    decoded_0 = issuer.decode_and_verify(cred_0, root.get_public_key())
    print(f"  cred_0: iss={decoded_0['iss']} sub={decoded_0['sub']} ✓")

    # Extract agent1's public key from cred_0, verify cred_1
    agent1_pub = issuer.get_child_public_key(cred_0)
    decoded_1 = issuer.decode_and_verify(cred_1, agent1_pub)
    print(f"  cred_1: iss={decoded_1['iss']} sub={decoded_1['sub']} ✓")

    # Extract agent2's public key from cred_1, verify cred_2
    agent2_pub = issuer.get_child_public_key(cred_1)
    decoded_2 = issuer.decode_and_verify(cred_2, agent2_pub)
    print(f"  cred_2: iss={decoded_2['iss']} sub={decoded_2['sub']} ✓")

    print("\n[test] Attempting chain substitution attack...")
    attacker = AgentKeyPair("attacker_999")
    forged = issuer.issue_tampered_credential(
        cred_1, attacker, agent3, scope, chain_depth=2
    )

    try:
        issuer.decode_and_verify(forged, agent1_pub)
        print("  FAIL — forged credential passed verification")
    except Exception as e:
        print(f"  PASS — forged credential correctly rejected: {type(e).__name__}")

    print("\n[test] All credential operations complete.")