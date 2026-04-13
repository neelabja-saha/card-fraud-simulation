import os
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, RSAPublicKey
from dotenv import load_dotenv

load_dotenv()

KEY_PASSWORD = os.getenv("ROOT_KEY_PASSWORD", "").encode("utf-8")


class KeyManager:
    """
    Manages RSA key pair generation for individual agents.
    Every agent in the simulation holds its own key pair.
    This closes DCVE-001 and DCVE-004 — chain substitution
    is now detectable at the signature level because a forged
    credential cannot be signed by the legitimate parent's private key.
    """

    @staticmethod
    def generate_key_pair() -> tuple[RSAPrivateKey, RSAPublicKey]:
        """
        Generate a fresh RSA-2048 key pair for a single agent.

        Returns:
            Tuple of (private_key, public_key)
        """
        private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=2048
        )
        public_key = private_key.public_key()
        return private_key, public_key

    @staticmethod
    def serialize_public_key(public_key: RSAPublicKey) -> str:
        """
        Serialize a public key to PEM string.
        Used when embedding the public key into a JWT credential.

        Args:
            public_key — RSA public key object

        Returns:
            PEM-encoded public key string
        """
        return public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode("utf-8")

    @staticmethod
    def deserialize_public_key(pem_string: str) -> RSAPublicKey:
        """
        Deserialize a PEM string back to a public key object.
        Used by the Verifier when reconstructing the chain.

        Args:
            pem_string — PEM-encoded public key string

        Returns:
            RSA public key object
        """
        return serialization.load_pem_public_key(
            pem_string.encode("utf-8")
        )

    @staticmethod
    def serialize_private_key(private_key: RSAPrivateKey) -> bytes:
        """
        Serialize a private key to encrypted PEM bytes.
        Password comes from ROOT_KEY_PASSWORD environment variable.

        Args:
            private_key — RSA private key object

        Returns:
            Encrypted PEM bytes
        """
        return private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.BestAvailableEncryption(
                KEY_PASSWORD
            )
        )

    @staticmethod
    def deserialize_private_key(pem_bytes: bytes) -> RSAPrivateKey:
        """
        Deserialize encrypted PEM bytes back to a private key object.

        Args:
            pem_bytes — encrypted PEM bytes

        Returns:
            RSA private key object
        """
        return serialization.load_pem_private_key(
            pem_bytes,
            password=KEY_PASSWORD
        )


class AgentKeyPair:
    """
    Holds an agent's RSA key pair in memory for the duration
    of the simulation. Private key is never written to disk —
    agents are ephemeral and their keys exist only in memory.

    This is intentionally different from Project 3's root_authority.py
    which persists keys to disk. Simulation agents are born and die
    within the simulation — disk persistence is not needed.
    """

    def __init__(self, agent_id: str):
        """
        Generate a fresh key pair for this agent at instantiation.

        Args:
            agent_id — unique agent identifier
        """
        self.agent_id = agent_id
        self.private_key, self.public_key = KeyManager.generate_key_pair()
        self.public_key_pem = KeyManager.serialize_public_key(self.public_key)

    def sign_payload(self, payload: dict) -> str:
        """
        Sign a JWT payload with this agent's private key.
        Called when this agent issues a credential to a child agent.

        Args:
            payload — dict to sign as JWT

        Returns:
            Signed JWT string
        """
        import jwt
        return jwt.encode(payload, self.private_key, algorithm="RS256")

    def get_public_key_pem(self) -> str:
        """Return this agent's public key as PEM string."""
        return self.public_key_pem


class RootAuthority:
    """
    The synthetic issuing bank — root of the trust hierarchy.
    Generates one key pair at simulation startup.
    Signs the first credential in every delegation chain.
    All agent public keys ultimately trace back to this root.
    """

    def __init__(self):
        self.private_key, self.public_key = KeyManager.generate_key_pair()
        self.public_key_pem = KeyManager.serialize_public_key(self.public_key)
        print("[root_authority] Root authority initialised — key pair generated")

    def sign_payload(self, payload: dict) -> str:
        """Sign a JWT payload with the root private key."""
        import jwt
        return jwt.encode(payload, self.private_key, algorithm="RS256")

    def get_public_key(self):
        """Return root public key object — used by Verifier."""
        return self.public_key

    def get_public_key_pem(self) -> str:
        """Return root public key as PEM string."""
        return self.public_key_pem


if __name__ == "__main__":
    import jwt

    print("[test] Generating root authority...")
    root = RootAuthority()

    print("\n[test] Generating agent key pairs...")
    agent1 = AgentKeyPair("agent_001")
    agent2 = AgentKeyPair("agent_002")

    print(f"  Agent 1 public key (first 60 chars): "
          f"{agent1.get_public_key_pem()[:60]}...")
    print(f"  Agent 2 public key (first 60 chars): "
          f"{agent2.get_public_key_pem()[:60]}...")

    print("\n[test] Signing a test payload with Agent 1's key...")
    test_payload = {
        "iss": "agent_001",
        "sub": "agent_002",
        "child_public_key": agent2.get_public_key_pem()
    }
    token = agent1.sign_payload(test_payload)
    print(f"  Token (first 80 chars): {token[:80]}...")

    print("\n[test] Verifying with Agent 1's public key...")
    decoded = jwt.decode(
        token,
        agent1.public_key,
        algorithms=["RS256"]
    )
    print(f"  iss: {decoded['iss']}")
    print(f"  sub: {decoded['sub']}")
    print(f"  child_public_key present: "
          f"{'child_public_key' in decoded}")

    print("\n[test] All key operations passed.")