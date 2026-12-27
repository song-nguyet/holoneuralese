"""
HoloNeuralese v1.0.0 — Unitary Holographic Neuralese Protocol, Bochner Semantic Encoder,
Byzantine-Resilient Riemannian Swarm Consensus, Shared-Key Unitary Cipher (`ntp1-keyed://`, legacy `ntp1-zk://`),
Persistent Episodic Memory Bus, Native Rust FFI & MCP Server.
"""

from .unitary_hrr import (
    sample_unitary_vector,
    sample_unitary_codebook,
    bind,
    unbind,
    invert,
    cosine_similarity,
    HolographicThoughtCapsule,
    resonator_factorize_3way,
)
from .semantic_rff import BochnerUnitaryEncoder, lightweight_text_embedding
from .episodic_memory import EpisodicMemoryStore
from .native_accel import fast_bind, fast_unbind, is_rust_ffi_active
from .procrustes_bridge import ProcrustesHeterogeneousBridge
from .stego_firewall import HolographicStegoFirewall
from .capsule import encode_ntp_uri, decode_ntp_uri
from .swarm_consensus import (
    RiemannianSwarmConsensus,
    SwarmConsensusResult,
    SharedKeyUnitaryCipher,
    ZeroTrustUnitaryCipher,
    naive_euclidean_average,
    project_to_unitary_torus,
)

from .heterogeneous_torus_bus import UniversalTorusBus
from .integrity import (
    AuthenticatedCapsule,
    project_quantized,
    reconstruct_from_decoded,
    seal_capsule,
    verify_branch,
    verify_capsule,
)

__version__ = "2.0.0"
__all__ = [
    "AuthenticatedCapsule",
    "project_quantized",
    "reconstruct_from_decoded",
    "seal_capsule",
    "verify_branch",
    "verify_capsule",
    "UniversalTorusBus",
    "sample_unitary_vector",
    "sample_unitary_codebook",
    "bind",
    "unbind",
    "invert",
    "cosine_similarity",
    "HolographicThoughtCapsule",
    "resonator_factorize_3way",
    "BochnerUnitaryEncoder",
    "lightweight_text_embedding",
    "EpisodicMemoryStore",
    "fast_bind",
    "fast_unbind",
    "is_rust_ffi_active",
    "ProcrustesHeterogeneousBridge",
    "HolographicStegoFirewall",
    "encode_ntp_uri",
    "decode_ntp_uri",
    "RiemannianSwarmConsensus",
    "SwarmConsensusResult",
    "SharedKeyUnitaryCipher",
    "ZeroTrustUnitaryCipher",
    "naive_euclidean_average",
    "project_to_unitary_torus",
]
