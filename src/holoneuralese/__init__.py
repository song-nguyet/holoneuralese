"""HoloNeuralese research utilities for structured vector-symbolic experiments.

Includes role-value binding, bounded retrieval, embedding alignment, an
experimental phase-torus outlier heuristic, shared-key compatibility
transport, optional AES-GCM transport, and MCP/SQLite utilities.
"""

from .unitary_hrr import (
    sample_unitary_vector,
    sample_unitary_codebook,
    bind,
    unbind,
    invert,
    cosine_similarity,
    HolographicThoughtCapsule,
    JointCodebookDecoder,
    counting_capacity_bound,
    decode_capsule_joint,
    resonator_factorize_3way,
)
from .semantic_rff import BochnerUnitaryEncoder, lightweight_text_embedding
from .episodic_memory import EpisodicMemoryStore
from .native_accel import fast_bind, fast_unbind, is_rust_ffi_active
from .procrustes_bridge import ProcrustesHeterogeneousBridge
from .cca_bridge import CCAHeterogeneousBridge
from .stego_firewall import HolographicStegoFirewall
from .capsule import (
    encode_ntp_uri,
    decode_ntp_uri,
    encode_ntp_bytes,
    decode_ntp_bytes,
    normalize_ntp_bytes,
    ntp_bytes_to_uri,
    encode_diversity_frames,
    decode_diversity_frames,
)
from .fec import (
    FecShardSet,
    encode_fec_shards,
    encode_ntp_fec_shards,
    decode_ntp_fec_shards,
    decode_fec_packets,
    encode_ntp_fec_packets,
    decode_ntp_fec_packets,
    inspect_fec_packets,
    plan_fec_options,
    plan_capsule_fec_options,
    erasure_recovery_probability,
    burst_loss_success_probability,
)
from .secure_fec import (
    encode_secure_fec_shards,
    decode_secure_fec_shards,
    encode_secure_fec_shards_sequenced,
    decode_secure_fec_shards_sequenced,
    encode_secure_ntp_fec_packets,
    decode_secure_ntp_fec_packets,
    encode_secure_ntp_fec_packets_sequenced,
    decode_secure_ntp_fec_packets_sequenced,
)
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
    reconstruct_with_audit,
    seal_capsule,
    verify_branch,
    verify_capsule,
)
from .channel_robust import (
    winsorize_channel_impulses,
    decode_capsule_robust,
    combine_diverse_capsules,
    combine_diversity_frames,
    decode_capsule_diverse,
)
from .aead_transport import AEADTransport, ReplayWindow, SqliteReplayWindow
from .persistent_replay import PersistentSqliteReplayWindow

__version__ = "2.2.0"
__all__ = [
    "AuthenticatedCapsule",
    "project_quantized",
    "reconstruct_from_decoded",
    "reconstruct_with_audit",
    "seal_capsule",
    "verify_branch",
    "verify_capsule",
    "AEADTransport",
    "ReplayWindow",
    "SqliteReplayWindow",
    "PersistentSqliteReplayWindow",
    "winsorize_channel_impulses",
    "decode_capsule_robust",
    "combine_diverse_capsules",
    "combine_diversity_frames",
    "decode_capsule_diverse",
    "UniversalTorusBus",
    "sample_unitary_vector",
    "sample_unitary_codebook",
    "bind",
    "unbind",
    "invert",
    "cosine_similarity",
    "HolographicThoughtCapsule",
    "JointCodebookDecoder",
    "counting_capacity_bound",
    "decode_capsule_joint",
    "resonator_factorize_3way",
    "BochnerUnitaryEncoder",
    "lightweight_text_embedding",
    "EpisodicMemoryStore",
    "fast_bind",
    "fast_unbind",
    "is_rust_ffi_active",
    "ProcrustesHeterogeneousBridge",
    "CCAHeterogeneousBridge",
    "HolographicStegoFirewall",
    "encode_ntp_uri",
    "decode_ntp_uri",
    "encode_ntp_bytes",
    "decode_ntp_bytes",
    "normalize_ntp_bytes",
    "ntp_bytes_to_uri",
    "encode_diversity_frames",
    "decode_diversity_frames",
    "FecShardSet",
    "encode_fec_shards",
    "encode_ntp_fec_shards",
    "decode_ntp_fec_shards",
    "decode_fec_packets",
    "encode_ntp_fec_packets",
    "decode_ntp_fec_packets",
    "inspect_fec_packets",
    "plan_fec_options",
    "plan_capsule_fec_options",
    "erasure_recovery_probability",
    "burst_loss_success_probability",
    "encode_secure_fec_shards",
    "decode_secure_fec_shards",
    "encode_secure_fec_shards_sequenced",
    "decode_secure_fec_shards_sequenced",
    "encode_secure_ntp_fec_packets",
    "decode_secure_ntp_fec_packets",
    "encode_secure_ntp_fec_packets_sequenced",
    "decode_secure_ntp_fec_packets_sequenced",
    "RiemannianSwarmConsensus",
    "SwarmConsensusResult",
    "SharedKeyUnitaryCipher",
    "ZeroTrustUnitaryCipher",
    "naive_euclidean_average",
    "project_to_unitary_torus",
]
