"""
HoloNeuralese — Unitary Holographic Neuralese Protocol & Compositional Thought Engine.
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
from .procrustes_bridge import ProcrustesHeterogeneousBridge
from .stego_firewall import HolographicStegoFirewall
from .capsule import encode_ntp_uri, decode_ntp_uri

__version__ = "0.1.0"
__all__ = [
    "sample_unitary_vector",
    "sample_unitary_codebook",
    "bind",
    "unbind",
    "invert",
    "cosine_similarity",
    "HolographicThoughtCapsule",
    "resonator_factorize_3way",
    "ProcrustesHeterogeneousBridge",
    "HolographicStegoFirewall",
    "encode_ntp_uri",
    "decode_ntp_uri",
]
