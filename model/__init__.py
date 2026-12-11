"""Generator models for AgenTwin.

The generator is the Simulate component of the Plan--Simulate--Check--Revise
loop; the model interface and unified representation follow the Methodology
section of the paper ("Problem Setup and Unified Representation" and
"Plan--Simulate--Check--Revise Loop").
"""
from .base import (
    BaseGenerator,
    VisitSequenceDataset,
    collate_visit_seq,
    encode_visit,
    encode_baseline,
    D_AE, D_CM, D_TX, D_LAB, D_LAB_GRADE, D_DT, D_VISIT, D_BASELINE,
    SOC_LIST, ATC_LIST, DRUG_CLASSES, LAB_LIST,
)
from .mlp_generator import MLPGenerator
from .transformer_cpm import TransformerCPMGenerator
from .baselines import TWINReproGenerator, EHRPDReproGenerator, HALOReproGenerator


MODEL_REGISTRY = {
    "mlp": MLPGenerator,
    "transformer_cpm": TransformerCPMGenerator,
    "twin_repro": TWINReproGenerator,
    "ehrpd_repro": EHRPDReproGenerator,
    "halo_repro": HALOReproGenerator,
}


def build_model(name: str, **kwargs) -> BaseGenerator:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](**kwargs)


__all__ = [
    "BaseGenerator", "VisitSequenceDataset", "collate_visit_seq",
    "encode_visit", "encode_baseline", "build_model", "MODEL_REGISTRY",
    "MLPGenerator", "TransformerCPMGenerator",
    "D_AE", "D_CM", "D_TX", "D_LAB", "D_LAB_GRADE", "D_DT", "D_VISIT", "D_BASELINE",
    "SOC_LIST", "ATC_LIST", "DRUG_CLASSES", "LAB_LIST",
]
