from dataclasses import dataclass
from typing import Optional

@dataclass
class ExplainabilityInput:
    cancer_domain: str          # "brain" | "breast" | "lung" | "skin"
    predicted_class: str        # "glioma", "malignant", "benign", "normal"
    confidence: float           # 0.0 – 1.0
    image_type: str             # "MRI" | "Mammogram"
    gradcam_summary: Optional[str] = None

@dataclass
class ExplainabilityOutput:
    cancer_explanation: str
    visual_evidence: str
    symptoms: list
    precautions: list
    next_steps: list
    confidence_interpretation: str
    limitations: str
    disclaimer: str
