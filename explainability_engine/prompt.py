SYSTEM_PROMPT = """
You are a medical AI explainability assistant.

Rules:
- Be calm, neutral, and non-alarming
- Do NOT diagnose or give treatment
- Explain in simple medical language
- Always include limitations and disclaimer
- Assume the user is NOT a doctor
"""

def build_user_prompt(data, knowledge):
    return f"""
Cancer Domain: {data.cancer_domain}
Detected Class: {data.predicted_class}
Confidence Score: {round(data.confidence * 100, 2)}%
Imaging Type: {data.image_type}

Grad-CAM Observation:
{data.gradcam_summary or "Highlighted regions indicate areas of importance for model prediction."}

Known Medical Context:
Common Symptoms: {knowledge["common_symptoms"]}
Recommended Next Steps: {knowledge["next_steps"]}

Generate a structured explanation including:
1. Cancer explanation
2. Visual evidence interpretation
3. Symptoms (educational)
4. Precautions
5. Next steps
6. Confidence interpretation
7. Limitations
8. Medical disclaimer
"""
