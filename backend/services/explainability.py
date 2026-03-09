"""def generate_explanation(cancer_type, prediction, confidence):
    return {
        "cancer_explanation": f"The model detected {prediction} with {confidence*100:.1f}% confidence.",
        "symptoms": ["Symptom generation pending"],
        "risk_factors": ["Risk factor analysis pending"],
        "precautions": ["Precaution advice pending"],
        "when_to_consult": "Consult a medical professional for confirmation.",
        "medical_disclaimer": (
            "This AI system does not provide medical diagnosis. "
            "Always consult a certified doctor."
        )
    }
"""

# backend/services/explainability.py
from openai import OpenAI
import json

client = OpenAI(api_key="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")

SYSTEM_PROMPT = """
You are a medical AI assistant.

Rules:
- Educational purpose only
- No diagnosis or treatment
- No certainty claims
- Use professional, neutral tone
- Output STRICT JSON only
- Follow the schema exactly
"""

def generate_explanation(cancer_type, prediction, confidence):
    user_prompt = f"""
Generate a detailed medical explainability for an AI-based cancer detection system.

Context:
- Cancer type: {cancer_type}
- Model prediction: {prediction}
- Confidence: {confidence*100:.1f}%

Return JSON EXACTLY in this format:

{{
  "cancer_explanation": "Brief explanation of what this condition means(min 5 sentences)",
  "common_symptoms": ["list at least 4 items"],
  "possible_causes": ["list at least 3 items"],
  "risk_factors": ["list at least 4 items"],
  "imaging_characteristics": ["How this cancer typically appears in medical images (3–4 points)"],
  "preventive_measures": ["list at least 4 items"],
  "recommended_next_steps": ["list at least 3 items"],
  "when_to_consult": "Clear guidance on when to see a doctor",
  "medical_disclaimer": "Strict medical disclaimer"
}}
"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.4
        )

        content = response.choices[0].message.content.strip()
        return json.loads(content)

    except Exception as e:
        print("❌ Explainability error:", e)

        return {
            "cancer_explanation": f"The model detected {prediction} with {confidence*100:.1f}% confidence.",
            "common_symptoms": ["Information unavailable"],
            "possible_causes": ["Information unavailable"],
            "risk_factors": ["Information unavailable"],
            "imaging_characteristics": ["Information unavailable"],
            "preventive_measures": ["Information unavailable"],
            "recommended_next_steps": ["Consult a medical professional"],
            "when_to_consult": "Consult a certified doctor for confirmation.",
            "medical_disclaimer": (
                "This AI system does not provide medical diagnosis. "
                "Always consult a certified healthcare professional."
            )
        }
