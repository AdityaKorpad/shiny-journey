from schemas import ExplainabilityInput, ExplainabilityOutput
from medical_knowledge import CANCER_KNOWLEDGE
from prompt import SYSTEM_PROMPT, build_user_prompt

def generate_explanation(llm_client, input_data: ExplainabilityInput) -> ExplainabilityOutput:
    knowledge = CANCER_KNOWLEDGE[input_data.cancer_domain]

    user_prompt = build_user_prompt(input_data, knowledge)

    response = llm_client.chat(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt
    )

    return ExplainabilityOutput(
        cancer_explanation=response["cancer_explanation"],
        visual_evidence=response["visual_evidence"],
        symptoms=response["symptoms"],
        precautions=response["precautions"],
        next_steps=response["next_steps"],
        confidence_interpretation=response["confidence_interpretation"],
        limitations=response["limitations"],
        disclaimer=response["disclaimer"]
    )
