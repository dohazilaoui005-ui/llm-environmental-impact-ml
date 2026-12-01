
"""
Generateur de scenarios de simulation pour l'impact energetique des LLM.
Proprietaire : Samira
"""

import numpy as np
import pandas as pd


def generate_scenario(
    number_of_requests=100,
    model_name="gemma:2b",
    seed=42
):
    """Genere un scenario synthetique de requetes LLM."""

    if number_of_requests <= 0:
        raise ValueError("Le nombre de requetes doit etre positif.")

    rng = np.random.default_rng(seed)

    prompt_tokens = rng.integers(
        low=20,
        high=1000,
        size=number_of_requests
    )

    response_tokens = rng.integers(
        low=20,
        high=500,
        size=number_of_requests
    )

    data = {
        "request_id": np.arange(1, number_of_requests + 1),
        "model_name": model_name,
        "prompt_token_length": prompt_tokens,
        "response_token_length": response_tokens
    }

    return pd.DataFrame(data)


def compare_load_scenarios(load_levels=(100, 500, 1000, 5000)):
    """
    Compare plusieurs volumes de requetes.

    Pour chaque scenario, calcule :
    - Nombre de requetes
    - Tokens totaux des prompts
    - Tokens totaux des reponses
    - Tokens totaux
    - Moyennes des tokens
    """

    results = []

    for number_of_requests in load_levels:

        scenario = generate_scenario(
            number_of_requests=number_of_requests,
            seed=42
        )

        total_prompt_tokens = scenario["prompt_token_length"].sum()
        total_response_tokens = scenario["response_token_length"].sum()

        results.append({
            "number_of_requests": number_of_requests,
            "total_prompt_tokens": total_prompt_tokens,
            "total_response_tokens": total_response_tokens,
            "total_tokens": total_prompt_tokens + total_response_tokens,
            "average_prompt_tokens": round(
                scenario["prompt_token_length"].mean(), 2
            ),
            "average_response_tokens": round(
                scenario["response_token_length"].mean(), 2
            )
        })

    return pd.DataFrame(results)


if __name__ == "__main__":

    print("=" * 60)
    print("SIMULATION DE CHARGE LLM")
    print("=" * 60)

    results = compare_load_scenarios()

    print("\nComparaison des scenarios :\n")

    print(results.to_string(index=False))

    print("\nSimulation terminee avec succes.")
