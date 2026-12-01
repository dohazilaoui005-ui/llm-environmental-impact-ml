
"""
Visualisation des scenarios de charge LLM.
Proprietaire : Samira
"""

from pathlib import Path

import matplotlib.pyplot as plt

from src.simulation.scenario_generator import compare_load_scenarios


def plot_total_tokens(results):
    """Graphique du volume total de tokens selon la charge."""

    plt.figure(figsize=(10, 6))

    plt.plot(
        results["number_of_requests"],
        results["total_tokens"],
        marker="o",
        linewidth=2
    )

    plt.title("Evolution du volume total de tokens")
    plt.xlabel("Nombre de requetes")
    plt.ylabel("Nombre total de tokens")
    plt.grid(True)
    plt.tight_layout()

    return plt.gcf()


def plot_token_comparison(results):
    """Compare les tokens des prompts et des reponses."""

    plt.figure(figsize=(10, 6))

    plt.plot(
        results["number_of_requests"],
        results["total_prompt_tokens"],
        marker="o",
        label="Tokens des prompts"
    )

    plt.plot(
        results["number_of_requests"],
        results["total_response_tokens"],
        marker="o",
        label="Tokens des reponses"
    )

    plt.title("Comparaison prompts et reponses")
    plt.xlabel("Nombre de requetes")
    plt.ylabel("Nombre total de tokens")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    return plt.gcf()


def generate_all_plots():
    """Genere et sauvegarde les graphiques."""

    results = compare_load_scenarios()

    output_folder = Path("reports/figures")
    output_folder.mkdir(parents=True, exist_ok=True)

    # Graphique 1
    figure1 = plot_total_tokens(results)

    figure1.savefig(
        output_folder / "total_tokens_vs_requests.png",
        dpi=300
    )

    plt.close(figure1)

    # Graphique 2
    figure2 = plot_token_comparison(results)

    figure2.savefig(
        output_folder / "prompt_vs_response_tokens.png",
        dpi=300
    )

    plt.close(figure2)

    print("Graphiques generes avec succes !")
    print("Emplacement :", output_folder.resolve())


if __name__ == "__main__":
    generate_all_plots()
