import typer

from imc_curator.services.adapt.base import ModelConfig
from imc_curator.services.adapt.immuvis import ImmuvisConfig
from imc_curator.completion import complete_models
from imc_curator.errors import CuratorUserError


MODEL_CONFIGS: dict[str, ModelConfig] = {
    ImmuvisConfig.model_name: ImmuvisConfig(),
}


def adapt(
    model: str = typer.Argument(
        ...,
        help="Name of the ML model to adapt the curated database for.",
        autocompletion=complete_models,
    ),
) -> None:
    """Generate model-specific config files from curated marker tables."""
    model_key = model.strip().casefold()
    config_instance = MODEL_CONFIGS.get(model_key)

    if config_instance is None:
        available = ", ".join(sorted(MODEL_CONFIGS))
        raise CuratorUserError(
            f"No adapt module is available for model {model!r}.\n\n"
            f"Available models:\n  {available}"
        )

    typer.echo(config_instance.adapt())
