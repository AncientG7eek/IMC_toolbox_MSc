import typer

from imc_curator import __version__
from imc_curator.commands.init import init
from imc_curator.commands.inspect import inspect
from imc_curator.commands.populate import populate
from imc_curator.commands.examine import examine
from imc_curator.commands.extract import extract
from imc_curator.commands.curate import curate
from imc_curator.commands.finalize import finalize
from imc_curator.commands.preprocess import preprocess
from imc_curator.commands.adapt import adapt
from imc_curator.commands.generate import generate
from imc_curator.commands.delete_dataset import delete_dataset
from imc_curator.commands.visualize_tiff import visualize_tiff
from imc_curator.error_handling import handle_user_errors


app = typer.Typer(
    name="imc-curator",
    help="Tools for curating imaging mass cytometry datasets.",
)


@app.callback(invoke_without_command=True)
def main(
    version: bool = typer.Option(
        False,
        "--version",
        help="Show the installed version and exit.",
        is_eager=True,
    ),
) -> None:
    """Curate Imaging Mass Cytometry datasets."""
    if version:
        typer.echo(f"imc-curator {__version__}")
        raise typer.Exit()


app.command()(handle_user_errors(init))
app.command()(handle_user_errors(inspect))
app.command()(handle_user_errors(populate))
app.command()(handle_user_errors(examine))
app.command()(handle_user_errors(extract))
app.command()(handle_user_errors(curate))
app.command()(handle_user_errors(finalize))
app.command()(handle_user_errors(preprocess))
app.command()(handle_user_errors(adapt))
app.command(name="generate")(handle_user_errors(generate))
app.command(name="generate-experiment", hidden=True)(
    handle_user_errors(generate)
)
app.command()(handle_user_errors(delete_dataset))
app.command(name="visualize-tiff")(handle_user_errors(visualize_tiff))
