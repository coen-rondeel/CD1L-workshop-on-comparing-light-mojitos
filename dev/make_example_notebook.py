"""Generate the example notebook from the main notebook, for development only.

``dev/sobhb_comparison_example.ipynb`` is generated: do not edit it. Edit the main
notebook ``sobhb_comparison.ipynb`` and rerun this script, so that the two stay in step.

The copy differs from the main notebook in two cells, by four text replacements. In the
settings cell (the code cell with id ``cell-04``):

1. The imports gain ``import sys``.
2. The import of ``utils.py`` is preceded by a ``sys.path`` entry for the folder above
   ``dev/``, so that the copy finds the helpers there.
3. The data paths point one folder up, at the fictitious example submissions
   ``data/sobhb_example`` and the example catalogue.

In the download cell (the markdown cell with id ``cell-02``):

4. The line about where to download the submissions is replaced by a sentence that
   says the example data is pre-generated, so that the reader can skip the step.

The copy holds no outputs and no execution counts, every cell has empty metadata, and
the notebook metadata keeps only ``kernelspec`` and ``language_info``. Cell ids, cell
types, all other sources and their order stay as in the main notebook. Run it in the
workshop environment:

    uv run python dev/make_example_notebook.py
"""

import argparse
from pathlib import Path

import nbformat

WORKSHOP_DIRECTORY = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = WORKSHOP_DIRECTORY / "sobhb_comparison.ipynb"
DEFAULT_OUTPUT = WORKSHOP_DIRECTORY / "dev" / "sobhb_comparison_example.ipynb"

KEPT_NOTEBOOK_METADATA = ("kernelspec", "language_info")

# * The type of each cell that gets replacements; the cell must have this type.
CELL_TYPES = {"cell-02": "markdown", "cell-04": "code"}

# * Pairs of (old text, new text) per cell id; each old text occurs once in its cell.
REPLACEMENTS: dict[str, tuple[tuple[str, str], ...]] = {
    # ! The old text of cell-02 copies the download line of the main notebook verbatim;
    # ! when that line changes, the script stops until this text follows.
    "cell-02": (
        (
            "Download the Mojito Light SOBHB submissions from the folder "
            "[`Inputs_from_L2/run2`]"
            "(https://nextcloud-dcc-fi-csc-okd-exchange1.2.rahtiapp.fi/apps/files/files/"
            "16991?dir=/l3c%20%282%29/Inputs_from_L2/run2) "
            "and the injection catalogue from the folder "
            "[`mojito_light_v1_0_0/catalogues`]"
            "(https://nextcloud-dcc-fi-csc-okd-globalstorage1.2.rahtiapp.fi/apps/files/files/"
            "41717?dir=/brickmarket%20%282%29/mojito_light_v1_0_0/catalogues), "
            "both on Nextcloud. The data is not public yet, so the links open only for "
            "accounts with access to these folders.\n",
            "Since the example data is pre-generated, you can ignore this step.\n",
        ),
    ),
    "cell-04": (
        (
            "import math\nimport warnings\n",
            "import math\nimport sys\nimport warnings\n",
        ),
        (
            "# The helpers of utils.py (reading, plots, row selectors); "
            "keep it next to the notebook.\n"
            "from utils import (\n",
            "# The helpers of utils.py (reading, plots, row selectors), "
            "one folder above dev/.\n"
            "sys.path.insert(0, str(Path.cwd().parent))\n"
            "from utils import (\n",
        ),
        (
            'DATA_DIRECTORY = Path("data")\n'
            'SUBMISSIONS_DIRECTORY = DATA_DIRECTORY / "sobhb"\n'
            "# Set the catalogue path to None to switch the injection overlay off.\n"
            "CATALOGUE_PATH = (\n"
            '    DATA_DIRECTORY / "catalogues" / '
            '"sobhb_cat_mojito_lite_processed_MT.hdf5"\n'
            ")\n",
            "# This copy reads the fictitious example submissions and catalogue.\n"
            'DATA_DIRECTORY = Path("../data")\n'
            'SUBMISSIONS_DIRECTORY = DATA_DIRECTORY / "sobhb_example"\n'
            "# Set the catalogue path to None to switch the injection overlay off.\n"
            'CATALOGUE_PATH = DATA_DIRECTORY / "catalogues" / '
            '"sobhb_example_catalogue.hdf5"\n',
        ),
    ),
}


def apply_replacements(cell_id: str, source: str) -> str:
    """Return the source of a cell with its replacements applied exactly once."""
    for old_text, new_text in REPLACEMENTS[cell_id]:
        occurrences = source.count(old_text)
        if occurrences != 1:
            raise SystemExit(
                f"Expected the text below once in cell {cell_id}, "
                f"found it {occurrences} times:\n{old_text}"
            )
        source = source.replace(old_text, new_text)
    return source


def make_example_notebook(notebook_path: Path, output_path: Path) -> None:
    """Read the main notebook, adapt the cells named in REPLACEMENTS, write the copy."""
    notebook = nbformat.read(notebook_path, as_version=4)
    for cell_id, cell_type in CELL_TYPES.items():
        matching_cells = [
            cell
            for cell in notebook.cells
            if cell.cell_type == cell_type and cell.get("id") == cell_id
        ]
        if len(matching_cells) != 1:
            raise SystemExit(f"Expected one {cell_type} cell with id {cell_id}.")
        matching_cells[0].source = apply_replacements(cell_id, matching_cells[0].source)
    for cell in notebook.cells:
        cell.metadata = nbformat.NotebookNode()
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    notebook.metadata = nbformat.NotebookNode(
        {
            key: notebook.metadata[key]
            for key in KEPT_NOTEBOOK_METADATA
            if key in notebook.metadata
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output_path)


def main() -> None:
    """Write the example notebook."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    make_example_notebook(arguments.notebook, arguments.output)
    print(f"Wrote {arguments.output}")


if __name__ == "__main__":
    main()
