# CD1L workshop: comparing global-fit posteriors

Notebooks for a first look at the submissions of the LISA common dataset Mojito Light (CD1L).
They compare the posteriors that different global fits found for the same sources, with the
package [mixed-signals](https://github.com/coen-rondeel/mixed-signals).

| Notebook | Sources |
| --- | --- |
| `sobhb_comparison.ipynb` | Stellar-origin binary black holes (SOBHBs) |
| `mbhb_comparison.ipynb` | Massive black-hole binaries (MBHBs) |
| `emri_comparison.ipynb` | Extreme mass-ratio inspirals (EMRIs) |

Each notebook runs the analysis section by section: matching the sources across submissions,
plots side by side, how Gaussian each posterior is, whitening, and the comparison metrics.

## Install

You need Python 3.12 or 3.13 on a Mac with Apple silicon, Linux or Windows (only macOS has been
tested). JAX publishes no packages for Intel Macs, and two dependencies have no packages for
Python 3.15 yet. JAX runs on the CPU, so no GPU is needed (GPU has not been tested). Both routes
fetch mixed-signals and ott-jax from GitHub, so git must be installed.

Start with cloning this repository locally to a specific folder:

```bash
git clone https://github.com/coen-rondeel/CD1L-workshop-on-comparing-light-mojitos.git cd1l_workshop
cd cd1l_workshop
```

To keep your own changes on GitHub, fork the repository first and clone your fork instead. 

With [uv](https://docs.astral.sh/uv/), one command builds the environment from the lock file.
The file `.python-version` makes uv use Python 3.13, which it downloads if needed:

```bash
uv sync
uv run jupyter lab
```

Without uv, create the environment with Python 3.12 or 3.13 (check with `python3 --version`; the
system Python of macOS is too old). `requirements.txt` holds the same package versions as the
lock file:

```bash
python3.13 -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Both pin mixed-signals and ott-jax to commits on GitHub. A plain install of mixed-signals from
GitHub would take ott-jax 0.6.0 from PyPI instead of the commit that mixed-signals is tested with.

## Data

Download the Mojito Light submissions from the folder
[`Inputs_from_L2/run2`](https://nextcloud-dcc-fi-csc-okd-exchange1.2.rahtiapp.fi/apps/files/files/16991?dir=/l3c%20%282%29/Inputs_from_L2/run2)
and the injection catalogues from the folder
[`mojito_light_v1_0_0/catalogues`](https://nextcloud-dcc-fi-csc-okd-globalstorage1.2.rahtiapp.fi/apps/files/files/41717?dir=/brickmarket%20%282%29/mojito_light_v1_0_0/catalogues),
both on Nextcloud. The links open only for accounts with access to these folders.

Since the data is not public yet, you will have to copy the data to your workspace making
sure the following structure is kept. Put the files under `data/`:

```text
data/
├── catalogues/
│   ├── sobhb_cat_mojito_lite_processed_MT.hdf5
│   ├── mbhb_cat_mojito_lite_processed_MT_rounding_fixed.hdf5
│   └── emri_cat_mojito_lite_processed_MT.hdf5
├── sobhb/
│   └── <global fit>/
│       ├── <index file>.h5
│       └── <posterior folder>/<posterior file>.h5
├── mbhb/
│   └── <global fit>/
│       ├── <index file>.h5
│       └── <posterior folder>/<posterior file>.h5
└── emri/
    └── <global fit>/
        ├── <index file>.h5
        └── <posterior folder>/<posterior file>.h5
```

Each folder in `data/sobhb/`, `data/mbhb/` and `data/emri/` is one submission, named after its
global fit. The index file holds the detection table `sources/detection`, whose column
`posterior_file` names the posterior files relative to the index file. The catalogues are optional:
they add the injected values to the plots and let Section 1 check the source labels that each
submission recorded.

The repository ships fictitious example data: three submissions in `data/sobhb_example/` and
the catalogue `data/catalogues/sobhb_example_catalogue.hdf5`. They describe no LISA data set.
`dev/sobhb_comparison_example.ipynb` runs the SOBHB notebook on them, so the analysis can be
tried before the real files arrive. On a laptop CPU, this run takes about 24 minutes, mostly in
Sections 3 and 5.

## For developers

`dev/` holds tools for the developers of the workshop; participants do not need them.

- `dev/make_sobhb_example_catalogue.py` writes the example catalogue from values set by hand
  inside the run 2 prior.
- `dev/make_sobhb_standins.py` writes synthetic SOBHB submissions in the level-2 layout into
  `data/sobhb_example/`, centred on the example catalogue. They hold planted problems, listed in
  the docstring of the script.
- `dev/make_example_notebook.py` writes `dev/sobhb_comparison_example.ipynb` from
  `sobhb_comparison.ipynb`. The copy reads the example data and differs only in its download
  and settings cells, so edit the main notebook and run the script again; do not edit the copy.

`utils.py` holds the helper functions of the notebooks: they read the submissions, draw the
plots behind the dropdowns and build the row selectors. The notebooks import it, so it must stay
next to them. The steps of the analysis stay in the notebook cells.

The notebooks are kept without outputs. Clear them before a commit:

```bash
uv run jupyter nbconvert --clear-output --inplace \
    --ClearMetadataPreprocessor.enabled=True \
    --ClearMetadataPreprocessor.preserve_nb_metadata_mask=kernelspec \
    --ClearMetadataPreprocessor.preserve_nb_metadata_mask=language_info \
    *.ipynb dev/*.ipynb
```

The metadata options also remove the saved widget state, which holds rendered plots, and the
execution timings of the cells; `--clear-output` alone keeps both.
