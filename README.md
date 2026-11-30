# IMC Toolbox

This repository contains two related projects.

## `imc_curator/`

The curation package and command-line interface. It discovers, reviews,
extracts and finalises heterogeneous Imaging Mass Cytometry datasets into a
shared curated database.

```bash
cd imc_curator
pip install -e .
imc-curator --help
```

See [`imc_curator/README.md`](imc_curator/README.md) for installation,
configuration and the full workflow.

## `clinical_classification/`

The downstream clinical classification experiments. It consumes curated
images, clinical tables, crop embeddings and a user-provided foundation-model
adapter. The foundation model itself, including architecture code, training
scripts and weights, remains external.

The project contains:

- frozen and fine-tuned clinical benchmarks;
- classical and mask/single-cell feature benchmarks;
- EDoctor hierarchical prediction;
- ABMIL experiment code;
- result analysis and plotting;
- configuration, Slurm and reproduction templates.

See [`clinical_classification/README.md`](clinical_classification/README.md)
for the plug-in guide and
[`clinical_classification/REPRODUCE_THESIS.md`](clinical_classification/REPRODUCE_THESIS.md)
for the thesis reproduction protocol.

## Development

Each subproject is an independent Python package with its own
`pyproject.toml`, tests and environment. Run commands from the relevant
subdirectory.

## License and citation

This repository is released under the MIT License. See [`LICENSE`](LICENSE)
and [`CITATION.cff`](CITATION.cff). Third-party provenance and dataset terms
are described in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
