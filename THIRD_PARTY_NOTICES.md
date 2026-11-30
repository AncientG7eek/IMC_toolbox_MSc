# Third-party notices

This repository includes original glue code and adapted research code from the
author's ImmuVis analysis work.

## Gated ABMIL

The gated ABMIL implementation under
`clinical_classification/src/abmil/models/ABMIL/` and the adapted runner under
`clinical_classification/src/abmil/src/` were carried over from the ImmuVis
analysis codebase:

https://github.com/dav3794/multiplex-image-model

The external ImmuVis `pyproject.toml` identifies the project as MIT. The
supplied MIT notice is reproduced in `LICENSE` and in the clinical package's
licence files. Archive the upstream source URL and exact source commit with any
public release.

The separate VirTues checkout is CC BY-NC-ND 4.0 and is not vendored in this
package.

## External foundation model

The ImmuVis architecture, pretraining code and weights are not included in this
repository. They remain external dependencies with their own licence. The
adapter in `clinical_classification/examples/immuvis_adapter.py` is only a
bridge to an external installation.

## Datasets

Danenberg, Cords, Jackson and other IMC datasets remain subject to their
original access conditions, licences and clinical-data policies. No dataset is
redistributed in this repository.

## Dependencies

All Python dependencies retain their own licences. The main direct dependencies
are listed in the two `pyproject.toml` files.
