# Branches and releases

`main` is the release branch. A `support/` branch, when one exists, carries
fixes for an earlier release. Keep experiments with a new Isaac version on a
separate branch until the [compatibility record](docs/ISAAC_COMPATIBILITY.md)
identifies the versions tested and the results obtained.

## Before tagging

A test of the plume can be made without Isaac. A test of a mounted sensor
requires a running scene. Record which experiment was made, on which
installation, and with what result.

- Run the [local checks](CONTRIBUTING.md#local-checks), including the slow
  plume tests and the distribution build. Investigate any change in the
  plume statistics before release.
- For changes to `scentience_isaaclab`, run `scripts/check_isaaclab_contract.py`
  and `scripts/check_isaaclab_binding.py` against the selected Lab version.
  Mark any integration awaiting a live test as such.
- Use tags of the form `vMAJOR.MINOR.PATCH`. Compare the tag with
  `pyproject.toml` and [CITATION.cff](CITATION.cff). CI does not check their
  agreement. Record the changes and the evidence in the [changelog](CHANGELOG.md).

## Software DOI

The [existing Zenodo draft for MORobo 2.5.1](https://zenodo.org/uploads/25509092)
is for maintainers with access to the deposit. Use the reserved
[version DOI](https://doi.org/10.5281/zenodo.25509092) in public citations.

Attach the source ZIP for the final `v2.5.1` tag to this draft. Check the
title, authors, version and release date against [CITATION.cff](CITATION.cff)
and the rights statement against the [repository terms](docs/LICENSES_AND_PROVENANCE.md).
Publish the draft and verify that the DOI resolves to the release. Enabling
automatic archiving for the same tag risks creating a second record.

For subsequent releases use **New version** on the Zenodo record. Reserve
the version DOI before tagging and include it in the README and citation.
