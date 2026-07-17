# GitHub upload checklist

- [ ] Copy this directory into the public GLASS repository.
- [ ] Retain the parent repository license and add third-party citations.
- [ ] Confirm that `core_snapshot/` matches the public GLASS release to be tagged.
- [ ] Run `python tools/validate_package.py` from the package root.
- [ ] Review `MANIFEST.tsv` and commit it with the code.
- [ ] Do not add files matched by `.gitignore`.
- [ ] Add a link from the parent repository README to `docs/EXPERIMENT_INDEX.md`.
- [ ] Create a release/tag that matches the revised manuscript submission.
- [ ] Update the manuscript only after the public commit or release is visible.

