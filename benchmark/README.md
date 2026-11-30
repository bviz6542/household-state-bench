# Benchmark definitions

`definitions/` contains the editable five-case design, source protocol anchors,
and expected public/private projections used by the portable compiler.

These are **blueprints**, not Habitat episode datasets. A definition with
`native_ready: false` cannot be launched as a native task. Case identifiers
9501–9505 describe the task family; they do not identify a historical run or
authorize reusing its seeds and results.

The package includes the same inputs as resources so CPU validation also works
from an installed wheel without the original author's directory tree. Edit the
repository definitions as the authoring input; keep the packaged resources in
sync and verify the source hashes before publishing a package.
