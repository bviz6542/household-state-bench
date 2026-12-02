# Dinner full112 Qwen27B numeric binding V2

The first latest-Dinner attempt initialized Habitat but stopped before its first
model request with `Three finite native coordinates required`. The original
inner stack was not saved. The source path supplies `list(numpy_array)` anchors;
these contain NumPy scalars, whereas the shared public-point validator accepts
only builtin `int`/`float`. This is a source-supported diagnosis, not a replay of
the consumed seed or a Qwen performance result.

V2 converts those supplied public-anchor values to finite builtin floats before
the unchanged V1 exporter runs. It does not move anything in Habitat or change
the full112 task, motions, 17 actions, three images, own-eight-ACK window,
900-second horizon, 64-choice limit, 192-token generation, or non-thinking mode.
The V1 worker and bridge remain byte-for-byte preserved. The new worker reuses
their existing group/ownership/close contract and pins both versions. V2 also
saves an exclusive inner traceback if native execution fails, without replacing
the original error or skipping owned-environment cleanup.

Five new CPU tests cover NumPy scalar conversion, invalid-coordinate rejection,
unchanged public-image request construction, error/cleanup evidence, and the
V2-only source gate. No simulator/model was run by these tests. ROOT must still
obtain the actual Native3.9 CPU-only representation proof, independent source
review, fresh-seed inventory, prospective freeze and exclusive GPU0 group before
a new manual attempt. The V1 seed and failure evidence must not be reused.
