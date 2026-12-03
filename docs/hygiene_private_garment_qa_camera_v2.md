# Hygiene V2 private garment QA view

The closed reference107040017 completed six works, then stopped at the actual
clothing visibility gate. Left upper-arm part390 had no new object-ID/RGB pixels
in either private QA view. The other six parts had at least four pixels in one
view; right upper-arm391 had exactly four in the front view. The before/after
native arrays, fixed camera matrices and actual seven-part bindings remain the
evidence. The run is not relabelled successful.

The actual sleeve vertices project inside both images, and the stored world
matrices match their bone bindings. Its projected surface was instead rendered
as human317 or torso389. This does not distinguish self-occlusion from a sleeve
buried inside the skinned avatar: the binding contract does not measure skin
clearance. The [selected evidence](evidence/hygiene_private_garment_qa_v2/actual_failed_visibility_and_camera_geometry_v1.json)
records that limitation.

The [new private profile](../benchmark/scenarios/after_work_hygiene_v2/garment_qa_camera_authoring_v2.json)
changes only `/garment_qa_cameras/oblique/eye/0`. Both original QA eyes were on the
same X side of the left sleeve. An exact mirror was rejected on CPU because its
eye is inside the saved window-frame207 bounds and its segment crosses curtain189.
The single replacement is derived from that actual curtain's minimum X minus a
fixed0.10m room-interior clearance: **−0.5382550716400146m**. All other camera
values remain identical. The new point and fourteen segments to the actual
sleeve AABB's corners/face centres clear the available231 prior static bounds
and thirteen current furniture/fixture bounds. These coarse bounds are not
current native rays, stage-triangle clearance or skinned-body visibility proof.

This is one prospective complementary-view test. It changes neither garments,
bindings, actor poses, physical task rules nor the three model-input cameras.
Exactly two private QA views, minimum four new changed pixels per part and the
original RGB-change threshold remain mandatory. Actual rendering must still
qualify every part. A further failure is preserved; it calls for surface-backed
asset diagnosis rather than camera/threshold success search. Even a pixel pass
does not establish visually convincing pajamas or cloth simulation.

ROOT can copy the existing bounded-cache controls to a fresh file without a new
helper. Read the exact published-main profile and preserve every other control:

```python
before = json.loads(prior_controls.read_text(encoding="utf-8"))
profile = json.loads(profile_path.read_text(encoding="utf-8"))
assert before["garment_qa_cameras"] == profile["prior_garment_qa_cameras"]
after = copy.deepcopy(before)
after["garment_qa_cameras"] = copy.deepcopy(profile["garment_qa_cameras"])
same = copy.deepcopy(after)
same["garment_qa_cameras"]["oblique"]["eye"][0] = before["garment_qa_cameras"]["oblique"]["eye"][0]
assert same == before
with fresh_controls.open("x", encoding="utf-8") as stream:
    json.dump(after, stream, indent=2, ensure_ascii=False, allow_nan=False)
    stream.write("\n")
```

The existing strict geometry/full-reference builders then pin the fresh controls
and exact main source. This copy is authoring input, not native validation. All
new execution and seed reservation remain ROOT's explicit actions.
