# Turning physical objects into study tasks

A task is `<guidance id>@<category>/<target instance>`: guidance authored on a reference instance,
performed on a different physical instance. The demo uses procedural objects; for the studies, repeat
these steps with real ones.

1. **Capture** the reference and every target instance (`docs/pipeline.md`). Keep the targets in the
   positions they will have in the study room.
2. **Lift the reference** and export it:

   ```bash
   python -m cwar lift captures/bicycle/ref --masks sam --features dinov2
   python -m cwar consistency captures/bicycle/ref --masks sam
   python -m cwar export captures/bicycle/ref --out data/instances/bicycle/ref
   ```

   Fix over-segmentation in the authoring tool (merge) and give every part you will anchor to a
   **name** and a **concept**. Repeated parts share a concept (`pedal` for both pedals). Concepts are
   what make a substitution count as "semantic, repeated".
3. **Author the guidance** in the authoring tool (`/?mode=author&instance=bicycle/ref`), one step per
   instruction, then save it as `data/guidance/<id>.json`.
4. **Annotate every target.** The runtime needs the target's parts in its own frame, with the **same
   names** as the reference parts the guidance uses, because the plan's ground truth is "the target
   part with this name". Lift the target the same way and rename its parts in the authoring tool, or
   label them by hand. Then add at least four registration landmarks on rigid, well-spread points.
   Export with `cwar export ... --out data/instances/bicycle/t1`; the part map's role is `target` once
   annotated.
5. **Check feasibility.** `cwar plan` drops a step whose part is missing on a target. It also only
   injects a semantic error on a step whose part has a plausible confuser (same concept or adjacent).
   `counterbalancing.csv` shows how many manipulations each block received.
6. **Safety review.** Walk through every step with every possible substitution: an instruction shown
   on the wrong part must still be harmless to perform. Keep objects unpowered and free of hot
   surfaces, liquids and sharp edges.

Recommended task shape (Section 6): 8 to 12 steps per block, with the manipulated steps spread over
parts with repeated instances and neighbours. Give each task its own target instance or its own region
of an object, so blocks do not teach each other.
