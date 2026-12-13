# Semantic splats: capture, lifting, part maps (Section 5.1)

This stage turns a capture of a **reference instance** into a *part map*: per-Gaussian part identities,
part frames, multi-view DINOv2 descriptors and a part-adjacency graph. Authoring (5.2) anchors content
to these parts, and transfer (5.3) matches them on other instances.

## Inputs

An instance folder holds the same layout whether the data is real or procedural:

```
<instance>/
  splat.ply              3DGS PLY in the INRIA layout (any 3DGS trainer)
  train/cameras.json     poses of the training images, in the splat's world frame
  train/rgb/<name>.png   the training images
  test/...               a few held-out views (for the view-consistency check)
  object.json            optional: ground truth for synthetic data or annotated targets
```

`cwar.io.cameras.load_cameras` also reads INRIA `cameras.json`, COLMAP text models and nerfstudio
`transforms.json`. The poses must be in the same frame as the splat. INRIA's `train.py` output already is. For nerfstudio's splatfacto,
export the splat with `ns-export gaussian-splat` and use the `transforms.json` the model was trained on.

### Capturing a real object

1. Walk around the object with a phone, two to three rings at different heights, 60 to 120 s of 4K
   video. Keep the object fully in frame; avoid motion blur.
2. Check the video and get the frames and poses:

   ```bash
   pip install -e .[capture]                      # OpenCV + pycolmap
   python -m cwar capture path/to/IMG_1234.MOV --out captures
   ```

   This keeps the sharpest frame in every half second, runs COLMAP on them and writes
   `captures/IMG_1234/report.md`: device and lens, blur, registered frames, rings and elevations,
   azimuth gaps and the stretches of video that did not register (`cwar.capture`). A step video or an
   extra pass is placed in its scan's frame with
   `python -m cwar capture captures/IMG_1234 captures/IMG_1240 --joint machine1 --out captures`: the
   clips are matched against each other and each clip's own model is mapped onto the scan's through
   the 3D points they share, and the report says whether those points lie on the machine (it did not
   move) or only on the room. A single joint COLMAP model is not used; on real captures it rebuilt the
   scan wrongly with a low reprojection error. Give a step video filmed with the same phone and zoom
   as its scan the scan's focal length (`--focal 1661`): close, one-sided footage barely constrains it.
   Then train 3DGS on `captures/<name>/work/frames` and the model in `work/sfm/sparse/<id>` (INRIA,
   gsplat or splatfacto, 30k iterations), leaving out frames the report lists as registered below the
   table top.
3. Crop the splat to the object: `GaussianCloud.crop(lo, hi)` or any splat editor. Gravity should be
   +Y: the runtime and the default label placement assume Y up.
4. Copy the PLY, `cameras.json` and the images into the layout above.

## Lifting

```bash
python -m cwar lift data/synth/bicycle/ref --masks sam --features dinov2
```

`cwar.lifting.lift.Lifter` performs these steps without any training:

1. **Votes.** Every training view is rasterized once with the pure-PyTorch tile rasterizer
   (`cwar.gs.raster`). It pulls the one-hot SAM mask signal and PCA-reduced DINOv2 features back onto
   the Gaussians through the exact 3DGS blending weights. This is the closed form behind FlashSplat and
   LUDVIG.
2. **Visibility.** A Gaussian counts as observed in a view only if the peak transmittance in front of
   it is at least 0.2. Occluded Gaussians otherwise inherit the occluder's mask through a sliver of
   blending weight.
3. **Association.** Masks have arbitrary ids per view. They are associated across views by 3D overlap
   along a camera tour, which is greedy, Gaga-style association.
4. **Split check.** An early SAM mask that merged two parts produces one group that later masks of
   both parts join. Such a group is consistently divided between two masks across views, so it is cut
   along the leading singular vector of that split pattern.
5. **Cleanup.** Spatial connected components, removal of tiny parts, kNN label propagation, and a
   re-vote of all masks against the partition.
6. **Part map.** Object-aligned part boxes (the anchor frame), PCA OBBs, multi-view part descriptors
   pooled inside each part's rendered footprint, and a contact-based adjacency graph.

Why mask-level association rather than local agreement statistics: evidence between neighbouring
Gaussians across a junction is biased. Junction pixels are often unlabelled when SAM separates two
parts, but covered when SAM merges them, so per-edge statistics fuse parts. Both alternatives were
implemented and measured during development (see the benchmark below) and were dropped.
`--assoc masks` keeps a 3D-IoU mask-graph variant for comparison.

### Lifting quality on procedural data

Bicycle reference, 48 views at 640x480, scored against ground-truth parts (mean best IoU over
observable parts, adjusted Rand index):

| masks | association | mean IoU | ARI |
|---|---|---|---|
| ground truth | greedy + split | 0.86 | 0.90 |
| ground truth with SAM-like corruption (merges, splits, drops, eroded edges) | greedy + split | 0.68 | 0.74 |
| SAM ViT-B on the renders | greedy + split | 0.37 | 0.38 |

The SAM row is limited by SAM, not by the lifting. On these renders SAM never segments the thin stays
and labels each wheel as one disc. Real captures at phone resolution give SAM far more pixels per part.
The authoring tool can merge parts and rename them, which fixes over-segmentation by hand.

### SAM

`cwar.perception.sam_amg.FastSamAMG` reimplements SAM's automatic mask generator on transformers'
`SamModel`. It uses a point grid, three masks per point, predicted-IoU and stability filtering, box
NMS, optional crop layers, and fp16 on CUDA. It runs at about 2.3 s per 640x480 image on an RTX 4060
Laptop GPU; the generic transformers `mask-generation` pipeline was far slower in our runs. Masks are
cached under `<split>/sam/`.

## View-consistency check (the ComplicitSplat measurement)

```bash
python -m cwar consistency data/synth/bicycle/ref --masks sam
```

On held-out views, `cwar.lifting.consistency` reports three things:

- **Rendered agreement.** Rendered part labels are matched (Hungarian on IoU) to fresh masks, giving a
  per-part IoU and pixel accuracy.
- **Identity consistency.** For each Gaussian, the share of held-out views in which the mask it falls
  in maps to its own part.
- **View dependence.** Each part's spherical-harmonic energy relative to DC, plus the dispersion of its
  DINOv2 descriptor across viewpoints.

Parts that are outliers on view dependence are flagged. Their appearance, and any descriptor matching
against them, changes with viewpoint, which is exactly what a ComplicitSplat-style camouflage exploits.
The report goes to `lifted/consistency.json` and its summary into the part map metadata.

## Outputs

`<instance>/lifted/partmap.json` + `partmap.npz` (`cwar.lifting.parts.PartMap`):

| field | meaning |
|---|---|
| `gaussian_part` (N) | part id per Gaussian, -1 unassigned |
| `parts[i].box_center`, `box_half` | object-aligned part box: the anchor frame |
| `parts[i].obb_*` | PCA oriented box (highlighting) |
| `descriptors` (P,D) | mean DINOv2 descriptor per part |
| view descriptors | up to 12 per part, from the best-observed views |
| `contact` / `adjacency` | Gaussians of part a touching part b; strength in [0,1] |
| `meta.gt_eval` | synthetic data only: lifting scored against ground truth |

`python -m cwar export <instance> --out data/instances/<cat>/<inst>` writes the runtime assets:
`splat.cwsplat` (positions, covariances, colours, part ids) and `partmap.json` (part frames, adjacency,
up to 400 surface samples per part, registration landmarks). Use `--gt` for a target instance whose
parts were annotated rather than lifted.

## Procedural data (for testing and piloting)

`cwar.synth` builds three parametric categories with ground-truth parts. Each has deliberately repeated
parts:

- **Bicycle:** left and right cranks, pedals, levers and stays; front and rear wheels.
- **Espresso machine:** a row of identical buttons and two identical knobs.
- **Cabinet:** two doors, four identical hinges and two handles.

Instances vary in proportions, colours, articulation (crank angle, open doors) and optional parts.
`python -m cwar synth` renders capture-style training views and held-out views. It also renders
headset-style live frames over cluttered backgrounds, with ground-truth part maps and depth.
