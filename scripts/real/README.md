# Real-capture pipeline

These scripts ran the whole pipeline on two real espresso machines on 2026-12-14. The chain went from phone video to steps shown in the app's desktop simulation. The Hamilton Beach (`captures/IMG_0030`) is the reference and the De'Longhi (`captures/IMG_0031`) is the target. The outputs, figures and results are in `data/results/real/` (see its README), which is gitignored.

Run everything from the repo root. The GPU steps use a separate environment, `..\.venv-gpu`, outside the repo; see `requirements-gpu.txt` to recreate it. SAM and DINOv2 weights are read from `CWAR_MODELS_DIR`.

```powershell
$GPY = "..\.venv-gpu\Scripts\python.exe"
$env:CWAR_MODELS_DIR = "C:\Users\leoji\confidently-wrong\models"
```

| Step | Script | Time on an RTX 4060 Laptop |
|---|---|---|
| 1. Splat from the walk at the end of each take | `train_splat.py` | 26 min / 15 min |
| 2. Metric instance frame and crop | `prep_instance.py`, `check_instance.py` | seconds |
| 3. Lift SAM masks and DINOv2 features into parts | `python -m cwar lift` | 7.3 / 7.7 min |
| 4. Name the parts the steps use (hand labels, also the scoring truth) | `name_parts.py` + `labels_*.json` | seconds |
| 5. Runtime copies for the app | `python -m cwar export` | seconds |
| 6. Author the steps on the reference | `author_steps.py` + `steps_hamilton.json` | seconds |
| 7. Transfer to one frame of the target, scored | `transfer_demo.py` | about 10 s |
| 8. Plan for the app, and a screenshot of every step | `build_plan.py`, `shot_real.js` | about 1 min |

```powershell
# 1. Gaussian splat on the walk frames only (the steps take the machine apart, which a static splat cannot show)
& $GPY -X utf8 scripts/real/train_splat.py captures/IMG_0030 captures/IMG_0030/work/splat --walk-from 77.0 --fps 59.971
& $GPY -X utf8 scripts/real/train_splat.py captures/IMG_0031 captures/IMG_0031/work/splat --walk-from 75.5 --fps 59.971

# 2. Metres from the 0.32 m blue ruler, +Y up, +Z toward the tripod camera, origin on the table; cropped to the machine
& $GPY -B scripts/real/prep_instance.py IMG_0030 data/real/espresso/hamilton-beach --ruler-m 0.32
& $GPY -B scripts/real/prep_instance.py IMG_0031 data/real/espresso/delonghi --ruler-m 0.32
& $GPY -B scripts/real/check_instance.py data/real/espresso/hamilton-beach data/results/real/instances/check_hamilton.jpg

# 3. Parts
& $GPY -B -m cwar --device cuda lift data/real/espresso/hamilton-beach --masks sam --features dinov2
& $GPY -B -m cwar --device cuda lift data/real/espresso/delonghi --masks sam --features dinov2

# 4. Names (clears all names first, then names the part under each labelled pixel)
& $GPY -B scripts/real/name_parts.py data/real/espresso/delonghi 04591.png scripts/real/labels_delonghi.json data/results/real/instances/named_delonghi.jpg
& $GPY -B scripts/real/name_parts.py data/real/espresso/hamilton-beach 07311.png scripts/real/labels_hamilton.json data/results/real/instances/named_hamilton.jpg

# 5. Runtime assets (no --gt: real machines have no ground-truth part file)
& $GPY -B -m cwar export data/real/espresso/hamilton-beach --out data/instances/espresso-real/hamilton-beach
& $GPY -B -m cwar export data/real/espresso/delonghi --out data/instances/espresso-real/delonghi

# 6. Steps (the tank step is skipped: no lifted part under its pixel)
& $GPY -B scripts/real/author_steps.py data/real/espresso/hamilton-beach 07311.png hb-real espresso-real/hamilton-beach data/guidance/hb-real.json data/results/real/instances/authored_hamilton.jpg scripts/real/steps_hamilton.json

# 7. Transfer to a De'Longhi frame; depth comes from the target's splat (a stand-in for phone depth)
& $GPY -B scripts/real/transfer_demo.py data espresso-real/hamilton-beach data/guidance/hb-real.json data/real/espresso/hamilton-beach 07311.png data/real/espresso/delonghi 04591.png data/results/real/transfer/transfer_04591.json data/results/real/transfer/transfer_04591.jpg espresso-real/delonghi
#    Controls on the reference machine itself: target data/real/espresso/hamilton-beach, frame 07168.png or 04670.png,
#    last argument espresso-real/hamilton-beach. Background greyed out: set $env:MASK_BG = "1" first.

# 8. One-block plan, then screenshots (start the server first in another terminal:
#    .venv\Scripts\python -m cwar serve --data data --port 8771 --host 127.0.0.1)
.venv\Scripts\python scripts/real/build_plan.py data/results/real/transfer/transfer_04591.json data/guidance/hb-real.json espresso-real/delonghi espresso-real/hamilton-beach candidates data/results/real/app/plan_real.json
node scripts/real/shot_real.js data/results/real/app/plan_real.json data/results/real/app/shot_real
```

To view the result in the app, run `.venv\Scripts\python -m cwar serve --data data` and open `/?mode=author&instance=espresso-real/delonghi`.

Checked after the move into the repo: steps 6 to 8 reproduce the saved results to within 0.1 mm. Steps 1 to 5 were not re-run, because they would overwrite the splats and part maps.

Known limits of this run:
- `build_plan.py` sets `confirm_required` to false for every step.
- `build_plan.py` pins each step at its scored placement and lists the live candidates after it. This changed after the first screenshots: before, the candidates view pinned a step on its first live candidate, which for a fallback was a region the matcher had given to another part. The app's own live path (`web/src/live.ts`) still does that.
- For geometry fallbacks, the confidence the service reports is the matcher's "not visible" probability (checked in the code and on all 36 saved placements).
- The improvement plan is in [docs/real-capture-improvements.md](../../docs/real-capture-improvements.md) (a copy of `data/results/real/improvements.md`).
