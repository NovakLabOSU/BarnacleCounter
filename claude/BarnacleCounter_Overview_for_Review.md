# BarnacleCounter — App Overview -- Plan


## What the App Does

BarnacleCounter runs entirely on your laptop and opens in a regular web browser — no internet connection required, no accounts, no cloud uploads. You point it at a folder of plate photos and it does the rest.

For each photo, the app automatically locates the plate boundary and the central silver washer, excluding the washer area from all counts and area calculations. It then scans the plate surface for individual barnacles, classifies each one by species, and measures it.

The app is designed to handle **any number of species**, not just two. Species names and the colors used to identify them are set by you in the app's settings — so if the experiment changes, the tool can change with it. Right now we have two species configured: white barnacles and dark brown/gray barnacles.

---

## What You Get Out of It

For each plate photo, the app produces:

- A **count per species** and a total count
- **Plate area, washer area, and effective counting area** (all in mm²)
- **Density per cm²** for each species
- **Mean and median barnacle size** per species — both area (mm²) and equivalent diameter (mm)
- **Individual coordinates** (x, y in mm from the plate corner) for every single barnacle detected, so you can run spatial statistics in R — nearest-neighbor distances, clustering indices, and so on
- An **annotated copy of the photo** with each barnacle outlined and color-coded by species

All of this is exported as spreadsheets: a summary file with one row per plate, and a detailed file with one row per individual barnacle. Both files are formatted to load directly into R.

---

## Reviewing and Correcting the Results

The app doesn't just hand you numbers and walk away. After it processes a photo, you open an interactive review screen in the browser and check its work. You can click to add barnacles it missed, click existing detections to delete them or change their species assignment, and drag points to reposition them.

Whenever the model is not confident about which species a barnacle belongs to, it flags that individual automatically and queues it for your explicit confirmation. You'll be shown a close-up of the barnacle alongside the two most likely species candidates and asked to decide. The image cannot be marked "done" until every flagged barnacle has been resolved — so nothing slips through unchecked.

For plates with no barnacles at all, there's a dedicated "Confirmed Zero" button so the app knows those plates were actually checked and not just forgotten.

If you want a second reviewer to look at an image without being influenced by the first reviewer's calls, a **blind review mode** hides all existing detections. The reviewer makes their marks from scratch, and any disagreements are highlighted for discussion.

---

## Quality Checks Built In

Before the app even starts counting, it checks each photo for problems: blurriness, poor exposure, or cases where the plate or washer can't be found. If something looks off, it warns you and asks whether to proceed or skip that image.

The app also reads the plate ID label visible in each photo (using text recognition) and checks it against the filename. If they don't match, you get a warning before anything is processed — a simple guard against misfiled images.

Every edit anyone makes is logged with a timestamp and reviewer name, giving a full audit trail of who changed what and when.

---

## Getting Better Over Time

The app improves as you use it. Every correction you make during review is saved as new training data. Periodically, you can trigger a retraining run, and the app will show you side-by-side accuracy statistics — before and after — including count error, bias, R², and a Bland-Altman plot of agreement. Traffic-light indicators (green / yellow / red) summarize whether the model meets reliability thresholds for no-algae plates and algae-covered plates separately. All of these evaluation figures can be exported for papers or reports.

Algae-covered plates are the hardest case. The model learns from your corrections on those plates and improves over time, but they will likely need more manual review early on.

---

## Settings and Data Safety

You set the plate's physical dimensions and washer size once, and the app uses those to convert all pixel measurements into real-world units. You can also set an optional edge-exclusion margin (e.g., ignore barnacles within 3 mm of the plate edge) if that's appropriate for your analysis.

All settings are saved in a readable file on your computer. At any time you can download a full backup — settings plus all annotation data — as a single ZIP file, and restore from it with one click if anything goes wrong.

---

## Documentation

The app will ship with a full user manual (a small website that opens in your browser) covering every step of the workflow, plus a troubleshooting section. There will also be a technical guide for extending the app if new species or features are needed down the road.
