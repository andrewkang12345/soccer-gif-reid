# Arsenal–City demo inputs

The ZIP in this folder is stored with Git LFS, not as a regular Git blob. It contains the desktop recording, the short demo clip, cropped reference photos for the 22 starters, lineup and number JSON files, and photo credits. It does not include model weights or predictions.

After checking out `branch1`, run `git lfs pull`. Extract the ZIP at the repository root into `demo_inputs/arsenal_city/`:

```powershell
New-Item -ItemType Directory -Force demo_inputs/arsenal_city | Out-Null
Expand-Archive demo_assets/arsenal_city/arsenal_city_full_demo_inputs.zip -DestinationPath demo_inputs/arsenal_city
```

The ZIP's `RUN_DEMO.md` has the photo-only video command. For the v8 checkpoint, use the existing download in [`DATA.md`](../../DATA.md); the detector can be obtained as described in [`README.md`](../../README.md). `SHARING.md` inside the ZIP records the video permission statement, roster sources and video hashes. `roster_starters/ATTRIBUTION.md` records each photo's Commons page, creator, license and hash. The clip and photos are demo inputs, not training data or an accuracy benchmark.
