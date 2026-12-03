# Train, validation, and test demo

This folder records the nine fixed-order examples used for the presentation. The examples come from the first three usable queries with distinct player IDs in each split, as selected by `demo_predictions.py`. We did not choose them by prediction outcome. `cases.json` records the repository-relative query paths, true names, and v8 top-ranked names.

The image crops, reference photos, and checkpoints are not copied into Git. The dataset and v8 checkpoint archives are already linked in [DATA.md](../../DATA.md); download and extract them before running the commands below. SoccerNet allows attributed screenshots in research presentations, but its [FAQ](https://www.soccer-net.org/faq) says the video NDA prevents redistribution of copyrighted material. Reference photos also have different source licences. Keep generated sheets and videos local unless their redistribution rights have been checked.

From the repository root, after following `DATA.md` and installing the project dependencies:

```powershell
foreach ($split in @('train', 'val', 'test')) {
    python -m experiments.soccernet_full_v2.demo_predictions --split $split --count 3 --device cuda:0
    python -m experiments.soccernet_full_v2.demo_predictions --split $split --count 3 --device cuda:0 --with-numbers
}
```

The outputs appear under `reports/demo_predictions/` as `train/`, `val/`, `test/`, and matching `*_numbers/` folders. Each case sheet shows a broadcast crop and its top three reference-photo matches. The number-assisted variant uses the **known roster number from the labelled manifest**; it does not read a number from the image or a live video.

On this nine-case snapshot, photos alone ranked the correct player first in 3/3 train, 0/3 validation, and 1/3 test cases. With known numbers the counts were 3/3, 2/3, and 1/3. These are examples, not split accuracy estimates; use the full v8 evaluation for quantitative results. The separate Lens--Como video is an outside development demo and does not turn these image cases into a train/validation/test video benchmark.
