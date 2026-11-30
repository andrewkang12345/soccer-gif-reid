"""Create reproducible roster-ranking sheets from the v8 checkpoint."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/soccernet_full_v2"


def image_panel(path, label, width=180, height=240):
    panel = Image.new("RGB", (width, height), "white")
    with Image.open(path) as source:
        thumb = ImageOps.contain(source.convert("RGB"), (width - 12, height - 35))
    panel.paste(thumb, ((width - thumb.width) // 2, 6))
    ImageDraw.Draw(panel).text((6, height - 24), label[:28], fill="black")
    return panel


def place_photo(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def save_sheet(query, references, prediction, output):
    candidates = prediction["ranked_identities"][:3]
    panels = [image_panel(query, "Broadcast query")]
    for candidate in candidates:
        identity = candidate["identity"]
        panels.append(image_panel(references[identity][0], f"{identity}: {candidate['similarity']:.3f}"))
    sheet = Image.new("RGB", (180 * len(panels), 240), "white")
    for index, panel in enumerate(panels):
        sheet.paste(panel, (index * 180, 0))
    sheet.save(output)


def dataset_cases(split, count):
    rows = [json.loads(line) for line in (DATA / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    queries = [row for row in rows if row["split"] == split and row["domain"] == "query"]
    references = [row for row in rows if row["split"] == split and row["domain"] == "reference"]
    by_identity = {}
    for row in references:
        by_identity.setdefault(row["pid"], []).append(row)
    by_game = {}
    for row in queries:
        by_game.setdefault(row["game"], []).append(row)
    cases = []
    selected_identities = set()
    for query in queries:
        if query["pid"] in selected_identities:
            continue
        game_queries = by_game[query["game"]]
        candidates = sorted({row["pid"] for row in game_queries} & by_identity.keys())
        if query["pid"] in candidates and len(candidates) >= 2:
            cases.append((query, candidates, by_identity, game_queries))
            selected_identities.add(query["pid"])
        if len(cases) == count:
            break
    if len(cases) < count:
        raise ValueError(f"Only {len(cases)} usable {split} cases found")
    return cases


def run_dataset(args):
    from .infer import rank

    output = args.output / (args.split + ("_numbers" if args.with_numbers else ""))
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for index, (query, candidates, by_identity, game_queries) in enumerate(dataset_cases(args.split, args.count), 1):
        with tempfile.TemporaryDirectory() as directory:
            roster = Path(directory) / "roster"
            display = {}
            for identity in candidates:
                player_rows = by_identity[identity]
                name = player_rows[0]["name"]
                display[name] = identity
                folder = roster / name
                folder.mkdir(parents=True, exist_ok=True)
                for photo_index, row in enumerate(player_rows):
                    source = Path(row["path"])
                    place_photo(source, folder / f"{photo_index:03d}{source.suffix}")
            match_key = hashlib.sha256(query["game"].encode("utf-8")).hexdigest()[:12]
            cache = args.output / args.split / "roster_cache" / f"{match_key}.pt"
            number_file = None
            if args.with_numbers:
                numbers = {}
                for identity in candidates:
                    player_query = next(row for row in game_queries if row["pid"] == identity)
                    numbers[by_identity[identity][0]["name"]] = player_query["number"]
                number_file = Path(directory) / "numbers.json"
                number_file.write_text(json.dumps(numbers), encoding="utf-8")
            prediction = rank(args.checkpoint, roster, query["path"], device=args.device,
                              top_k=3, cache=cache, roster_crop=False,
                              roster_numbers=number_file,
                              photo_weight=0.5 if args.with_numbers else 1.0)
            references = {name: [Path(by_identity[identity][0]["path"])] for name, identity in display.items()}
            save_sheet(query["path"], references, prediction, output / f"case_{index:02d}.jpg")
            correct_name = next(name for name, identity in display.items() if identity == query["pid"])
            summaries.append({"query": query["path"], "match": query["game"], "truth": correct_name,
                              "predicted": prediction["ranked_identities"][0]["identity"],
                              "correct": prediction["ranked_identities"][0]["identity"] == correct_name,
                              "ranking": prediction["ranked_identities"]})
    (output / "predictions.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{args.split}: {sum(case['correct'] for case in summaries)}/{len(summaries)} selected cases correct; see {output}")


def run_external(args):
    from .infer import rank
    from soccer_gif_reid.common import image_paths

    output = args.output / "external"
    output.mkdir(parents=True, exist_ok=True)
    prediction = rank(args.checkpoint, args.roster, args.query, device=args.device,
                      top_k=3, roster_crop=not args.prepared_roster,
                      roster_numbers=args.roster_numbers, photo_weight=args.photo_weight,
                      roster_weights=args.roster_weights)
    query = image_paths(args.query)[0] if args.query.is_dir() else args.query
    references = {folder.name: image_paths(folder)
                  for folder in args.roster.iterdir() if folder.is_dir()}
    save_sheet(query, references, prediction, output / "prediction.jpg")
    (output / "prediction.json").write_text(json.dumps(prediction, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"External query ranking saved in {output}; no accuracy claim without an independent label")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/soccernet_full_v8/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/demo_predictions")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--query", type=Path)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--roster-numbers", type=Path)
    parser.add_argument("--photo-weight", type=float, default=1.0)
    parser.add_argument("--prepared-roster", action="store_true")
    parser.add_argument("--roster-weights", type=Path)
    parser.add_argument("--with-numbers", action="store_true", help="Use validation-selected v8 photo weight and known roster numbers")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint missing: {args.checkpoint}. See DATA.md")
    if args.split:
        if args.count < 1:
            parser.error("--count must be positive")
        if not (DATA / "manifest.jsonl").is_file():
            parser.error("Dataset missing. See DATA.md")
        run_dataset(args)
    elif args.query and args.roster:
        if not args.query.exists():
            parser.error(f"Query missing: {args.query}")
        if not args.roster.is_dir():
            parser.error(f"Roster directory missing: {args.roster}")
        if not args.prepared_roster:
            from .infer import DEFAULT_ROSTER_WEIGHTS
            if not Path(args.roster_weights or DEFAULT_ROSTER_WEIGHTS).is_file():
                parser.error("YOLO crop weights are unavailable. Pass --roster-weights or use --prepared-roster with cropped reference photos.")
        run_external(args)
    else:
        parser.error("Provide --split or both --query and --roster")


if __name__ == "__main__":
    main()
