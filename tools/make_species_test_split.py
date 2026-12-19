"""Create the AP-10K test subset for one or more species, where `evaluate --split test` expects it.

`main.py prepare` writes only train/val subsets. This writes
data/ap-10k/annotations/species/<slug>/ap10k-test-split<N>.json with the same slug and
category IDs that `prepare` and `evaluate` use, so `evaluate --split test` finds it.

usage (from the project root):
  python tools/make_species_test_split.py --species dog fox wolf
  python tools/make_species_test_split.py --species "argali sheep" cow sheep --split 1
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nuwa.species import category_ids, normalize_species, species_slug  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--species", nargs="+", required=True)
    parser.add_argument("--split", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--data-root", default="data/ap-10k")
    args = parser.parse_args()

    root = Path(args.data_root)
    source = root / "annotations" / "ap10k-test-split{}.json".format(args.split)
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    species = normalize_species(args.species)
    if species == ["all"]:
        sys.exit("Use evaluate --species all --split test for the full benchmark.")
    ids = set(category_ids(data["categories"], species))
    annotations = [a for a in data["annotations"] if a["category_id"] in ids]
    image_ids = {a["image_id"] for a in annotations}
    subset = dict(data, annotations=annotations, images=[i for i in data["images"] if i["id"] in image_ids])

    target_dir = root / "annotations" / "species" / species_slug(species)
    if not (target_dir / "ap10k-val-split{}.json".format(args.split)).is_file():
        sys.exit("Run `python main.py prepare --species ...` with the same species first: " + str(target_dir))
    target = target_dir / "ap10k-test-split{}.json".format(args.split)
    target.write_text(json.dumps(subset), encoding="utf-8")

    names = {c["id"]: c["name"] for c in data["categories"]}
    per_species = {names[i]: sum(a["category_id"] == i for a in annotations) for i in sorted(ids)}
    print("Wrote", target.as_posix())
    print("Test animals {} | images {} | per species {}".format(len(annotations), len(subset["images"]), per_species))


if __name__ == "__main__":
    main()
