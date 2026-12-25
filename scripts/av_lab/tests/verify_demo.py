"""Verify the accepted M7.0D demonstration against its immutable input corpora."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def invalid_constant(value):
    raise ValueError(value)


def read_json(path):
    return json.loads(path.read_bytes(), parse_constant=invalid_constant)


def verify_inputs():
    capture = Path("out/av-lab/m7.0a.4/20261225T003456Z-717ad9c-b383f1")
    historical = read_json(capture / "baseline-before.json")
    for name, digest in historical.items():
        assert sha256(Path("out/av-lab/baseline") / name) == digest, name
    count = 0
    for index in capture.glob("*/checksums.json"):
        for name, digest in read_json(index).items():
            assert sha256(index.parent / name) == digest, name
            count += 1
    assert (len(historical), count) == (585, 290)

    count = 0
    for index in Path("out/vfx-preview-demo/m7.0b").glob("*/preview-manifest.json"):
        doc = read_json(index)
        tiles = doc["visual_artifacts"]
        assert sha256(index.parent / tiles["path"]) == tiles["sha256"]
        entries = list(tiles["contents"]["images"])
        entries.extend(sheet["artifact"] for sheet in tiles["contents"]["sheets"])
        for key in ("current_match", "diagnostic"):
            view = doc.get(key)
            if view:
                entries.extend([view, *view["frames"]])
        for entry in entries:
            assert sha256(index.parent / entry["path"]) == entry["sha256"], entry["path"]
            count += 1
    assert count == 397


def verify_run(root):
    files = {path for path in root.rglob("*") if path.is_file()}
    verified = set()
    counts = Counter()
    recipes, components, signatures = set(), set(), set()
    errors = []
    for path in sorted(files):
        if path.suffix == ".png":
            with Image.open(path) as image:
                assert image.format == "PNG"
                image.verify()
            counts["png"] += 1
        if path.suffix != ".json":
            continue
        doc = read_json(path)
        counts[path.name] += 1
        assert doc["status"] == "COMPLETE", path
        for entry in doc["artifacts"]:
            target = path.parent / entry["path"]
            assert target.stat().st_size == entry["bytes"] and sha256(target) == entry["sha256"], target
            verified.add(target)
        if path.name == "metrics.json":
            if doc["source"]["measurement_category"] == "control_signal":
                counts["control"] += 1
            else:
                partition = doc["spectral"]["parseval"]
                assert partition["bins_counted"] == partition["total_rfft_bins"], path
                errors.append(partition["relative_error"])
        elif path.name == "package-analysis.json":
            manifest = read_json(Path("out/sfx-preview-demo/m7.0c") / path.parent.name / "audio-preview-manifest.json")
            assert manifest["status"] == "COMPLETE"
            if manifest.get("selection"):
                signatures.add(manifest["selection"]["signature_kind"])
            for group in doc["component_energy_groups"]:
                if manifest["mode"].startswith("recipe"):
                    recipes.add(group["parent_label"])
                    components.update((group["parent_label"], c["component"]) for c in group["components"])
                if group["all_components_present"]:
                    assert group["interference_validity"] == "valid"
                    assert group["component_energy_coverage"] == "complete"
                    assert group["linear_sum_max_abs_err"] <= 1e-6
                    assert group["cross_term_energy"] == group["parent_energy"] - group["sum_component_energy"]
                else:
                    counts["partial_groups"] += 1
                    assert group["omitted_components"] == ["grit"]
                    assert group["component_energy_coverage"] == "partial"
                    assert group["interference_validity"] == "incomplete_component_set"
                    assert group["cross_term_energy"] is None and group["linear_sum_max_abs_err"] is None
                if group["parent_label"] == "hazard-grind":
                    print(path.parent.name, group)
    assert verified == {p for p in files if p.suffix != ".json"}
    assert counts == {"metrics.json": 153, "package-analysis.json": 17, "batch-summary.json": 1,
                      "control": 15, "png": 873, "partial_groups": 1}, counts
    assert (len(files), len(verified), len(errors)) == (1215, 1044, 138)
    assert (len(recipes), len(components), len(signatures)) == (14, 33, 8)
    print(counts, "files", len(files), "hashed", len(verified), "max Parseval error", max(errors))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run verification without Python optimization.")
    verify_inputs()
    verify_run(Path(sys.argv[1]))
