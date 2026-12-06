"""Rebuild the 47 released XFUND-zh panels from the official zh.val.json and zh.val.zip."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image


def prepare(annotations: Path, images: Path, output: Path):
    source = json.loads(annotations.read_text(encoding="utf-8"))
    if (source["lang"], source["split"]) != ("zh", "val"):
        raise ValueError("Expected official XFUND zh val annotations")
    docs = {d["img"]["fname"]: d for d in source["documents"]}
    specs = json.loads((Path(__file__).parent / "manifests/xfund_panels.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp, ZipFile(images) as archive:
        stage = Path(tmp) / "panels"
        (stage / "media").mkdir(parents=True)
        cases = []
        for spec in specs:
            doc = docs[spec["page"]]
            raw = archive.read(spec["page"])
            if sha256(raw).hexdigest() != spec["page_sha256"]:
                raise ValueError(f"Changed XFUND source image {spec['page']}")
            crop = spec["crop_xyxy"]
            with Image.open(BytesIO(raw)) as im:
                panel = im.convert("RGB").crop(crop)
            if sha256(panel.tobytes()).hexdigest() != spec["rgb_sha256"]:
                raise ValueError(f"Changed XFUND crop pixels for {spec['id']}")
            path = f"media/{spec['id']}-crop.png"
            panel.save(stage / path)
            native = {e["id"]: e for e in doc["document"]}
            entities = {uid: native[eid] for uid, eid in spec["entities"].items()}
            units = [{"id": uid, "type": "region", "box_xyxy": [v - crop[i % 2] for i, v in enumerate(e["box"])]}
                     for uid, e in entities.items()]
            fields = []
            for f in spec["fields"]:
                key, value = (entities[uid] for uid in f["evidence_ids"])
                if key["label"] != "question" or value["label"] != "answer":
                    raise ValueError(f"Invalid XFUND field entities for {f['id']}")
                fields.append({**f, "question": f"这份表单的「{key['text']}」填写了什么？", "answer": value["text"]})
            cases.append({"id": spec["id"], "page": spec["page"], "units": units, "fields": fields,
                          "media": {"path": path}})
        (stage / "cases.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
        stage.rename(output)
    return len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for cases.jsonl and panel images")
    args = parser.parse_args()
    print(f"Prepared {prepare(args.annotations, args.images_zip, args.output_dir)} XFUND panels")
