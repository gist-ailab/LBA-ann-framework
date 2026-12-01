import json
import os

from sklearn.model_selection import train_test_split


def save_coco(file, info, licenses, images, annotations, categories):
    data = {
        "info": info,
        "licenses": licenses,
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    with open(file, "wt", encoding="UTF-8") as coco:
        json.dump(data, coco, indent=2, sort_keys=True)


def filter_annotations(annotations, images):
    image_ids = {int(image["id"]) for image in images}
    return [annotation for annotation in annotations if int(annotation["image_id"]) in image_ids]


def filter_images(images, annotations):
    annotated_ids = {int(annotation["image_id"]) for annotation in annotations}
    return [image for image in images if int(image["id"]) in annotated_ids]


def train_val_split(json_path, save_root, split=0.8):
    with open(json_path, "rt", encoding="UTF-8") as annotations_file:
        coco = json.load(annotations_file)

    annotations = coco["annotations"]
    images = filter_images(coco["images"], annotations)
    train_images, val_images = train_test_split(images, train_size=split)
    train_annotations = filter_annotations(annotations, train_images)
    val_annotations = filter_annotations(annotations, val_images)

    for filename, subset_images, subset_annotations in (
        ("train.json", train_images, train_annotations),
        ("val.json", val_images, val_annotations),
    ):
        save_coco(
            os.path.join(save_root, filename),
            coco["info"],
            coco["licenses"],
            subset_images,
            subset_annotations,
            coco["categories"],
        )

    print(f"Saved {len(train_annotations)} entries in train.json and {len(val_annotations)} in val.json")
    return len(train_annotations)
