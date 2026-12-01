import os
import json

from natsort import natsorted

from PySide6 import QtGui
from PySide6 import QtCore
from widgets.shape import Shape

class AnnProjectManager:
    def __init__(self, path):
        self.project_folder = path
        self.image_folder = os.path.join(path, "images").replace('\\', '/')
        self.ann_save_path = os.path.join(path, "anns").replace('\\', '/')

        self.load_meta()
        self.load_img_list()
        self.load_ann_list()

    def load_meta(self):
        with open(os.path.join(self.project_folder, "meta.json"), encoding="utf-8") as file:
            meta_data = json.load(file)

        categories = meta_data["categories"]
        self.categories = [category["name"] for category in categories]
        self.colors = [category["fill_color"] for category in categories]
        self.name2color = dict(zip(self.categories, self.colors))
        self.info = meta_data["info"]

    def load_img_list(self):
        self.image_list = natsorted(os.listdir(self.image_folder))

    def _annotation_path(self, image_name):
        filename = image_name.split(".", 1)[0] + ".json"
        return os.path.join(self.ann_save_path, filename)

    def load_ann_list(self):
        self.anns_list = []
        for image_name in self.image_list:
            path = self._annotation_path(image_name).replace('\\', '/')
            if os.path.exists(path):
                with open(path, encoding="utf-8") as file:
                    data = json.load(file)
                shapes = [self._load_shape(shape_data) for shape_data in data["shapes"]]
            else:
                shapes = []
            self.anns_list.append(shapes)

    def _load_shape(self, data):
        label = data["label"]
        color = QtGui.QColor(*self.name2color[label], 128)
        shape = Shape(label=label, shape_type=data["shape_type"], line_color=color)
        shape.line_color = QtGui.QColor(0, 255, 0, 0)
        shape.fill_color = color
        for point in data["points"]:
            shape.addPoint(QtCore.QPoint(*point))
        return shape

    def save_ann_shapes(self, idx, width, height):
        image_name = self.image_list[idx]
        shapes = [
            {
                "label": shape.label,
                "points": [[point.x(), point.y()] for point in shape.points],
                "group_id": shape.group_id,
                "shape_type": shape.shape_type,
                "flags": shape.flags,
            }
            for shape in self.anns_list[idx]
        ]
        data = {
            "shapes": shapes,
            "imagePath": image_name,
            "imageData": None,
            "imageHeight": height,
            "imageWidth": width,
        }
        with open(self._annotation_path(image_name), "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent="\t")
