import io
import PIL.Image
import numpy as np
from math import sqrt

def distance(p):
    return sqrt(p.x() * p.x() + p.y() * p.y())

def img_pil_to_data(img_pil):
    f = io.BytesIO()
    img_pil.save(f, format="PNG")
    img_data = f.getvalue()
    return img_data

def img_arr_to_data(img_arr):
    img_pil = PIL.Image.fromarray(img_arr)
    img_data = img_pil_to_data(img_pil)
    return img_data

def distancetoline(point, line):
    p1, p2 = line
    p1 = np.array([p1.x(), p1.y()])
    p2 = np.array([p2.x(), p2.y()])
    p3 = np.array([point.x(), point.y()])
    if np.dot((p3 - p1), (p2 - p1)) < 0:
        return np.linalg.norm(p3 - p1)
    if np.dot((p3 - p2), (p1 - p2)) < 0:
        return np.linalg.norm(p3 - p2)
    if np.linalg.norm(p2 - p1) == 0:
        return np.linalg.norm(p3 - p1)
    return np.linalg.norm(np.cross(p2 - p1, p1 - p3)) / np.linalg.norm(p2 - p1)


def find_box_coordinates(box):
    x_values, y_values = zip(*((point[0], point[1]) for point in box))
    return [min(x_values), min(y_values), max(x_values), max(y_values)]


def img_qt_to_arr(img_qt):
    w, h, d = img_qt.size().width(), img_qt.size().height(), img_qt.depth()
    pixels = img_qt.bits().tobytes()
    image = np.frombuffer(pixels, dtype=np.uint8).reshape((h, w, d // 8))
    return image[:, :, :3].copy()
