from pathlib import Path
import itertools
import cv2
import csv
import matplotlib
import numpy as np
from ultralytics import SAM
from matplotlib import pyplot as plt
matplotlib.use('TkAgg')
from matplotlib.patches import Rectangle
from tqdm import tqdm


annotation_path = Path("/mnt/e/Projet_cerfo/26-1277_UNIGILL_Decpte_Bernache_Drone2/annotation_test/")
save_path = Path("/mnt/e/Projet_cerfo/26-1277_UNIGILL_Decpte_Bernache_Drone2/annotation_test/26-1277_UNIGILL_Decpte_Bernache_Drone2_Dataset")
image_folder_path = Path("/mnt/e/Projet_cerfo/26-1277_UNIGILL_Decpte_Bernache_Drone2/annotation_test/Data_Packs")
save_path.mkdir(parents=True, exist_ok=True)

# paramètres pour la préparation du jeux de données
patch_size = 512
model_name = "sam2.1_b.pt"  # "sam2.1_t.pt", "sam2.1_s.pt", "sam2.1_b.pt", "sam2.1_l.pt"
box_pad = 20

# Associer les étiquettes du fichier d'annotation CSV aux identifiants de classe YOLO
LABEL_TO_YOLO_ID = {
    "goose": 0,  # Canada goose
    "duck": 1,    # Duck
    "other": 2,     # others 
}


def load_csv_annotations(csv_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Group points and YOLO class IDs by image filename from a CSV with columns:
    [label_name, x, y, image_name, orig_w, orig_h]
    """
    grouped: dict[str, tuple[list[list[int]], list[int]]] = {}

    with open(csv_path, newline="", encoding="utf-8-sig") as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) < 4:
                continue
            raw_label = row[0].strip().lower()
            if raw_label not in LABEL_TO_YOLO_ID:
                continue
            try:
                x = int(float(row[1]))
                y = int(float(row[2]))
            except ValueError:
                continue

            img_name = row[3].strip()
            if not img_name:
                continue

            pts, lbls = grouped.setdefault(img_name, ([], []))
            pts.append([x, y])
            lbls.append(LABEL_TO_YOLO_ID[raw_label])

    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for img_name, (pts, lbls) in grouped.items():
        result[img_name] = (np.array(pts, dtype=int), np.array(lbls, dtype=int))
    return result


def extract_patch_points(
    idx_i: int,
    idx_j: int,
    patch_size: int,
    points: np.ndarray,
    labels: np.ndarray,
) -> tuple[list[list[int]], list[int]]:
    patch_points, patch_labels = [], []
    if points.size == 0:
        return patch_points, patch_labels

    for (px, py), lbl in zip(points, labels):
        if idx_j < px < idx_j + patch_size and idx_i < py < idx_i + patch_size:
            patch_points.append([int(px - idx_j), int(py - idx_i)])
            patch_labels.append(int(lbl))
    return patch_points, patch_labels


def show_boxes(boxes: np.ndarray, box_labels: list[int], ax):
    color_choices = {0: "g", 1: "y", 2: "r"}
    for box, label in zip(boxes, box_labels):
        cx, cy, w, h = box[:4]
        x0 = cx - w / 2
        y0 = cy - h / 2

        if isinstance(label, (list, np.ndarray)):
            label = label[0]
        edgecolor = color_choices.get(int(label), "c")
        ax.add_patch(Rectangle((x0, y0), w, h, edgecolor=edgecolor, facecolor=(0, 0, 0, 0), lw=2))


def show_masks(masks: np.ndarray, ax, random_color: bool = False):
    if masks.size == 0:
        return
    _, h, w = masks.shape
    mask_image = np.zeros((h, w, 4), dtype=np.float32)
    for i in range(masks.shape[0]):
        if random_color:
            color = np.concatenate([np.random.random(3), np.array([0.6], dtype=np.float32)])
        else:
            color = np.array([30 / 255, 144 / 255, 255 / 255, 0.6], dtype=np.float32)
        mask_image += masks[i, ..., None] * color[None, None, :]
    ax.imshow(np.clip(mask_image, 0.0, 1.0))


def extract_yolo_boxes(boxes: np.ndarray, labels: list[int], img_size: int) -> list[list[str]]:
    yolo_boxes = []
    for box, lbl in zip(boxes, labels):
        normalized = [val / img_size for val in box[:4]]
        yolo_boxes.append([str(lbl)] + [str(val) for val in normalized])
    return yolo_boxes



def run_class_inference(
    model: SAM,
    patch: np.ndarray,
    class_points: list[list[int]],
    yolo_class_id: int,
    pad: int = 25,
):
    h, w = patch.shape[:2]
    boxes_xyxy = [
        [
            max(0, px - pad),
            max(0, py - pad),
            min(w - 1, px + pad),
            min(h - 1, py + pad),
        ]
        for px, py in class_points
    ]
    prompt_labels = [yolo_class_id] * len(class_points)
    results = model.predict(patch, bboxes=boxes_xyxy, labels=prompt_labels, verbose=False)
    res = results[0]
    if res.boxes is None or res.masks is None:
        return None
    return res.boxes.xywh.cpu().numpy(), res.masks.data.cpu().numpy(), prompt_labels



model = SAM(model_name)

csv_files = sorted(annotation_path.rglob("*.csv"))
subfolders = [p for p in sorted(image_folder_path.iterdir()) if p.is_dir()]
image_exts = {".jpg", ".jpeg", ".png"}

for csv_path in csv_files:
    annotations_by_image = load_csv_annotations(csv_path)
    if not annotations_by_image:
        continue

    # Construit une seule fois par CSV car toute les annotations sont dans un dossier
    lower_map = {k.lower(): v for k, v in annotations_by_image.items()}

    for subfolder in subfolders:
        print(subfolder.name)
        image_files = sorted(
            p for p in subfolder.iterdir()
            if p.is_file() and p.suffix.lower() in image_exts
        )

        for image_path in tqdm(image_files, desc=subfolder.name):
            # Ne traite l'image que si son nom apparaît dans le CSV d'annotation courant
            pts_and_lbls = annotations_by_image.get(image_path.name) # Récupère les points et labels de l'image correspondance exacte
            if pts_and_lbls is None:
                pts_and_lbls = lower_map.get(image_path.name.lower())
            # Ignore l'image si elle ne figure pas dans le CSV d'annotation courant
            if pts_and_lbls is None:
                continue

            points, labels = pts_and_lbls
            if points.size == 0:
                continue

            img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue

            for idx_i in range(0, img.shape[0] - patch_size + 1, patch_size):
                for idx_j in range(0, img.shape[1] - patch_size + 1, patch_size):
                    patch = img[idx_i : idx_i + patch_size, idx_j : idx_j + patch_size]
                    patch_points, patch_labels = extract_patch_points(
                        idx_i, idx_j, patch_size, points, labels
                    )

                    yolo_boxes = []
                    if patch_points:
                        boxes_list, masks_list, labels_list = [], [], []

                        for yolo_id in sorted(set(patch_labels)):
                            pts = [p for p, l in zip(patch_points, patch_labels) if l == yolo_id]
                            if pts:
                                out = run_class_inference(model, patch, pts, yolo_id, pad=box_pad)
                                if out is not None:
                                    b_xywh, m_data, p_lbls = out
                                    boxes_list.append(b_xywh)
                                    masks_list.append(m_data)
                                    labels_list.append(p_lbls)

                        if boxes_list:
                            combined_boxes = np.concatenate(boxes_list, axis=0)
                            combined_masks = np.concatenate(masks_list, axis=0)
                            labels_list_flat = list(itertools.chain.from_iterable(labels_list))
                            yolo_boxes = extract_yolo_boxes(combined_boxes, labels_list_flat, patch_size)

                            # Show results
                            #plt.imshow(patch)
                            #show_boxes(combined_boxes, labels_list, plt.gca())
                            #show_masks(combined_masks, plt.gca())
                            #plt.show()
                        

                    base_name = f"{image_path.stem}_patch_{idx_i}_{idx_j}"
                    cv2.imwrite(str(save_path / f"{base_name}.jpg"), patch)
                    with open(save_path / f"{base_name}.txt", "w") as f:
                        for row in yolo_boxes:
                            f.write(" ".join(row) + "\n")