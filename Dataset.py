"""
YOLOv3 Dataset Module - Minimal Version
========================================

Complete module with preprocessing and ultra-fast dataset loading.

Usage:
    # First time: preprocess your data
    python dataset_complete.py --preprocess

    # Normal usage: import and use
    from dataset_complete import YOLOv3DatasetUltraFast
"""

import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
from torch.utils.data import Dataset

from constants import ANCHORS, class_labels
from utils import plot_from_targets, plot_yolo_boxes


# PREPROCESSING
# Per rendere più veloce possibile l'addestramento, faccio tutte le
# trasformazioni prima e salvo i campioni trasformati nel disco
def preprocess_dataset(input_dir, output_dir, image_size=416):
    """
    Preprocess dataset: resize, pad, normalize, and save.
    """

    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)

    # Preprocessing pipeline
    # Faccio un resize di tutte le immagini per renderle 416x416
    # mantenendo le proporzioni originali
    preprocess = A.Compose(
        [
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=cv2.BORDER_CONSTANT,
                value=0
            ),
            A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255.0),
        ],
        bbox_params=A.BboxParams(format="yolo", min_visibility=0.4, label_fields=[])
    )

    # Get images
    image_dir = os.path.join(input_dir, "images")
    label_dir = os.path.join(input_dir, "labels")

    image_files = sorted([f for f in os.listdir(image_dir)
                          if f.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))])

    # Process images
    for img_filename in tqdm(image_files, desc=f"Processing {input_dir}"):
        try:
            # Load image
            img_path = os.path.join(image_dir, img_filename)
            image = np.array(Image.open(img_path).convert("RGB"))

            # Load labels
            label_filename = os.path.splitext(img_filename)[0] + '.txt'
            label_path = os.path.join(label_dir, label_filename)

            bboxes = []
            if os.path.exists(label_path):
                data = np.loadtxt(label_path, ndmin=2)
                if data.size > 0:
                    coords = np.clip(data[:, 1:5], 0.0, 1.0)
                    valid_mask = (coords[:, 2] > 0) & (coords[:, 3] > 0)

                    if np.any(valid_mask):
                        coords = coords[valid_mask]
                        classes = data[valid_mask, 0]
                        bboxes = np.column_stack([coords, classes]).tolist()

            if not bboxes:
                continue

            # Apply preprocessing
            transformed = preprocess(image=image, bboxes=bboxes)
            processed_image = transformed["image"]
            processed_bboxes = transformed["bboxes"]

            if not processed_bboxes:
                continue

            # Save preprocessed image
            base_name = os.path.splitext(img_filename)[0]
            np.save(
                os.path.join(output_dir, "images", f"{base_name}.npy"),
                processed_image.astype(np.float32)
            )

            # Save labels
            label_data = np.array(processed_bboxes)
            label_output = np.column_stack([
                label_data[:, 4],
                label_data[:, 0:4]
            ])
            np.savetxt(
                os.path.join(output_dir, "labels", f"{base_name}.txt"),
                label_output,
                fmt='%d %.6f %.6f %.6f %.6f'
            )

        except Exception as e:
            continue


# DATASET CLASS
class YOLOv3Dataset(Dataset):
    """
    Dataset con classe al primo posto: [class, x, y, w, h]
    Ho già scalato prima tutte le immagini e le box, nella getitem deve
    solo fare trasformazioni casuali (per augmentation) e restituire il campione
    """

    def __init__(self, data_dir, anchors, image_size=416, grid_sizes=(13,26,52), num_classes=2, augment=True):
        """
        Restituisce una lista di campioni che contengono l'immagine (file npy) e le box (lista di vettori)
        """
        self.data_dir = data_dir
        self.image_dir = os.path.join(data_dir, "images")
        self.label_dir = os.path.join(data_dir, "labels")
        self.image_size = image_size
        self.augment = augment
        self.grid_sizes = grid_sizes
        self.anchors = torch.tensor(anchors[0] + anchors[1] + anchors[2], dtype=torch.float32)
        self.num_anchors_per_scale = 3
        self.num_classes = num_classes
        self.ignore_iou_thresh = 0.5 # questo è nel caso di due anchor buone per lo stesso obj

        # Caricamento in RAM dei campioni
        npy_files = sorted([f for f in os.listdir(self.image_dir) if f.endswith('.npy')])
        self.samples = []
        for npy_file in tqdm(npy_files, desc=f"Loading {data_dir}"):
            image = np.load(os.path.join(self.image_dir, npy_file))
            label_path = os.path.join(self.label_dir, npy_file.replace(".npy", ".txt"))
            bboxes = self._load_labels(label_path)
            self.samples.append({'image': image, 'bboxes': bboxes})

        self._setup_transforms()


    def _load_labels(self, label_path):
        """
        Prende il nome del sample e restituisce una lista con le box
        nel formato [class, x, y, w, h]     (quello del file)
        """
        bboxes = []
        classes = []
        if os.path.exists(label_path):
            data = np.loadtxt(label_path, ndmin=2)
            if data.size > 0:
                # Prendi solo x, y, w, h e assicurati che siano nel range [0, 1]
                coords = np.clip(data[:, 1:5], 0.0, 1.0).tolist()
                classes = data[:, 0].astype(int).tolist()

                # Uniamo per comodità interna: [[x, y, w, h, class], ...]
                for i in range(len(coords)):
                    bboxes.append(coords[i] + [classes[i]])
        return bboxes


    def _setup_transforms(self):
        """
        Prepara le trasformazioni da fare all'immagine durante il train
        se augment=False, restituisce semplicemente l'immagine come tensore
        """
        bbox_params = A.BboxParams(format="yolo", label_fields=[], min_visibility=0.4)

        if self.augment:
            self.transform = A.Compose([
                # Cambio del 50% uno dei param della foto con probab 50%
                A.ColorJitter(0.5, 0.5, 0.5, 0.5, p=0.5),
                A.HorizontalFlip(p=0.5),
                ToTensorV2()
            ], bbox_params=bbox_params)
        else:
            self.transform = A.Compose([ToTensorV2()], bbox_params=bbox_params)


    def __getitem__(self, idx):
        """
        Prende l'indice del campione e restituisce una coppia
        image = tensore img (trasformata se serve)
        bboxes = box in formato YOLO3 usato nella loss
        """
        sample = self.samples[idx]
        image = sample['image'].copy()
        bboxes = sample['bboxes'].copy()

        transformed = self.transform(image=image, bboxes=bboxes)
        image = transformed["image"]
        bboxes = transformed["bboxes"]

        targets = self._build_targets(bboxes)
        return image, targets


    def _build_targets(self, bboxes):
        """
        Riscrive il target da semplice lista di bbox al formato usato nella loss:
        un tensore [ancore, S, S, [conf, x, y, w, h, classe] ]
        """
        targets = [torch.zeros((self.num_anchors_per_scale, s, s, 6)) for s in self.grid_sizes]
        from utils import iou

        # per ogni oggetto nell'img prende la sua box e la confronta con le 9 anchor boxes (iou)
        for box in bboxes:
            x, y, width, height, class_label = box

            box_wh = torch.tensor([width, height])
            iou_anchors = iou(box_wh, self.anchors, is_pred=False)
            anchor_indices = iou_anchors.argsort(descending=True) # ordina le anchors dalla migliore

            has_anchor = [False, False, False]   # all'inizio non ha ancore associate
            for anchor_idx in anchor_indices:
                scale_idx = anchor_idx // self.num_anchors_per_scale # capisce la scala
                anchor_on_scale = anchor_idx % self.num_anchors_per_scale
                s = self.grid_sizes[scale_idx]
                i, j = int(s * y), int(s * x)   # calcola la cella

                # controllo se l'ancora è libera
                anchor_taken = targets[scale_idx][anchor_on_scale, i, j, 0]

                if not anchor_taken and not has_anchor[scale_idx]:
                    targets[scale_idx][anchor_on_scale, i, j, 0] = 1 # confidenza 1
                    targets[scale_idx][anchor_on_scale, i, j, 1:5] = torch.tensor(
                        [s * x - j,     # box in relazione alla cella
                         s * y - i,
                         width * s,
                         height * s]    )
                    targets[scale_idx][anchor_on_scale, i, j, 5] = int(class_label) # classe
                    has_anchor[scale_idx] = True # indico che l'ancora è occupata
                elif not anchor_taken and iou_anchors[anchor_idx] > self.ignore_iou_thresh:
                    targets[scale_idx][anchor_on_scale, i, j, 0] = -1 # se un'altra ancora è buona,
                    # imposto la confidenza a -1, per dire alla loss di ignorare la box quasi buona
                    # gestisco il caso in cui la rete predice due box buone, ma ne accetto solo una

        return tuple(targets)


    def __len__(self):
        return len(self.samples)



def main():
    # LO USO SOLO UNA VOLTA PER CREARE IL DATASET PREPROCESSATO
    # input_dir = "./dataset/VAL"
    # output_dir = "./dataset/VAL_preprocessed"
    # preprocess_dataset(input_dir, output_dir)

    # ORA MI SERVE SOLO PER VEDERE SE é ANDATA BENE

    # 1. Test con get_raw_sample (Utility semplice)
    img_path = r"C:\Users\nicco\PycharmProjects\YOLOv3_from_scratch\dataset\VAL\images\G1_0007.jpg"
    label_path = r"C:\Users\nicco\PycharmProjects\YOLOv3_from_scratch\dataset\VAL\labels\G1_0007.txt"
    plot_yolo_boxes(img_path, label_path)

    # 2. Verifico che ridimensiona bene le img
    val_dataset = YOLOv3Dataset("./dataset/VAL_preprocessed", ANCHORS, augment=False)
    img, targets = val_dataset[0]
    plot_from_targets(img, targets, class_labels)

    # 3. Verifico che la augmentation funziona
    val_dataset = YOLOv3Dataset("./dataset/VAL_preprocessed", ANCHORS, augment=True)
    img, targets = val_dataset[0]
    plot_from_targets(img, targets, class_labels)

if __name__ == "__main__":
    main()