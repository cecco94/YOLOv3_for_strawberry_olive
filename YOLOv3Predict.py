import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

from YOLOv3Net import YOLOv3
from constants import ANCHORS, class_labels, image_size, device
from utils import decode_predictions_to_boxes, nms


class YOLOInference:
    """
    Classe per fare inferenza su nuove immagini
     """
    def __init__(self, checkpoint_path, conf_threshold=0.5, iou_threshold=0.4):
        self.device = device
        self.image_size = image_size
        # per fare non max suppr.
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        # Carica il modello
        print(f"Caricamento modello da {checkpoint_path}...")
        self.model = YOLOv3(num_classes=len(class_labels)).to(self.device)
        self.load_checkpoint(checkpoint_path)
        self.model.eval() # moello in modalità evaluation (non train)

        # Prepara le trasformazioni
        self.transform = A.Compose(
            [
                A.LongestMaxSize(max_size=image_size),
                A.PadIfNeeded(
                    min_height=image_size,
                    min_width=image_size,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=0
                ),
                A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
                ToTensorV2(),
            ]
        )

        # Moltiplichiamo il tensore delle ancore per lo scalare image_size.
        self.scaled_anchors = (
                torch.tensor(ANCHORS).to(self.device) * self.image_size
        )

    def load_checkpoint(self, checkpoint_path):
        # Usa weights_only=True se il file contiene SOLO lo state_dict, False se contiene tutto il dizionario
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            # Fallback per versioni vecchie di torch che non supportano weights_only
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)

    def predict_and_plot(self, image_path):
        """
        Prende il percorso di un'immagine, predice le box e le plotta.
        """
        # Carica e trasforma l'immagine
        image = np.array(Image.open(image_path).convert("RGB"))
        original_image = image.copy()  # Copia per il plot finale

        transformed = self.transform(image=image)
        img_tensor = transformed["image"].unsqueeze(0).to(self.device)

        # Predizione
        with torch.no_grad():
            out = self.model(img_tensor)

        # Conversione output in Bounding Boxes
        bboxes = []
        for i in range(3):  # Per ogni scala (0, 1, 2)
            S = out[i].shape[2]  # Recupera la dimensione della griglia (13, 26 o 52)

            # Le ancore in constants.py sono normalizzate (0-1).
            # La funzione decode_predictions_to_boxes divide per S.
            # Quindi dobbiamo moltiplicare le ancore per S prima di passarle.
            anchor = torch.tensor([tuple(a) for a in ANCHORS[i]]).to(self.device) * S
            # codifico le predizioni della rete nel formato giusto
            boxes_scale = decode_predictions_to_boxes(out[i], anchor, S, is_predictions=True)
            for box in boxes_scale:
                bboxes += box  # Appiattisce la lista del batch

        # Non-Maximum Suppression (rimuove box sovrapposte e con bassa confidenza)
        nms_boxes = nms(bboxes, self.iou_threshold, self.conf_threshold)

        if not nms_boxes:
            print("Nessuna box trovata sopra la soglia di confidenza.")
        else:
            print(f"Trovate {len(nms_boxes)} box!")

        # Plot
        self.plot_boxes(original_image, nms_boxes)

    def plot_boxes(self, image, boxes):
        """
        Disegna le box sull'immagine originale.
        Le box in arrivo da NMS sono normalizzate [0,1] rispetto alla griglia 416x416.
        Dobbiamo riportarle alle dimensioni originali dell'immagine, tenendo conto del padding.
        """
        img_h, img_w, _ = image.shape

        # Logica per rimuovere il padding aggiunto da Albumentations:
        # Albumentations LongestMaxSize scala il lato più lungo a 416
        # PadIfNeeded aggiunge padding per rendere l'immagine quadrata
        scale = self.image_size / max(img_h, img_w)
        pad_w = (self.image_size - img_w * scale) / 2
        pad_h = (self.image_size - img_h * scale) / 2

        fig, ax = plt.subplots(1, figsize=(10, 10))
        ax.imshow(image)

        cmap = plt.get_cmap("tab10")
        colors = [cmap(i) for i in np.linspace(0, 1, len(class_labels))]

        for box in boxes:
            class_pred = int(box[0])
            conf = box[1]
            box_data = box[2:]  # x, y, w, h (tutti 0-1 rispetto all'immagine quadrata 416x416)

            # Converti da coordinate normalizzate 416x416 a pixel 416x416
            x_c = box_data[0] * self.image_size
            y_c = box_data[1] * self.image_size
            w = box_data[2] * self.image_size
            h = box_data[3] * self.image_size

            # Rimuovi il padding e scala indietro alle dimensioni originali
            x_c = (x_c - pad_w) / scale
            y_c = (y_c - pad_h) / scale
            w = w / scale
            h = h / scale

            # Calcola coordinate angolo alto-sinistra
            x_min = x_c - (w / 2)
            y_min = y_c - (h / 2)

            # Disegna
            rect = patches.Rectangle(
                (x_min, y_min), w, h,
                linewidth=2,
                edgecolor=colors[class_pred],
                facecolor="none"
            )
            ax.add_patch(rect)

            label_text = f"{class_labels[class_pred]}: {conf:.2f}"
            plt.text(
                x_min, y_min, label_text,
                color="white", fontsize=10, bbox={"color": colors[class_pred], "pad": 0}
            )

        plt.axis("off")
        plt.show()


if __name__ == "__main__":
    # Percorso del modello salvato
    checkpoint_file = "best_yolo.pth"

    # Percorso di un'immagine di test (puoi prenderne una dal validation set)
    test_image = r"./dataset/test/test68.jpg"  # Cambia con il tuo percorso

    inference = YOLOInference(checkpoint_file, conf_threshold=0.75, iou_threshold=0.2)
    inference.predict_and_plot(test_image)