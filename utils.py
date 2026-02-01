import torch
import torch.nn as nn
import torch.optim as optim

from PIL import ImageFile
from constants import class_labels, device
ImageFile.LOAD_TRUNCATED_IMAGES = True
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import numpy as np
from PIL import Image



def iou(box1, box2, is_pred=True):
    """
    Calcola la Intersection over Union (IoU)
    le coordinate delle box sono nella forma (centro_x, centro_y, width, height)

    """
    if is_pred:
        # Dalle coordinate del centro passo alle coordinate degli spigoli
        b1_x1 = box1[..., 0:1] - box1[..., 2:3] / 2 # centro_x - w/2 = sinistra
        b1_y1 = box1[..., 1:2] - box1[..., 3:4] / 2 # su
        b1_x2 = box1[..., 0:1] + box1[..., 2:3] / 2 # destra
        b1_y2 = box1[..., 1:2] + box1[..., 3:4] / 2 # giù

        b2_x1 = box2[..., 0:1] - box2[..., 2:3] / 2
        b2_y1 = box2[..., 1:2] - box2[..., 3:4] / 2
        b2_x2 = box2[..., 0:1] + box2[..., 2:3] / 2
        b2_y2 = box2[..., 1:2] + box2[..., 3:4] / 2

        # Get the coordinates of the intersection rectangle
        x1 = torch.max(b1_x1, b2_x1) # quello meno a sinistra
        y1 = torch.max(b1_y1, b2_y1) # quello meno in alto
        x2 = torch.min(b1_x2, b2_x2) # quello meno in basso
        y2 = torch.min(b1_y2, b2_y2) # quello meno a destra

        # Se non ci sono intersezioni forzo le dimensioni a 0
        intersection = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

        # Area unione
        box1_area = abs((b1_x2 - b1_x1) * (b1_y2 - b1_y1))
        box2_area = abs((b2_x2 - b2_x1) * (b2_y2 - b2_y1))
        union = box1_area + box2_area - intersection

        # IoU
        epsilon = 1e-6  # per evitare di dividere per zero
        iou_score = intersection / (union + epsilon)
        return iou_score

    else:
        # Quando creo le label cerco la anchor box più simile all'oggetto per ogni
        # oggetto dell'immagine. Non mi interessa la posizione, solo la forma (w, h)
        # quindi uso questa versione semplificata
        intersection_area = torch.min(box1[..., 0], box2[..., 0]) * \
                            torch.min(box1[..., 1], box2[..., 1])

        box1_area = box1[..., 0] * box1[..., 1]
        box2_area = box2[..., 0] * box2[..., 1]
        union_area = box1_area + box2_area - intersection_area

        iou_score = intersection_area / union_area
        return iou_score


def nms(bboxes, iou_threshold, threshold):
    """
    Applica la Non-Maximum Suppression per eliminare le box sovrapposte
    prende una lista di box [class_pred, prob_score, x, y, w, h]  e
    restituisce quella lista sfoltita
    """
    # Filtra le box con confidenza sotto la soglia base
    bboxes = [box for box in bboxes if box[1] > threshold]

    # Ordina le box per confidenza decrescente (la più sicura per prima)
    bboxes = sorted(bboxes, key=lambda x: x[1], reverse=True)

    bboxes_after_nms = []

    while bboxes:
        # Prendi la box con la confidenza più alta
        chosen_box = bboxes.pop(0)

        # Filtra le box rimaste:
        # Tieni la box SOLO SE:
        # a) È di una classe diversa dalla chosen_box
        # b) OPPURE ha una IoU bassa con la chosen_box (non si sovrappongono)
        filtered_bboxes = []
        for box in bboxes:
            same_class = (box[0] == chosen_box[0])
            overlap = iou(
                torch.tensor(chosen_box[2:]).unsqueeze(0),
                torch.tensor(box[2:]).unsqueeze(0)
            )
            if not same_class or overlap < iou_threshold:
                filtered_bboxes.append(box)

        bboxes = filtered_bboxes

        # Aggiungi la chosen_box alla lista finale
        bboxes_after_nms.append(chosen_box)

    return bboxes_after_nms


def decode_predictions_to_boxes(predictions, anchors, s, is_predictions=True):
    """
    Prende i numeri che escono dalla rete e li converte in box sensate
    In uscita ho una lista di box [class_pred, prob_score, x, y, w, h]

    predictions: tensore in uscita dalla rete, di forma (Batch, 3, S, S, 5 + NumClasses)
                                                            5 = [conf, x, y, w, h]
    anchors: le anchor box di riferimento. Le forme prestabilite che vado a modificare
    s: gird size
    is_predictions: permette di gestire sia le predizioni della rete, sia il ground truth
    """
    # Prende solo le future x, y, w, h
    batch_size = predictions.shape[0]
    num_anchors = len(anchors)
    box_predictions = predictions[..., 1:5]

    # Se devo trattare l'uscita della rete, devo trattare questi dati
    # (sigmoide per x,y,confid,  esponenziale per w,h,  classe=classe con punteggio maggiore)
    if is_predictions:
        # Le coord x,y sono rispetto alla cella. Per assicurarmi che varino tra 0 e 1
        # le passo alla sigmoide
        box_predictions[..., 0:2] = torch.sigmoid(box_predictions[..., 0:2])

        # I valori w,h indicano quanto devo scalare le dimensioni dell'ancora
        # quindi scalo anchors per e^w, e^h
        anchors = anchors.reshape(1, len(anchors), 1, 1, 2)
        box_predictions[..., 2:] = torch.exp(box_predictions[..., 2:]) * anchors

        scores = torch.sigmoid(predictions[..., 0:1]) # mando la confidence tra 0 e 1
        # La classe predetta è quella con valore maggiore
        best_class = torch.argmax(predictions[..., 5:], dim=-1).unsqueeze(-1)

    # Se devo trattare i dati che vengono dal ground truth ho meno lavoro,
    # perchè sono già nel formato giusto
    else:
        scores = predictions[..., 0:1]
        best_class = predictions[..., 5:6]

    # Trovo la cella
    cell_indices = (
        torch.arange(s)
        .repeat(predictions.shape[0], 3, s, 1)
        .unsqueeze(-1)
        .to(predictions.device)
    )

    # X finale = (offset nella cella + indice colonna cella) / larghezza griglia
    x = (box_predictions[..., 0:1] + cell_indices)/s
    y = (box_predictions[..., 1:2] + cell_indices.permute(0, 1, 3, 2, 4))/s
    # W, H finali = dimensione calcolata / dimensione griglia
    width_height = box_predictions[..., 2:4]/s

    # Trasforma il tensore 4D (Batch, 3, 13, 13, 6) in una lista 2D (Batch, 507, 6)
    # Ogni riga ora contiene: [classe, score, x, y, w, h]
    converted_bboxes = torch.cat(
        (best_class, scores, x, y, width_height), dim=-1
        ).reshape(batch_size, num_anchors * s * s, 6)
    return converted_bboxes.tolist()


def plot_from_targets(image, targets, class_labels):
    """
    Plotta l'img con le box dopo che ho processato il dataset
    image: Tensore [3, H, W]
    targets: Tupla di 3 tensori [(3, 13, 13, 6), (3, 26, 26, 6), (3, 52, 52, 6)]
    class_labels: Lista dei nomi delle classi
    """
    # 1. Converti immagine da CHW a HWC per matplotlib
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()

    # 2. Estrai i box dai targets
    bboxes = []
    # Grid sizes: [13, 26, 52]
    grid_sizes = [t.shape[1] for t in targets]

    for s_idx, target in enumerate(targets):
        S = grid_sizes[s_idx]
        # Trova gli indici dove la confidenza è 1
        # target shape: [num_anchors, S, S, 6] -> [conf, x, y, w, h, class]
        obj_indices = (target[..., 0] == 1).nonzero(as_tuple=True)

        for i in range(len(obj_indices[0])):
            anc_idx, row, col = obj_indices[0][i], obj_indices[1][i], obj_indices[2][i]
            data = target[anc_idx, row, col]

            # Recupera i dati
            # data[1:3] sono x, y locali (0-1)
            # data[3:5] sono w, h relativi alla griglia
            # data[5] è la classe

            x_cell, y_cell = data[1], data[2]
            w_grid, h_grid = data[3], data[4]
            cls = int(data[5])

            # Converti in coordinate globali [0, 1]
            x_global = (col + x_cell) / S
            y_global = (row + y_cell) / S
            w_global = w_grid / S
            h_global = h_grid / S

            bboxes.append([cls, x_global.item(), y_global.item(), w_global.item(), h_global.item()])

    # 3. Disegno
    fig, ax = plt.subplots(1)
    ax.imshow(image)
    height, width, _ = image.shape

    # Colori per le classi
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in np.linspace(0, 1, len(class_labels))]

    for box in bboxes:
        cls, x, y, w, h = box
        # Calcola l'angolo in alto a sinistra (Top-Left)
        upper_left_x = (x - w / 2) * width
        upper_left_y = (y - h / 2) * height

        rect = patches.Rectangle(
            (upper_left_x, upper_left_y),
            w * width,
            h * height,
            linewidth=2,
            edgecolor=colors[cls],
            facecolor="none",
        )
        ax.add_patch(rect)
        plt.text(upper_left_x, upper_left_y, s=class_labels[cls],
                 color="white", bbox={"color": colors[cls], "pad": 0})

    plt.show()


def plot_yolo_boxes(image_path, label_path):
    """
    Plotta un'immagine con le bounding box in formato YOLO.
    L'immagine e le box sono quelle prese direttamente dal dataset
    senza trasformazioni
    """
    # Carica l'immagine per ottenere le dimensioni originali
    img = Image.open(image_path)
    img_w, img_h = img.size

    # Crea la figura
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img)

    # Leggi il file delle labels
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Errore: File {label_path} non trovato.")
        return

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        cls, x_c, y_c, w, h = map(float, parts)

        # Denormalizzazione delle coordinate
        width = w * img_w
        height = h * img_h
        x_min = (x_c * img_w) - (width / 2)
        y_min = (y_c * img_h) - (height / 2)

        # Crea il rettangolo
        rect = patches.Rectangle(
            (x_min, y_min), width, height,
            linewidth=2, edgecolor='red', facecolor='none'
        )
        ax.add_patch(rect)

        # Aggiunge l'etichetta della classe
        plt.text(
            x_min, y_min, f"Classe: {int(cls)}",
            color='white', fontsize=10, fontweight='bold',
            bbox=dict(facecolor='red', alpha=0.5, edgecolor='none')
        )

    plt.axis('off')  # Nasconde gli assi
    plt.show()