import torch
from torch import nn
from utils import iou


def generalized_iou(bboxes1, bboxes2, box_format="midpoint"):
    """
    Calcola la Generalized Intersection over Union (GIoU).
    Gestisce meglio il caso di box che non si intersecano

    bboxes1: predizioni (batch_size, 4)
    bboxes2: target (batch_size, 4)
    box_format: "midpoint" (x,y,w,h) o "corners" (x1,y1,x2,y2)
    """
    if box_format == "midpoint":
        # Conversione da centro, larghezza, altezza ad angoli (x1, y1, x2, y2)
        b1_x1 = bboxes1[..., 0:1] - bboxes1[..., 2:3] / 2
        b1_y1 = bboxes1[..., 1:2] - bboxes1[..., 3:4] / 2
        b1_x2 = bboxes1[..., 0:1] + bboxes1[..., 2:3] / 2
        b1_y2 = bboxes1[..., 1:2] + bboxes1[..., 3:4] / 2

        b2_x1 = bboxes2[..., 0:1] - bboxes2[..., 2:3] / 2
        b2_y1 = bboxes2[..., 1:2] - bboxes2[..., 3:4] / 2
        b2_x2 = bboxes2[..., 0:1] + bboxes2[..., 2:3] / 2
        b2_y2 = bboxes2[..., 1:2] + bboxes2[..., 3:4] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = bboxes1[..., 0:1], bboxes1[..., 1:2], bboxes1[..., 2:3], bboxes1[..., 3:4]
        b2_x1, b2_y1, b2_x2, b2_y2 = bboxes2[..., 0:1], bboxes2[..., 1:2], bboxes2[..., 2:3], bboxes2[..., 3:4]

    # 1. Calcolo IoU classica
    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)

    intersection = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)

    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1
    union = (w1 * h1) + (w2 * h2) - intersection

    iou = intersection / (union + 1e-6)

    # 2. Calcolo GIoU (Trovare il box contenitore C)
    c_x1 = torch.min(b1_x1, b2_x1)
    c_y1 = torch.min(b1_y1, b2_y1)
    c_x2 = torch.max(b1_x2, b2_x2)
    c_y2 = torch.max(b1_y2, b2_y2)

    # Area del minimo rettangolo racchiudente C
    area_c = (c_x2 - c_x1) * (c_y2 - c_y1)

    # Formula GIoU: IoU - (Area(C) - Union) / Area(C)
    giou = iou - (area_c - union) / (area_c + 1e-6)

    return giou


class YOLOLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.sigmoid = nn.Sigmoid()

        # per favorire diversamente ogni parte della loss
        self.lambda_box = 10.0
        self.lambda_no_obj = 0.5
        self.lambda_obj = 1.0
        self.lambda_class = 1.0

    def forward(self, pred, target, anchors):
        # 1. Maschere
        obj = target[..., 0] == 1
        no_obj = target[..., 0] == 0

        # 2. No Object Loss
        no_object_loss = self.bce(pred[..., 0:1][no_obj], target[..., 0:1][no_obj])

        # --- MODIFICA QUI ---
        S = target.shape[2]
        # Calcoliamo e ESPANDIAMO le ancore per l'intero batch e griglia
        scaled_anchors = (anchors.reshape(1, 3, 1, 1, 2) * S).expand_as(target[..., 3:5])
        # --------------------

        # 3. Object Loss (passiamo le ancore già espanse)
        object_loss = self.obj_loss(target, scaled_anchors, pred, obj)

        # 4. Box Coordinate Loss (passiamo le ancore già espanse)
        box_loss = self.box_loss(target, scaled_anchors, pred, obj)

        # 5. Class Loss
        class_loss = self.class_loss(target, pred, obj)

        return (
                self.lambda_box * box_loss
                + self.lambda_obj * object_loss
                + self.lambda_no_obj * no_object_loss
                + self.lambda_class * class_loss
        )


    def obj_loss(self, target, scaled_anchors, pred, obj):
        # Calcoliamo i box predetti per l'IOU (senza modificare pred in-place)
        box_preds = torch.cat([
            self.sigmoid(pred[..., 1:3]),
            torch.exp(pred[..., 3:5]) * scaled_anchors
        ], dim=-1)

        # Calcoliamo IOU tra predizioni e target reali
        ious = iou(box_preds[obj], target[..., 1:5][obj]).detach()

        # Supervisioniamo la confidenza con l'IOU reale (più stabile di MSE)
        object_loss = self.bce(
            pred[..., 0:1][obj], ious * target[..., 0:1][obj]
        )
        return object_loss

    def box_loss(self, target, scaled_anchors, pred, obj):
        # Predizioni grezze convertite in coordinate globali/locali
        # Nota: box_preds deve essere calcolato come abbiamo fatto per l'obj_loss
        # usando sigmoid per xy e exp per wh

        batch_size = pred.shape[0]
        anchors_expanded = scaled_anchors.expand_as(target[..., 3:5])

        # Costruiamo i box completi per le celle con oggetto
        p_xy = self.sigmoid(pred[..., 1:3][obj])
        p_wh = torch.exp(pred[..., 3:5][obj]) * anchors_expanded[obj]

        t_xy = target[..., 1:3][obj]
        t_wh = target[..., 3:5][obj]

        # Calcolo GIoU
        giou_val = generalized_iou(
            torch.cat([p_xy, p_wh], dim=-1),
            torch.cat([t_xy, t_wh], dim=-1),
            box_format="midpoint"
        )

        # La loss è 1 - GIoU (vogliamo massimizzare GIoU, quindi minimizzare 1-GIoU)
        loss_giou = torch.mean(1.0 - giou_val)

        return loss_giou

    def class_loss(self, target, pred, obj):
        relevant_preds = pred[..., 5:][obj]
        class_targets = torch.zeros_like(relevant_preds)

        # Prendi gli indici delle classi
        true_classes = target[..., 5][obj].long()

        # Riempimento One-Hot
        class_targets[torch.arange(true_classes.shape[0]), true_classes] = 1.0

        return self.bce(relevant_preds, class_targets)