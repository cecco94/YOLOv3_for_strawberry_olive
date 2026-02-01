import os
import torch
from matplotlib import pyplot as plt
from torch import optim
from tqdm import tqdm

from YOLOv3Net import YOLOv3
from YOLOv3Loss import YOLOLoss
from Dataset import YOLOv3Dataset
from constants import ANCHORS, leanring_rate, EPOCHS, PATIENCE, BATCH_SIZE


def batch_loss(loader, model, optimizer, loss_fn, scaler, device, anchor_tensors):
    """
    Calcola la loss di un batch
    """

    loop = tqdm(loader, leave=True) # è una progress bar
    losses = []

    for batch_idx, (x, y) in enumerate(loop):
        # prendo i valori veri
        x = x.to(device)
        y0, y1, y2 = (y[0].to(device), y[1].to(device), y[2].to(device))

        with torch.amp.autocast('cuda'): # usa il formato numerico più efficiente
            out = model(x)  #valori predetti
            loss = (    # sommo la loss di tutte e 3 le griglie
                    loss_fn(out[0], y0, anchor_tensors[0])
                    + loss_fn(out[1], y1, anchor_tensors[1])
                    + loss_fn(out[2], y2, anchor_tensors[2])
            )

        optimizer.zero_grad()   # ripulisco il gradiente dai param accumulati
        scaler.scale(loss).backward()   # backpropagation
        scaler.step(optimizer)  # step di ottimizzazione
        scaler.update() # serve a gestire dinamicamente il formato numerico

        losses.append(loss.item())

        # Monitoraggio Memoria GPU
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        used_gb = (total_bytes - free_bytes) / (1024 ** 3)
        total_gb = total_bytes / (1024 ** 3)

        # Aggiornamento barra di progresso
        loop.set_postfix(
            loss=sum(losses) / len(losses),
            gpu_mem=f"{used_gb:.1f}/{total_gb:.1f}GB"
        )

    # Ritorno la loss media
    return sum(losses) / len(losses)


def plotta_valori_loss(valori_loss_train, valori_loss_val, ckpt_dir):
    """
    Genera e salva il grafico delle loss di Training e Validation.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(valori_loss_train, label='Train Loss')
    plt.plot(valori_loss_val, label='Val Loss')

    plt.title('Andamento della Loss durante il Training')
    plt.xlabel('Epoche')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Salva il grafico nella cartella dei checkpoint
    plot_path = os.path.join(ckpt_dir, 'loss_plot.png')
    plt.savefig(plot_path)
    plt.close()  # Chiude la figura per liberare memoria

    print(f"Grafico delle loss salvato in: {plot_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Converto le ANCHORS in tensori e le spostiamo sul device
    # ANCHORS è una lista di liste di tuple -> Tensor [3, 3, 2]
    anchor_tensors = torch.tensor(ANCHORS, dtype=torch.float32).to(device)

    model = YOLOv3(num_classes=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=leanring_rate, weight_decay=1e-5)
    loss_fn = YOLOLoss()
    scaler = torch.amp.GradScaler('cuda') # ottimizza la precisione numerica fp16, fp32

    train_dataset = YOLOv3Dataset("./dataset/TRAIN_preprocessed", ANCHORS)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    val_dataset = YOLOv3Dataset("./dataset/VAL_preprocessed", ANCHORS, augment=False)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # per early stopping
    best_loss = float("inf")
    counter = 0

    # per il plot
    train_loss = []
    val_loss = []

    print(f"Inizio training su {device}...")

    for epoch in range(EPOCHS):
        model.train()   # imposto il modello in modalità addestramento
        avg_loss = batch_loss(train_loader, model, optimizer, loss_fn, scaler, device, anchor_tensors)
        train_loss.append(avg_loss)
        torch.cuda.empty_cache()   # per pulire la vram

        model.eval() # imposto il modello in modalità inferenza
        val_losses = [] # per fare la media
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y0, y1, y2 = y[0].to(device), y[1].to(device), y[2].to(device)

                out = model(x)
                loss = (
                        loss_fn(out[0], y0, anchor_tensors[0]) +
                        loss_fn(out[1], y1, anchor_tensors[1]) +
                        loss_fn(out[2], y2, anchor_tensors[2])
                )
                val_losses.append(loss.item())

        current_val_loss = sum(val_losses) / len(val_losses) # loss media
        val_loss.append(current_val_loss)
        torch.cuda.empty_cache()
        print(f"Epoch [{epoch + 1}/{EPOCHS}] - Train Loss: {avg_loss:.4f} - Val Loss: {current_val_loss:.4f}")

        # per early stopping:
        if current_val_loss < best_loss:
            best_loss = current_val_loss
            counter = 0
            torch.save(model.state_dict(), "best_yolo.pth")
            print("✓ Checkpoint salvato!")
        else:
            counter += 1
            if counter >= PATIENCE:
                print(f"Early stopping attivato dopo {epoch + 1} epoche.")
                break

    # salvo i grafici delle loss
    if not os.path.exists("plot"):
        os.makedirs("plot")
    plotta_valori_loss(train_loss, val_loss, "plot")


if __name__ == "__main__":
    main()