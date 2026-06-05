import os
import torch
import torch.nn as nn
import torch.optim as optim
from src import dataset
import src.config as config
from src.model import Transformer
from src.dataset import get_dataset, get_tokenizer, get_dataloader
import matplotlib.pyplot as plt



def train_epoch(model, dataloader, optimizer, loss_fn, device=config.DEVICE):
  model.train()

  total_loss = 0.0

  for _ , (src, tgt, src_mask, tgt_mask) in enumerate(dataloader):
    src, tgt = src.to(device), tgt.to(device)
    src_mask, tgt_mask = src_mask.to(device), tgt_mask.to(device)

    tgt_input = tgt[:, :-1]
    tgt_y = tgt[:, 1:]
    tgt_mask_input = tgt_mask[:, :-1]

    src_mask = src_mask.unsqueeze(1).unsqueeze(2)
    tgt_mask_input = tgt_mask_input.unsqueeze(1).unsqueeze(2)

    optimizer.zero_grad()

    logits = model(src, tgt_input, src_mask=src_mask, tgt_mask=tgt_mask_input)
    loss = loss_fn(logits.view(-1, config.VOCAB_SIZE), tgt_y.contiguous().view(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    total_loss += loss.item()

  return total_loss / len(dataloader)

def evaluate(model, dataloader, loss_fn, device=config.DEVICE):
  model.eval()
  val_loss = 0

  with torch.no_grad():
    for idx, (src, tgt, src_mask, tgt_mask) in enumerate(dataloader):
      src, tgt = src.to(device), tgt.to(device)
      src_mask, tgt_mask = src_mask.to(device), tgt_mask.to(device)

      tgt_input = tgt[:, :-1]
      tgt_y = tgt[:, 1:]
      tgt_mask_input = tgt_mask[:, :-1]

      src_mask = src_mask.unsqueeze(1).unsqueeze(2)
      tgt_mask_input = tgt_mask_input.unsqueeze(1).unsqueeze(2)

      logits = model(src, tgt_input, src_mask=src_mask, tgt_mask=tgt_mask_input)
      loss = loss_fn(logits.view(-1, config.VOCAB_SIZE), tgt_y.contiguous().view(-1))
      val_loss += loss.item()
  
  return val_loss / len(dataloader)


def main():
    print("Starting training loop...")

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    tokenizer = get_tokenizer()
    dataset = get_dataset()
    train_dataloader = get_dataloader(dataset["train"], tokenizer, config.BATCH_SIZE)
    val_dataloader = get_dataloader(dataset["validation"], tokenizer, config.BATCH_SIZE)

    model = Transformer(
        src_vocab_size=config.VOCAB_SIZE,
        tgt_vocab_size=config.VOCAB_SIZE,
        d_model=config.D_MODEL,
        num_heads=config.NHEAD,
        d_ff=config.D_FF,
        max_seq_len=config.MAX_SEQ_LEN,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT
    ).to(config.DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    for epoch in range(config.EPOCHS):
        train_loss = train_epoch(model, train_dataloader, optimizer, loss_fn)
        validation_loss = evaluate(model, val_dataloader, loss_fn)
        train_losses.append(train_loss)
        val_losses.append(validation_loss)
        print(f"Epoch: {epoch} | Train Loss: {train_loss} | Validation Loss: {validation_loss}")
        if validation_loss < best_val_loss:
            best_val_loss = validation_loss
            torch.save(model.state_dict(), f"checkpoints/best_model.pth")
            print(f"Model checkpoint saved at epoch {epoch} with validation loss {validation_loss}")
    print("Training complete.")
    plt.plot(train_losses, label="Train Loss", color="blue")
    plt.plot(val_losses, label="Validation Loss", color="orange")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.savefig("outputs/loss_plot.png")
    plt.show()

if __name__ == "__main__":
    main()