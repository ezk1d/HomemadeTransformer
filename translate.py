import torch
import src.config as config
from src.model import Transformer
from src.dataset import get_tokenizer


# Creating a translation function from English to German

def en_to_de(sentence, model, tokenizer, max_len=100, device=config.DEVICE):
  model.eval()

  src_encoded = tokenizer(sentence, return_tensors="pt")
  src_tokens = src_encoded["input_ids"].to(device)
  src_mask = src_encoded["attention_mask"].unsqueeze(1).unsqueeze(2).to(device)

  with torch.no_grad():
    enc_x = model.pos_encodings(model.src_embeddings(src_tokens))

    for encoder_layer in model.encoder_stack:
      enc_x = encoder_layer(enc_x, src_mask=src_mask)
    
  decoded = [tokenizer.cls_token_id]

  for _ in range(max_len):
    tgt = torch.tensor([decoded], dtype=torch.int64, device=device)
    tgt_len = tgt.size(1)

    with torch.no_grad():
      dec_x = model.pos_encodings(model.tgt_embeddings(tgt))

      for decoder_layer in model.decoder_stack:
        dec_x = decoder_layer(dec_x, enc_x, src_mask=src_mask)

      logits = model.final_layer(dec_x)
    
    next_token = logits[0, -1, :].argmax(dim=-1).item()
    decoded.append(next_token)

    if next_token == tokenizer.sep_token_id:
      break
  translated = tokenizer.decode(decoded, skip_special_tokens=True)
  return translated
    

def main():
    print("Loading model and tokenizer...")
    tokenizer = get_tokenizer()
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
    
    model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location=config.DEVICE))
    print("Model loaded successfully!")
    
    sentence = input("Enter an English sentence to translate to German: ")
    translation = en_to_de(sentence, model, tokenizer)
    print(f"Translation: {translation}")

if __name__ == "__main__":
    main()