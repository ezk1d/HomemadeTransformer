import datasets
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

from src.config import MAX_SEQ_LEN

def get_dataset():
    data = datasets.load_dataset("bentrevett/multi30k")
    return data

def get_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    return tokenizer  

def get_dataloader(dataset, tokenizer, batch_size):
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer)
    )
    
    return dataloader

def collate(batch, tokenizer):
  src_texts = [item["en"] for item in batch]
  tgt_texts = [item["de"] for item in batch]

  src = tokenizer(
      src_texts,
      padding=True,
      truncation=True,
      max_length=MAX_SEQ_LEN,
      return_tensors="pt"
  )

  tgt = tokenizer(
      tgt_texts,
      padding=True,
      truncation=True,
      max_length=MAX_SEQ_LEN,
      return_tensors="pt"
  )

  src_tokens = src["input_ids"]
  tgt_tokens = tgt["input_ids"]
  src_paddings = src["attention_mask"]
  tgt_paddings = tgt["attention_mask"]

  return src_tokens, tgt_tokens, src_paddings, tgt_paddings