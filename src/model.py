import torch
from torch import nn
import math

class InputEmbeddings(nn.Module):
  def __init__(self, vocab_size, d_model):
    super().__init__()
    self.d_model = d_model
    self.embeddings = nn.Embedding(vocab_size, d_model)

  def forward(self, x):
    embedded = self.embeddings(x) * math.sqrt(self.d_model)
    return embedded
  
class PositionalEncoding(nn.Module):
  def __init__(self, max_seq_length, d_model, dropout):
    super().__init__()
    self.d_model = d_model
    self.dropout = nn.Dropout(p=dropout)
    encodings = torch.zeros(max_seq_length, self.d_model, dtype=torch.float32)

    pos_vector = torch.arange(0, max_seq_length, dtype=torch.float32).unsqueeze(1)
    dim_vector = torch.arange(0, self.d_model, step=2)
    denominator = torch.exp(dim_vector * (-math.log(10000) / self.d_model)).unsqueeze(0)

    raw_values = pos_vector @ denominator
    torch.sin(raw_values, out=encodings[:, 0::2])
    torch.cos(raw_values, out=encodings[:, 1::2])

    encodings = encodings.unsqueeze(0)
    self.register_buffer("encodings", encodings)

  def forward(self, x):
    length = x.size(1)
    x = x + self.encodings[:, :length]
    return self.dropout(x)
  

class MultiHeadAttention(nn.Module):
  def __init__(self, num_heads, d_model,):
    super().__init__()

    self.num_heads = num_heads
    self.d_model = d_model
    self.dropout = nn.Dropout(p=0.0)

    self.wq = nn.Linear(d_model, d_model)
    self.wk = nn.Linear(d_model, d_model)
    self.wv = nn.Linear(d_model, d_model)
    self.wo = nn.Linear(d_model, d_model)

  def forward(self, q, k = None, v = None, causal=False, mask=None):
    if k == None: k = q
    if v == None: v = q

    Bq, Tq, Cq = q.size()
    Bk, Tk, Ck = k.size()
    Bv, Tv, Cv = v.size()

    # Ensure batch sizes and model dimensions are consistent
    assert Bq == Bk == Bv, "Batch sizes of q, k, v must be equal"
    assert Cq == Ck == Cv == self.d_model, "Model dimensions of q, k, v must be equal to d_model"

    dk = self.d_model // self.num_heads

    Q = (self.wq(q)).view(Bq, Tq, self.num_heads, dk).transpose(1, 2)
    K = (self.wk(k)).view(Bk, Tk, self.num_heads, dk).transpose(1, 2)
    V = (self.wv(v)).view(Bv, Tv, self.num_heads, dk).transpose(1, 2)

    raw_att_scores = (Q @ K.transpose(-2, -1))

    att = raw_att_scores / (math.sqrt(dk))
    if causal:
      lt_mask = torch.triu(torch.ones(att.size(-1), att.size(-1)), diagonal=1).to(att.device)
      att = att.masked_fill(lt_mask == 1, float('-inf'))
    if mask is not None:
      att = att.masked_fill(mask == 0, float('-inf'))

    att = F.softmax(att, dim=-1)
    att = self.dropout(att);
    y = (att @ V).transpose(1, 2).contiguous().view(Bq, Tq, Cq)
    y = self.wo(y)
    return y

class MLP(nn.Module):
  def __init__(self, d_model, d_ff, dropout):
    super().__init__()
    self.w1 = nn.Linear(d_model, d_ff)
    self.relu = nn.ReLU()
    self.w2 = nn.Linear(d_ff, d_model)
    self.dropout = nn.Dropout(p=dropout)

  def forward(self, x):
    return self.dropout(self.w2(self.relu(self.w1(x))))
  

class LayerNorm(nn.Module):
  def __init__(self, d_model, epsilon=1e-5):
    super().__init__()
    self.gamma = nn.Parameter(torch.ones(d_model))
    self.beta = nn.Parameter(torch.zeros(d_model))
    self.epsilon = epsilon

  def forward(self, x):
    mean = torch.mean(x, dim=-1, keepdim=True)
    var = torch.var(x, dim=-1, keepdim=True, correction=0)

    output = self.gamma * ((x - mean) / torch.sqrt(var + self.epsilon)) + self.beta
    return output

class EncoderBlock(nn.Module):
  def __init__(self, num_heads, d_model, d_ff, dropout):
    super().__init__()
    self.ln_1 = LayerNorm(d_model=d_model)
    self.mha = MultiHeadAttention(num_heads=num_heads, d_model=d_model)
    self.ln_2 = LayerNorm(d_model=d_model)
    self.ff = MLP(d_model=d_model, d_ff=d_ff, dropout=dropout)

  def forward(self, x, src_mask):
    x = x + self.mha(self.ln_1(x), mask=src_mask)
    x = x + self.ff(self.ln_2(x))
    return x

class DecoderBlock(nn.Module):
  def __init__(self, num_heads, d_model, d_ff, dropout):
    super().__init__()
    self.ln_1 = LayerNorm(d_model=d_model)
    self.self_attention = MultiHeadAttention(num_heads=num_heads, d_model=d_model)
    self.ln_2 = LayerNorm(d_model=d_model)
    self.cross_attention = MultiHeadAttention(num_heads=num_heads, d_model=d_model)
    self.ln_3 = LayerNorm(d_model=d_model)
    self.ff = MLP(d_model=d_model, d_ff=d_ff, dropout=dropout)

  def forward(self, x, enc_output, src_mask, tgt_mask):
    x = x + self.self_attention(self.ln_1(x), causal=True, mask=tgt_mask)
    x = x + self.cross_attention(q=self.ln_2(x), k=enc_output, v=enc_output, mask=src_mask)
    x = x + self.ff(self.ln_3(x))
    return x

class Transformer(nn.Module):
  def __init__(self, src_vocab_size, tgt_vocab_size, d_model, num_heads, d_ff, max_seq_len, num_layers=6, dropout=0.0):
    super().__init__()

    # Input Output Embeddings and Positional Encodings
    self.src_embeddings = InputEmbeddings(src_vocab_size, d_model)
    self.tgt_embeddings = InputEmbeddings(tgt_vocab_size, d_model)
    self.pos_encodings = PositionalEncoding(max_seq_len, d_model, dropout)

    # Encoder Stack
    self.encoder_stack = nn.ModuleList(
        [EncoderBlock(num_heads, d_model, d_ff, dropout)
        for _ in range(num_layers)])

    # Decoder Stack
    self.decoder_stack = nn.ModuleList(
        [DecoderBlock(num_heads, d_model, d_ff, dropout)
        for _ in range(num_layers)])

    # Final Linear Layer
    self.final_layer = nn.Linear(d_model, tgt_vocab_size)

  def forward(self, src, tgt, src_mask=None, tgt_mask=None):
    enc_x = self.pos_encodings(self.src_embeddings(src))

    for encoder_layer in self.encoder_stack:
      enc_x = encoder_layer(enc_x, src_mask)

    dec_x = self.pos_encodings(self.tgt_embeddings(tgt))

    for decoder_layer in self.decoder_stack:
      dec_x = decoder_layer(dec_x, enc_x, src_mask, tgt_mask)

    logits = self.final_layer(dec_x)

    return logits