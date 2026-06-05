# Reconstructing "Attention Is All You Need": A From-Scratch Transformer Implementation

A rigorous, from-scratch reconstruction of the classic Transformer architecture introduced by Vaswani et al. in *Attention Is All You Need*. Shifting away from standard notebook-style high-level APIs, this project serves as a deep dive into the underlying tensor mechanics, structural multi-head routing, and autoregressive decoding spaces that define modern sequence-to-sequence modeling.

The final system is built modularly in raw PyTorch, utilizing Hugging Face's multilingual BERT tokenizer purely for vocabulary tokenization, and optimized via an engineered regularization sweep.

---

## Architectural Insights & Core Implementations

Recreating this paper required translating mathematical equations directly into structural PyTorch tensor blocks. 

### 1. Tokenization
* **What I Learned:** Tokenization is the process of breaking down chunks of text into smaller pieces called tokens that can be managed by the model. There are 3 types of tokenizers, first is Word-Level Tokenization which splits the text based on whitespace; Word-Level is the most intuitive when dealing with Western languages such as English and Spanish, however, it falters when dealing with Eastern languages that have ambigous word boundaries like Japanese. Character-Level tokenization splits the text into individual characters, and while it is the easiest to implement, the standalone characters don't provide much context, making it harder to capture patterns within data. Then there is Sub-Word Tokenization which strikes a balance between character and word level which helps it capture words not in the vocabulary.
* **What I Did:** For this project, I used Hugging Face's multilingual BERT tokenizer, it is a pretrained model based on on the top 104 languages in the world. Since this project is mostly focused on replicating the attention mechanism, I wanted to leverage a pre-trained tokenizer to avoid any hiccups that come with tokenization such as dealing with words that are not in the vocabulary as well as having a smaller vocab size.

### 2. Embeddings and Positional Encodings.
* **What I Learned:** After we have broken down the text into tokens, we need to convert those tokens into something the computer understands. To do this, we turn each token into a vector of numbers by turning the token into an ID and applying an embedding matrix. This vector encodes all semantic meaning of that word, ideally we'd like words with similar semantic meanings to have similar vectors. For example, the vector for father and the vector for king should have a similar encoding that represents gender.
* Additionally, the Transformer architecture makes use of positional encodings that is responsible for telling the model what position the token occupies in the sequence. Transformers rely on positional encodings because they process all tokens at the same time and having positional encodings removes the property of permutation invariance.
* **What I Did:** The original paper uses trigonometric functions for positional encodings so that is also what I did here. Trigonometic functions are bounded (doesn't grow with long sequences), consistent regardless of sequence length, and easy for the model to generalize.

### 3. Scaled Dot-Product & Multi-Head Attention (MHA)
* **What I Learned:** The mathematical beauty of Multi-Head Attention lies in splitting the embedding dimension ($d_{model} = 512$) into specialized subspaces. 
* **What I Did:** I originally benchmarked the system with 4 heads ($d_k = 64$). Upgrading to the paper's default of **8 heads** ($d_k = 64$) fundamentally improved context tracking. It forced the model to leverage parallel "linguistic feature channels" (e.g., tracking gendered noun agreements vs. long-range German verb final-position sorting) without increasing the absolute parameter count.
* **The Scale Factor:** Implementing the scaling factor $\frac{1}{\sqrt{d_k}}$ manually highlighted its role in preventing dot-products from growing excessively large in high dimensions, which would otherwise push the softmax function into regions with dangerously small gradients.

### 4. Causal Masking & Structural Alignment
* **What I Learned:** During training, the Decoder processes the whole sequence at once via **Teacher Forcing**. To maintain the integrity of a real-world autoregressive scenario, future tokens must be completely blinded.
* **What I Did** I engineered a dynamic, 4D broadcasting system combining a target padding mask with a lower-triangular boolean mask (`lt_mask`). This explicitly zeroes out upper-triangular energy scores in the self-attention matrix, ensuring position $i$ can only attend to positions less than or equal to $i$.

### 5. Pre-Normalization vs Post Normalization
* **What I Learned:** When doing research on the transformer and modern ones at that I noticed that most use Pre-Layer Normalization unlike Post Layer Normalization in the paper. I read another paper "On Layer Normalization in the Transformer Architecture" by Xiong et al (2020) that goes more in depth on the difference. The paper showed that the original transformer used a warm-up stage during training in order to avoid dealing with extremely large gradients; however, this problem can be avoided if you normalize before passing into the sublayer.
* **What I did:** When making the forward functions for the encoder and decoder, I would pass the data through the LayerNorm before it goes into the attention or feed forward layers.

---

## 📈 Optimization, Metrics Tracking, and Taming Model Capacity

A major milestone of this project was setting up proper validation tracking to observe the exact moment the network shifted from generalized learning to brittle memorization.



### Experiment 1: The Baseline Architecture (Overfitting)
* **Configuration:** 4 Attention Heads, 10% Dropout, Hard One-Hot Targets, No Weight Decay.
* **Observation:** Training loss glided down to a deceptive **0.24** by Epoch 19. However, the Validation Loss plateaued at Epoch 13 (**3.34**) and turned sharply upward to **3.55**.
* **Takeaway:** Cross-entropy with hard one-hot targets forces the network to calculate predictions with absolute certainty ($1.0$). To achieve this, the model drove its logit weights to extremes, memorizing unique phrasing patterns in the training set rather than learning German syntax.

### Experiment 2: The Fully Regularized Framework (Optimal Generalization)
* **Configuration:** 8 Attention Heads, 15% Dropout, 0.1 Label Smoothing, 0.01 Weight Decay (AdamW).
* **Observation:** Epoch 0 loss started significantly higher (Train: ~29.1, Val: ~15.2) due to **Label Smoothing** allocating 10% of the target probability mass across the 119k-token vocabulary. Training loss reached a realistic floor of **2.81**, while Validation Loss converged cleanly to **3.65** without bending backward.
* **Takeaway:** Forcing the model to remain structurally uncertain via label smoothing and higher dropout acted as a powerful regularizer. It stabilized attention routing paths and dramatically boosted out-of-distribution validation performance.

---

## 🛠️ Key Engineering Challenges & Debugging Journey

1. **The Pre-Tokenization Shape Pitfall:** Early implementations tokenized sentences individually before batching, leading to multi-nested variable-length row errors. I resolved this by writing a custom `collate` to intercept dataloader batches, tokenize the raw text dynamically at runtime, and enforce uniform sequence-length padding directly across the batch tensors.
2. **Dynamic Tensor Shifting Misalignments:** Encountered sequence mismatches during target shifting ($tgt[:, :-1]$ for decoder inputs vs. $tgt[:, 1:]$ for loss targets). Debugging this required restructuring the causal masks to match the dynamically updating sequence columns down the processing timeline.
3. **Hardware & Memory Optimization:** CPU bound-checking pipelines severely constrained execution. Migrating the data architecture onto an active CUDA device on a remote T4 GPU unlocked massive parallel speedups. I also integrated explicit `torch.no_grad()` blocks and encoder-output caching (`memory`) in the inference loop to prevent VRAM memory overflows during autoregressive generation.

---

## 📁 Repository Structure

```text
transformer-translation/
│
├── src/
│   ├── __init__.py
│   ├── config.py         # Model hyperparameters (d_model, nhead, dropout, etc.)
│   ├── model.py          # Custom Encoder, Decoder, and Multi-Head Attention layers
│   ├── dataset.py        # Tokenizer initialization and dynamic collation pipeline
│   └── utils.py          # Look-ahead causal masking and metric plotters
│
├── checkpoints/          # Stores early-stopped optimal weight snapshots (.pt files)
│
├── outputs/              # Evaluation assets destination
│   └── loss_curve.png    # Matplotlib line chart tracking training history
│
├── train.py              # Main training orchestration and evaluation engine
├── translate.py          # Interactive command-line inference loop interface
└── requirements.txt      # Environment dependencies for perfect reproducibility