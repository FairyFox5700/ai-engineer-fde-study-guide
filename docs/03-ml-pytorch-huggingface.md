# Machine Learning — PyTorch and Hugging Face

## 1. Fundamentals

Machine learning is the practice of building systems that improve at a task by learning statistical patterns from data rather than being explicitly programmed with rules. Instead of writing `if-else` logic to detect spam, you show a model thousands of labeled emails and let it infer the decision boundary itself. The three classical paradigms are **supervised learning** (you have input-output pairs, e.g. images labeled "cat"/"dog", and the model learns a mapping `f(x) -> y`), **unsupervised learning** (you only have inputs and want to discover structure — clusters, compressed representations, anomalies — with no labels), and **reinforcement learning** (an agent takes actions in an environment and learns from scalar rewards over time, optimizing long-term return rather than a single prediction). Most of what an AI engineer touches day to day — classification, regression, embeddings, fine-tuning — is supervised or self-supervised learning; RL shows up mainly in RLHF/RLAIF alignment of LLMs and in robotics/control problems.

Neural networks rose to prominence because they are universal function approximators that scale: given enough data, compute, and layers, they consistently outperform hand-engineered features on perception tasks (vision, speech, language). The 2012 ImageNet moment (AlexNet) proved GPUs could train deep convolutional nets fast enough to be practical, and the 2017 "Attention Is All You Need" paper introduced the transformer, which removed the sequential bottleneck of RNNs and parallelized sequence modeling across GPU cores. Deep learning's dominance is really a story of three things compounding: more data (the internet), more compute (GPUs/TPUs getting cheaper per FLOP), and architectures (transformers) that use that compute efficiently via self-attention instead of recurrence.

PyTorch matters because it is the de facto research-to-production language of modern deep learning: eager-mode execution with a define-by-run computational graph makes debugging feel like normal Python, `torch.compile` gives you graph-mode speed when you need it, and essentially every state-of-the-art open model (Llama, Mistral, Falcon, Qwen, Gemma) ships PyTorch weights first. Understanding tensors, autograd, `nn.Module`, and the training loop is the substrate everything else sits on — even if you never write a custom training loop in client work, you must be able to read one to debug a fine-tuning job that's diverging or OOMing.

The Hugging Face ecosystem (`transformers`, `datasets`, `tokenizers`, `peft`, `accelerate`, `bitsandbytes`) matters because it turned "download and fine-tune a transformer" from a multi-week research exercise into a few lines of code. As a forward-deployed engineer (FDE), you will rarely train a model from scratch — you will load a pretrained checkpoint from the Hub, adapt it with LoRA/PEFT or full fine-tuning on a client's proprietary data, quantize it to fit their hardware budget, and wrap it in an inference service. Fluency in `AutoModel`/`AutoTokenizer`, `Trainer`, `LoraConfig`, and `BitsAndBytesConfig` is the practical 80% of applied LLM engineering, and it's exactly what client engagements demand under time pressure: get a working, measurably-better model into a Docker container, on budget, this sprint.

Finally, this stack matters because it's the common language across the industry — when a client's data science team says "we fine-tuned a LoRA adapter on our distilbert classifier and it's overfitting," you need to immediately know what knobs to check (rank, learning rate, dropout, epochs, dataset size) without re-deriving the fundamentals. The rest of this guide builds that fluency through runnable code, not slides.

## 2. Architecture

**The Transformer Block.** A transformer processes a sequence of token embeddings through a stack of identical blocks. Each block has two sub-layers: multi-head self-attention (lets every token look at every other token and build a context-aware representation) and a position-wise feed-forward network (a 2-layer MLP applied independently to each token). Both sub-layers are wrapped with a residual connection and layer normalization, which stabilizes gradients across very deep stacks (GPT-3 has 96 layers).

```
                    ┌─────────────────────────────┐
                    │        Transformer Block     │
                    │                               │
   x ──────┬───────►│  LayerNorm                    │
           │        │      │                        │
           │        │      ▼                        │
           │        │  Multi-Head Self-Attention     │
           │        │      │                        │
           │        ▼      ▼                        │
           └──────►(+)◄────┘   residual connection  │
                    │                               │
                    ├───────►│  LayerNorm            │
                    │        │      │                │
                    │        │      ▼                │
                    │        │  Feed-Forward (MLP)   │
                    │        │  Linear→GELU→Linear   │
                    │        ▼      ▼                │
                    └──────►(+)◄────┘  residual      │
                             │                        │
                             ▼                        │
                           output                     │
                    └─────────────────────────────┘
```

BERT stacks only the encoder side of this (bidirectional attention — every token attends to every other token, used for classification/embedding tasks). GPT stacks only the decoder side with **causal** (masked) self-attention — token *i* can only attend to tokens `<= i`, which is what makes autoregressive generation coherent. T5 keeps both: an encoder processes the full input bidirectionally, then a decoder generates output tokens causally while cross-attending to the encoder's output.

**Autograd and the computational graph.** PyTorch builds a dynamic directed acyclic graph (DAG) of operations as your code executes ("define-by-run"). Every `Tensor` with `requires_grad=True` that results from an operation stores a `grad_fn` pointing back to the operation that created it and its inputs. Calling `.backward()` on a scalar loss walks this graph in reverse topological order, applying the chain rule at each node to accumulate `.grad` on every leaf tensor (typically your model's parameters).

```
Forward pass:                          Backward pass (loss.backward()):

x ──► Linear(W1,b1) ──► ReLU ──► Linear(W2,b2) ──► loss
      │                                    │
      grad_fn=AddmmBackward       grad_fn=MseLossBackward
                                             │
                                 dL/dW2 ◄────┤ chain rule
                                 dL/db2 ◄────┤ applied at
                                             │ each node,
                                 dL/dReLU ◄──┤ walking the
                                             │ graph in
                                 dL/dW1 ◄────┤ reverse
                                 dL/db1 ◄────┘
```

A training step is always the same four-beat rhythm: **(1) forward pass** — run input through the model to get predictions, **(2) compute loss** — compare predictions to targets with a loss function, **(3) backward pass** — `loss.backward()` populates `.grad` on every parameter via autograd, **(4) optimizer step** — `optimizer.step()` updates parameters using those gradients (e.g. `w -= lr * w.grad`), followed by `optimizer.zero_grad()` to clear gradients before the next iteration (PyTorch accumulates gradients by default, so forgetting this is one of the most common bugs).

## 3. Implementation — Worked Examples

Install the stack once for all examples below:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.44.2 datasets peft accelerate bitsandbytes scikit-learn evaluate
```

### 3.1 Supervised vs Unsupervised vs Reinforcement Learning

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_blobs

X, y = make_blobs(n_samples=300, centers=3, n_features=2, random_state=42)

# --- Supervised: we HAVE labels y, learn X -> y ---
clf = LogisticRegression(max_iter=200).fit(X, y)
print("Supervised accuracy:", clf.score(X, y))

# --- Unsupervised: we DO NOT use y, discover structure in X alone ---
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
print("Unsupervised cluster assignments (first 10):", kmeans.labels_[:10])

# --- Reinforcement learning (conceptual sketch): an agent learns from REWARD, not labels ---
import random
Q = {}  # state -> action -> value table (tabular Q-learning)
actions = ["left", "right"]
for episode in range(500):
    state = 0
    for step in range(10):
        Q.setdefault(state, {a: 0.0 for a in actions})
        action = max(Q[state], key=Q[state].get) if random.random() > 0.1 else random.choice(actions)
        next_state = state + 1 if action == "right" else max(0, state - 1)
        reward = 1.0 if next_state == 9 else -0.01  # sparse reward for reaching goal
        Q.setdefault(next_state, {a: 0.0 for a in actions})
        Q[state][action] += 0.1 * (reward + 0.9 * max(Q[next_state].values()) - Q[state][action])
        state = next_state
print("Learned Q-values for state 0:", Q[0])
```

### 3.2 Classification and Regression in PyTorch

```python
import torch
import torch.nn as nn

# --- Logistic regression (binary classification) ---
X = torch.randn(200, 4)
y = (X[:, 0] + X[:, 1] > 0).float().unsqueeze(1)

logreg = nn.Sequential(nn.Linear(4, 1))  # linear layer; BCEWithLogitsLoss adds the sigmoid
opt = torch.optim.Adam(logreg.parameters(), lr=0.05)
loss_fn = nn.BCEWithLogitsLoss()
for epoch in range(200):
    opt.zero_grad()
    logits = logreg(X)
    loss = loss_fn(logits, y)
    loss.backward()
    opt.step()
print("Final classification loss:", loss.item())

# --- Linear regression (continuous target) ---
Xr = torch.randn(200, 1)
yr = 3.0 * Xr + 1.0 + 0.1 * torch.randn(200, 1)  # y = 3x + 1 + noise

linreg = nn.Linear(1, 1)
opt_r = torch.optim.SGD(linreg.parameters(), lr=0.1)
mse = nn.MSELoss()
for epoch in range(200):
    opt_r.zero_grad()
    pred = linreg(Xr)
    loss = mse(pred, yr)
    loss.backward()
    opt_r.step()
print("Learned weight/bias:", linreg.weight.item(), linreg.bias.item())  # should approach 3.0, 1.0
```

### 3.3 Train/Val/Test Splits

```python
from sklearn.model_selection import train_test_split
import numpy as np

X = np.random.randn(1000, 10)
y = np.random.randint(0, 2, size=1000)

# First split off test set (held out until the very end)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=42
)
# Then split remaining into train/val (val used for hyperparameter tuning / early stopping)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.1765, stratify=y_train_full, random_state=42
)
print(f"train={len(X_train)} val={len(X_val)} test={len(X_test)}")  # ~70/15/15
```

### 3.4 Overfitting and Underfitting

```python
import torch, torch.nn as nn

X = torch.linspace(-3, 3, 60).unsqueeze(1)
y = X**2 + 0.3 * torch.randn_like(X)  # quadratic ground truth with noise
X_train, y_train = X[:40], y[:40]
X_val, y_val = X[40:], y[40:]

def train_model(hidden_units, epochs=2000):
    model = nn.Sequential(nn.Linear(1, hidden_units), nn.ReLU(), nn.Linear(hidden_units, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X_train), y_train)
        loss.backward()
        opt.step()
    train_loss = nn.functional.mse_loss(model(X_train), y_train).item()
    val_loss = nn.functional.mse_loss(model(X_val), y_val).item()
    return train_loss, val_loss

for h in [1, 4, 256]:
    tr, val = train_model(h)
    print(f"hidden_units={h:>4}  train_loss={tr:.4f}  val_loss={val:.4f}")
# hidden_units=1   -> UNDERFITTING: both train and val loss stay high (not enough capacity)
# hidden_units=4   -> good fit: train and val loss both low and close together
# hidden_units=256 -> OVERFITTING: train_loss keeps dropping, val_loss plateaus/rises
# Plot: x-axis = hidden_units, two lines (train_loss, val_loss) diverging at high capacity
```

### 3.5 Bias/Variance Tradeoff

A high-bias model (e.g. `hidden_units=1` above, or linear regression on a nonlinear problem) is too simple to capture the true pattern — it underfits, with high error on *both* train and validation sets. A high-variance model (e.g. `hidden_units=256` with few training examples) fits the training noise itself — low train error, high validation error, and wildly different results if retrained on a different data sample. The goal is the sweet spot where total error (bias² + variance + irreducible noise) is minimized — in the experiment above, `hidden_units=4` sits near that sweet spot for this toy quadratic function. In practice you navigate this tradeoff with model capacity, regularization strength (weight decay, dropout), and training data volume.

### 3.6 Feature Engineering (Tabular Data)

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

df = pd.DataFrame({
    "age": [25, 42, 31, 58, 23],
    "income": [50000, 82000, 61000, 120000, 45000],
    "city": ["NYC", "SF", "NYC", "LA", "SF"],
})

numeric_features = ["age", "income"]
categorical_features = ["city"]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),           # zero mean, unit variance
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),  # one-hot encode
])

X_transformed = preprocessor.fit_transform(df)
print(X_transformed.shape)  # (5, 2 numeric + 3 one-hot city categories = 5 columns)
```

### 3.7 Loss Functions

```python
import torch, torch.nn as nn

# Classification: CrossEntropyLoss expects raw logits + class indices
logits = torch.tensor([[2.0, 0.5, 0.1], [0.2, 1.8, 0.3]])
targets = torch.tensor([0, 1])
ce_loss = nn.CrossEntropyLoss()
print("CE loss:", ce_loss(logits, targets).item())

# Regression: MSELoss expects matching shapes
preds = torch.tensor([3.0, 1.5, 2.2])
actuals = torch.tensor([2.8, 1.0, 2.0])
mse_loss = nn.MSELoss()
print("MSE loss:", mse_loss(preds, actuals).item())
```

### 3.8 Optimization: SGD vs Adam vs AdamW

```python
import torch, torch.nn as nn, copy

base_model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
X, y = torch.randn(256, 10), torch.randn(256, 1)

for opt_name, opt_cls, kwargs in [
    ("SGD", torch.optim.SGD, {"lr": 0.01, "momentum": 0.9}),
    ("Adam", torch.optim.Adam, {"lr": 0.001}),
    ("AdamW", torch.optim.AdamW, {"lr": 0.001, "weight_decay": 0.01}),
]:
    model = copy.deepcopy(base_model)
    opt = opt_cls(model.parameters(), **kwargs)
    for _ in range(100):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(X), y)
        loss.backward()
        opt.step()
    print(f"{opt_name}: final loss = {loss.item():.4f}")
# SGD: simple, needs careful LR tuning, generalizes well with enough steps
# Adam: adapts per-parameter learning rates via running moment estimates, converges fast
# AdamW: decouples weight decay from the gradient update (fixes Adam's L2 regularization bug) — default for transformers
```

### 3.9 Neural Networks, Perceptrons, Activation Functions

```python
import torch, torch.nn as nn
import matplotlib  # for conceptual reference; plotting omitted in this snippet

x = torch.linspace(-5, 5, 11)
print("Sigmoid:", torch.sigmoid(x).round(decimals=2))
print("ReLU:   ", torch.relu(x).round(decimals=2))
print("GELU:   ", torch.nn.functional.gelu(x).round(decimals=2))
```

A perceptron is `output = activation(w·x + b)` — a single linear decision boundary squashed through a nonlinearity. Stack many perceptrons in layers and you get an MLP capable of approximating arbitrary functions (universal approximation theorem), but *only* because of the nonlinear activation — stacked linear layers collapse into one linear layer. **Sigmoid** saturates (gradients vanish) for large |x|, so it's rarely used in hidden layers anymore. **ReLU** (`max(0, x)`) is cheap and avoids saturation on the positive side but has a "dead neuron" problem (zero gradient for x<0). **GELU** (`x * Φ(x)`, a smooth approximation using the Gaussian CDF) is the standard in transformers (BERT, GPT) because it's smooth everywhere (better gradient flow than ReLU's hard kink) and empirically improves convergence on large language models.

### 3.10 Forward/Backprop via torch.autograd

```python
import torch

# Manual tiny backprop example — inspect .grad directly
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(3.0)
y_true = torch.tensor(10.0)

y_pred = w * x + b           # forward pass: y_pred = 2*3 + 1 = 7
loss = (y_pred - y_true) ** 2  # forward pass: loss = (7-10)^2 = 9

print("grad_fn on loss:", loss.grad_fn)  # <PowBackward0 ...> — proof a graph was built
loss.backward()              # backward pass: computes dLoss/dw and dLoss/db

print("w.grad:", w.grad)  # dLoss/dw = 2*(y_pred - y_true)*x = 2*(-3)*3 = -18
print("b.grad:", b.grad)  # dLoss/db = 2*(y_pred - y_true)   = 2*(-3)   = -6
```

### 3.11 Gradient Descent and Optimizers with LR Scheduling

```python
import torch, torch.nn as nn

model = nn.Linear(20, 1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

X, y = torch.randn(512, 20), torch.randn(512, 1)
for epoch in range(100):
    optimizer.zero_grad()
    loss = nn.functional.mse_loss(model(X), y)
    loss.backward()
    optimizer.step()
    scheduler.step()
    if epoch % 25 == 0:
        print(f"epoch {epoch}: loss={loss.item():.4f} lr={scheduler.get_last_lr()[0]:.6f}")
```

### 3.12 BatchNorm and Dropout

```python
import torch.nn as nn

class RegularizedMLP(nn.Module):
    def __init__(self, in_dim=64, hidden=128, out_dim=10, p_drop=0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)      # normalizes activations per-batch -> faster, stabler training
        self.drop = nn.Dropout(p_drop)         # randomly zeroes activations -> prevents co-adaptation/overfitting
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = self.drop(x)
        return self.fc2(x)

import torch
model = RegularizedMLP()
model.train()   # BatchNorm uses batch statistics, Dropout is active
out_train = model(torch.randn(16, 64))
model.eval()    # BatchNorm uses running statistics, Dropout is a no-op
out_eval = model(torch.randn(16, 64))
```

### 3.13 Tensors, Autograd, Computational Graphs

```python
import torch

a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
b = a * 2
c = b.sum()
print(c.grad_fn)        # <SumBackward0 object ...>
print(c.grad_fn.next_functions)  # points back to MulBackward0 -> AccumulateGrad
c.backward()
print(a.grad)            # tensor([2., 2., 2.])  d(sum(2a))/da = 2 for each element

# requires_grad=False by default for data you don't want gradients on (e.g. raw inputs/labels)
x = torch.randn(4, 4)               # no grad tracking
w = torch.randn(4, 4, requires_grad=True)  # grad tracking ON
y = x @ w
print(y.requires_grad)  # True — propagates if ANY input requires grad
```

### 3.14 nn.Module — A Real Custom MLP

```python
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)

model = MLP(in_dim=20, hidden_dim=64, out_dim=3)
print(model)
print("Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
```

### 3.15 Dataset + DataLoader

```python
import torch
from torch.utils.data import Dataset, DataLoader

class ToyDataset(Dataset):
    def __init__(self, n=1000, dim=20):
        self.X = torch.randn(n, dim)
        self.y = torch.randint(0, 3, (n,))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = ToyDataset()
loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)  # num_workers>0 for real disk-bound data

for batch_X, batch_y in loader:
    print(batch_X.shape, batch_y.shape)  # torch.Size([32, 20]) torch.Size([32])
    break
```

### 3.16 Full Training Loop

```python
import torch, torch.nn as nn
from torch.utils.data import DataLoader

model = MLP(in_dim=20, hidden_dim=64, out_dim=3)
train_loader = DataLoader(ToyDataset(800), batch_size=32, shuffle=True)
val_loader = DataLoader(ToyDataset(200), batch_size=32, shuffle=False)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(5):
    model.train()
    train_loss = 0.0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * X_batch.size(0)

    model.eval()
    val_loss, correct = 0.0, 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            val_loss += loss.item() * X_batch.size(0)
            correct += (logits.argmax(1) == y_batch).sum().item()

    print(f"epoch {epoch}: train_loss={train_loss/800:.4f} val_loss={val_loss/200:.4f} val_acc={correct/200:.3f}")
```

### 3.17 GPU Acceleration

```python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP(20, 64, 3).to(device)
X = torch.randn(32, 20).to(device)
y = model(X)
print("Running on:", device, "| output device:", y.device)
# Device-agnostic pattern: always write code against `device`, never hardcode "cuda"
```

### 3.18 Checkpoints (Save/Load/Resume)

```python
import torch

checkpoint = {
    "epoch": 5,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": 0.42,
}
torch.save(checkpoint, "checkpoint.pt")

# Resuming training later:
ckpt = torch.load("checkpoint.pt", map_location=device, weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
optimizer.load_state_dict(ckpt["optimizer_state_dict"])
start_epoch = ckpt["epoch"] + 1
print(f"Resuming from epoch {start_epoch}, last loss {ckpt['loss']}")
```

### 3.19 Mixed Precision Training

```python
import torch
from torch.cuda.amp import autocast, GradScaler

model = MLP(20, 64, 3).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scaler = GradScaler()
X, y = torch.randn(32, 20).cuda(), torch.randint(0, 3, (32,)).cuda()

optimizer.zero_grad()
with autocast(dtype=torch.float16):          # forward pass runs in fp16 where safe
    logits = model(X)
    loss = torch.nn.functional.cross_entropy(logits, y)
scaler.scale(loss).backward()                 # scales loss to prevent fp16 underflow
scaler.step(optimizer)                        # unscales gradients, steps if no inf/nan
scaler.update()                               # adjusts scale factor for next iteration
print("Mixed precision loss:", loss.item())
```

### 3.20 Tokenization

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
text = "PyTorch and Hugging Face power modern NLP."

encoded = tokenizer(text, padding="max_length", truncation=True, max_length=16, return_tensors="pt")
print(encoded["input_ids"])
print(tokenizer.convert_ids_to_tokens(encoded["input_ids"][0]))
# ['[CLS]', 'pytorch', 'and', 'hugging', 'face', 'power', 'modern', 'nl', '##p', '.', '[SEP]', '[PAD]', ...]
print(tokenizer.decode(encoded["input_ids"][0], skip_special_tokens=True))
print("Special tokens:", tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token)
```

### 3.21 Embeddings

```python
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

# Raw learnable embedding layer
embed = nn.Embedding(num_embeddings=10000, embedding_dim=128)
token_ids = torch.tensor([5, 42, 999])
vectors = embed(token_ids)
print(vectors.shape)  # torch.Size([3, 128])

# Looking at real contextual embeddings from a pretrained model
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")
inputs = tokenizer("Hello world", return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
print(outputs.last_hidden_state.shape)  # [batch=1, seq_len, hidden=768] — contextual, not static
```

### 3.22 Positional Encoding (Sinusoidal, from "Attention Is All You Need")

```python
import torch, math

def sinusoidal_positional_encoding(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    position = torch.arange(0, seq_len).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

pe = sinusoidal_positional_encoding(seq_len=10, d_model=16)
print(pe.shape)  # torch.Size([10, 16]) — added elementwise to token embeddings before layer 1
```

### 3.23 Self-Attention and Multi-Head Attention from Scratch

```python
import torch, torch.nn as nn, math

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)   # [batch, seq, seq]
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn_weights = torch.softmax(scores, dim=-1)
    return attn_weights @ V, attn_weights

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, T, D = x.shape
        Q = self.q_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # [B, heads, T, d_k]
        K = self.k_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.v_proj(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        out, attn = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, T, D)  # merge heads back
        return self.out_proj(out)

mha = MultiHeadAttention(d_model=64, n_heads=8)
x = torch.randn(2, 10, 64)  # [batch=2, seq_len=10, d_model=64]
out = mha(x)
print(out.shape)  # torch.Size([2, 10, 64])
```

### 3.24 Encoder vs Decoder

* **BERT (encoder-only):** bidirectional self-attention, no causal mask — every token sees the full sentence. Pretrained with masked language modeling. Best for classification/embedding/retrieval, not generation.
* **GPT (decoder-only):** causal self-attention (lower-triangular mask) — token *i* only sees tokens `<= i`. Pretrained with next-token prediction. Best for open-ended generation.
* **T5 (encoder-decoder):** encoder reads input bidirectionally; decoder generates output causally while cross-attending to encoder output. Best for sequence-to-sequence tasks (translation, summarization).

```python
seq_len = 5
causal_mask = torch.tril(torch.ones(seq_len, seq_len))  # lower triangular = 1, rest = 0
print(causal_mask)
# used as the `mask` argument in scaled_dot_product_attention for GPT-style decoders
```

### 3.25 Assembling a Minimal Transformer Block

```python
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=8, d_ff=256, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.ln1(x), mask))   # pre-norm residual attention
        x = x + self.drop(self.ff(self.ln2(x)))            # pre-norm residual feed-forward
        return x

block = TransformerBlock()
x = torch.randn(2, 10, 64)
print(block(x).shape)  # torch.Size([2, 10, 64]) — same shape in/out, stackable N times
```

### 3.26 Hugging Face Transformers Library — AutoModel Variants

```python
from transformers import AutoModel, AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer

# Base model: raw hidden states, no task head (for embeddings/feature extraction)
base = AutoModel.from_pretrained("distilbert-base-uncased")

# Classification head attached automatically
clf = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

# Causal LM head for text generation
tok = AutoTokenizer.from_pretrained("gpt2")
lm = AutoModelForCausalLM.from_pretrained("gpt2")
inputs = tok("The future of AI engineering is", return_tensors="pt")
output_ids = lm.generate(**inputs, max_new_tokens=20, do_sample=True, top_p=0.9, temperature=0.8)
print(tok.decode(output_ids[0], skip_special_tokens=True))
```

### 3.27 Model Hub

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Loading directly from the Hugging Face Hub by repo id
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
# Files (config.json, pytorch_model.bin/safetensors, tokenizer.json, vocab) are cached locally
# in ~/.cache/huggingface/hub after first download.
```

### 3.28 Fast Tokenizers and Batch Encoding

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=True)
batch = ["Short sentence.", "A considerably longer sentence that needs truncation handling."]
encoded = tokenizer(batch, padding=True, truncation=True, max_length=12, return_tensors="pt")
print(encoded["input_ids"].shape)   # [2, 12] — padded to the longest/truncated sequence
print(encoded["attention_mask"])    # 1s for real tokens, 0s for padding — tells the model what to ignore
```

### 3.29 Pipelines

```python
from transformers import pipeline

sentiment = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
print(sentiment("This FDE engagement is going really well."))
# [{'label': 'POSITIVE', 'score': 0.9998}]

generator = pipeline("text-generation", model="gpt2")
print(generator("In production machine learning,", max_new_tokens=25, num_return_sequences=1))
```

### 3.30 Hugging Face `datasets` Library

```python
from datasets import load_dataset

dataset = load_dataset("imdb")  # 25k train / 25k test movie reviews, binary sentiment
print(dataset)
print(dataset["train"][0]["text"][:200])

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_fn(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=256)

tokenized = dataset.map(tokenize_fn, batched=True)
tokenized = tokenized.rename_column("label", "labels")
tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
print(tokenized["train"][0]["input_ids"].shape)
```

### 3.31 Fine-Tuning with the Trainer API

```python
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorWithPadding,
)
from datasets import load_dataset
import evaluate, numpy as np

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

dataset = load_dataset("imdb")
small_train = dataset["train"].shuffle(seed=42).select(range(2000))  # small subset for a fast demo
small_eval = dataset["test"].shuffle(seed=42).select(range(500))

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)

small_train = small_train.map(tokenize_fn, batched=True)
small_eval = small_eval.map(tokenize_fn, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)  # dynamic padding per batch

accuracy = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return accuracy.compute(predictions=preds, references=labels)

training_args = TrainingArguments(
    output_dir="./distilbert-imdb",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=2,
    weight_decay=0.01,
    load_best_model_at_end=True,
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=small_train,
    eval_dataset=small_eval,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.save_model("./distilbert-imdb-final")
```

### 3.32 PEFT / LoRA Fine-Tuning

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset

model_name = "gpt2"  # small causal LM for a fast, reproducible demo
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
base_model = AutoModelForCausalLM.from_pretrained(model_name)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                       # rank of the low-rank decomposition — bigger = more capacity, more params
    lora_alpha=16,             # scaling factor applied to LoRA output (alpha/r is the effective scale)
    lora_dropout=0.05,
    target_modules=["c_attn"],  # GPT-2's combined QKV projection — where LoRA adapters are inserted
    bias="none",
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
# trainable params: ~294,912 || all params: ~124,734,720 || trainable%: ~0.236

dataset = load_dataset("imdb", split="train").shuffle(seed=42).select(range(500))

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128, padding="max_length")

tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset.column_names)
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)  # causal LM, not masked LM

args = TrainingArguments(
    output_dir="./gpt2-lora-imdb",
    per_device_train_batch_size=8,
    num_train_epochs=1,
    learning_rate=2e-4,
    logging_steps=20,
    save_strategy="epoch",
)
trainer = Trainer(model=model, args=args, train_dataset=tokenized, data_collator=collator)
trainer.train()

model.save_pretrained("./gpt2-lora-adapter")  # saves ONLY the small adapter weights (a few MB, not the base model)
```

### 3.33 Quantization with bitsandbytes

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

bnb_config_4bit = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",             # NormalFloat4 — tuned for normally-distributed weights
    bnb_4bit_compute_dtype=torch.bfloat16,  # compute happens in bf16 even though storage is 4-bit
    bnb_4bit_use_double_quant=True,         # quantizes the quantization constants too — extra ~0.4GB saved on 7B models
)

model_name = "mistralai/Mistral-7B-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model_4bit = AutoModelForCausalLM.from_pretrained(
    model_name, quantization_config=bnb_config_4bit, device_map="auto"
)
print(model_4bit.get_memory_footprint() / 1e9, "GB")  # ~4-5 GB instead of ~14 GB in fp16

# 8-bit variant for a middle ground between speed/accuracy and memory
bnb_config_8bit = BitsAndBytesConfig(load_in_8bit=True)
model_8bit = AutoModelForCausalLM.from_pretrained(
    model_name, quantization_config=bnb_config_8bit, device_map="auto"
)
```

## 4. Performance

**Profiling with `torch.profiler`.** Wrap a training/inference step to see where time and memory actually go — you will often find data loading or `.to(device)` transfers dominate, not the matmuls themselves:

```python
import torch
from torch.profiler import profile, ProfilerActivity

model = MLP(20, 64, 3).cuda()
x = torch.randn(64, 20).cuda()

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
    for _ in range(10):
        out = model(x)
        loss = out.sum()
        loss.backward()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
# Columns: Name, Self CPU %, Self CPU, CPU total, CUDA total, # of Calls
# Look for ops with large "CUDA total" — those are your bottlenecks (often aten::mm / aten::addmm / aten::copy_)
```

**GPU memory profiling.**

```python
import torch
print(torch.cuda.memory_summary(device=None, abbreviated=True))
# Shows: allocated memory, reserved (cached) memory, peak allocated, number of allocations.
# "Reserved" > "Allocated" is normal — PyTorch's caching allocator holds freed memory for reuse.
# A sustained climb in "Allocated" across iterations means a memory leak (commonly: accumulating
# loss.item() -> loss without .item(), or storing tensors in a list without .detach()).
```

**What drives latency and throughput.** Four levers dominate: (1) **batch size** — larger batches amortize fixed kernel-launch overhead and improve GPU utilization up to a point, then hit memory limits; (2) **sequence length** — attention is O(n²) in sequence length, so doubling context length roughly quadruples attention compute/memory; (3) **precision** — fp32 (4 bytes/param) → fp16/bf16 (2 bytes, ~2x throughput on Tensor Cores) → int8 (1 byte) → int4 (0.5 bytes), each step trading a small amount of numerical precision for large speed/memory wins; (4) **model size** — parameter count directly drives both memory footprint and FLOPs per forward pass.

**Real memory math for model weights.** A model with `N` parameters needs roughly `N × bytes_per_param` just for weights:

| Precision | Bytes/param | 7B model weights | 13B model weights | 70B model weights |
|---|---|---|---|---|
| fp32 | 4 | ~28 GB | ~52 GB | ~280 GB |
| fp16/bf16 | 2 | ~14 GB | ~26 GB | ~140 GB |
| int8 | 1 | ~7 GB | ~13 GB | ~70 GB |
| int4 (nf4) | 0.5 | ~3.5 GB | ~6.5 GB | ~35 GB |

For **training** (not just inference), add optimizer state: AdamW stores two extra fp32 moment tensors per parameter (8 bytes/param) plus gradients (4 bytes/param in fp32, or often kept fp32 even under mixed precision) — a 7B model in full fp32 AdamW training needs roughly `7B × (4 weights + 4 grad + 8 optimizer) = 7B × 16 bytes ≈ 112 GB` before activations, which is exactly why full fine-tuning of 7B+ models needs multi-GPU sharding (FSDP/DeepSpeed) while **LoRA** sidesteps this entirely: with `r=8` on a 7B model's attention projections, trainable parameters are typically 0.1–0.5% of the base model (tens of millions, not billions), so optimizer state shrinks from ~56GB to a few hundred MB — this is *the* reason LoRA fine-tuning fits on a single consumer GPU where full fine-tuning does not.

**Benchmarking inference latency.**

```python
import torch, time

model = AutoModelForCausalLM.from_pretrained("gpt2").cuda().eval()
tokenizer = AutoTokenizer.from_pretrained("gpt2")
inputs = tokenizer("Benchmarking inference latency", return_tensors="pt").to("cuda")

torch.cuda.synchronize()
start = time.perf_counter()
with torch.no_grad():
    for _ in range(20):
        _ = model.generate(**inputs, max_new_tokens=32)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
print(f"Avg latency per generation: {elapsed / 20 * 1000:.2f} ms")

# For finer-grained kernel timing, use CUDA events instead of wall clock:
starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
starter.record()
with torch.no_grad():
    _ = model.generate(**inputs, max_new_tokens=32)
ender.record()
torch.cuda.synchronize()
print(f"CUDA event latency: {starter.elapsed_time(ender):.2f} ms")
```

## 5. Production

**Dockerfile for serving a Hugging Face model** (CUDA base image gives you the driver/runtime libraries bitsandbytes and PyTorch's CUDA kernels need):

```dockerfile
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y python3.10 python3-pip && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY app/ ./app/
# Pre-download model weights at build time so cold-start doesn't hit the Hub at runtime
RUN python3 -c "from transformers import AutoModelForSequenceClassification, AutoTokenizer; \
    AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased-finetuned-sst-2-english'); \
    AutoTokenizer.from_pretrained('distilbert-base-uncased-finetuned-sst-2-english')"

EXPOSE 8000
CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Minimal FastAPI inference server:**

```python
# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
import torch

app = FastAPI()
device = 0 if torch.cuda.is_available() else -1
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=device,
)

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    label: str
    score: float

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    result = classifier(req.text)[0]
    return PredictResponse(label=result["label"], score=result["score"])

@app.get("/health")
def health():
    return {"status": "ok", "device": "cuda" if torch.cuda.is_available() else "cpu"}
```

Run locally with `uvicorn app.main:app --reload` and test with `curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text":"great product"}'`.

**Batching inference servers.** For higher throughput than one-request-at-a-time FastAPI, use **TorchServe** (packages a model as a `.mar` archive with a custom handler, supports dynamic batching via `batch_size`/`max_batch_delay` in `config.properties`) or a hand-rolled micro-batcher: collect incoming requests in an async queue for a few milliseconds, run one `model(batched_input)` forward pass, and fan results back out — this amortizes fixed per-call overhead across many requests and is exactly how vLLM/TGI achieve high throughput for LLM serving.

**Model versioning and registry.** Treat model artifacts like code: tag each fine-tuned checkpoint with a semantic version and the training run's config hash (base model, dataset version, hyperparameters, git commit of training code). Use the Hugging Face Hub's private repos (or MLflow Model Registry / an internal S3-backed registry) to store artifacts with immutable version tags, and record evaluation metrics alongside each version so a regression is traceable to an exact change.

**Monitoring.** Track p50/p95/p99 request latency and requests/sec at the API layer; track GPU utilization, memory used, and temperature via `nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv -l 5` or, at fleet scale, NVIDIA DCGM exporters feeding Prometheus/Grafana. A classifier whose p95 latency creeps up with flat GPU utilization usually points to CPU-side tokenization or data-transfer bottlenecks, not the model itself.

**Troubleshooting CUDA OOM.** `RuntimeError: CUDA out of memory` has a standard triage order: (1) reduce batch size, (2) enable gradient checkpointing (`model.gradient_checkpointing_enable()` — trades recomputation for not storing all activations), (3) switch to mixed precision (fp16/bf16) or quantized loading (4-bit/8-bit via bitsandbytes), (4) reduce sequence length if possible, (5) check for accidental activation/gradient retention (e.g. `loss` appended to a Python list without `.item()`, which keeps the whole graph alive), (6) as a last resort, shard across GPUs with `device_map="auto"` or FSDP/DeepSpeed ZeRO.

**Security.** Only load checkpoints from sources you trust — pickled PyTorch checkpoints (`.bin`, legacy `.pt`) can execute arbitrary code on load via `pickle`, which is why `transformers` now defaults to `.safetensors` (data-only, no code execution) and `torch.load` in PyTorch 2.x supports `weights_only=True` to refuse anything beyond plain tensors. For client engagements, pin exact model revisions (`revision="<commit_hash>"` in `from_pretrained`) rather than floating `main`, verify checksums for any model file transferred outside the Hub, and keep clear data lineage for any client data used in fine-tuning (contractual/compliance requirement, not just a technical one).

```python
# Safe loading pattern
torch.load("checkpoint.pt", map_location="cpu", weights_only=True)  # refuses arbitrary pickle code execution
AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf", revision="8cca527612d856d7d32bd94f8103728d614eb852")
```

## 6. Trade-offs

| Dimension | PyTorch | TensorFlow/JAX |
|---|---|---|
| Debugging | Eager, Pythonic, easy `pdb`/print debugging | TF graph mode historically harder; JAX functional style has a learning curve |
| Ecosystem for LLMs | Dominant — nearly all open checkpoints ship PyTorch first | Lagging for open-weight LLM releases; JAX strong in Google-internal/large-scale research |
| Production serving | TorchServe, Triton, vLLM, FastAPI | TF Serving mature; JAX needs more custom tooling |
| Best for FDE work | **Default choice** — matches the Hub ecosystem | Use only if client's existing infra mandates it |

| Dimension | Full Fine-Tuning | LoRA / PEFT | Prompt Engineering / RAG |
|---|---|---|---|
| Cost (compute/$) | High — full optimizer state, often multi-GPU | Low — single GPU often sufficient | Lowest — no training, just inference + retrieval infra |
| Accuracy on narrow domain task | Highest ceiling if data is abundant | Near full-fine-tune quality for most tasks at a fraction of cost | Good for knowledge-grounding; weaker for style/behavior shift |
| Latency impact | None beyond base model | Negligible (adapters merge into base weights or add a small matmul) | Added retrieval step increases latency |
| Complexity to stand up | High (distributed training infra, data pipeline) | Medium (dataset + LoraConfig + Trainer) | Medium (vector DB, chunking, retrieval tuning) |
| When to use (client engagement) | Client has large proprietary labeled dataset and strict in-house behavior requirements | Default choice for domain adaptation on a budget/timeline | Client needs up-to-date or proprietary *facts* injected without changing model behavior |

| Dimension | Full Precision (fp32/fp16) | Quantized (int8/int4) |
|---|---|---|
| Memory | Baseline (see Section 4 table) | 2-8x smaller |
| Accuracy | Reference quality | Usually <1-2% degradation with nf4/int8 on modern quant methods; can be worse on small/sensitive models |
| Latency | Higher memory bandwidth needs can bottleneck | Often faster on memory-bound workloads (less data to move), though int4 compute itself may need dequant overhead |
| Complexity | None extra | Requires `bitsandbytes`/`AutoGPTQ`/`AWQ` tooling, calibration data for some methods |
| When to use | Accuracy-critical tasks, ample GPU budget | Client hardware-constrained (single GPU, edge deployment) or cost-constrained at scale |

For a typical forward-deployed engagement: start with prompt engineering/RAG to validate the use case cheaply, move to LoRA fine-tuning once you have a labeled dataset and need behavior the prompt can't reliably produce, and reserve full fine-tuning + custom infra for when the client has committed budget and genuinely needs maximum quality at scale. Default to 4-bit/8-bit quantized inference unless the client's accuracy bar explicitly rules it out.

## Practical Projects (fully worked)

### Project 1: Train a Basic Neural Network (MLP on Synthetic Data)

```python
import torch, torch.nn as nn
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=2000, n_features=20, n_classes=3, n_informative=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 3),
        )
    def forward(self, x):
        return self.net(x)

model = Classifier()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    logits = model(X_train_t)
    loss = criterion(logits, y_train_t)
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        model.eval()
        with torch.no_grad():
            test_acc = (model(X_test_t).argmax(1) == y_test_t).float().mean().item()
        print(f"epoch {epoch}: train_loss={loss.item():.4f} test_acc={test_acc:.3f}")

model.eval()
with torch.no_grad():
    final_acc = (model(X_test_t).argmax(1) == y_test_t).float().mean().item()
print(f"Final test accuracy: {final_acc:.3f}")
```

### Project 2: Use a Pretrained Transformer for Real Inference

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
reviews = [
    "The onboarding process was smooth and the support team responded within minutes.",
    "This integration broke our pipeline and documentation was outdated.",
]
for text, result in zip(reviews, classifier(reviews)):
    print(f"[{result['label']} {result['score']:.3f}] {text}")

generator = pipeline("text-generation", model="gpt2")
print(generator("Deploying a fine-tuned LLM to production requires", max_new_tokens=30)[0]["generated_text"])
```

### Project 3: Fine-Tune a Small LM with LoRA/PEFT (complete, from Section 3.32)

See Section 3.32 for the full runnable script: it loads `gpt2`, wraps it with `LoraConfig(r=8, lora_alpha=16, target_modules=["c_attn"])` via `get_peft_model`, fine-tunes on a 500-example slice of IMDB with the `Trainer`, and saves only the adapter with `model.save_pretrained("./gpt2-lora-adapter")`. To reload for inference later:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("gpt2")
model = PeftModel.from_pretrained(base, "./gpt2-lora-adapter")  # merges adapter at load time
tokenizer = AutoTokenizer.from_pretrained("gpt2")

inputs = tokenizer("This movie was", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

### Project 4: Compare CPU vs GPU Inference Latency

```python
import torch, time
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)
text = "Benchmarking latency across devices is an essential FDE skill." * 2

def benchmark(device_str, n_runs=50):
    device = torch.device(device_str)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)

    # warmup (first call includes JIT/kernel-selection overhead)
    with torch.no_grad():
        for _ in range(5):
            model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed / n_runs * 1000  # ms per inference

cpu_ms = benchmark("cpu")
print(f"CPU avg latency: {cpu_ms:.2f} ms")

if torch.cuda.is_available():
    gpu_ms = benchmark("cuda")
    print(f"GPU avg latency: {gpu_ms:.2f} ms")
    print(f"Speedup: {cpu_ms / gpu_ms:.1f}x")
else:
    print("No CUDA device available — GPU benchmark skipped")
```

### Project 5: Experiment with Quantization (Memory and Trade-off Comparison)

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

model_name = "gpt2-large"  # substitute a 7B model if you have the GPU budget to see dramatic savings

# Full precision baseline
model_fp16 = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).cuda()
fp16_mem = model_fp16.get_memory_footprint() / 1e9
print(f"fp16 memory footprint: {fp16_mem:.2f} GB")
del model_fp16
torch.cuda.empty_cache()

# 4-bit quantized
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model_4bit = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb_config, device_map="auto")
int4_mem = model_4bit.get_memory_footprint() / 1e9
print(f"int4 (nf4) memory footprint: {int4_mem:.2f} GB")
print(f"Memory reduction: {fp16_mem / int4_mem:.1f}x")

# Trade-off note: nf4 double-quantized 7B-class models typically show <1-2 perplexity point
# degradation vs fp16 on standard benchmarks, with generation latency comparable or slightly
# better due to reduced memory bandwidth pressure — but per-token compute can be slightly slower
# than bf16 on hardware without native int4 Tensor Core paths, so always benchmark on target hardware.
```

## Interview Q&A (with real answers)

**1. Explain backpropagation — the chain rule mechanics, how gradients flow backward through a computational graph, how PyTorch autograd implements this.**

Backpropagation is the chain rule applied systematically across a computational graph to compute the gradient of a scalar loss with respect to every parameter. If `loss = f(g(h(x, w)))`, the chain rule says `dLoss/dw = dLoss/df * df/dg * dg/dh * dh/dw`. Instead of deriving this symbolically, PyTorch computes it numerically by recording every operation performed on tensors with `requires_grad=True` into a dynamic DAG: each node stores a reference to the operation that produced it (`grad_fn`, e.g. `MulBackward0`, `AddmmBackward0`) and to its input tensors. When you call `.backward()` on a scalar output, autograd performs a reverse topological traversal of this graph: starting from the output node (gradient = 1.0 since `d(loss)/d(loss) = 1`), it visits each node in reverse order and calls that node's locally-defined backward function, which knows how to compute the local Jacobian-vector product given the incoming gradient ("upstream gradient"). This propagates gradients backward layer by layer until every leaf tensor (parameters) has its `.grad` attribute populated via `AccumulateGrad` nodes — hence why gradients *accumulate* across multiple `.backward()` calls unless you call `optimizer.zero_grad()` between steps. Because the graph is built dynamically at every forward call ("define-by-run"), you can use arbitrary Python control flow (loops, conditionals) and the graph will still be correct for backprop — this is the key practical advantage PyTorch's eager autograd has over static-graph frameworks.

**2. Explain the attention mechanism — scaled dot-product attention math, why scaling matters, what multi-head attention adds.**

Self-attention lets each position in a sequence build a representation by weighting information from every other position based on learned relevance. Each token is projected into three vectors: a Query (what am I looking for), a Key (what do I offer), and a Value (what information do I carry). Attention is computed as `Attention(Q, K, V) = softmax(QKᵀ / √d_k) V`. The dot product `QKᵀ` measures similarity between every query and every key, producing a `[seq_len, seq_len]` score matrix; `softmax` turns each row into a probability distribution over which positions to attend to; multiplying by `V` produces a weighted sum of value vectors — the output representation for each position is literally a convex combination of other tokens' value vectors, weighted by relevance. The `/√d_k` scaling matters because as `d_k` (the key dimension) grows, the variance of the dot products grows proportionally to `d_k`, pushing softmax inputs into regions with extremely small gradients (the softmax saturates toward one-hot) — dividing by `√d_k` keeps the variance roughly constant at 1 regardless of dimension, so training stays numerically stable. Multi-head attention runs several of these attention operations in parallel, each with its own learned Q/K/V projection subspace (typically `d_model / n_heads` dimensions each), then concatenates and linearly projects the results. This matters because a single attention head is forced to average all types of relationships (syntax, coreference, position) into one weighting; multiple heads let the model learn to attend to different kinds of relationships simultaneously (e.g. one head tracking subject-verb agreement, another tracking long-range topical relevance) without any one head's concerns diluting another's.

**3. Training vs inference — differences in compute pattern, memory requirements, mode flags, dropout/batchnorm behavior.**

Training requires both a forward pass (compute predictions) and a backward pass (compute gradients via autograd), roughly doubling the compute of inference alone, plus an optimizer step. Inference is forward-only. Memory-wise, training must retain all intermediate activations from the forward pass because the backward pass needs them to compute local gradients (this is why `torch.no_grad()` during evaluation/inference dramatically cuts memory — it tells autograd not to build the graph at all, since no backward pass will happen) and must additionally store optimizer state (AdamW keeps two extra float tensors per parameter for first/second moment estimates) — for a given model size, training memory is typically 3-4x+ larger than inference-only memory. The `model.train()` and `model.eval()` flags switch behavior for layers that behave differently in each regime: `nn.Dropout` randomly zeroes activations during `train()` to regularize, but becomes a no-op (identity) during `eval()` so inference is deterministic; `nn.BatchNorm1d/2d` uses the current mini-batch's mean/variance during `train()` but switches to accumulated running statistics (computed via exponential moving average across training) during `eval()`, so inference doesn't depend on whatever batch happens to be passed in. Forgetting `model.eval()` before inference is one of the most common silent-correctness bugs — results become batch-size-dependent and non-deterministic because dropout/batchnorm are still in training mode.

**4. What is LoRA and why does it work — low-rank decomposition, reduced trainable parameters, where it's inserted, memory/compute savings.**

LoRA (Low-Rank Adaptation) is based on the empirical observation that the *change* in weights needed to adapt a large pretrained model to a new task has a low "intrinsic rank" — i.e., even though a weight matrix `W` might be `4096x4096`, the update `ΔW` needed to specialize the model can be well-approximated by a much lower-rank matrix. Instead of fine-tuning `W` directly, LoRA freezes the original `W` entirely and learns a decomposition `ΔW = B·A`, where `A` is `[r, d_in]` and `B` is `[d_out, r]` with `r` (the rank) typically 4-64, far smaller than `d_in`/`d_out`. The forward pass becomes `h = Wx + (B·A)x · (alpha/r)`, where `alpha` is a scaling hyperparameter. Because `r << d`, the number of trainable parameters introduced is a tiny fraction of the original matrix size (e.g. a `4096x4096` matrix has ~16.7M parameters; with `r=8`, `A` and `B` together have `8×4096×2 ≈ 65K` parameters — a ~250x reduction for that matrix). LoRA adapters are typically inserted into the attention projection matrices (query/key/value/output projections, or in GPT-2's case the combined `c_attn`), since that's where most of the "what to attend to" task-specific adaptation happens; some setups also adapt the MLP layers. This yields two compounding savings: far fewer parameters need gradients and optimizer state (AdamW's 8 bytes/param overhead now applies to tens of millions instead of billions of parameters), and because the base weights never change, the same base model can serve many different LoRA adapters by swapping a few megabytes of adapter weights rather than reloading a full multi-gigabyte checkpoint per task.

**5. What happens when a model overfits, and how quantization reduces memory.**

Overfitting is diagnosed by a widening gap between training and validation metrics: training loss continues to decrease (sometimes toward near-zero) while validation loss stops improving and starts increasing — the model has started memorizing idiosyncrasies/noise specific to the training set rather than learning generalizable patterns. Other symptoms include validation accuracy plateauing or declining while train accuracy keeps climbing, and the model being unusually sensitive to small input perturbations. Mitigations, roughly in order of how often they're reached for: **more training data** (the single most effective fix when feasible), **regularization** (L2 weight decay penalizes large weights, encouraging simpler decision boundaries), **dropout** (forces redundant, non-co-adapted representations), **early stopping** (halt training when validation loss stops improving, using the checkpoint with best validation performance rather than the final epoch), **reducing model capacity** (fewer layers/parameters if the model is clearly over-parameterized for the data available), and **data augmentation** (synthetically expanding effective training set diversity).

Quantization reduces memory by storing each parameter with fewer bits: fp32 uses 4 bytes/parameter, fp16/bf16 uses 2 bytes (half the memory, roughly double the effective memory bandwidth for the same transfer), int8 uses 1 byte, and int4 (e.g. bitsandbytes' NF4 format) uses roughly 0.5 bytes effectively once packed. Concretely, a 7B-parameter model needs `7×10⁹ × 4 bytes ≈ 28 GB` in fp32 but only `7×10⁹ × 0.5 bytes ≈ 3.5 GB` in int4 — an 8x reduction, which is what makes running a 7B+ model feasible on a single consumer GPU. The trade-off is that lower-precision representations have a smaller dynamic range and coarser quantization steps, which can introduce rounding error into weight values; modern quantization schemes (NF4's non-uniform bins matched to the expected normal distribution of transformer weights, double quantization of the scale constants themselves, and careful choice of which layers to quantize) keep this degradation small (often under 1-2 perplexity points) for inference, though extremely aggressive quantization or quantizing models that are already small/sensitive can produce more noticeable accuracy loss — which is why benchmarking on the client's actual target task, not just a generic perplexity number, is essential before shipping a quantized model to production.
