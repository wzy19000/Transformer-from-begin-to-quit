'''A simple implementation of a Transformer model.
关注它的模型结构。
'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------- Positional Encoding -----------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # 偶数维
        pe[:, 1::2] = torch.cos(position * div_term)  # 奇数维
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# ----------- Multi-Head Attention -----------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, T, C = x.size()
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.d_k)
        q, k, v = qkv.unbind(dim=2)  # [B, T, num_heads, d_k]

        scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.einsum("bhts,bshd->bthd", attn, v)
        out = out.reshape(B, T, C)
        return self.o(out)

# ----------- FeedForward -----------
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.net(x)

# ----------- Transformer Block -----------
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ff = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        x = self.norm2(x + self.ff(x))
        return x

# ----------- Encoder -----------
class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len=50):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])

    def forward(self, x):
        x = self.pos(self.embed(x))
        for layer in self.layers:
            x = layer(x)
        return x

# ----------- Seq2Seq Model (Encoder + Decoder 简化为 Encoder-only copy task) -----------
class TransformerModel(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_layers=2, num_heads=4, d_ff=256):
        super().__init__()
        self.encoder = Encoder(vocab_size, d_model, num_layers, num_heads, d_ff)
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        h = self.encoder(x)
        return self.out(h)

# ----------- Training: Copy Task -----------
def generate_data(batch_size, seq_len, vocab_size):
    return torch.randint(1, vocab_size, (batch_size, seq_len))

def train():
    vocab_size = 20
    model = TransformerModel(vocab_size)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for step in range(500):
        x = generate_data(batch_size=32, seq_len=10, vocab_size=vocab_size)
        y = x.clone()  # copy task

        logits = model(x)  # [B, T, vocab]
        loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 50 == 0:
            print(f"step {step}, loss {loss.item():.4f}")

if __name__ == "__main__":
    train()
