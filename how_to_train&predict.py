'''
A simple implementation of a Transformer.
关注它的流程。
'''
import torch
import torch.nn as nn
import torch.optim as optim

# Generate synthetic data: simple sequence prediction (e.g., next number)
def generate_data(seq_len=10, num_samples=1000):
    X = torch.randint(0, 100, (num_samples, seq_len))
    y = torch.roll(X, shifts=-1, dims=1)  # Next number in sequence
    return X, y

class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=32, nhead=4, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Parameter(torch.zeros(1, 100, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, src):
        x = self.embedding(src) + self.pos_encoder[:, :src.size(1), :]
        x = x.transpose(0, 1)  # (seq_len, batch, d_model)
        x = self.transformer(x)
        x = x.transpose(0, 1)  # (batch, seq_len, d_model)
        return self.fc(x)

# Hyperparameters
vocab_size = 100
seq_len = 10
batch_size = 32
epochs = 5

# Data
X, y = generate_data(seq_len=seq_len, num_samples=1000)
dataset = torch.utils.data.TensorDataset(X, y)
loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Model, loss, optimizer
model = SimpleTransformer(vocab_size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training loop
for epoch in range(epochs):
    for batch_X, batch_y in loader:
        optimizer.zero_grad()
        output = model(batch_X)
        loss = criterion(output.view(-1, vocab_size), batch_y.view(-1))
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

#save the model
torch.save(model.state_dict(), 'simple_transformer.pth')

# Example prediction
with torch.no_grad():
    test_seq = torch.randint(0, vocab_size, (1, seq_len))
    pred = model(test_seq)
    predicted_next = pred.argmax(dim=-1)
    print("Input:", test_seq)
    print("Predicted next:", predicted_next)