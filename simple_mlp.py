# Minimal PyTorch MLP on sklearn toy dataset
# Run: python simple_mlp.py
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np

# 1) Data
X, y = make_classification(n_samples=2000, n_features=20, n_informative=10,
                           n_classes=2, random_state=42)
X = StandardScaler().fit_transform(X)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.long)

# 2) Model
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x):
        return self.net(x)

model = MLP(in_dim=X_train.shape[1])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# 3) Training setup
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
batch_size = 64
epochs = 20

# 4) Training loop
def train():
    model.train()
    idx = torch.randperm(X_train.size(0))
    for i in range(0, X_train.size(0), batch_size):
        batch_idx = idx[i:i+batch_size]
        xb = X_train[batch_idx].to(device)
        yb = y_train[batch_idx].to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def evaluate():
    model.eval()
    with torch.no_grad():
        logits = model(X_val.to(device))
        preds = logits.argmax(dim=1)
        acc = (preds.cpu() == y_val).float().mean().item()
    return acc

for epoch in range(1, epochs+1):
    train()
    acc = evaluate()
    print(f"Epoch {epoch}/{epochs}  Val Acc: {acc:.4f}")