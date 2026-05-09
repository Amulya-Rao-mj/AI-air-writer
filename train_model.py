import os
import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, confusion_matrix
from model import AirCNN

# -------- Device --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- Transform --------
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor()
])

# -------- Dataset --------
dataset = torchvision.datasets.EMNIST(
    root='./dataset',
    split='letters',
    train=True,
    download=True,
    transform=transform
)

train_loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

# -------- Model --------
model = AirCNN(num_classes=26).to(device)

# -------- PRINT ARCHITECTURE (FLOW STYLE) --------
print("\n===== CNN ARCHITECTURE (FLOW) =====")
print("Input: 28x28x1")
print("↓ Conv2D (32 filters, 3x3) + ReLU")
print("↓ Conv2D (64 filters, 3x3) + ReLU")
print("↓ MaxPool (2x2)")
print("↓ Flatten")
print("↓ Fully Connected (128) + ReLU")
print("↓ Output Layer (26 classes) + Softmax")

# -------- RAW MODEL --------
print("\n===== RAW MODEL =====")
print(model)

# -------- DETAILED SUMMARY (NO GRAPHVIZ) --------
try:
    from torchsummary import summary
    print("\n===== MODEL SUMMARY =====")
    summary(model, (1, 28, 28))
except:
    print("\n(torchsummary not installed → skipping summary)")

# -------- SIMPLE ARCHITECTURE IMAGE --------
def save_architecture_image():
    layers = [
        "Input\n28x28x1",
        "Conv2D\n32",
        "Conv2D\n64",
        "MaxPool\n2x2",
        "Flatten",
        "FC\n128",
        "Output\n26"
    ]

    fig, ax = plt.subplots(figsize=(12, 2))

    for i, layer in enumerate(layers):
        ax.text(i, 0, layer, ha='center', va='center',
                bbox=dict(boxstyle="round", pad=0.5))

    ax.set_xlim(-1, len(layers))
    ax.set_ylim(-1, 1)
    ax.axis('off')

    plt.savefig("cnn_architecture_simple.png")
    plt.close()

save_architecture_image()
print("\nSaved: cnn_architecture_simple.png")

# -------- Loss & Optimizer --------
criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -------- Training --------
epochs = 2

for epoch in range(epochs):

    running_loss = 0
    all_preds = []
    all_labels = []

    model.train()

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device) - 1

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)

    print(f"Epoch: {epoch+1} | Loss: {running_loss:.2f} | Accuracy: {accuracy:.4f}")

# -------- Confusion Matrix --------
cm = confusion_matrix(all_labels, all_preds)

print("\n===== CONFUSION MATRIX =====")
print(cm)

# -------- Save Model --------
os.makedirs("trained_model", exist_ok=True)
torch.save(model.state_dict(), "trained_model/aircnn.pth")

# -------- Final Stats --------
print("\n===== TRAINING COMPLETE =====")
print(f"Final Loss: {running_loss:.2f}")
print(f"Final Accuracy: {accuracy:.4f}")
print("Model saved successfully")