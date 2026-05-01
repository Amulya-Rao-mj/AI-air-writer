import os
import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from model import AirCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28,28)),
    transforms.ToTensor()
])

dataset = torchvision.datasets.EMNIST(
    root='./dataset',
    split='letters',
    train=True,
    download=True,
    transform=transform
)

train_loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

model = AirCNN(num_classes=26).to(device)

criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 5

for epoch in range(epochs):

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device) - 1

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print("Epoch:", epoch+1, "Loss:", running_loss)

os.makedirs("trained_model", exist_ok=True)

torch.save(model.state_dict(), "trained_model/aircnn.pth")

print("Model saved")