from torchvision import datasets, transforms
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
def get_dataloader(batch_size : int = 64):
    transform = transforms.ToTensor()
    train_data = datasets.EMNIST(root="./data",
                                split = "letters",
                                train = True, 
                                download = True, 
                                transform = transform,
                                target_transform = lambda y: y - 1)
    test_data = datasets.EMNIST(root="./data",
                                split = "letters",
                                train = False, 
                                download = True, 
                                transform = transform,
                                target_transform = lambda y: y - 1)
    train_loader = DataLoader(train_data, batch_size, shuffle = True)
    test_loader = DataLoader(test_data, batch_size, shuffle = False)
    return train_loader, test_loader
class LetterCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels = 1, out_channels = 16, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(in_channels = 16, out_channels = 32, kernel_size = 3, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classificator = nn.Sequential(
            nn.Linear(1568, 128),
            nn.ReLU(),
            nn.Linear(128, 26)
        )
    def forward(self, data):
        data1 = self.layer1(data)
        data2 = self.layer2(data1)
        data3 = data2.flatten(1)
        out = self.classificator(data3)
        return out
def train_model(model, train_loader, test_loader, epochs=3, device="cuda"):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)
    model.train()
    for _ in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            probs = logits.argmax(-1)
            correct += (probs == labels).sum().item()
            total += labels.size(0)
    return correct / total * 100
@torch.no_grad()
def predict_letter(model : nn.Module, image : torch.Tensor, temperature: float = 0.7, top_k: int = 3, device: str = "cuda"):
    model.eval()
    image = image.unsqueeze(0).to(device)
    model.to(device)
    logits = model(image)
    probs = F.softmax(logits / temperature, dim = -1)
    topk_values, topk_indices = torch.topk(probs, k = top_k, dim = -1)
    predictions = {
    chr(ord("A") + idx.item()): round(prob.item() * 100, 1)
    for prob, idx in zip(topk_values[0], topk_indices[0])}
    for letter, conf in predictions.items():
        print(f"  {letter}: {conf}%")

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    train_loader, test_loader = get_dataloader(batch_size=64)
    model = LetterCNN()

    accuracy = train_model(model, train_loader, test_loader, epochs=3, device=device)
    print(f"Test accuracy: {accuracy:.2f}%")

    sample_img, true_label = test_loader.dataset[0]
    true_letter = chr(ord("A") + true_label)
    print(f"\nTrue letter: {true_letter}")
    print("Predictions:")
    predict_letter(model, sample_img, temperature=0.7, top_k=3, device=device)