import torch 
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms 

"""
Convolution Neural Network
"""   
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # Layer 1
            nn.Conv2d(1, 32, 3, padding=1), # Detects edges outputs 32
            nn.BatchNorm2d(32), # Normalizes the 32 outputs prevents outfitting
            nn.GELU(), # Smooths Gradients
            
            # Layer 2
            nn.Conv2d(32, 64, 3, padding=1), # Learns more complex patterns 64 otuputs 
            nn.BatchNorm2d(64), # Normalizes the 64 outputs 
            nn.GELU(), # Smooths Gradients
            
            # Layer 3 
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), 
            nn.GELU(),
            
            # Layer 4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            
            nn.MaxPool2d(2), # Looks at every 2x2 patch and takes max value 
            nn.Dropout(0.25), # Randomly sets 25% of the activations to 0 
            nn.Flatten(), # Converts the 3d output to a 2d tensor 
            nn.Linear(256 * 14 * 14, 256), # Takes all the outputs from before and turns it into 128 outputs
            nn.GELU(), # Smooths Gradients
            nn.Dropout(0.5), # Randomly sets 50% of the activations to 0
            nn.Linear(256, 62) # Maps the final 128 to the 62 possible characters
        )
    
    def forward(self, x):
        return self.net(x)

"""
Deeper CNN
"""
class BetterCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1 
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            # Block 2 
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64,64,3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            # Block 3 
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            nn.AdaptiveAvgPool2d(1), # Reduce special dimension to 1x1
            nn.Flatten()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(128, 62)
        )
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# Training loop 
def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    # Set model to training mode
    model.train()
    processed = 0
    
    for batch, (x, y) in enumerate(dataloader):
        (x, y) = x.to(device), y.to(device)
        
        # Compute prediction and loss 
        pred = model(x)
        loss = loss_fn(pred, y)
        
        # Back propagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        processed += len(x)
        if batch % 100 == 0:
            print(f"loss: {loss:.6f} [{processed}/{len(dataloader.dataset)}]")

# Test loop   
def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    
    # Set model to eval mode 
    model.eval()
    num_batches = len(dataloader)
    test_loss, correct = 0, 0
    
    with torch.no_grad():
        for x, y in dataloader:
            # Move to correct device
            (x, y) = x.to(device), y.to(device)
            pred = model(x)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        
        test_loss /= num_batches
        correct /= size
        print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
        
if __name__ == "__main__":
    # Use cuda if possible otherwise cpu
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    
    # Hyper parameters 
    epochs = 5
    learning_rate = 1e-3
    batch_size = 512

    # Load EMNIST (Numbers, Uppercase letters, Lowercase letters)
    transform = transforms.ToTensor()

    train_data = datasets.EMNIST(root="data", split="byclass", train=True, download=True, transform=transform)
    test_data = datasets.EMNIST(root="data", split="byclass", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)

    model = BetterCNN().to(device)
    # Loss function and optimizer 
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for t in range(epochs):
        print(f"Epoch: {t+1}\n-----------------------")
        train(train_loader, model, loss_fn, optimizer)
        test(test_loader, model, loss_fn)
    print(f"Done!")