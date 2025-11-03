"""
Implements a neural network using Pytorch on the MNIST datset. 
Uses 1 hidden layer can pick between sigmoid or ReLU forward pass functions.
Optional plotting to check digit predictions manually.
Optionally can use a convolution neural network to get higher accuracy. 
author: Pietro Paniccia
"""
import matplotlib.pyplot as plt 
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms 
from torchviz import make_dot
from torchsummary import summary

# All Editable Variables
USECNN = False # Uses a CNN instead of basic NN
PLOTLOSS = False # Creates plots of Loss vs epoch and Loss vs Epoch
PLOTIMG = False # Creates a plot to visually show the MNIST digit with the prediction and actual 

# For Plotting Purposes 
batchtrain_losses = []
batchtest_losses = []
epochtrain_losses = []
epochtest_losses = []

"""
Basic Neural Network that takes 28 * 28 inputs (MNIST is 28x28 pixels)
One hidden layer into the 10 outputs corresponding to each digit.
"""
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512), 
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(), 
            nn.Linear(512, 10)
        )
        
    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits
"""
Convolution Neural Network
"""   
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), # Detects edges outputs 32
            nn.BatchNorm2d(32), # Normalizes the 32 outputs prevents outfitting
            nn.GELU(), # Smooths Gradients
            nn.Conv2d(32, 64, 3, padding=1), # Learns more complex patterns 64 otuputs 
            nn.BatchNorm2d(64), # Normalizes the 64 outputs 
            nn.GELU(), # Smooths Gradients
            nn.MaxPool2d(2), # Looks at every 2x2 patch and takes max value 
            nn.Dropout(0.25), # Randomly sets 25% of the activations to 0 
            nn.Flatten(), # Converts the 3d output to a 2d tensor 
            nn.Linear(64 * 14 * 14, 128), # Takes all the outputs from before and turns it into 128 outputs
            nn.GELU(), # Smooths Gradients
            nn.Dropout(0.5), # Randomly sets 50% of the activations to 0
            nn.Linear(128, 10) # Maps the final 128 to the 10 possible digits
        )
    
    def forward(self, x):
        return self.net(x)
        
# Define training loop
def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    # Set the model to training mode
    model.train()
    total_loss = 0
    for batch, (x, y) in enumerate(dataloader):
        # Move data to correct device
        (x, y) = x.to(device), y.to(device)
        # Compute prediction and loss
        pred = model(x)
        loss = loss_fn(pred, y)
        
        # Back propagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        
        total_loss += loss.item()
        
        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(x)
            print(f"loss : {loss:>7f} [{current:>5d}/{size:>5d}]")
        avg_loss = total_loss / len(dataloader)
        batchtrain_losses.append(avg_loss)
    return avg_loss

            
def test(dataloader, model, loss_fn):
    # Set model to evaluation mode
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0
    
    with torch.no_grad():
        for x, y in dataloader:
            # Move data to correct device
            (x, y) = x.to(device), y.to(device)
            pred = model(x)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
        
    test_loss /= num_batches
    correct /= size
    batchtest_losses.append(test_loss)
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
    return test_loss

if __name__ == "__main__":
    # Hyper Parameters
    learning_rate = 1e-2
    batch_size = 64
    epochs = 10
    
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")

    if USECNN:
        model = CNN().to(device)
    else:    
        model = NeuralNetwork().to(device)

    # Define loss function and optimizer 
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr = learning_rate)

    # Load MNIST
    transform = transforms.ToTensor()

    train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

    for t in range(epochs):
        print(f"Epoch {t+1}\n-----------------------")
        train_loss = train(train_loader, model, loss_fn, optimizer)
        test_loss = test(test_loader, model, loss_fn)
        if PLOTLOSS:
            epochtrain_losses.append(train_loss)
            epochtest_losses.append(test_loss)
    print(f"Done!")

    # If enabled Plots both loss per batch and then loss per epoch 
    # Loss per batch tends to be noisy
    if PLOTLOSS:
        plt.plot(batchtrain_losses, label="Train Loss")
        plt.plot(batchtest_losses, label="Test Loss")
        plt.xlabel("Batch")
        plt.ylabel("Loss")
        plt.title("Training and Test Loss Per Batch Over Time")
        plt.legend()
        plt.show()
        
        plt.plot(epochtrain_losses, label="Train Loss")
        plt.plot(epochtest_losses, label="Test Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Test Loss Per Epoch Over Time")
        plt.legend()
        plt.show()

    # Makes a plot that includes images of the MNIST digit along with prediction and actual digit
    if PLOTIMG:
        num_samples = 50
        rows, cols = 5, 10
        
        # Grab first batch from test loader
        for x_batch, y_batch in test_loader:
            x_vis = x_batch[:num_samples].cpu()
            y_vis_true = y_batch[:num_samples]
            break
        
        # Forward pass for predictions
        with torch.no_grad():
            model.eval()
            logits = model(x_vis.to(device))
            y_pred = logits.argmax(dim=1).cpu()
        
        # Create grid 
        fig, axes = plt.subplots(rows, cols, figsize=(cols*2, rows*2))
        axes = axes.flatten() # Flatten to make indexing easy 
        
        for i in range(num_samples):
            axes[i].imshow(x_vis[i].squeeze(), cmap='gray')
            axes[i].set_title(f"Predicted:{y_pred[i].item()}\nTrue:{y_vis_true[i].item()}", fontsize=8)
            plt.axis('off')
            
        plt.tight_layout()
        plt.show()