import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
import nn_util as util
import pandas as pd
import matplotlib.pyplot as plt

training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

class NeuralNetwork(nn.Module):
    def __init__(self, verbose=False):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )
        print(self if verbose else None)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

class NeuralNetworkPlot():
    def __init__(self):
        self.df = pd.DataFrame(columns=['Epoch', 'Loss', 'Accuracy'])
    
    def append(self, epoch, loss, accuracy):
        self.df.loc[len(self.df)] = [epoch, loss, accuracy]
    
    def plot(self):
        plt.figure(figsize=(10, 5))

        plt.subplot(1, 2, 1)
        plt.plot(self.df['Epoch'], self.df['Accuracy'])
        plt.scatter(self.df['Epoch'], self.df['Accuracy'])
        plt.legend(['Accuracy'])
        plt.xlabel('Epoch')
        plt.title('Training Accuracy over Epochs')
        plt.grid()
        plt.ylim((0, 100))
        plt.xlim((0, 11))
        
        plt.tight_layout()
        plt.show()
    

def get_labels(training=False):
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    fig, axes = plt.subplots(2, 8, figsize=(16, 5))
    if not training:
        # Grab one batch
        images, labels = next(iter(DataLoader(test_data, batch_size=64)))
        model = load_model()
        # Get predictions
        model.eval()
        with torch.no_grad():
            outputs = model(images)
            predicted = outputs.argmax(dim=1)

        # Plot
        for i, ax in enumerate(axes.flat):
            img = images[i].squeeze().numpy() * 0.5 + 0.5  # unnormalize
            ax.imshow(img, cmap='gray')
            true = class_names[labels[i]]
            pred = class_names[predicted[i]]
            ax.set_title(pred, color='green' if pred == true else 'red', fontsize=9)
            ax.axis('off')

        plt.suptitle('Model Predictions\n(Green = correct, Red = incorrect)', fontsize=12)
        
    else:
        images, labels = next(iter(DataLoader(training_data, batch_size=64)))
        for i, ax in enumerate(axes.flat):
            img = images[i].squeeze().numpy() * 0.5 + 0.5  # unnormalize
            ax.imshow(img, cmap='gray')
            true = class_names[labels[i]]
            ax.set_title(true, color='black', fontsize=9)
            ax.axis('off')

        plt.suptitle('Ground Truth Labels', fontsize=12)
    plt.tight_layout()
    plt.show()

def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    # Set the model to training mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        # Compute prediction and loss
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * batch_size + len(X)
            #print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def test_loop(dataloader, model, loss_fn):
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    return (test_loss, correct)
    #print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
    
def load_model():
    model = NeuralNetwork()
    model.load_state_dict(torch.load('model_weights.pth', weights_only=True))
    model.eval()
    return model

def main():
    # if len(*args) != 3:
    #     print("Usage: python NeuralNetwork.py <learning_rate> <batch_size> <epochs>")
    #     exit(-1)
    # else:
    #     learning_rate = float(*args[1])
    #     batch_size = int(*args[2])
    #     epochs = int(*args[3])
    
    batch_size = 64
    train_dataloader = DataLoader(training_data, batch_size=64)
    test_dataloader = DataLoader(test_data, batch_size=64)
    print(f"Size of training data: {len(training_data)}")
    print(f"Size of test data:     {len(test_data)}")
    
    model = NeuralNetwork(verbose=True)
    
    nnp = NeuralNetworkPlot()
    learning_rate = 1e-3
    # Initialize the loss function
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    
    epochs = 10
    for t in range(epochs):
        train_loop(train_dataloader, model, loss_fn, optimizer)
        test_statistics = test_loop(test_dataloader, model, loss_fn)
        nnp.append(t+1, test_statistics[0], 100*test_statistics[1])
        print(f"Epoch {t+1}, Loss: {test_statistics[0]:>8f}, Accuracy: {100*test_statistics[1]:>0.1f}%")
    
    nnp.plot()
    
    # Save the model's weights
    print ("Saving model weights...")
    torch.save(model.state_dict(), 'model_weights.pth')
    
    print("Done!")
    
if __name__ == '__main__':
    get_labels(False)
    get_labels(True)