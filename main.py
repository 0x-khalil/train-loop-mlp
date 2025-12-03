from mnist_loader import MNISTLoader
from model import MLP
from optimizers import Adam, SGD, RMSprop
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def train_step(model, optimizer, x_batch, y_batch):
    probs = model.forward(x_batch)
    batch_size = x_batch.shape[0]
    dz = (probs - y_batch) / batch_size
    layer_grads = model.backward(dz)

    flat_grads = []
    for dw, db in layer_grads:
        flat_grads.extend([dw, db])

    optimizer.step(flat_grads)
    loss = -np.mean(np.sum(y_batch * np.log(probs + 1e-8), axis=1))
    return loss

# --- Main Execution ---
loader = MNISTLoader()
(x_train, y_train), (x_test, y_test) = loader.load()

batch_size = 64
epochs = 5
results = {}

configs = [
    {"name": "SGD", "class": SGD, "lr": 0.01},
    {"name": "RMSprop", "class": RMSprop, "lr": 0.001},
    {"name": "Adam", "class": Adam, "lr": 0.001}
]

for config in configs:
    print(f"\n--- Testing Optimizer: {config['name']} ---")

    # Initialize a FRESH model for each optimizer
    model = MLP(784, [256, 128, 64], 10)
    optimizer = config['class'](model.get_params(), lr=config['lr'])

    history = []

    for epoch in range(epochs):
        indices = np.random.permutation(len(x_train))
        x_train_shuffled = x_train[indices]
        y_train_shuffled = y_train[indices]

        epoch_loss = 0
        for i in range(0, len(x_train), batch_size):
            x_batch = x_train_shuffled[i:i+batch_size]
            y_batch = y_train_shuffled[i:i+batch_size]
            loss = train_step(model, optimizer, x_batch, y_batch)
            epoch_loss += loss

        avg_loss = epoch_loss / (len(x_train) // batch_size)
        history.append(avg_loss)
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    results[config['name']] = {
        "model": model,
        "history": history
    }

plt.figure(figsize=(10, 6))
for name, data in results.items():
    plt.plot(range(1, epochs + 1), data["history"], label=name, marker='o')

plt.title("Optimizer Comparison: Training Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()


best_model = results["Adam"]["model"]
