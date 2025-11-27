# main.py
from mnist_loader import MNISTLoader
from model import MLP
from optimizers import Adam, SGD
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(model, x_test, y_test):

    probs = model.forward(x_test)
    y_pred = np.argmax(probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix: MNIST Classifications')
    plt.show()

def plot_misclassified(model, x_test, y_test, num_images=5):
    probs = model.forward(x_test)
    y_pred = np.argmax(probs, axis=1)
    y_true = np.argmax(y_test, axis=1)


    errors = np.where(y_pred != y_true)[0]

    plt.figure(figsize=(15, 5))
    for i, idx in enumerate(errors[:num_images]):
        plt.subplot(1, num_images, i + 1)
        plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')
        plt.title(f"True: {y_true[idx]}\nPred: {y_pred[idx]}")
        plt.axis('off')
    plt.show()
loader = MNISTLoader()
(x_train, y_train), (x_test, y_test) = loader.load()

#init
model = MLP(784, [256, 128, 64], 10)
optimizer = Adam(model.get_params(), lr=0.001)

# training loop
batch_size = 64
epochs = 5

print("Starting Training...")
for epoch in range(epochs):
    indices = np.random.permutation(len(x_train))
    x_train, y_train = x_train[indices], y_train[indices]

    epoch_loss = 0
    for i in range(0, len(x_train), batch_size):
        x_batch = x_train[i:i+batch_size]
        y_batch = y_train[i:i+batch_size]

        loss = train_step(model, optimizer, x_batch, y_batch)
        epoch_loss += loss

    # 4. Evaluation
    test_probs = model.forward(x_test)
    predictions = np.argmax(test_probs, axis=1)
    accuracy = np.mean(predictions == np.argmax(y_test, axis=1))

    print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(x_train):.4f} - Test Acc: {accuracy:.4f}")
    # ... training loop finishes ...

    print("Generating Evaluation Plots...")
    plot_confusion_matrix(model, x_test, y_test)
    plot_misclassified(model, x_test, y_test)
    visualize_weights(model, layer_idx=0)
