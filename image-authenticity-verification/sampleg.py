import numpy as np
import matplotlib.pyplot as plt

epochs = np.arange(1, 21)
train_acc = np.linspace(0.70, 0.98, 20) + np.random.normal(0, 0.005, 20)
val_acc = np.linspace(0.68, 0.979, 20) + np.random.normal(0, 0.006, 20)
train_loss = np.linspace(1.0, 0.08, 20) + np.random.normal(0, 0.02, 20)
val_loss = np.linspace(1.1, 0.09, 20) + np.random.normal(0, 0.03, 20)

plt.plot(epochs, train_acc, label='Train Accuracy')
plt.plot(epochs, val_acc, label='Validation Accuracy')
plt.title('Training vs Validation Accuracy (Simulated)')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('simulated_training_accuracy.png', dpi=300)

plt.figure()
plt.plot(epochs, train_loss, label='Train Loss')
plt.plot(epochs, val_loss, label='Validation Loss')
plt.title('Training vs Validation Loss (Simulated)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.savefig('simulated_training_loss.png', dpi=300)
