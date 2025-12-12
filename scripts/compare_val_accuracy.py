import matplotlib.pyplot as plt

# Function to parse val_accuracy.txt files
def parse_val_accuracy(file_path):
    epochs = []
    top1 = []
    top5 = []
    with open(file_path, 'r') as f:
        for line in f:
            # Split the line into epoch and accuracy parts
            epoch_part, accuracy_part = line.strip().split(':')
            # Extract the epoch number
            epoch = int(epoch_part.split('=')[1])
            # Extract top1 and top5 accuracy values
            accuracies = accuracy_part.split(',')
            top1_acc = float(accuracies[0].split('=')[1])
            top5_acc = float(accuracies[1].split('=')[1])
            # Append to respective lists
            epochs.append(epoch)
            top1.append(top1_acc)
            top5.append(top5_acc)
    return epochs, top1, top5

# File paths for the two val_accuracy.txt files
file_original = '../jobs/train_ghn/original_imagenet/large/val_accuracy.txt'
file_half_samples = '../jobs/train_ghn/half_classes_imagenet/large/val_accuracy.txt'

# Parse the files
epochs_original, top1_original, top5_original = parse_val_accuracy(file_original)
epochs_half, top1_half, top5_half = parse_val_accuracy(file_half_samples)

# Plot the results
plt.figure(figsize=(10, 6))

# Top-1 accuracy comparison
plt.plot(epochs_original, top1_original, label='Original ImageNet - Top1', marker='o')
plt.plot(epochs_half, top1_half, label='Half Classes ImageNet - Top1', marker='o')

# Top-5 accuracy comparison
plt.plot(epochs_original, top5_original, label='Original ImageNet - Top5', linestyle='--')
plt.plot(epochs_half, top5_half, label='Half Classes ImageNet - Top5', linestyle='--')

# Add labels, legend, and title
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Training GHN3 Validation Accuracy: Original vs Half Classes ImageNet on Large model')
plt.legend()
plt.grid(True)

# Save and show the plot
plt.savefig('../jobs/train_ghn/half_classes_imagenet/large/large_half_classes_comparison.png')