import os
import matplotlib.pyplot as plt

base_path = 'data/images'
splits = ['train', 'val', 'test']
classes = ['real', 'ai']

data_counts = {}

for split in splits:
    split_counts = {}
    for cls in classes:
        path = os.path.join(base_path, split, cls)
        count = len(os.listdir(path))
        split_counts[cls] = count
    data_counts[split] = split_counts

# Summing total across all splits
total_real = sum(data_counts[s]['real'] for s in splits)
total_ai = sum(data_counts[s]['ai'] for s in splits)

labels = ['Real Images', 'AI-Generated Images']
sizes = [total_real, total_ai]
colors = ['#66b3ff', '#ff9999']

plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
plt.title('Dataset Composition (Total)')
plt.savefig('dataset_composition.png', dpi=300)
plt.show()

print("Total Real:", total_real, " | Total AI:", total_ai)
