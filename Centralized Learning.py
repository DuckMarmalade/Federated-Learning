#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import kagglehub
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# Download dataset
path = kagglehub.dataset_download("shiv28/animal-5-mammal")

# Image generators
training_generator = ImageDataGenerator(rescale=1./255,
                                        rotation_range=7,
                                        horizontal_flip=True,
                                        zoom_range=0.2)
client_dataset = training_generator.flow_from_directory(path+"/Animal/train",
                                                        target_size = (64, 64),
                                                        batch_size = 1,
                                                        class_mode = 'categorical',
                                                        shuffle = True)
test_generator = ImageDataGenerator(rescale=1./255)

# Load validation dataset (used for assignment & evaluation)
test_dataset = test_generator.flow_from_directory(
    path + "/Animal/val",
    target_size=(64, 64),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Map label indices back to class names
inv_map = {v: k for k, v in test_dataset.class_indices.items()}

# Model definition
def create_model():
    model = Sequential([
        Input(shape=(64, 64, 3)),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Conv2D(32, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(6272, activation='relu'),
        Dense(6272, activation='relu'),
        Dense(len(test_dataset.class_indices), activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Experiment parameters
NUM_CLIENTS = 1000
SAMPLES_PER_CLIENT = 13
BATCH_SIZE = 32
MAX_ROUNDS = SAMPLES_PER_CLIENT
CHECKPOINT_DIR = 'centralized_checkpoints'
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Assign unique samples from test set to each client
total_comm_cost=0.0
comm_history=[]

total_samples = client_dataset.samples
indices = np.arange(total_samples)
np.random.shuffle(indices)
clients = []
for i in range(NUM_CLIENTS):
    idxs = indices[i * SAMPLES_PER_CLIENT:(i+1) * SAMPLES_PER_CLIENT]
    filepaths = [client_dataset.filepaths[j] for j in idxs]
    labels = [client_dataset.labels[j] for j in idxs]
    clients.append({
        'id': i,
        'filepaths': filepaths,
        'labels': labels,
        'pointer': 0,
        'battery':  random.random(),
        'strength': random.random(),
        'compute':  random.random(),
        'comm':     random.choice(['free','paid']),
    })

# Initialize server dataset containers
server_filepaths = []
server_labels = []

# Initialize model
model = create_model()
history = []

# Centralized training loop
for rnd in range(1, MAX_ROUNDS + 1):
    print(f"\n=== Round {rnd} ===")
    # Retrieve one sample from each client
    new_paths = []
    new_labels = []
    for c in clients:
        p = c['pointer']
        new_paths.append(c['filepaths'][p])
        new_labels.append(c['labels'][p])
        c['pointer'] += 1
        c['battery']=random.random()
        c['strength']=random.random()
        c['compute']=random.random()
        c['comm']=random.choice(['free','paid'])
        
    prev_total_count=total_comm_cost
    for c in clients:
        multiplier = 0.5 if c['comm']=='free' else 1.0
        client_cost = multiplier / (c['strength'] + 1e-6)
        total_comm_cost += client_cost
    comm_cost_round=total_comm_cost-prev_total_count
    comm_history.append(comm_cost_round)
    print(f"communication cost this round : {comm_cost_round:.2f}")
    
    # Add to server's growing dataset
    server_filepaths.extend(new_paths)
    server_labels.extend(new_labels)

    # Prepare DataFrame for generator
    df = pd.DataFrame({
        'filename': server_filepaths,
        'class_name': [inv_map[lbl] for lbl in server_labels]
    })

    # Create training generator
    train_gen = training_generator.flow_from_dataframe(
        dataframe=df,
        directory=None,
        x_col='filename',
        y_col='class_name',
        classes=list(test_dataset.class_indices.keys()),
        target_size=(64, 64),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    # Train for one epoch on accumulated data
    model.fit(train_gen, epochs=1, verbose=1)

    # Evaluate on validation set");
    loss, acc = model.evaluate(test_dataset, verbose=0)
    print(f"Validation accuracy after round {rnd}: {acc:.4f}")
    history.append(acc)

    # Save model checkpoint
    ckpt_path = os.path.join(CHECKPOINT_DIR, f'round_{rnd:02d}.h5')
    model.save(ckpt_path)
print(f"\ntotal communication cost over {len(comm_history)} rounds: {total_comm_cost:.2f}")

# Plot accuracy progression
plt.figure()
plt.plot(range(1, MAX_ROUNDS + 1), history, marker='o')
plt.xlabel('Round')
plt.ylabel('Validation Accuracy')
plt.title('Validation Accuracy per Round')
plt.grid(True)
plt.savefig('centralized_progress.png')
rounds=list(range(1,len(comm_history)+1))

plt.figure()
plt.plot(rounds, comm_history, marker='X')
plt.xlabel('Round')
plt.ylabel('Communication cost')
plt.title('Communiction cost per Round')
plt.grid(True)
plt.savefig('comm_cost.png')