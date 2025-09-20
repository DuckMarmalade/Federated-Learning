#!/usr/bin/env python3
import os
import random
import re
import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import kagglehub

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, clone_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras import backend as K

path = kagglehub.dataset_download("shiv28/animal-5-mammal")

training_generator = ImageDataGenerator(rescale=1./255,
                                        rotation_range=7,
                                        horizontal_flip=True,
                                        zoom_range=0.2)
client_train = training_generator.flow_from_directory(path+"/Animal/train",
                                                        target_size = (64, 64),
                                                        batch_size = 1,
                                                        class_mode = 'categorical',
                                                        shuffle = True)

test_generator = ImageDataGenerator(rescale=1./255)
test_dataset = test_generator.flow_from_directory(path+"/Animal/val",
                                                     target_size = (64, 64),
                                                     batch_size = 1,
                                                     class_mode = 'categorical',
                                                     shuffle = False)

inv_map = {v: k for k, v in client_train.class_indices.items()}

def make_client_generator(client,
                          batch_size=32,
                          target_size=(64, 64),
                          class_mode='categorical'):

    class_names = [inv_map[label] for label in client['labels']]

    df = pd.DataFrame({
        'filename': client['filepaths'],
        'class_name': class_names
    })

    datagen = ImageDataGenerator(rescale=1./255,
                                  rotation_range=7,
                                  horizontal_flip=True,
                                  zoom_range=0.2)
    return datagen.flow_from_dataframe(
        dataframe=df,
        x_col='filename',
        y_col='class_name',
        classes=list(client_train.class_indices.keys()),
        target_size=target_size,
        batch_size=batch_size,
        class_mode=class_mode,
        shuffle=True,
    )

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
        Dense(5, activation='softmax')
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

NUM_CLIENTS = 1000
TARGET_ACC = 0.98
MAX_ROUNDS = 100
C = 0.01      # fraction of clients per round
E = 1        # local epochs
B = 32       # batch size
MASK_SCALE  = 0.1

num_samples = client_train.samples
clients = []
for i in range(NUM_CLIENTS):
    shard = np.random.choice(num_samples, size=1920, replace=False)
    fnames = [client_train.filenames[j] for j in shard]
    paths = [os.path.join(client_train.directory, f) for f in fnames]
    labels = [client_train.labels[j] for j in shard]
    clients.append({
        'id':       i,
        'battery':  random.random(),
        'strength': random.random(),
        'compute':  random.random(),
        'comm':     random.choice(['free','paid']),
        'filepaths': paths,
        'labels':    labels,
        'indices':   shard.tolist(),
    })

CHECKPOINT_DIR = 'fedavg_checkpoints'
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

model = create_model()

ckpt_files = [f for f in os.listdir(CHECKPOINT_DIR) if re.match(r'round_\d{2}\.weights.h5', f)]
if ckpt_files:
    latest = sorted(ckpt_files, key=lambda x: int(re.findall(r'\d+', x)[0]))[-1]
    latest_round = int(re.findall(r'\d+', latest)[0])
    ckpt_path = os.path.join(CHECKPOINT_DIR, latest)
    model.load_weights(ckpt_path)
    start_round = latest_round + 1
    print(f"=> Loaded checkpoint from {latest} (round {latest_round}); resuming from round {start_round}")
else:
    start_round = 1
    print("=> No checkpoints found; starting from round 1")

history = []
comm_history = []
total_comm_cost = 0.0

def select_clients(clients, frac):
    scores = []
    for c in clients:
        base = 0.5*c['battery'] + 0.2*c['strength'] + 0.3*c['compute']
        if c['comm']=='free': base *= 1.1
        scores.append(base)
    M = max(int(frac * len(clients)), 1)
    chosen_idx = np.argsort(scores)[-M:]
    return [clients[i] for i in chosen_idx]

def train_and_return(weights, client):
    global total_comm_cost
    multiplier = 0.5 if client['comm']=='free' else 1.0
    client_cost = multiplier / (client['strength'] + 1e-6)
    total_comm_cost += client_cost
    model.set_weights(global_weights)
    model.fit(make_client_generator(client), epochs=E, batch_size=B, verbose=0)
    return model.get_weights()

for rnd in range(start_round, MAX_ROUNDS+1):
    print(f"\n=== Round {rnd} ===")

    for c in clients:
        c['battery']  = random.random()
        c['strength'] = random.random()
        c['compute']  = random.random()
        c['comm']     = random.choice(['free','paid'])

    selected = select_clients(clients, C)
    global_weights = model.get_weights()

    masks = {}
    sel_ids     = [c['id'] for c in selected]
    n_weights   = len(global_weights)

    # for all but the last client: sample Gaussian noise
    for cid in sel_ids[:-1]:
        masks[cid] = [
            np.random.normal(scale=MASK_SCALE, size=w.shape)
            for w in global_weights
        ]
    # last client’s mask is negative sum of the rest
    last_id     = sel_ids[-1]
    masks[last_id] = []
    for k in range(n_weights):
        total = sum(masks[cid][k] for cid in sel_ids[:-1])
        masks[last_id].append(-total)
    
    weight_updates = []

    prev_total_comm = total_comm_cost

    for c in selected:
        raw_w = train_and_return(global_weights, c)
        masked_w = [
            raw_w[k] + masks[c['id']][k]
            for k in range(n_weights)
        ]
        weight_updates.append(masked_w)

    comm_cost_round = total_comm_cost - prev_total_comm
    comm_history.append(comm_cost_round)
    print(f"Communication cost this round: {comm_cost_round:.2f}")

    new_weights = [np.mean(w, axis=0) for w in zip(*weight_updates)]
    model.set_weights(new_weights)

    loss, acc = model.evaluate(test_dataset, verbose=0)
    print(f"Global test acc: {acc:.4f}")
    history.append(acc)

    ckpt = f'round_{rnd:02d}.weights.h5'
    model.save_weights(os.path.join(CHECKPOINT_DIR, ckpt))

    for c in clients:
        used = set(c['indices'])
        all_idx = set(range(num_samples))
        new_idx = np.random.choice(list(all_idx - used), size=32, replace=False)

        c['indices'].extend(new_idx.tolist())

        new_fnames = [client_train.filenames[j] for j in new_idx]
        new_paths  = [os.path.join(client_train.directory, f) for f in new_fnames]
        new_labels = [client_train.labels[j]    for j in new_idx]

        c['filepaths'].extend(new_paths)
        c['labels'].extend(new_labels)

    if acc >= TARGET_ACC:
        print(f"Reached {TARGET_ACC:.2%} at round {rnd}")
        break

rounds_completed = len(history)
print(f"\nTotal communication cost over {rounds_completed} rounds: {total_comm_cost:.2f}")

plt.plot(range(1, rounds_completed+1), history, marker='o')
plt.xlabel('Round')
plt.ylabel('Test Accuracy')
plt.title('Test Accuracy per Round')
plt.grid(True)
plt.savefig('fl_progress.png')

plt.figure()
plt.plot(range(1, rounds_completed+1), comm_history, marker='x')
plt.xlabel('Round')
plt.ylabel('Communication Cost')
plt.title('Communication Cost per Round')
plt.grid(True)
plt.savefig('comm_cost.png')
