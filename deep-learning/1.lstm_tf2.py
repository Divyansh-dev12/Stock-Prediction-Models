import sys, warnings
if not sys.warnoptions:
    warnings.simplefilter('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime, timedelta
from tqdm import tqdm
import tensorflow as tf
from tensorflow import keras

sns.set()
tf.random.set_seed(1234)
print(f"TensorFlow {tf.__version__} — ready")

# ── Data ──────────────────────────────────────────────────────────────────────
df = pd.read_csv('../dataset/GOOG-year.csv')
print(df.head())

minmax = MinMaxScaler().fit(df.iloc[:, 4:5].astype('float32'))
df_log = minmax.transform(df.iloc[:, 4:5].astype('float32'))
df_log = pd.DataFrame(df_log)

test_size       = 30
simulation_size = 10

df_train = df_log.iloc[:-test_size]
df_test  = df_log.iloc[-test_size:]
print("shapes — full:", df.shape, "train:", df_train.shape, "test:", df_test.shape)

# ── Hyperparameters ───────────────────────────────────────────────────────────
num_layers    = 1
size_layer    = 128
timestamp     = 5
epoch         = 300
dropout_rate  = 0.8
future_day    = test_size
learning_rate = 0.01
input_size    = df_log.shape[1]   # 1 (Close only)

# ── Model (Keras functional, mirrors original LSTM + dense) ───────────────────
def build_model():
    inp        = keras.Input(shape=(None, input_size), name="X")
    hidden_in  = keras.Input(shape=(num_layers * 2 * size_layer,), name="hidden")

    # split concatenated [h, c] state back into (h, c) for each layer
    h = tf.split(hidden_in[:, :num_layers * size_layer],  num_layers, axis=1)
    c = tf.split(hidden_in[:, num_layers * size_layer:],  num_layers, axis=1)

    x = inp
    state_outputs = []
    for layer_i in range(num_layers):
        lstm = keras.layers.LSTM(
            size_layer,
            return_sequences=True,
            return_state=True,
            dropout=1 - dropout_rate,
            name=f"lstm_{layer_i}",
        )
        x, h_out, c_out = lstm(x, initial_state=[h[layer_i], c[layer_i]])
        state_outputs.extend([h_out, c_out])

    # logits from last timestep — mirrors outputs[-1] in TF1 dynamic_rnn
    last_out = x[:, -1, :]                              # (batch, size_layer)
    logits   = keras.layers.Dense(input_size, name="logits")(last_out)

    # pack all h and c states: [h0,h1,...,c0,c1,...] → concat
    h_all = tf.concat(state_outputs[0::2], axis=1)     # all h states
    c_all = tf.concat(state_outputs[1::2], axis=1)     # all c states
    last_state = tf.concat([h_all, c_all], axis=1)

    model = keras.Model(inputs=[inp, hidden_in], outputs=[logits, last_state])
    return model

# ── Helpers ───────────────────────────────────────────────────────────────────
def calculate_accuracy(real, predict):
    real    = np.array(real) + 1
    predict = np.array(predict) + 1
    return (1 - np.sqrt(np.mean(np.square((real - predict) / real)))) * 100

def anchor(signal, weight):
    buffer, last = [], signal[0]
    for i in signal:
        smoothed = last * weight + (1 - weight) * i
        buffer.append(smoothed)
        last = smoothed
    return buffer

# ── Forecast function ─────────────────────────────────────────────────────────
def train_step(model, optimizer, batch_x, batch_y, init_value):
    with tf.GradientTape() as tape:
        logits, last_state = model([batch_x, init_value], training=True)
        loss = tf.reduce_mean(tf.square(batch_y - logits))
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return logits, last_state, loss

def forecast():
    model     = build_model()
    optimizer = keras.optimizers.legacy.Adam(learning_rate=learning_rate)
    date_ori  = pd.to_datetime(df.iloc[:, 0]).tolist()

    pbar = tqdm(range(epoch), desc='train loop')
    for i in pbar:
        init_value   = np.zeros((1, num_layers * 2 * size_layer), dtype='float32')
        total_loss, total_acc = [], []
        for k in range(0, df_train.shape[0] - 1, timestamp):
            index   = min(k + timestamp, df_train.shape[0] - 1)
            batch_x = np.expand_dims(df_train.iloc[k:index].values,     axis=0).astype('float32')
            batch_y = df_train.iloc[k + 1: index + 1].values.astype('float32')

            logits, last_state, loss = train_step(
                model, optimizer,
                tf.constant(batch_x),
                tf.constant(batch_y),
                tf.constant(init_value),
            )
            init_value = last_state.numpy()
            total_loss.append(loss.numpy())
            total_acc.append(calculate_accuracy(batch_y[:, 0], logits.numpy()[:, 0]))
        pbar.set_postfix(cost=np.mean(total_loss), acc=np.mean(total_acc))

    # ── Inference ─────────────────────────────────────────────────────────────
    output_predict = np.zeros((df_train.shape[0] + future_day, df_train.shape[1]), dtype='float32')
    output_predict[0] = df_train.iloc[0]
    upper_b    = (df_train.shape[0] // timestamp) * timestamp
    init_value = np.zeros((1, num_layers * 2 * size_layer), dtype='float32')

    for k in range(0, upper_b, timestamp):
        out_logits, last_state = model(
            [np.expand_dims(df_train.iloc[k: k + timestamp].values, 0).astype('float32'),
             init_value], training=False)
        init_value = last_state.numpy()
        output_predict[k + 1: k + timestamp + 1] = out_logits.numpy()

    fd = future_day
    if upper_b != df_train.shape[0]:
        out_logits, last_state = model(
            [np.expand_dims(df_train.iloc[upper_b:].values, 0).astype('float32'),
             init_value], training=False)
        output_predict[upper_b + 1: df_train.shape[0] + 1] = out_logits.numpy()
        init_value = last_state.numpy()
        fd -= 1
        date_ori.append(date_ori[-1] + timedelta(days=1))

    for i in range(fd):
        o = output_predict[-fd - timestamp + i: -fd + i if -fd + i != 0 else None]
        out_logits, last_state = model(
            [np.expand_dims(o, 0).astype('float32'), init_value], training=False)
        init_value = last_state.numpy()
        output_predict[-fd + i] = out_logits.numpy()[-1]
        date_ori.append(date_ori[-1] + timedelta(days=1))

    output_predict = minmax.inverse_transform(output_predict)
    return anchor(output_predict[:, 0], 0.3)[-test_size:]

# ── Run simulations ───────────────────────────────────────────────────────────
results = []
for i in range(simulation_size):
    print(f"\n── Simulation {i + 1}/{simulation_size} ──")
    results.append(forecast())

# ── Accuracy & Plot ───────────────────────────────────────────────────────────
true_close  = df['Close'].iloc[-test_size:].values
accuracies  = [calculate_accuracy(true_close, r) for r in results]
mean_acc    = np.mean(accuracies)
print(f"\nMean accuracy across {simulation_size} simulations: {mean_acc:.4f}%")

plt.figure(figsize=(15, 5))
for no, r in enumerate(results):
    plt.plot(r, label=f'forecast {no + 1}', alpha=0.7)
plt.plot(true_close, label='true trend', c='black', linewidth=2)
plt.legend(loc='upper left', fontsize=8)
plt.title(f'LSTM Stock Forecast — avg accuracy: {mean_acc:.4f}%')
plt.tight_layout()

out_path = '../output/lstm_forecast.png'
plt.savefig(out_path, dpi=150)
print(f"Plot saved → {out_path}")
plt.close()
