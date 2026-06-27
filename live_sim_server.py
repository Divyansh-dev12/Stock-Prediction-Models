"""
Live trading simulation server — streams STLTECH LSTM events via SSE.
Run: python live_sim_server.py
Serves on http://localhost:5050/stream
"""
import json, time, threading, warnings, sys
warnings.filterwarnings('ignore')
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import timedelta
import numpy as np, pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow import keras
import yfinance as yf

tf.random.set_seed(1234)

# ── Global state ──────────────────────────────────────────────────────────────
EVENTS   = []
DONE     = False
STOP_SIM = False      # set True to abort current run
LOCK     = threading.Lock()

def push(evt_type, payload):
    with LOCK:
        EVENTS.append({"type": evt_type, "data": payload, "ts": time.time()})

def reset_state():
    global EVENTS, DONE, STOP_SIM
    with LOCK:
        EVENTS   = []
        DONE     = False
        STOP_SIM = False

# ── SSE HTTP handler ──────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass   # silence request logs

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST')
        self.end_headers()

    def do_POST(self):
        if self.path == '/restart':
            global STOP_SIM
            with LOCK:
                STOP_SIM = True
            time.sleep(0.5)
            reset_state()
            t = threading.Thread(target=run_simulation, daemon=True)
            t.start()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(b'{"status":"restarted"}')

    def do_GET(self):
        if self.path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            sent = 0
            while True:
                with LOCK:
                    batch = EVENTS[sent:]
                if batch:
                    for evt in batch:
                        line = f"data: {json.dumps(evt)}\n\n"
                        try:
                            self.wfile.write(line.encode())
                            self.wfile.flush()
                        except:
                            return
                    sent += len(batch)
                if DONE and sent >= len(EVENTS):
                    break
                time.sleep(0.2)
        elif self.path == '/health':
            self.send_response(200); self.end_headers()
            self.wfile.write(b'ok')

# ── Simulation logic ──────────────────────────────────────────────────────────
def run_simulation():
    global DONE
    try:
        push('status', {'msg': 'Fetching STLTECH.NS data...'})
        raw = yf.download('STLTECH.NS', period='2y', auto_adjust=False, progress=False)
        raw.columns = raw.columns.get_level_values(0)
        df = raw.reset_index()
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
        df = df[['Date','Open','High','Low','Close','Adj Close','Volume']]

        push('status', {'msg': f'Got {len(df)} rows. Price range ₹{df.Close.min():.2f}–₹{df.Close.max():.2f}'})
        push('meta', {'rows': len(df), 'min_price': float(df.Close.min()), 'max_price': float(df.Close.max())})

        minmax   = MinMaxScaler().fit(df.iloc[:,4:5].astype('float32'))
        df_log   = pd.DataFrame(minmax.transform(df.iloc[:,4:5].astype('float32')))
        test_size = 30
        df_train  = df_log.iloc[:-test_size]

        num_layers, size_layer, timestamp = 1, 128, 5
        epoch, dropout_rate, lr = 300, 0.8, 0.01
        input_size = df_log.shape[1]
        BUDGET = 100000
        SIM_COUNT = 10

        def build_model():
            inp = keras.Input(shape=(None, input_size), name='X')
            hin = keras.Input(shape=(num_layers*2*size_layer,), name='hidden')
            h = tf.split(hin[:, :num_layers*size_layer], num_layers, axis=1)
            c = tf.split(hin[:, num_layers*size_layer:], num_layers, axis=1)
            x, so = inp, []
            for i in range(num_layers):
                lstm = keras.layers.LSTM(size_layer, return_sequences=True, return_state=True,
                                         dropout=1-dropout_rate, name=f'lstm_{i}')
                x, ho, co = lstm(x, initial_state=[h[i], c[i]])
                so.extend([ho, co])
            logits = keras.layers.Dense(input_size)(x[:,-1,:])
            last_state = tf.concat([tf.concat(so[0::2],1), tf.concat(so[1::2],1)], 1)
            return keras.Model([inp, hin], [logits, last_state])

        def calc_acc(real, pred):
            r,p = np.array(real)+1, np.array(pred)+1
            return float((1-np.sqrt(np.mean(np.square((r-p)/r))))*100)

        def anchor(sig, w):
            buf, last = [], sig[0]
            for v in sig:
                last = last*w+(1-w)*v; buf.append(last)
            return buf

        def train_step(model, opt, bx, by, hv):
            with tf.GradientTape() as t:
                lg, ls = model([bx, hv], training=True)
                loss = tf.reduce_mean(tf.square(by-lg))
            opt.apply_gradients(zip(t.gradient(loss, model.trainable_variables), model.trainable_variables))
            return lg, ls, loss

        all_results = []

        for sim_i in range(SIM_COUNT):
            if STOP_SIM: break
            push('sim_start', {'sim': sim_i+1, 'total': SIM_COUNT})
            model = build_model()
            opt   = keras.optimizers.legacy.Adam(learning_rate=lr)

            for ep in range(epoch):
                hv = np.zeros((1, num_layers*2*size_layer), 'float32')
                losses, accs = [], []
                for k in range(0, df_train.shape[0]-1, timestamp):
                    idx = min(k+timestamp, df_train.shape[0]-1)
                    bx  = np.expand_dims(df_train.iloc[k:idx].values, 0).astype('float32')
                    by  = df_train.iloc[k+1:idx+1].values.astype('float32')
                    lg, last_s, loss = train_step(model, opt, tf.constant(bx), tf.constant(by), tf.constant(hv))
                    hv = last_s.numpy()
                    losses.append(float(loss.numpy()))
                    accs.append(calc_acc(by[:,0], lg.numpy()[:,0]))

                if ep % 30 == 0 or ep == epoch-1:
                    push('epoch', {
                        'sim': sim_i+1, 'ep': ep+1, 'total_ep': epoch,
                        'loss': round(float(np.mean(losses)), 6),
                        'acc': round(float(np.mean(accs)), 2)
                    })

            # Inference
            out = np.zeros((df_train.shape[0]+test_size, df_train.shape[1]), 'float32')
            out[0] = df_train.iloc[0]
            upper_b = (df_train.shape[0]//timestamp)*timestamp
            hv = np.zeros((1, num_layers*2*size_layer), 'float32')
            date_ori = pd.to_datetime(df['Date']).tolist()

            for k in range(0, upper_b, timestamp):
                ol, ls = model([np.expand_dims(df_train.iloc[k:k+timestamp].values,0).astype('float32'), hv], training=False)
                hv = ls.numpy(); out[k+1:k+timestamp+1] = ol.numpy()

            fd = test_size
            if upper_b != df_train.shape[0]:
                ol, ls = model([np.expand_dims(df_train.iloc[upper_b:].values,0).astype('float32'), hv], training=False)
                out[upper_b+1:df_train.shape[0]+1] = ol.numpy()
                hv = ls.numpy(); fd -= 1
                date_ori.append(date_ori[-1]+timedelta(days=1))

            for i in range(fd):
                o = out[-fd-timestamp+i:-fd+i if -fd+i!=0 else None]
                ol, ls = model([np.expand_dims(o,0).astype('float32'), hv], training=False)
                hv = ls.numpy(); out[-fd+i] = ol.numpy()[-1]
                date_ori.append(date_ori[-1]+timedelta(days=1))

            forecast = anchor(minmax.inverse_transform(out)[:,0], 0.3)[-test_size:]
            true_close = df['Close'].iloc[-test_size:].values.astype(float)
            acc = calc_acc(true_close, forecast)

            # ── Trading simulation on this forecast ──────────────────────────
            cash, shares, avg_buy, trades_log = BUDGET, 0, 0, []
            portfolio_history = [BUDGET]

            for i in range(len(forecast)):
                price   = float(true_close[i])
                f_price = float(forecast[i])
                signal  = 'HOLD'
                port_val = cash + shares * price

                # Buy: forecast > current price by >2%
                if f_price > price * 1.02 and cash >= price:
                    spend = port_val * 0.3
                    qty   = int(min(spend, cash) / price)
                    if qty > 0:
                        avg_buy = (avg_buy * shares + price * qty) / (shares + qty) if shares > 0 else price
                        shares += qty; cash -= qty * price
                        signal = 'BUY'
                        trades_log.append({'day': i, 'action':'BUY', 'qty': qty,
                                           'price': round(price,2), 'forecast': round(f_price,2),
                                           'cash': round(cash,2), 'shares': shares})

                # Sell: forecast < current price by >2%
                elif f_price < price * 0.98 and shares > 0:
                    pnl = (price - avg_buy) * shares
                    cash += shares * price
                    trades_log.append({'day': i, 'action':'SELL', 'qty': shares,
                                       'price': round(price,2), 'forecast': round(f_price,2),
                                       'pnl': round(pnl,2), 'cash': round(cash,2), 'shares': 0})
                    shares = 0; avg_buy = 0; signal = 'SELL'

                portfolio_history.append(round(cash + shares * price, 2))

                push('trade_day', {
                    'sim': sim_i+1, 'day': i,
                    'date': df['Date'].iloc[-test_size+i] if -test_size+i < 0 else df['Date'].iloc[i],
                    'price': round(price, 2),
                    'forecast': round(f_price, 2),
                    'signal': signal,
                    'cash': round(cash, 2),
                    'shares': shares,
                    'port_val': round(cash + shares * price, 2),
                    'pnl': round((cash + shares * price) - BUDGET, 2)
                })

            final_val = cash + shares * true_close[-1]
            final_pnl = final_val - BUDGET
            all_results.append({'sim': sim_i+1, 'acc': acc, 'pnl': round(final_pnl,2),
                                 'final_val': round(final_val,2), 'trades': len(trades_log),
                                 'forecast': [round(x,2) for x in forecast],
                                 'true': [round(x,2) for x in true_close.tolist()]})

            push('sim_done', {
                'sim': sim_i+1, 'acc': round(acc,4),
                'pnl': round(final_pnl,2), 'final_val': round(final_val,2),
                'trades': len(trades_log), 'trades_log': trades_log,
                'forecast': [round(x,2) for x in forecast],
                'true': [round(x,2) for x in true_close.tolist()]
            })

        # Final summary
        mean_acc = float(np.mean([r['acc'] for r in all_results]))
        mean_pnl = float(np.mean([r['pnl'] for r in all_results]))
        push('final', {
            'mean_acc': round(mean_acc,4),
            'mean_pnl': round(mean_pnl,2),
            'results': all_results
        })

    except Exception as e:
        push('error', {'msg': str(e)})
    finally:
        DONE = True

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Starting live simulation server on http://localhost:5050", flush=True)
    sim_thread = threading.Thread(target=run_simulation, daemon=True)
    sim_thread.start()
    server = HTTPServer(('localhost', 5050), Handler)
    print("Server ready — streaming events", flush=True)
    server.serve_forever()
