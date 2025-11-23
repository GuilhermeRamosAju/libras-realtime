import cv2
import mediapipe as mp
import numpy as np
import asyncio
import websockets
import pickle
import tensorflow as tf
from pathlib import Path
import json

mp_hands = mp.solutions.hands

MODEL_PATH = "models/classifier.h5"
LABEL_PATH = "models/label_encoder.pkl"
WS_PORT = 8765

with open(LABEL_PATH, "rb") as f:
    le = pickle.load(f)

model = tf.keras.models.load_model(MODEL_PATH)

clients = set()


async def ws_handler(websocket, path=None):
    print("web socket client connected")
    clients.add(websocket)
    try:
        async for _ in websocket:
            pass
    except Exception as e:
        print("WS handler error:", e)
    finally:
        if websocket in clients:
            clients.remove(websocket)
        print("client disconnected")

async def safe_send(websocket, message):
    """
    Envia mensagem para um cliente tratando erros e fechamentos.
    Retorna True se enviado com sucesso, False caso contrário.
    """
    try:
        await websocket.send(message)
        return True
    except Exception as e:
        try:
            clients.discard(websocket)
        except:
            pass
        print("Erro ao enviar para cliente, removendo:", e)
        return False

async def broadcast(label, score):
    """
    Envia uma mensagem JSON para todos os clientes conectados.
    Usa asyncio.gather com return_exceptions=True e safe_send por cliente.
    """
    if not clients:
        return
    msg = {"label": label, "score": float(score)}
    text = json.dumps(msg)
    # cria uma tarefa de envio por cliente
    tasks = [asyncio.create_task(safe_send(c, text)) for c in list(clients)]
    # aguarda todas com tolerância a exceções
    results = await asyncio.gather(*tasks, return_exceptions=True)
    # opcional: log de quantos receberam com sucesso
    success_count = sum(1 for r in results if r is True)
    #print(f"Broadcast enviado: {success_count}/{len(tasks)}")

def predict_from_landmark(landmark):
    x = np.array(landmark).reshape(1, -1).astype(np.float32)
    out = model.predict(x)
    idx = int(np.argmax(out, axis=1)[0])
    score = float(out[0, idx])
    label = le.inverse_transform([idx])[0]
    return label, score

# parâmetros de estabilidade
THRESHOLD = 0.7        # só considera predições com confiança >= 0.7
STABLE_FRAMES = 3      # quantos frames consecutivos o mesmo label precisa aparecer para ser considerado válido
COOLDOWN_SECS = 1.0    # tempo mínimo entre envios do mesmo label (segundos)

async def capture_loop():
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
    print("Iniciando captura...")

    import time
    # estado para estabilidade
    candidate_label = None
    candidate_count = 0
    last_sent_label = None
    last_sent_time = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                await asyncio.sleep(0.1)
                continue
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(img_rgb)
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0]
                arr = []
                for p in lm.landmark:
                    arr.extend([p.x, p.y, p.z])
                label, score = predict_from_landmark(arr)

                if score >= THRESHOLD:
 
                    if candidate_label == label:
                        candidate_count += 1
                    else:
                        candidate_label = label
                        candidate_count = 1


                    if candidate_count >= STABLE_FRAMES:
                        now = time.time()
 
                        if (label != last_sent_label) and (now - last_sent_time >= COOLDOWN_SECS):
                            print(f"[INFER -> SEND] {label} ({score:.2f}) stable={candidate_count}")
                            await broadcast(label, score)
                            last_sent_label = label
                            last_sent_time = now
                       
                else:
                    candidate_label = None
                    candidate_count = 0

            else:
                candidate_label = None
                candidate_count = 0

            await asyncio.sleep(0.02)

    except asyncio.CancelledError:
        pass
    finally:
        cap.release()
        hands.close()

async def main():
    server = await websockets.serve(ws_handler, "0.0.0.0", WS_PORT)
    print("WebSocket server rodando na porta", WS_PORT)
    try:
        await capture_loop()
    finally:
        server.close()
        await server.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())
