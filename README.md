# Libras Realtime (Raspberry Pi + Webcam)

Objetivo: este repositório contém um protótipo que reconhece sinais de Libras em tempo real a partir de uma webcam USB conectada a um Raspberry Pi e envia as traduções por WebSocket para uma página web.

Este README descreve passo a passo como configurar um Raspberry Pi para reproduzir o projeto (instalação, deploy do modelo TFLite, dependências, execução e soluções para problemas comuns).

# 📌 Visão Geral

Este projeto captura gestos de Libras via webcam, extrai landmarks das mãos usando **MediaPipe**, classifica usando um **modelo TFLite** e envia o sinal reconhecido por **WebSocket** para um cliente web.

Você pode treinar um modelo no notebook/PC e depois rodar a inferência no Raspberry Pi.

---

# 🧰 Requisitos

### Hardware

- Raspberry Pi 3 / 4 / 400 (PI 4 recomendado)
- Webcam USB compatível (v4l2)
- Cartão SD 16GB+
- Acesso à rede (Wi-Fi ou Ethernet)

### Software

- Raspberry Pi OS atualizado
- Python 3.9+
- Navegador web (PC / celular)

---

# 📁 Estrutura do Repositório
```
libras-realtime/
├── capture/                     # Scripts para coleta e extração de dados
│   ├── extract_landmarks_from_video.py   # Extrai landmarks de arquivos de vídeo
│   └── live_capture_label.py             # Captura landmarks ao vivo pela webcam
│
├── train/                       # Treinamento do modelo
│   └── train_from_landmarks.py           # Treina rede neural com landmarks
│
├── server/                      # Inferência em tempo real + WebSocket
│   └── infer_pi.py                         # Roda no Raspberry Pi (TFLite)
│   └── websocket_server.py                         # Roda no Raspberry Pi (TFLite)
│
├── web/                         # Cliente web que recebe os sinais via WebSocket
│   ├── index.html                          # Interface do usuário
│
├── models/                      # Modelos de IA
│   ├── classifier.h5                         # Modelo treinado (PC)
│   ├── classifier.tflite                     # Modelo otimizado para o Pi
│   └── label_encoder.pkl                     # Codificador das classes
│
├── data/                        # Dados usados no treino
│   ├── raw_videos/                           # Vídeos originais (IGNORADO NO GIT)
│   └── landmarks/                            # Landmarks extraídos .npz (IGNORADO NO GIT)
│
├── requirements.txt             # Dependências Python
├── README.md                    # Documentação do projeto
└── .gitignore                   # Ignora arquivos pesados (opcional)
```

# Criar a pasta venv (recomendo fazer pelo cmd)
```
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
# Instalar dependências
```
pip install -r requirements.txt
```
# Rodar o extract_landmarks_from_video.py para cada vídeo
```
Ex: python capture/extract_landmarks_from_video.py data/raw_videos/oi.mp4 oi
```
# Rodar o treino
```
python train/train_from_landmarks.py
```
# Rodar o server e acessa o index.html
```
python server/infer_pi.py
```
