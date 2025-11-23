import asyncio, websockets, json
from collections import deque

clients = set()

async def handler(ws, path):
    print("Cliente conectado")
    clients.add(ws)
    try:
        async for msg in ws:
            pass
    except Exception as e:
        print("Erro ws:", e)
    finally:
        clients.remove(ws)
        print("Cliente desconectado")

async def broadcaster():
    while True:
        await asyncio.sleep(1)

async def send_to_all(msg):
    if not clients:
        return
    await asyncio.wait([c.send(msg) for c in clients])

GLOBAL = {"send": None}

def start_server(host="0.0.0.0", port=8765):
    loop = asyncio.get_event_loop()
    start = websockets.serve(handler, host, port)
    loop.run_until_complete(start)
    print(f"WebSocket server listening ws://{host}:{port}")
    loop.run_forever()

if __name__ == "__main__":
    start_server()
