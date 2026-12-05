import depthai as dai
import numpy as np
import cv2
import time
import threading

from flask import Flask, Response
from depthai_nodes.node import ParsingNeuralNetwork

app = Flask(__name__)

latest_frame = None
lock = threading.Lock()

# Cityscapes semantic segmentation colors (RGB)
colors = np.array([
    [128,64,128],   # Road
    [244,35,232],   # Sidewalk
    [70,70,70],     # Building
    [102,102,156],  # Wall
    [190,153,153],  # Fence
    [153,153,153],  # Pole
    [250,170,30],   # Traffic light
    [220,220,0],    # Traffic sign
    [0,200,0],      # Vegetation
    [160,100,40],   # Terrain
    [70,130,180],   # Sky
    [220,20,60],    # Person
    [255,0,0],      # Rider
    [0,0,142],      # Car
    [0,0,70],       # Truck
    [0,60,100],     # Bus
    [0,80,100],     # Train
    [0,0,230],      # Motorcycle
    [119,11,32]     # Bicycle
], dtype=np.uint8)

def generate():
    while True:
        with lock:
            frame = latest_frame

        if frame is not None:
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + frame + b'\r\n'
            )

        time.sleep(0.1)

@app.route('/')
def index():
    return """
    <html>
    <body style="background:#101820;color:white;
    font-family:Arial;text-align:center">
    <h1>UCSD TEAM 3</h1>
    <h2>OAK-D | LIVE TERRAIN SEGMENTATION</h2>
    <img src="/stream" style="width:90%;max-width:1200px">
    <p>PP-LiteSeg | Myriad X | 19 Classes</p>
    </body>
    </html>
    """

@app.route('/stream')
def stream():
    return Response(
        generate(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

def webserver():
    app.run(
        host='127.0.0.1',
        port=8080,
        threaded=True,
        use_reloader=False
    )

threading.Thread(
    target=webserver,
    daemon=True
).start()

model = dai.NNModelDescription(
    "luxonis/pp-liteseg:1024x512"
)

with dai.Pipeline() as pipeline:

    camera = pipeline.create(
        dai.node.Camera
    ).build()

    nn = pipeline.create(
        ParsingNeuralNetwork
    ).build(camera, model)

    queue = nn.out.createOutputQueue(
        maxSize=1,
        blocking=False
    )

    pipeline.start()

    print("TERRAIN AI RUNNING")

    start = time.monotonic()
    count = 0
    fps = 0.0

    while pipeline.isRunning():

        result = queue.get()

        mask = np.asarray(result.getCvMask()).squeeze()

        if mask.ndim != 2:
            raise ValueError(f"Unexpected mask shape: {mask.shape}")

        image = np.zeros((*mask.shape,3),dtype=np.uint8)

        valid = (mask >= 0) & (mask < len(colors))

        image[valid] = colors[mask[valid].astype(int)]

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        count += 1
        elapsed = time.monotonic() - start

        if elapsed >= 2:
            fps = count / elapsed
            print(f"AI ACTIVE | FPS: {fps:.2f}")
            count = 0
            start = time.monotonic()

        cv2.putText(
            image,
            f"OAK-D AI | {fps:.2f} FPS",
            (15,35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255,255,255),
            2
        )

        success, encoded = cv2.imencode(
            '.jpg',
            image,
            [cv2.IMWRITE_JPEG_QUALITY,85]
        )

        if success:
            with lock:
                latest_frame = encoded.tobytes()
