import depthai as dai
import numpy as np
import cv2
import time
import threading

from flask import Flask, Response
from depthai_nodes.node import ParsingNeuralNetwork

app = Flask(__name__)

frames = {}
lock = threading.Lock()

# Cityscapes colors in RGB
colors = np.array([
    [128,64,128],
    [244,35,232],
    [70,70,70],
    [102,102,156],
    [190,153,153],
    [153,153,153],
    [250,170,30],
    [220,220,0],
    [0,200,0],
    [160,100,40],
    [70,130,180],
    [220,20,60],
    [255,0,0],
    [0,0,142],
    [0,0,70],
    [0,60,100],
    [0,80,100],
    [0,0,230],
    [119,11,32]
], dtype=np.uint8)

def generate(mode):
    previous = None

    while True:
        with lock:
            frame = frames.get(mode)

        if frame is not None and frame is not previous:
            previous = frame

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n'
                + frame + b'\r\n'
            )

        time.sleep(0.03)

@app.route('/')
def index():
    return """
    <html>
    <head>
    <title>UCSD Team 3 | Terrain Vision</title>
    <style>
    body {
        background:#0b1117;
        color:#edf3f8;
        font-family:Arial;
        text-align:center;
        margin:30px;
    }
    h1 {
        color:#f5c542;
        letter-spacing:3px;
    }
    button {
        background:#20354a;
        color:white;
        padding:14px 24px;
        border:1px solid #456078;
        border-radius:8px;
        margin:5px;
        cursor:pointer;
        font-size:15px;
    }
    button:hover {
        background:#35628b;
    }
    img {
        width:96%;
        max-width:1250px;
        border-radius:12px;
        margin-top:20px;
        border:1px solid #405065;
    }
    </style>
    </head>
    <body>

    <h1>UCSD TEAM 3</h1>
    <h2>AUTONOMOUS EMERGENCY RESPONSE ROBOT</h2>
    <p>OAK-D LITE | MYRIAD X | PP-LITESEG</p>

    <button onclick="change('rgb')">Original RGB</button>
    <button onclick="change('seg')">Segmentation</button>
    <button onclick="change('overlay')">AI Overlay</button>
    <button onclick="change('terrain')">Traversability</button>

    <br>

    <img id="video" src="/stream/overlay">

    <p>
    <span style="color:lime">Road</span> |
    <span style="color:#90ee90">Sidewalk</span> |
    <span style="color:yellow">Terrain</span> |
    <span style="color:orange">Vegetation</span> |
    <span style="color:red">Obstacle candidate</span> |
    <span style="color:gray">Unknown</span>
    </p>

    <script>
    function change(mode) {
        document.getElementById("video").src =
            "/stream/" + mode;
    }
    </script>

    </body>
    </html>
    """

@app.route('/stream/<mode>')
def stream(mode):
    return Response(
        generate(mode),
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

print("Initializing terrain dashboard...")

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

    mask_queue = nn.out.createOutputQueue(
        maxSize=4,
        blocking=False
    )

    rgb_queue = nn.passthrough.createOutputQueue(
        maxSize=4,
        blocking=False
    )

    pipeline.start()

    print("ONBOARD AI INITIALIZED")
    print("Waiting for synchronized frames...")

    start = time.monotonic()
    count = 0
    fps = 0.0

    rgb_buffer = {}
    mask_buffer = {}
    last_report = time.monotonic()

    while pipeline.isRunning():

        rgb_msg = rgb_queue.tryGet()
        mask_msg = mask_queue.tryGet()

        if rgb_msg is not None:
            rgb_buffer[rgb_msg.getSequenceNum()] = rgb_msg

        if mask_msg is not None:
            mask_buffer[mask_msg.getSequenceNum()] = mask_msg

        common = rgb_buffer.keys() & mask_buffer.keys()

        if not common:
            for buf in (rgb_buffer, mask_buffer):
                while len(buf) > 8:
                    del buf[min(buf)]

            if time.monotonic() - last_report > 5:
                print("Waiting for matching frame IDs")
                print("RGB:", list(rgb_buffer))
                print("Mask:", list(mask_buffer))
                last_report = time.monotonic()

            time.sleep(0.003)
            continue

        seq = max(common)

        rgb = rgb_buffer[seq].getCvFrame()
        mask = np.asarray(
            mask_buffer[seq].getCvMask()
        ).squeeze()

        for buf in (rgb_buffer, mask_buffer):
            for key in list(buf):
                if key <= seq:
                    del buf[key]

        if mask.ndim != 2:
            print("Unexpected mask shape:", mask.shape)
            continue

        h, w = rgb.shape[:2]

        if mask.shape != (h, w):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (w,h),
                interpolation=cv2.INTER_NEAREST
            )

        seg = np.zeros((h,w,3), dtype=np.uint8)

        valid = (mask >= 0) & (mask < len(colors))

        seg[valid] = colors[mask[valid].astype(int)]

        seg = cv2.cvtColor(seg, cv2.COLOR_RGB2BGR)

        overlay = cv2.addWeighted(
            rgb, 0.60,
            seg, 0.40,
            0
        )

        # Preliminary traversability colors in BGR
        terrain = np.full(
            (h,w,3), 100, dtype=np.uint8
        )

        terrain[mask == 0] = [0,200,0]
        terrain[mask == 1] = [144,238,144]
        terrain[mask == 9] = [0,255,255]
        terrain[mask == 8] = [0,140,255]

        obstacles = [2,3,4,5,6,7,11,12,13,14,15,16,17,18]

        terrain[np.isin(mask, obstacles)] = [0,0,220]

        terrain = cv2.addWeighted(
            rgb, 0.35,
            terrain, 0.65,
            0
        )

        count += 1
        elapsed = time.monotonic() - start

        if elapsed >= 2:
            fps = count / elapsed

            print(
                f"SYNC OK | FPS: {fps:.2f} | "
                f"Frame: {seq} | Resolution: {w}x{h}"
            )

            start = time.monotonic()
            last_report = start
            count = 0

        outputs = {
            "rgb": rgb.copy(),
            "seg": seg,
            "overlay": overlay,
            "terrain": terrain
        }

        encoded_frames = {}

        for name, image in outputs.items():

            cv2.putText(
                image,
                f"{name.upper()} | {fps:.2f} FPS",
                (15,35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255,255,255),
                2
            )

            success, encoded = cv2.imencode(
                '.jpg',
                image,
                [cv2.IMWRITE_JPEG_QUALITY,85]
            )

            if success:
                encoded_frames[name] = encoded.tobytes()

        with lock:
            frames.update(encoded_frames)
