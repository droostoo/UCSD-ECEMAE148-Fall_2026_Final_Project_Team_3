import depthai as dai
import time
from depthai_nodes.node import ParsingNeuralNetwork

print("=================================")
print("UCSD TEAM 3 - ONBOARD TERRAIN AI")
print("=================================")
print("DepthAI:", dai.__version__)

model = dai.NNModelDescription(
    "luxonis/pp-liteseg:1024x512"
)

with dai.Pipeline() as pipeline:

    print("Initializing OAK-D Lite...")

    camera = pipeline.create(
        dai.node.Camera
    ).build()

    print("Downloading and loading PP-LiteSeg...")

    nn = pipeline.create(
        ParsingNeuralNetwork
    ).build(camera, model)

    queue = nn.out.createOutputQueue(
        maxSize=1,
        blocking=False
    )

    print("Starting onboard inference...")

    pipeline.start()

    count = 0
    total = 0
    start = time.monotonic()

    print("Waiting for first segmentation mask...")

    while pipeline.isRunning():

        result = queue.get()

        total += 1
        count += 1

        if total == 1:
            print("FIRST SEGMENTATION RECEIVED!")
            print("Output type:", type(result))
            print("Available methods:", dir(result))
            start = time.monotonic()
            count = 0

        elapsed = time.monotonic() - start

        if elapsed >= 2.0:

            fps = count / elapsed

            print(
                f"AI ACTIVE | FPS: {fps:.2f} | "
                f"Total masks: {total}"
            )

            count = 0
            start = time.monotonic()
