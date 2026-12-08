import depthai as dai
import numpy as np
import time

from depthai_nodes.node import ParsingNeuralNetwork

print("====================================")
print("UCSD TEAM 3 - RGBD + TERRAIN AI")
print("====================================")

model = dai.NNModelDescription(
    "luxonis/pp-liteseg:1024x512"
)

with dai.Pipeline() as pipeline:

    print("Initializing RGB camera...")

    rgb = pipeline.create(
        dai.node.Camera
    ).build(dai.CameraBoardSocket.CAM_A)

    print("Initializing stereo cameras...")

    left = pipeline.create(
        dai.node.Camera
    ).build(dai.CameraBoardSocket.CAM_B)

    right = pipeline.create(
        dai.node.Camera
    ).build(dai.CameraBoardSocket.CAM_C)

    stereo = pipeline.create(dai.node.StereoDepth)

    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setExtendedDisparity(False)

    left.requestOutput(
        (640,400),
        type=dai.ImgFrame.Type.GRAY8,
        fps=10
    ).link(stereo.left)

    right.requestOutput(
        (640,400),
        type=dai.ImgFrame.Type.GRAY8,
        fps=10
    ).link(stereo.right)

    print("Loading terrain neural network...")

    nn = pipeline.create(
        ParsingNeuralNetwork
    ).build(rgb, model)

    ai_queue = nn.out.createOutputQueue(
        maxSize=1,
        blocking=False
    )

    depth_queue = stereo.depth.createOutputQueue(
        maxSize=1,
        blocking=False
    )

    print("Starting combined pipeline...")

    pipeline.start()

    print("PIPELINE ACTIVE")

    start = time.monotonic()
    ai_count = 0
    depth_count = 0
    distance = None
    coverage = 0.0

    while pipeline.isRunning():

        ai_msg = ai_queue.tryGet()
        depth_msg = depth_queue.tryGet()

        if ai_msg is not None:
            ai_count += 1

        if depth_msg is not None:

            depth_count += 1

            depth = depth_msg.getFrame()

            h, w = depth.shape

            roi = depth[
                h//2-25:h//2+25,
                w//2-25:w//2+25
            ]

            valid = roi[(roi > 0) & (roi < 10000)]

            coverage = 100 * valid.size / roi.size

            if valid.size > 25:
                distance = np.median(valid) / 1000.0
            else:
                distance = None

        elapsed = time.monotonic() - start

        if elapsed >= 2.0:

            ai_fps = ai_count / elapsed
            depth_fps = depth_count / elapsed

            dist_text = (
                f"{distance:.2f} m"
                if distance is not None and depth_count
                else "N/A"
            )

            print(
                f"AI: {ai_fps:.2f} FPS | "
                f"DEPTH: {depth_fps:.2f} FPS | "
                f"CENTER: {dist_text} | "
                f"VALID: {coverage:.1f}%"
            )

            ai_count = 0
            depth_count = 0
            start = time.monotonic()

        time.sleep(0.002)
