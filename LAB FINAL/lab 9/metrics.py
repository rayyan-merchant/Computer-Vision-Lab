# FPS

import time

start = time.perf_counter()

results = model(frame, verbose=False)

end = time.perf_counter()

elapsed = end - start

fps = 1 / elapsed

print("FPS:", fps)
print("Time (ms):", elapsed * 1000)



# model size
import os

size_mb = os.path.getsize(
    "yolov8n.pt"
) / (1024 ** 2)

print("Size (MiB):", size_mb)


# params
params = sum(
    p.numel() for p in model.parameters()
)

print("Parameters:", params)


