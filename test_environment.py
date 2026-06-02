import os
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'

print("Testing environment...")
print("-" * 50)

try:
    import numpy as np
    print(f"✅ NumPy: {np.__version__}")
    if np.__version__.startswith('2.'):
        print("❌ ERROR: NumPy 2.x detected! Must be 1.x")
except Exception as e:
    print(f"❌ NumPy: {e}")

try:
    import google.protobuf
    print(f"✅ Protobuf: {google.protobuf.__version__}")
except Exception as e:
    print(f"❌ Protobuf: {e}")

try:
    import tensorflow as tf
    print(f"✅ TensorFlow: {tf.__version__}")
except Exception as e:
    print(f"❌ TensorFlow: {e}")

try:
    import mediapipe as mp
    print(f"✅ MediaPipe: {mp.__version__}")
except Exception as e:
    print(f"❌ MediaPipe: {e}")

try:
    import cv2
    print(f"✅ OpenCV: {cv2.__version__}")
except Exception as e:
    print(f"❌ OpenCV: {e}")

print("-" * 50)