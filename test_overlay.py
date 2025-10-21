print("Script started")
import sys
print("Imports starting...")

import numpy as np
print("numpy ok")

import matplotlib
matplotlib.use('Agg')
print("matplotlib backend set")

import matplotlib.pyplot as plt
print("pyplot ok")

import matplotlib.image as mpimg
print("image module ok")

import pandas as pd
print("pandas ok")

print("All imports successful!")

try:
    # Try to load image
    print("Loading image...")
    img = mpimg.imread('IMG_3823.jpg')
    print(f"Image loaded: {img.shape}, dtype: {img.dtype}")
    
    # Try to load CSV
    print("Loading CSV...")
    df = pd.read_csv('Lab 3 Volt Data - Sheet1.csv', header=None)
    print(f"CSV loaded: {df.shape}")
    
    # Try to create a simple plot
    print("Creating test plot...")
    fig, ax = plt.subplots()
    ax.imshow(img)
    plt.savefig('test_image_load.png', dpi=100)
    print("Test plot saved!")
    plt.close()
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()

print("Script completed")

