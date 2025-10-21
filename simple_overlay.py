import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd

print("START")

# Load data
df = pd.read_csv('Lab 3 Volt Data - Sheet1.csv', header=None)
voltage_data = df.iloc[:-1, 1:].values.astype(float)
voltage_data = np.flipud(voltage_data)

# Calculate field
x = np.arange(0, 21)
y = np.arange(0, 21)
X, Y = np.meshgrid(x, y)
dV_dy, dV_dx = np.gradient(voltage_data)
Ex = -dV_dx
Ey = -dV_dy

# Load image
img = mpimg.imread('IMG_3823.jpg')
h, w = img.shape[0], img.shape[1]

# Grid mapping to pixels
left, right, bottom, top = 100, 900, 700, 3700
X_px = left + (X / 20.0) * (right - left)
Y_px = bottom + (Y / 20.0) * (top - bottom)

# Create figure
fig, ax = plt.subplots(figsize=(14, 10))
ax.imshow(img, extent=[0, w, 0, h], origin='lower')

# Add equipotentials (cyan)
cnt = ax.contour(X_px, Y_px, voltage_data, levels=15, colors='cyan', linewidths=3)
ax.clabel(cnt, fmt='%.1f V', fontsize=9, colors='white')

# Add field lines (yellow)
ax.streamplot(X_px, Y_px, Ex, Ey, color='yellow', linewidth=2, density=1.5)

ax.set_title('Overlay Visualization', color='white', fontsize=14)
ax.set_xlim(0, w)
ax.set_ylim(0, h)

plt.savefig('simple_overlay.png', dpi=200, bbox_inches='tight', facecolor='black')
print("DONE - saved simple_overlay.png")
plt.close()

