#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd
import matplotlib.patches as patches
import sys

def log(msg):
    """Print with immediate flush"""
    print(msg)
    sys.stdout.flush()

log("="*60)
log("ELECTRIC FIELD OVERLAY SCRIPT")
log("="*60)

try:
    log("\n[1/6] Loading CSV data...")
    df = pd.read_csv('Lab 3 Volt Data - Sheet1.csv', header=None)
    voltage_data = df.iloc[:-1, 1:].values.astype(float)
    voltage_data = np.flipud(voltage_data)
    log(f"      Data grid: {voltage_data.shape} (voltage range: {voltage_data.min():.1f}-{voltage_data.max():.1f} V)")
    
    log("\n[2/6] Calculating electric field...")
    x = np.arange(0, 21)
    y = np.arange(0, 21)
    X, Y = np.meshgrid(x, y)
    
    dV_dy, dV_dx = np.gradient(voltage_data)
    Ex = -dV_dx
    Ey = -dV_dy
    speed = np.sqrt(Ex**2 + Ey**2)
    log(f"      Max field strength: {speed.max():.2f} V/cm")
    
    log("\n[3/6] Loading lab setup image...")
    img_array = mpimg.imread('IMG_3823.jpg')
    img_height, img_width = img_array.shape[0], img_array.shape[1]
    log(f"      Image size: {img_width} x {img_height} pixels")
    
    # Calculate grid boundaries based on image analysis
    # The physical grid paper occupies a portion of the image
    # Refined estimates based on 5712x4284 image:
    grid_left_px = 100
    grid_right_px = 900
    grid_bottom_px = 700
    grid_top_px = 3700
    
    # Create meshgrid in pixel coordinates
    X_pixel = grid_left_px + (X / 20.0) * (grid_right_px - grid_left_px)
    Y_pixel = grid_bottom_px + (Y / 20.0) * (grid_top_px - grid_bottom_px)
    
    log("\n[4/6] Creating cyan/yellow overlay visualization...")
    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111)
    
    # Display the original image
    ax.imshow(img_array, aspect='auto', extent=[0, img_width, 0, img_height], origin='lower')
    
    # Plot equipotential lines (cyan)
    contour = ax.contour(X_pixel, Y_pixel, voltage_data, levels=15, 
                         colors='cyan', linewidths=4, alpha=0.85)
    ax.clabel(contour, inline=True, fontsize=11, fmt='%.1f V', 
              colors='white')
    
    # Plot electric field streamlines (yellow)
    streamplot = ax.streamplot(X_pixel, Y_pixel, Ex, Ey, 
                                 color='yellow', density=1.5, 
                                 linewidth=3, arrowsize=2.5, 
                                 arrowstyle='->', alpha=0.75)
    
    # Draw grid boundary
    rect = patches.Rectangle((grid_left_px, grid_bottom_px), 
                             grid_right_px - grid_left_px,
                             grid_top_px - grid_bottom_px,
                             linewidth=4, edgecolor='red', 
                             facecolor='none', linestyle='--', alpha=0.6)
    ax.add_patch(rect)
    
    # Labels and title
    ax.set_xlabel('Image X (pixels)', fontsize=14, fontweight='bold', color='white')
    ax.set_ylabel('Image Y (pixels)', fontsize=14, fontweight='bold', color='white')
    ax.set_title('Equipotential Lines (Cyan) and Field Lines (Yellow) Overlaid on Physical Setup', 
                 fontsize=16, fontweight='bold', color='white', pad=20)
    
    # Info box
    textstr = f'''Grid: 20x20 cm
Voltage: 0-{voltage_data.max():.1f} V
Cyan: Equipotentials
Yellow: E-field lines
Red box: Grid boundary'''
    props = dict(boxstyle='round', facecolor='black', alpha=0.75, 
                edgecolor='white', linewidth=3)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props, color='white', fontweight='bold')
    
    ax.set_xlim(0, img_width)
    ax.set_ylim(0, img_height)
    
    plt.tight_layout()
    plt.savefig('overlay_visualization.png', dpi=300, bbox_inches='tight', facecolor='black')
    log("      [OK] Saved: overlay_visualization.png")
    plt.close()
    
    log("\n[5/6] Creating color-mapped overlay visualization...")
    fig2 = plt.figure(figsize=(16, 12))
    ax2 = fig2.add_subplot(111)
    
    # Dim the background image
    img_dimmed = (img_array * 0.5).astype(np.uint8)
    ax2.imshow(img_dimmed, aspect='auto', extent=[0, img_width, 0, img_height], origin='lower')
    
    # Filled contours for voltage
    contourf = ax2.contourf(X_pixel, Y_pixel, voltage_data, levels=25, 
                            cmap='plasma', alpha=0.5)
    
    # Equipotential lines (white)
    contour2 = ax2.contour(X_pixel, Y_pixel, voltage_data, levels=12, 
                           colors='white', linewidths=3, alpha=0.95)
    ax2.clabel(contour2, inline=True, fontsize=10, fmt='%.1f V',
              colors='cyan')
    
    # Field lines (lime green)
    streamplot2 = ax2.streamplot(X_pixel, Y_pixel, Ex, Ey,
                                  color='lime', density=1.2,
                                  linewidth=2.5, arrowsize=2,
                                  arrowstyle='->', alpha=0.85)
    
    # Colorbar
    cbar = plt.colorbar(contourf, ax=ax2, fraction=0.04, pad=0.02)
    cbar.set_label('Voltage (V)', fontsize=13, fontweight='bold', color='white')
    cbar.ax.tick_params(colors='white', labelsize=11)
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white', weight='bold')
    
    ax2.set_xlabel('Image X (pixels)', fontsize=14, fontweight='bold', color='white')
    ax2.set_ylabel('Image Y (pixels)', fontsize=14, fontweight='bold', color='white')
    ax2.set_title('Electric Field with Voltage Color Map Overlay', 
                  fontsize=16, fontweight='bold', color='white', pad=20)
    
    textstr2 = '''White: Equipotentials
Lime: E-field
Color: Voltage'''
    props2 = dict(boxstyle='round', facecolor='black', alpha=0.8, 
                  edgecolor='lime', linewidth=3)
    ax2.text(0.02, 0.98, textstr2, transform=ax2.transAxes, fontsize=12,
             verticalalignment='top', bbox=props2, color='white', fontweight='bold')
    
    ax2.set_xlim(0, img_width)
    ax2.set_ylim(0, img_height)
    
    plt.tight_layout()
    plt.savefig('overlay_visualization_v2.png', dpi=300, bbox_inches='tight', facecolor='black')
    log("      [OK] Saved: overlay_visualization_v2.png")
    plt.close()
    
    log("\n[6/6] Creating high-contrast overlay...")
    fig3 = plt.figure(figsize=(16, 12))
    ax3 = fig3.add_subplot(111)
    
    # Very dim background
    img_vdim = (img_array * 0.3).astype(np.uint8)
    ax3.imshow(img_vdim, aspect='auto', extent=[0, img_width, 0, img_height], origin='lower')
    
    # Plot only the field lines and equipotentials with high contrast
    contour3 = ax3.contour(X_pixel, Y_pixel, voltage_data, levels=20, 
                           colors='deepskyblue', linewidths=3.5, alpha=0.95)
    ax3.clabel(contour3, inline=True, fontsize=10, fmt='%.1f V',
              colors='yellow',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
    
    streamplot3 = ax3.streamplot(X_pixel, Y_pixel, Ex, Ey,
                                  color='red', density=1.4,
                                  linewidth=3, arrowsize=2.5,
                                  arrowstyle='->', alpha=0.9)
    
    ax3.set_xlabel('Image X (pixels)', fontsize=14, fontweight='bold', color='white')
    ax3.set_ylabel('Image Y (pixels)', fontsize=14, fontweight='bold', color='white')
    ax3.set_title('High Contrast: Equipotentials (Blue) and E-Field (Red)', 
                  fontsize=16, fontweight='bold', color='white', pad=20)
    
    ax3.set_xlim(0, img_width)
    ax3.set_ylim(0, img_height)
    
    plt.tight_layout()
    plt.savefig('overlay_visualization_v3.png', dpi=300, bbox_inches='tight', facecolor='black')
    log("      [OK] Saved: overlay_visualization_v3.png")
    plt.close()
    
    log("\n" + "="*60)
    log("SUCCESS! All overlays created.")
    log("="*60)
    log("\nGenerated files:")
    log("  1. overlay_visualization.png - Cyan equipotentials + yellow field")
    log("  2. overlay_visualization_v2.png - Color-mapped voltage overlay")
    log("  3. overlay_visualization_v3.png - High-contrast blue/red overlay")
    log("\nNote: Grid alignment can be adjusted by modifying these values:")
    log(f"      grid_left_px={grid_left_px}, grid_right_px={grid_right_px}")
    log(f"      grid_bottom_px={grid_bottom_px}, grid_top_px={grid_top_px}")
    log("="*60)
    
except Exception as e:
    log(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

