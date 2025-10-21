import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd
import matplotlib.patches as patches
import sys

try:
    print("Loading data and image...")
    
    # Read the CSV data
    df = pd.read_csv('Lab 3 Volt Data - Sheet1.csv', header=None)
    
    # Extract the data
    voltage_data = df.iloc[:-1, 1:].values.astype(float)
    voltage_data = np.flipud(voltage_data)
    
    # Create coordinate grids
    x = np.arange(0, 21)
    y = np.arange(0, 21)
    X, Y = np.meshgrid(x, y)
    
    # Calculate electric field
    dV_dy, dV_dx = np.gradient(voltage_data)
    Ex = -dV_dx
    Ey = -dV_dy
    speed = np.sqrt(Ex**2 + Ey**2)
    
    # Load the lab setup image using matplotlib
    img_array = mpimg.imread('IMG_3823.jpg')
    
    print(f"Image size: {img_array.shape}")
    print(f"Grid data size: {voltage_data.shape}")
    
    # Analyze the image to find the grid boundaries
    img_height = img_array.shape[0]
    img_width = img_array.shape[1]
    
    # Map our data grid (0-20 cm) to pixel coordinates of the physical grid
    # These values are estimates and can be adjusted for better alignment
    grid_left_px = 80      # Left edge of grid in image pixels
    grid_right_px = 920    # Right edge of grid in image pixels  
    grid_bottom_px = 150   # Bottom edge of grid in image pixels
    grid_top_px = 980      # Top edge of grid in image pixels
    
    # Create meshgrid in pixel coordinates
    X_pixel = grid_left_px + (X / 20.0) * (grid_right_px - grid_left_px)
    Y_pixel = grid_bottom_px + (Y / 20.0) * (grid_top_px - grid_bottom_px)
    
    # ============ VERSION 1: Cyan/Yellow Overlay ============
    print("Creating cyan/yellow overlay...")
    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
    
    # Display the original image
    ax.imshow(img_array, aspect='auto', extent=[0, img_width, 0, img_height])
    
    # Create overlay axes
    ax2 = ax.inset_axes([0, 0, 1, 1], transform=ax.transData)
    ax2.set_xlim(0, img_width)
    ax2.set_ylim(0, img_height)
    
    # Plot equipotential lines
    contour = ax2.contour(X_pixel, Y_pixel, voltage_data, levels=15, 
                           colors='cyan', linewidths=3, alpha=0.8)
    ax2.clabel(contour, inline=True, fontsize=10, fmt='%.1f V', 
               colors='white', fontweight='bold', inline_spacing=10)
    
    # Plot electric field streamlines
    streamplot = ax2.streamplot(X_pixel, Y_pixel, Ex, Ey, 
                                  color='yellow', density=1.2, 
                                  linewidth=2.5, arrowsize=2, 
                                  arrowstyle='->', alpha=0.7)
    
    ax2.set_xlim(0, img_width)
    ax2.set_ylim(0, img_height)
    ax2.axis('off')
    
    # Add title and labels
    ax.set_xlabel('Image Pixels (X)', fontsize=12, fontweight='bold', color='white')
    ax.set_ylabel('Image Pixels (Y)', fontsize=12, fontweight='bold', color='white')
    ax.set_title('Equipotential Lines (Cyan) and Field Lines (Yellow) Overlaid on Lab Setup', 
                 fontsize=14, fontweight='bold', color='white', pad=20)
    
    # Add information box
    textstr = ('Grid Range: 0-20 cm\n'
               f'Voltage: 0-{voltage_data.max():.1f} V\n'
               'Cyan lines: Equipotentials\n'
               'Yellow lines: Electric Field')
    props = dict(boxstyle='round', facecolor='black', alpha=0.7, edgecolor='white', linewidth=2)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, color='white', fontweight='bold')
    
    # Draw grid boundary rectangle
    rect = patches.Rectangle((grid_left_px, grid_bottom_px), 
                             grid_right_px - grid_left_px,
                             grid_top_px - grid_bottom_px,
                             linewidth=3, edgecolor='red', 
                             facecolor='none', linestyle='--', alpha=0.5)
    ax.add_patch(rect)
    
    plt.tight_layout()
    plt.savefig('overlay_visualization.png', dpi=300, bbox_inches='tight', facecolor='black')
    print("[OK] Saved: overlay_visualization.png")
    plt.close()
    
    # ============ VERSION 2: Color-mapped with reduced brightness ============
    print("Creating color-mapped version...")
    fig2, ax3 = plt.subplots(1, 1, figsize=(14, 12))
    
    # Display image with reduced brightness
    if img_array.dtype == np.uint8:
        img_array_dim = (img_array * 0.6).astype(np.uint8)
    else:
        img_array_dim = img_array * 0.6
    ax3.imshow(img_array_dim, aspect='auto', extent=[0, img_width, 0, img_height])
    
    # Create overlay axes
    ax4 = ax3.inset_axes([0, 0, 1, 1], transform=ax3.transData)
    ax4.set_xlim(0, img_width)
    ax4.set_ylim(0, img_height)
    
    # Plot filled equipotential contours
    contourf = ax4.contourf(X_pixel, Y_pixel, voltage_data, levels=20, 
                             cmap='plasma', alpha=0.4)
    
    # Plot equipotential lines
    contour2 = ax4.contour(X_pixel, Y_pixel, voltage_data, levels=12, 
                            colors='white', linewidths=2.5, alpha=0.9)
    ax4.clabel(contour2, inline=True, fontsize=9, fmt='%.1f V',
               colors='yellow', fontweight='bold')
    
    # Plot field lines
    streamplot2 = ax4.streamplot(X_pixel, Y_pixel, Ex, Ey,
                                   color='lime', density=1.0,
                                   linewidth=2, arrowsize=1.5,
                                   arrowstyle='->', alpha=0.8)
    
    ax4.set_xlim(0, img_width)
    ax4.set_ylim(0, img_height)
    ax4.axis('off')
    
    # Add colorbar
    cbar = plt.colorbar(contourf, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label('Voltage (V)', fontsize=12, fontweight='bold', color='white')
    cbar.ax.tick_params(colors='white', labelsize=10)
    
    ax3.set_xlabel('Image Pixels (X)', fontsize=12, fontweight='bold', color='white')
    ax3.set_ylabel('Image Pixels (Y)', fontsize=12, fontweight='bold', color='white')
    ax3.set_title('Electric Field Visualization with Voltage Color Map', 
                  fontsize=14, fontweight='bold', color='white', pad=20)
    
    # Add annotation
    textstr2 = ('White lines: Equipotentials\n'
                'Lime lines: Electric Field\n'
                'Color: Voltage intensity')
    props2 = dict(boxstyle='round', facecolor='black', alpha=0.8, edgecolor='lime', linewidth=2)
    ax3.text(0.02, 0.98, textstr2, transform=ax3.transAxes, fontsize=11,
             verticalalignment='top', bbox=props2, color='white', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('overlay_visualization_v2.png', dpi=300, bbox_inches='tight', facecolor='black')
    print("[OK] Saved: overlay_visualization_v2.png")
    plt.close()
    
    print("\n" + "="*50)
    print("OVERLAY VISUALIZATIONS COMPLETE!")
    print("="*50)
    print("\nGenerated files:")
    print("  1. overlay_visualization.png - Cyan/yellow overlay")
    print("  2. overlay_visualization_v2.png - Color-mapped version")
    print("\nNote: Grid alignment is approximate. You can adjust the")
    print("grid boundary pixel values in the script for better alignment:")
    print(f"  grid_left_px = {grid_left_px}")
    print(f"  grid_right_px = {grid_right_px}")
    print(f"  grid_bottom_px = {grid_bottom_px}")
    print(f"  grid_top_px = {grid_top_px}")

except Exception as e:
    print(f"\nERROR: {str(e)}", file=sys.stderr)
    import traceback
    traceback.print_exc()
    sys.exit(1)
