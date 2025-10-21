import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd
import sys

try:
    print("Loading data...")
    # Read the CSV data
    df = pd.read_csv('Lab 3 Volt Data - Sheet1.csv', header=None)
    
    # Extract the data - skip the last row (which contains x coordinates) and first column (y coordinates)
    voltage_data = df.iloc[:-1, 1:].values.astype(float)
    
    # The data is arranged with y=20 at top (row 0) to y=0 at bottom (row 20)
    # So we need to flip it vertically to match standard coordinates
    voltage_data = np.flipud(voltage_data)
    
    # Create coordinate grids (21x21 grid from 0 to 20)
    x = np.arange(0, 21)
    y = np.arange(0, 21)
    X, Y = np.meshgrid(x, y)
    
    # Calculate the electric field components (E = -∇V)
    # Using numpy gradient (returns derivatives in y, x order)
    dV_dy, dV_dx = np.gradient(voltage_data)
    Ex = -dV_dx  # Electric field in x direction
    Ey = -dV_dy  # Electric field in y direction
    speed = np.sqrt(Ex**2 + Ey**2)
    
    print(f"Grid size: {voltage_data.shape}")
    print(f"Voltage range: {voltage_data.min():.2f} V to {voltage_data.max():.2f} V")
    
    # ============ Plot 1: Equipotential Lines ============
    print("\nCreating equipotential plot...")
    fig1 = plt.figure(figsize=(10, 9))
    ax1 = fig1.add_subplot(111)
    
    # Add background color map
    contourf = ax1.contourf(X, Y, voltage_data, levels=50, cmap='viridis', alpha=0.6)
    
    # Plot equipotential contour lines
    contour = ax1.contour(X, Y, voltage_data, levels=20, colors='white', linewidths=2)
    ax1.clabel(contour, inline=True, fontsize=10, fmt='%.1f V', colors='white')
    
    ax1.set_xlabel('X Position (cm)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Y Position (cm)', fontsize=14, fontweight='bold')
    ax1.set_title('Equipotential Lines from Lab Measurements', fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.3, color='white', linestyle='--')
    ax1.set_aspect('equal')
    
    # Add a colorbar
    cbar1 = plt.colorbar(contourf, ax=ax1)
    cbar1.set_label('Voltage (V)', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('equipotential_lines.png', dpi=300, bbox_inches='tight')
    print("[OK] Saved: equipotential_lines.png")
    plt.close()
    
    # ============ Plot 2: Electric Field Lines ============
    print("Creating field lines plot...")
    fig2 = plt.figure(figsize=(10, 9))
    ax2 = fig2.add_subplot(111)
    
    # Plot equipotential lines in background (lighter)
    ax2.contour(X, Y, voltage_data, levels=20, colors='lightblue', linewidths=1, alpha=0.6)
    
    # Plot electric field streamlines
    streamplot = ax2.streamplot(X, Y, Ex, Ey, color=speed, cmap='plasma', 
                                 density=1.8, linewidth=2, arrowsize=2, arrowstyle='->')
    
    ax2.set_xlabel('X Position (cm)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Y Position (cm)', fontsize=14, fontweight='bold')
    ax2.set_title('Electric Field Lines (Perpendicular to Equipotentials)', 
                  fontsize=16, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    ax2.set_facecolor('#f0f0f0')
    
    # Add a colorbar for field strength
    cbar2 = plt.colorbar(streamplot.lines, ax=ax2)
    cbar2.set_label('Electric Field Strength |E| (V/cm)', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('field_lines.png', dpi=300, bbox_inches='tight')
    print("[OK] Saved: field_lines.png")
    plt.close()
    
    # ============ Plot 3: Combined View ============
    print("Creating combined plot...")
    fig3 = plt.figure(figsize=(12, 10))
    ax3 = fig3.add_subplot(111)
    
    # Plot voltage as background
    contourf2 = ax3.contourf(X, Y, voltage_data, levels=50, cmap='viridis', alpha=0.5)
    
    # Plot equipotential lines (blue)
    contour2 = ax3.contour(X, Y, voltage_data, levels=15, colors='blue', linewidths=2.5)
    ax3.clabel(contour2, inline=True, fontsize=10, fmt='%.1f V')
    
    # Plot electric field lines (red) - perpendicular to equipotentials
    streamplot2 = ax3.streamplot(X, Y, Ex, Ey, color='red', 
                                  density=1.5, linewidth=2, arrowsize=2, arrowstyle='->')
    
    ax3.set_xlabel('X Position (cm)', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Y Position (cm)', fontsize=14, fontweight='bold')
    ax3.set_title('Equipotential Lines (blue) and Electric Field Lines (red)', 
                  fontsize=16, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.set_aspect('equal')
    
    # Add colorbar
    cbar3 = plt.colorbar(contourf2, ax=ax3)
    cbar3.set_label('Voltage (V)', fontsize=13, fontweight='bold')
    
    # Add text annotation explaining the relationship
    textstr = 'Note: Electric field lines are perpendicular\nto equipotential lines'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    ax3.text(0.02, 0.98, textstr, transform=ax3.transAxes, fontsize=11,
             verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    plt.savefig('combined_field_visualization.png', dpi=300, bbox_inches='tight')
    print("[OK] Saved: combined_field_visualization.png")
    plt.close()
    
    # ============ Plot 4: Field Vectors (Quiver Plot) ============
    print("Creating vector field plot...")
    fig4 = plt.figure(figsize=(10, 9))
    ax4 = fig4.add_subplot(111)
    
    # Downsample for clearer vector visualization
    skip = 1
    contourf3 = ax4.contourf(X, Y, voltage_data, levels=50, cmap='viridis', alpha=0.5)
    contour3 = ax4.contour(X, Y, voltage_data, levels=15, colors='white', linewidths=1.5, alpha=0.7)
    
    # Plot electric field vectors
    quiver = ax4.quiver(X[::skip, ::skip], Y[::skip, ::skip], 
                         Ex[::skip, ::skip], Ey[::skip, ::skip],
                         speed[::skip, ::skip], cmap='hot', 
                         scale=40, width=0.004, alpha=0.8)
    
    ax4.set_xlabel('X Position (cm)', fontsize=14, fontweight='bold')
    ax4.set_ylabel('Y Position (cm)', fontsize=14, fontweight='bold')
    ax4.set_title('Electric Field Vectors with Equipotential Background', 
                  fontsize=16, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.set_aspect('equal')
    
    # Add colorbar
    cbar4 = plt.colorbar(quiver, ax=ax4)
    cbar4.set_label('Electric Field Strength |E| (V/cm)', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('field_vectors.png', dpi=300, bbox_inches='tight')
    print("[OK] Saved: field_vectors.png")
    plt.close()
    
    # Print statistics
    print("\n" + "="*50)
    print("VOLTAGE STATISTICS")
    print("="*50)
    print(f"Minimum voltage: {voltage_data.min():.2f} V")
    print(f"Maximum voltage: {voltage_data.max():.2f} V")
    print(f"Voltage range: {voltage_data.max() - voltage_data.min():.2f} V")
    
    print("\n" + "="*50)
    print("ELECTRIC FIELD STATISTICS")
    print("="*50)
    print(f"Maximum field strength: {speed.max():.2f} V/cm")
    print(f"Minimum field strength: {speed.min():.2f} V/cm")
    print(f"Average field strength: {speed.mean():.2f} V/cm")
    
    # Find location of maximum field
    max_field_idx = np.unravel_index(speed.argmax(), speed.shape)
    print(f"\nMaximum field at: X={max_field_idx[1]}, Y={max_field_idx[0]}")
    print(f"Voltage at that point: {voltage_data[max_field_idx]:.2f} V")
    
    print("\n" + "="*50)
    print("VISUALIZATION COMPLETE!")
    print("="*50)
    print("\nGenerated files:")
    print("  1. equipotential_lines.png - Contour map of voltage")
    print("  2. field_lines.png - Electric field streamlines")
    print("  3. combined_field_visualization.png - Both overlaid")
    print("  4. field_vectors.png - Vector field representation")
    print("\n")
    
except Exception as e:
    print(f"\nERROR: {str(e)}", file=sys.stderr)
    import traceback
    traceback.print_exc()
    sys.exit(1)

