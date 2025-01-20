import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def create_gaussian_kernel(kernel_size=41, sigma=2):
    """Create a 2D Gaussian kernel."""
    center = (kernel_size - 1) / 2
    x, y = np.meshgrid(np.arange(kernel_size), np.arange(kernel_size))
    x = x - center
    y = y - center
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / kernel.max()

def visualize_gaussian_filter():
    # Create kernel
    kernel = create_gaussian_kernel()
    
    # Create figure with subplots
    fig = plt.figure(figsize=(15, 5))
    
    # 2D Heatmap
    ax1 = fig.add_subplot(131)
    im = ax1.imshow(kernel, cmap='viridis')
    ax1.set_title('2D Gaussian Filter (Heatmap)')
    plt.colorbar(im, ax=ax1)
    
    # 3D Surface plot
    ax2 = fig.add_subplot(132, projection='3d')
    x, y = np.meshgrid(np.arange(kernel.shape[0]), np.arange(kernel.shape[1]))
    ax2.plot_surface(x, y, kernel, cmap='viridis')
    ax2.set_title('3D Gaussian Filter')
    
    # 1D Cross section
    ax3 = fig.add_subplot(133)
    center_row = kernel[kernel.shape[0]//2]
    ax3.plot(center_row)
    ax3.set_title('1D Cross Section')
    ax3.set_xlabel('Position')
    ax3.set_ylabel('Value')
    
    plt.tight_layout()
    plt.savefig("visuals/GuassingPlot_41ker_2sigma")

# Create and show the visualization
visualize_gaussian_filter()