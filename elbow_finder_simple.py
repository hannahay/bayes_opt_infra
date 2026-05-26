import numpy as np
import matplotlib.pyplot as plt

def find_elbow_point(x_values, y_values):
    """
    Find the elbow point of a curve using the maximum distance method.
    """
    x = np.array(x_values)
    y = np.array(y_values)
    
    # Normalize the data to [0, 1] range for better elbow detection
    x_norm = (x - x.min()) / (x.max() - x.min())
    y_norm = (y - y.min()) / (y.max() - y.min())
    
    # Create line from first to last point
    first_point = np.array([x_norm[0], y_norm[0]])
    last_point = np.array([x_norm[-1], y_norm[-1]])
    
    # Calculate distances from each point to the line
    distances = []
    for i in range(len(x_norm)):
        point = np.array([x_norm[i], y_norm[i]])
        # Distance from point to line (first to last)
        distance = np.abs(np.cross(last_point - first_point, first_point - point)) / np.linalg.norm(last_point - first_point)
        distances.append(distance)
    
    # Find the point with maximum distance (elbow)
    elbow_index = np.argmax(distances)
    
    return elbow_index, x[elbow_index], y[elbow_index]

# Your data processing and plotting code:
def plot_entropy_rates_with_elbow(entropy_rates):
    """
    Plot entropy rates means over averaging windows and find the elbow point.
    """
    # Extract data
    windows = sorted(entropy_rates.keys())
    means = [entropy_rates[w]["mean"] for w in windows]
    stds = [entropy_rates[w]["std"] for w in windows]
    
    # Find elbow point
    elbow_idx, elbow_x, elbow_y = find_elbow_point(windows, means)
    elbow_window = windows[elbow_idx]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot the curve with error bars
    ax.errorbar(windows, means, yerr=stds, 
                marker='o', capsize=5, capthick=2, 
                linewidth=2, markersize=8, 
                label='Mean ± Std')
    
    # Highlight the elbow point
    ax.scatter([elbow_x], [elbow_y], 
               color='red', s=200, zorder=5, 
               label=f'Elbow Point (window={elbow_window})')
    
    # Add vertical line at elbow
    ax.axvline(x=elbow_x, color='red', linestyle='--', alpha=0.7)
    
    # Formatting
    ax.set_xlabel('Averaging Window')
    ax.set_ylabel('Entropy Rate')
    ax.set_title(f'Entropy Rates vs Averaging Window\nElbow at window = {elbow_window}')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    
    return elbow_window, fig

# Usage example:
# elbow_window, fig = plot_entropy_rates_with_elbow(entropy_rates)
# print(f"Elbow point found at averaging window: {elbow_window}")
# plt.show()
