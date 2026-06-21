import matplotlib.pyplot as plt

def plot_pipeline_results(timestamps: list[float], raw_values: list[float], filtered_values: list[float], output_path: str = "output_plot.png") -> None:
    """
    Plots the raw and filtered time-series data.
    
    Args:
        timestamps: List of timestamp values.
        raw_values: List of original raw values.
        filtered_values: List of processed/filtered values.
        output_path: Path to save the resulting plot.
    """
    # Create a professional figure layout
    plt.figure(figsize=(10, 6))
    
    # Plot raw_values vs timestamps as a noisy background line
    plt.plot(timestamps, raw_values, label="Raw Data", color="gray", alpha=0.5, linestyle="--")
    
    # Plot filtered_values vs timestamps as a bold, solid foreground line
    plt.plot(timestamps, filtered_values, label="Filtered Data", color="blue", linewidth=2.5, linestyle="-")
    
    # Add clean axis labels, title, legend, and active grid
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude/Reading")
    plt.title("Adaptive Time-Series Pipeline Results")
    plt.legend()
    plt.grid(True)
    
    # Save the final plot securely to the specified output_path
    plt.savefig(output_path, bbox_inches="tight")
    
    # Clean up and release the figure from memory
    plt.close()
