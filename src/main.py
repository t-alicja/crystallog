from processing import XRDProcessor
import matplotlib.pyplot as plt

processor = XRDProcessor.from_file('data\GIXD_3_1_phi0.xy')

processor.clean_data(window_size=15, poly_order=3)

angles, intensities = processor.find_structure_peaks(height=100, distance=10)

print(f"Found {len(angles)} peaks at angles: {angles}")

plt.figure(figsize=(10, 6))
plt.plot(processor.angle, processor.intensity, label='Cleaned Data')
plt.plot(angles, intensities, "x", label='Detected Peaks', color='red')
plt.xlabel('2-Theta (degrees)')
plt.ylabel('Intensity')
plt.title('X-Ray Diffraction Peak Analysis')
plt.legend()
plt.show()
