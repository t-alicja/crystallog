import pandas as pd
import numpy as np
from scipy.signal import find_peaks, savgol_filter


class XRDProcessor:
    def __init__(self, angle, intensity):
        self.angle = np.array(angle)
        self.intensity = np.array(intensity)

    @classmethod
    def from_file(cls, filepath, skip_rows=0):
        data = pd.read_csv(filepath, sep=r'\s+', skiprows=skip_rows, names=['2theta', 'counts'])
        return cls(data['2theta'], data['counts'])

    def clean_data(self, window_size=11, poly_order=2):
        self.intensity = savgol_filter(self.intensity, window_size, poly_order)
        return self.intensity

    def find_structure_peaks(self, height=500, distance=20):
        peaks, _ = find_peaks(self.intensity, height=height, distance=distance)
        return self.angle[peaks], self.intensity[peaks]
