import numpy as np
import pandas as pd

def simulate_behavioral_windows(num_hosts=128, windows=1000):
    timestamps = np.arange(windows)
    data = []
    for h in range(num_hosts):
        for w in timestamps:
            error_rate = np.random.exponential(0.01)
            failed_logins = np.random.poisson(0.2)
            uba_deviation = np.random.beta(2, 5)
            label = 1 if (error_rate > 0.05 or failed_logins > 3) else 0
            data.append([h, w, error_rate, failed_logins, uba_deviation, label])
    return pd.DataFrame(data, columns=['host_id', 'window', 'error_rate', 'failed_logins', 'uba_deviation', 'label'])
