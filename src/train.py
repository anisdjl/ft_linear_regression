import numpy as np
from parse import parse_dataset, THETA_PATH, DATA_PATH
import sys

miles, prices = parse_dataset()
x_min = np.min(miles)
x_max = np.max(miles)

y_min = np.min(prices)
y_max = np.max(prices)

def normalize() -> tuple:
    if x_max == x_min:
        print("[ERROR]: all mileages are identical, cannot perform a linear regression")
        sys.exit(1)
    if y_max == y_min:
        print("[ERROR]: all prices are identical, cannot perform a linear regression")
        sys.exit(1)

    x_norm = (miles - x_min) / (x_max - x_min)
    y_norm = (prices - y_min) / (y_max - y_min)

    return x_norm, y_norm

def denormalize(x_min, x_max, y_min, y_max, theta_a, theta_b) -> tuple:
    real_theta_a = theta_a * (y_max - y_min) / (x_max - x_min)
    real_theta_b = y_min + (y_max - y_min) * theta_b - real_theta_a * x_min
    
    return real_theta_a, real_theta_b

def train() -> None:
    theta_a = 0
    theta_b = 0
    
    tmp_theta_a: float
    tmp_theta_b: float
    
    learning_rate: float = 0.1

    miles_normalised, prices_normalised = normalize()

    for _ in range(2000):
        predictions = theta_b + theta_a * miles_normalised

        tmp_theta_a = learning_rate * np.mean((predictions - prices_normalised) * miles_normalised)
        tmp_theta_b = learning_rate * np.mean((predictions - prices_normalised))

        theta_a -= tmp_theta_a
        theta_b -= tmp_theta_b
    
    theta_a, theta_b = denormalize(x_min, x_max, y_min, y_max, theta_a, theta_b)

    try:
        with open(THETA_PATH, "w") as thetafile:
            thetafile.write(str(theta_a))
            thetafile.write("\n")
            thetafile.write(str(theta_b))
    
    except (FileNotFoundError, PermissionError, StopIteration):
        print("[ERROR]: could not open the file theta.txt")

    return

if __name__ == "__main__":
    train()