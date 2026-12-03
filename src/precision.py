import numpy as np
from parse import parse_dataset, THETA_PATH, DATA_PATH

def precision():
    miles, prices = parse_dataset()
    theta_a = 0
    theta_b = 0

    try:
        with open(THETA_PATH, 'r') as theta_values:
            lines = theta_values.readlines()
            
            if len(lines) == 2:
                try:
                    theta_a = float(lines[0])
                    theta_b = float(lines[1])

                except ValueError:
                    print("[ERROR]: thetas must be numerical")

    except FileNotFoundError, PermissionError, StopIteration:
        print("[INFO]: no thetas yet, using default values")

    predictions = theta_b + theta_a * miles

    mae = np.mean(np.abs(prices - predictions)) # erreur moyene en devise
    mse = np.sum((prices - predictions) ** 2) # erreur quadratique moyenne

    ss_res = np.sum((prices - predictions) ** 2)
    ss_tot = np.sum((prices - np.mean(prices)) ** 2)
    if ss_tot != 0:
        r2 = 1 - (ss_res / ss_tot)
    else:
        r2 = 0

    print(f"R2 score : {r2 * 100:.2f}%")
    print(f"MAE      : {mae:.2f} €")

    return


if __name__ == "__main__":
    precision()