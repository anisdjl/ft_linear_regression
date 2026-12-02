import matplotlib.pyplot as plt
import csv
import sys
from parse import THETA_PATH, DATA_PATH


def visualize_points() -> None:
    miles: list[float] = []
    prices: list[float] = []
    theta_a = 0
    theta_b = 0

    try:
        with open(DATA_PATH, 'r') as dataset:
            reader = csv.reader(dataset)
            next(reader)

            for row in reader:
                try:
                    if len(row) == 2:
                        miles.append(float(row[0]))
                        prices.append(float(row[1]))
                    else:
                        raise ValueError("[ERROR]: the row must contain two columns")
    
                except ValueError:
                    print("[ERROR]: the file must contain only numerical values")
                    sys.exit(1)
    except (FileNotFoundError, PermissionError, StopIteration):
        print("[ERROR]: couldn't load data")
        sys.exit(1)

    try:
        with open(THETA_PATH, 'r') as theta_values:
            lines = theta_values.readlines()
            
            if len(lines) == 2:
                try:
                    theta_a = float(lines[0])
                    theta_b = float(lines[1])

                except ValueError:
                    print("Error: thetas must be numerical")

    except (FileNotFoundError, PermissionError, StopIteration):
        print("[INFO]: no thetas yet, using default values")

    line_y = [theta_b + theta_a * m for m in miles]
    plt.plot(miles, line_y, color='r', label='Regression line')

    plt.scatter(miles, prices, color = 'g', s = 100)
    plt.xticks(rotation = 25)
    plt.xlabel('Miles')
    plt.ylabel('Prices')
    plt.grid()
    
    plt.show()


if __name__ == "__main__":
    visualize_points()