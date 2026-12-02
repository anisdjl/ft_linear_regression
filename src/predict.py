import numpy as np
from parse import parse_dataset
import sys


def predict() -> None:
    theta_a = 0
    theta_b = 0

    try:
        with open('../theta.txt', 'r') as theta_values:
            lines = theta_values.readlines()
            
            if len(lines) == 2:
                try:
                    theta_a = float(lines[0])
                    theta_b = float(lines[1])

                except ValueError:
                    print("Error: thetas must be numerical")

    except FileNotFoundError, PermissionError, StopIteration:
        print("Error: no thetas yet, using default values")

    print(f"theta a = {theta_a}, theta b = {theta_b}")

    try:
        mileage = input("Enter a mileage: ")
        mileage_float = float(mileage)
        if mileage_float < 0:
            raise ValueError()

    except ValueError:
        print("Error: can't predict the price, the mileage must be a positive numerical value")
        sys.exit(1)

    except KeyboardInterrupt, EOFError:
        print("\nBye")
        sys.exit(1)

    estimatePrice = theta_b + theta_a * mileage_float

    print(f"The estimated price of a car with {mileage_float}km is {estimatePrice}")


if __name__ == "__main__":
    predict()