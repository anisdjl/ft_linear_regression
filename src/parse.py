import csv
import sys
import numpy as np

def parse_dataset() -> tuple:
    miles: list[float] = []
    prices: list[float] = []

    try:
        with open('../data.csv', 'r') as dataset:
            reader = csv.reader(dataset)
            next(reader)

            for row in reader:
                try:
                    if len(row) == 2:
                        miles.append(float(row[0]))
                        prices.append(float(row[1]))
                    else:
                        raise ValueError("Error: the row must contain two columns")
    
                except ValueError:
                    print("Error: the file must contain only numerical values")
                    sys.exit(1)

            print("file opened sucessfully")

    except FileNotFoundError, PermissionError, StopIteration:
        print("Error: failed to load data")
        sys.exit(1)


    return np.array(miles), np.array(prices)

if __name__ == "__main__":
    print(parse_dataset())