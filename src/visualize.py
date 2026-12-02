import matplotlib.pyplot as plt
import csv


def visualize_points() -> None:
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

        plt.scatter(miles, prices, color = 'g', s = 100)
        plt.xticks(rotation = 25)
        plt.xlabel('Miles')
        plt.ylabel('Prices')
        plt.grid()
        
        plt.show()

    except FileNotFoundError, PermissionError, StopIteration:
        print("Error: failed to open the data file")


if __name__ == "__main__":
    visualize_points()