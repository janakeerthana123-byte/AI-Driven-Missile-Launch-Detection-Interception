import pandas as pd
import numpy as np

def generate_missile_sample(rows=11, cols=61):

    matrix = np.random.normal(-120, 3, (rows, cols))

    v0 = np.random.uniform(40, 80)
    a = np.random.uniform(30, 60)

    fc = 8.75e9
    c = 3e8

    for t in range(rows):

        v = v0 + a * t

        fd = (2 * v * fc) / c

        col_index = int((fd / 5000) % cols)

        matrix[t, col_index:col_index+3] = np.random.normal(-70, 2, 3)

    return matrix

missile_matrix = generate_missile_sample()

pd.DataFrame(missile_matrix).to_csv(
    r"C:\Users\sastra\Desktop\Missile detection\missile_test.csv",
    header=False,
    index=False
)

print("Missile radar test file created")