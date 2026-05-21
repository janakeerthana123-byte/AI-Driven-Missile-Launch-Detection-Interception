import numpy as np
import pandas as pd
import os

save_path = r"C:\Users\sastra\Desktop\Missile detection\missiles"

os.makedirs(save_path, exist_ok=True)

def generate_missile_sample(rows=11, cols=61):

    matrix = np.random.normal(-120, 4, (rows, cols))

    v0 = np.random.uniform(40,120)       # different speeds
    a = np.random.uniform(10,80)         # acceleration
    width = np.random.randint(2,6)       # doppler spread
    intensity = np.random.uniform(-80,-60)

    fc = 8.75e9
    c = 3e8

    for t in range(rows):

        v = v0 + a * t

        fd = (2 * v * fc) / c

        col_index = int((fd/5000) % cols)

        matrix[t, col_index:col_index+width] = np.random.normal(intensity,2,width)

    return matrix


# generate many missile radar samples
for i in range(10000):

    missile_matrix = generate_missile_sample()

    pd.DataFrame(missile_matrix).to_csv(
        os.path.join(save_path,f"missile_{i}.csv"),
        header=False,
        index=False
    )

print("5000 missile radar samples generated.")