import numpy as np

# Q1. Sensor Readings

temperature = np.array([25, 28, 31, 35, 38, 27, 33, 40])

# a. Add 2°C to every reading
corrected = temperature + 2
print("Corrected temperatures:", corrected)

# b. Convert Celsius to Fahrenheit
fahrenheit = (9/5) * corrected + 32
print("Temperatures in Fahrenheit:", fahrenheit)

# c. Identify readings greater than 32°C
readings = corrected[corrected > 32]
print("Readings greater than 32°C:", readings)

# d. Count readings exceeding 32°C
count = np.sum(corrected > 32)
print("Count:", count)

# e. Vectorization and Boolean indexing
print("Vectorization performs operations on entire arrays without explicit loops.")
print("Boolean indexing selects elements based on specified conditions.")


# Q2. Daily Steps Matrix

steps = np.array([
    [5000, 6200, 7100],
    [8000, 7500, 9000],
    [4500, 5100, 4800],
    [9000, 8500, 9500]
])

# a. Total steps recorded
print("Total steps:", np.sum(steps))

# b. Mean number of steps
print("Mean steps:", np.mean(steps))

# c. Maximum and minimum values
print("Maximum steps:", np.max(steps))
print("Minimum steps:", np.min(steps))

# d. Total steps for each day
print("Total steps for each day:", np.sum(steps, axis=0))

# e. Total steps for each user
print("Total steps for each user:", np.sum(steps, axis=1))

# f. User/day position containing maximum steps
print("Maximum position:", np.unravel_index(np.argmax(steps), steps.shape))


# Q3. NumPy Array Operations

# a. Create original array
original = np.array([1, 2, 3, 4, 5, 6])
print("Original array:", original)

# b. Create a slice from index 1 to 4
subset = original[1:5]
print("Subset:", subset)

# c. Modify first element of subset
subset[0] = 999
print("Original after modification:", original)
print("Modified subset:", subset)

# d. Create a copied slice and modify it
copied = original[1:5].copy()
copied[0] = 500
print("Original array:", original)
print("Copied array:", copied)

# e. Create and reshape array
matrix = np.arange(1, 13).reshape(3, 4)
print("3x4 Matrix:\n", matrix)

# f. NumPy indexing and slicing
print("First row:", matrix[0])
print("Last row:", matrix[-1])
print("Second column:", matrix[:, 1])
print("Rows 1-2 and columns 2-3:\n", matrix[1:3, 2:4])

# g. Create flattened versions
flat = matrix.flatten()
raveled = matrix.ravel()

print("Flattened array:", flat)
print("Raveled array:", raveled)

# h. Modify ravel array
raveled[0] = 100
print("Original after modifying ravel:", matrix)

# i. Modify flatten array
flat[1] = 200
print("Original after modifying flatten:", matrix)

# j. Display array properties
print("Shape:", matrix.shape)
print("Dimensions:", matrix.ndim)
print("Size:", matrix.size)
print("Data type:", matrix.dtype)


# Q4. Least Squares Prediction System

X = np.array([
    [6, 70, 3],
    [5, 50, 6],
    [8, 80, 2],
    [4, 30, 8]
])

y = np.array([40, 65, 30, 85])

# a. Display shape and dimensions
print("Shape of X:", X.shape)
print("Dimensions of X:", X.ndim)

# b. Calculate transpose
XT = X.T
print("Transpose of X:\n", XT)

# c. Calculate matrix product
product = XT @ X
print("X transpose multiplied by X:\n", product)

# d. Calculate matrix inverse
inverse = np.linalg.inv(product)
print("Inverse:\n", inverse)

# e. Implement Ordinary Least Squares
beta = inverse @ XT @ y
print("Regression coefficients:", beta)

# f. Explain coefficients
print("Coefficients represent the contribution of sleep hours, activity level, and stress level to the predicted assistance score.")

# g. Predict score for a new user
new_user = np.array([5, 40, 7])
prediction = new_user @ beta

print("Predicted assistance score:", prediction)
