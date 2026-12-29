# Lab 10: Linear Regression using Gradient Descent

# 1. Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import copy
import math


# 2. Load Dataset
df = pd.read_csv("Salary_dataset.csv")

print("First five elements of dataset:")
print(df.head())


# 3. Prepare Training Data
x_train = df["YearsExperience"].to_numpy()
y_train = df["Salary"].to_numpy() / 1000

print("\nType of x_train:", type(x_train))
print("First five elements of x_train:\n", x_train[:5])

print("\nType of y_train:", type(y_train))
print("First five elements of y_train:\n", y_train[:5])

print("\nShape of x_train:", x_train.shape)
print("Shape of y_train:", y_train.shape)
print("Number of training examples:", len(x_train))


# 4. Visualize Dataset
plt.scatter(x_train, y_train, marker='x', c='r')

plt.title("Salary vs Years of Experience")
plt.ylabel("Salary in Thousands")
plt.xlabel("Years of Experience")

plt.show()


# 5. Compute Cost - Exercise 1

def compute_cost(x, y, w, b):

    m = x.shape[0]

    total_cost = 0

    yp = np.zeros(m)

    yp = np.dot(x, w) + b

    total_cost = (1 / (2 * m)) * np.sum((yp - y)**2)

    return total_cost


# Test Compute Cost
initial_w = 2
initial_b = 1

cost = compute_cost(x_train, y_train, initial_w, initial_b)

print("\nCost at initial w:", cost)


# 6. Compute Gradient - Exercise 2

def compute_gradient(x, y, w, b):

    m = x.shape[0]

    dj_dw = 0
    dj_db = 0

    yp = np.zeros(m)

    yp = np.dot(x, w) + b

    dj_db = (1 / m) * np.sum(yp - y)

    dj_dw = (1 / m) * np.sum((yp - y) * x)

    return dj_dw, dj_db


# Test Compute Gradient
initial_w = 0
initial_b = 0

tmp_dj_dw, tmp_dj_db = compute_gradient(
    x_train, y_train, initial_w, initial_b
)

print("\nGradient at initial w, b:")
print(tmp_dj_dw, tmp_dj_db)


# Test Gradient with non-zero values
test_w = 0.2
test_b = 0.2

tmp_dj_dw, tmp_dj_db = compute_gradient(
    x_train, y_train, test_w, test_b
)

print("\nGradient at test w, b:")
print(tmp_dj_dw, tmp_dj_db)


# 7. Batch Gradient Descent

def gradient_descent(x, y, w_in, b_in,
                     cost_function, gradient_function,
                     alpha, num_iters):

    m = len(x)

    J_history = []
    w_history = []

    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):

        dj_dw, dj_db = gradient_function(x, y, w, b)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        cost = cost_function(x, y, w, b)

        J_history.append(cost)

        if i % math.ceil(num_iters / 10) == 0:

            w_history.append(w)

            print(f"Iteration {i}: Cost {cost:.4f}")

    return w, b, J_history, w_history


# 8. Train Linear Regression Model

initial_w = 0.0
initial_b = 0.0

iterations = 1500
alpha = 0.01

w, b, J_history, w_history = gradient_descent(
    x_train, y_train,
    initial_w, initial_b,
    compute_cost, compute_gradient,
    alpha, iterations
)

print("\nFinal parameters:")
print("w =", w)
print("b =", b)


# 9. Plot Linear Regression Line

m = x_train.shape[0]

predicted = np.zeros(m)

for i in range(m):

    predicted[i] = w * x_train[i] + b

sorted_indices = np.argsort(x_train)

plt.plot(
    x_train[sorted_indices],
    predicted[sorted_indices],
    c='b'
)

plt.scatter(x_train, y_train, marker='x', c='r')

plt.title("Salary vs Years of Experience")
plt.ylabel("Salary in Thousands")
plt.xlabel("Years of Experience")

plt.show()


# 10. Make Predictions

experience1 = 3.5
predict1 = w * experience1 + b

print(
    "\nPredicted salary for 3.5 years experience: $%.2f"
    % (predict1 * 1000)
)

experience2 = 7.0
predict2 = w * experience2 + b

print(
    "Predicted salary for 7 years experience: $%.2f"
    % (predict2 * 1000)
)
