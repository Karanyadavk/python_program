import numpy as np
import math

def f(x):
    return x - math.cos(x)

def df(x):
    return 1 + math.sin(x)

def g(x):
    # Rearranged for fixed point: x = cos(x)
    return math.cos(x)

def bisection(a, b, tol=1e-6, max_iter=100):
    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    iterations = 0
    while (b - a) / 2 > tol and iterations < max_iter:
        c = (a + b) / 2.0
        if f(c) == 0:
            return c, iterations + 1
        elif f(a) * f(c) < 0:
            b = c
        else:
            a = c
        iterations += 1
    return (a + b) / 2, iterations

def newton_raphson(x0, tol=1e-6, max_iter=100):
    iterations = 0
    for _ in range(max_iter):
        x1 = x0 - f(x0) / df(x0)
        iterations += 1
        if abs(x1 - x0) < tol:
            return x1, iterations
        x0 = x1
    return x0, iterations

def secant(x0, x1, tol=1e-6, max_iter=100):
    iterations = 0
    for _ in range(max_iter):
        f0, f1 = f(x0), f(x1)
        if f1 - f0 == 0:
            return None, iterations
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        iterations += 1
        if abs(x2 - x1) < tol:
            return x2, iterations
        x0, x1 = x1, x2
    return x1, iterations

def fixed_point(x0, tol=1e-6, max_iter=100):
    iterations = 0
    for _ in range(max_iter):
        x1 = g(x0)
        iterations += 1
        if abs(x1 - x0) < tol:
            return x1, iterations
        x0 = x1
    return x1, iterations

def print_diff_table(diff_table, method_name):
    print(f"\n{method_name} Difference Table:")
    n = diff_table.shape[0]
    for i in range(n):
        row = []
        for j in range(n - i):
            row.append(f"{diff_table[i][j]:.6f}")
        print("  ".join(row))

def newton_forward_diff_table(y):
    n = len(y)
    diff_table = np.zeros((n, n))
    diff_table[:,0] = y
    for j in range(1, n):
        for i in range(n - j):
            diff_table[i][j] = diff_table[i+1][j-1] - diff_table[i][j-1]
    return diff_table

def newton_forward(x, y, value):
    diff_table = newton_forward_diff_table(y)
    print_diff_table(diff_table, "Newton Forward")
    h = x[1] - x[0]
    u = (value - x[0]) / h
    sum_ = y[0]
    u_product = 1
    fact = 1
    for i in range(1, len(y)):
        u_product *= (u - (i - 1))
        fact *= i
        sum_ += (u_product * diff_table[0][i]) / fact
    return sum_

def newton_backward_diff_table(y):
    n = len(y)
    diff_table = np.zeros((n, n))
    diff_table[:,0] = y
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            diff_table[i][j] = diff_table[i][j-1] - diff_table[i-1][j-1]
    return diff_table

def newton_backward(x, y, value):
    diff_table = newton_backward_diff_table(y)
    print_diff_table(diff_table, "Newton Backward")
    h = x[1] - x[0]
    u = (value - x[-1]) / h
    sum_ = y[-1]
    u_product = 1
    fact = 1
    for i in range(1, len(y)):
        u_product *= (u + (i - 1))
        fact *= i
        sum_ += (u_product * diff_table[-1][i]) / fact
    return sum_

def lagrange(x, y, value):
    n = len(x)
    result = 0
    for i in range(n):
        term = y[i]
        for j in range(n):
            if j != i:
                term *= (value - x[j]) / (x[i] - x[j])
        result += term
    return result

# Example usage of root-finding with iteration count
b_root, b_iter = bisection(0, 1)
n_root, n_iter = newton_raphson(0.5)
s_root, s_iter = secant(0, 1)
f_root, f_iter = fixed_point(0.5)
print(f"Bisection Method Root: {b_root:.6f}, Iterations: {b_iter}")
print(f"Newton-Raphson Method Root: {n_root:.6f}, Iterations: {n_iter}")
print(f"Secant Method Root: {s_root:.6f}, Iterations: {s_iter}")
print(f"Fixed Point Iteration Root: {f_root:.6f}, Iterations: {f_iter}")

# Interpolation example using sin curve with difference tables
x = np.array([0, np.pi/6, np.pi/4, np.pi/3, np.pi/2])
y = np.sin(x)
val = np.pi/5

print(f"\nInterpolating sin(x) at x = {val:.4f}")

nf_result = newton_forward(x, y, val)
print(f"Newton Forward Interpolation Result: {nf_result:.6f}")

nb_result = newton_backward(x, y, val)
print(f"Newton Backward Interpolation Result: {nb_result:.6f}")

lag_result = lagrange(x, y, val)
print(f"Lagrange Interpolation Result: {lag_result:.6f}")

