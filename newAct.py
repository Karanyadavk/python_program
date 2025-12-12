import numpy as np
import math

def f(x):
    return x - math.cos(x)

def df(x):
    return 1 + math.sin(x)

def g(x):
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

b_root, b_iter = bisection(0, 1)
n_root, n_iter = newton_raphson(0.5)
s_root, s_iter = secant(0, 1)
f_root, f_iter = fixed_point(0.5)

print(f"Bisection Method Root: {b_root:.6f}, Iterations: {b_iter}")
print(f"Newton-Raphson Method Root: {n_root:.6f}, Iterations: {n_iter}")
print(f"Secant Method Root: {s_root:.6f}, Iterations: {s_iter}")
print(f"Fixed Point Iteration Root: {f_root:.6f}, Iterations: {f_iter}")

A = np.array([
    [10., 2., 1.],
    [2., 20., -2.],
    [-2., 3., 10.]
])
b = np.array([9., -44., 22.])

def gauss_seidel(A, b, x0=None, tol=1e-6, max_iter=100):
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy()
    for k in range(max_iter):
        x_new = x.copy()
        for i in range(n):
            s1 = np.dot(A[i, :i], x_new[:i])
            s2 = np.dot(A[i, i + 1:], x[i + 1:])
            x_new[i] = (b[i] - s1 - s2) / A[i, i]
        if np.allclose(x, x_new, atol=tol):
            return x_new, k+1
        x = x_new
    return x, max_iter

def gauss_jacobi(A, b, x0=None, tol=1e-6, max_iter=100):
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy()
    for k in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            s = np.dot(A[i, :i], x[:i]) + np.dot(A[i, i + 1:], x[i + 1:])
            x_new[i] = (b[i] - s) / A[i, i]
        if np.allclose(x, x_new, atol=tol):
            return x_new, k+1
        x = x_new
    return x, max_iter

def gauss_elimination(A, b):
    n = len(b)
    Aug = np.concatenate((A, b.reshape(-1,1)), axis=1)
    for i in range(n):
        Aug[i] = Aug[i] / Aug[i,i]
        for j in range(i+1, n):
            Aug[j] = Aug[j] - Aug[i] * Aug[j,i]
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = Aug[i, -1] - np.dot(Aug[i, i+1:n], x[i+1:n])
    return x, n

gs_root, gs_iter = gauss_seidel(A, b)
gj_root, gj_iter = gauss_jacobi(A, b)
ge_root, ge_iter = gauss_elimination(A, b)

print(f"Gauss-Seidel Solution: {gs_root}, Iterations: {gs_iter}")
print(f"Gauss-Jacobi Solution: {gj_root}, Iterations: {gj_iter}")
print(f"Gauss Elimination Solution: {ge_root}, Operations: {ge_iter}")

x = np.array([0, np.pi/6, np.pi/4, np.pi/3, np.pi/2])
y = np.sin(x)

def newton_forward(x, y, value):
    n = len(y)
    diff_table = np.zeros((n, n))
    diff_table[:,0] = y
    for j in range(1, n):
        for i in range(n-j):
            diff_table[i][j] = diff_table[i+1][j-1] - diff_table[i][j-1]
    h = x[1] - x[0]
    u = (value - x[0]) / h
    sum_ = y[0]
    u_product = 1
    fact = 1
    for i in range(1, n):
        u_product *= (u - (i - 1))
        fact *= i
        sum_ += (u_product * diff_table[0][i]) / fact
    return sum_

def newton_backward(x, y, value):
    n = len(y)
    diff_table = np.zeros((n, n))
    diff_table[:,0] = y
    for j in range(1, n):
        for i in range(n-1, j-1, -1):
            diff_table[i][j] = diff_table[i][j-1] - diff_table[i-1][j-1]
    h = x[1] - x[0]
    u = (value - x[-1]) / h
    sum_ = y[-1]
    u_product = 1
    fact = 1
    for i in range(1, n):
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

val = np.pi/5
print(f"Newton Forward result at x={val:.4f}: {newton_forward(x, y, val):.6f}")
print(f"Newton Backward result at x={val:.4f}: {newton_backward(x, y, val):.6f}")
print(f"Lagrange result at x={val:.4f}: {lagrange(x, y, val):.6f}")

