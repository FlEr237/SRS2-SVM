import numpy as np
from scipy import optimize


def f(x):
    return x**2 + x - 1


def df(x):
    return 2 * x + 1


def phi(x):
    return 1 / (1 + x)


def tabulate_and_locate(a, b, step):
    points = np.linspace(a, b, round((b - a) / step) + 1)
    print(f"Табулирование f(x) на [{a:g}; {b:g}], шаг {step:g}")
    print(f"{'x':>6} {'f(x)':>11}")
    for x in points:
        print(f"{x:6.2f} {f(x):11.6f}")

    for left, right in zip(points[:-1], points[1:]):
        if f(left) * f(right) < 0:
            print(f"Локализация корня: [{left:g}; {right:g}]")
            print(f"f(a) * f(b) = {f(left) * f(right):.6f}")
            return float(left), float(right)
    raise ValueError("На сетке не найден отрезок со сменой знака")


def check_convergence(a, b):
    # На [a; b] функция phi убывает, а максимум |phi'| достигается в a.
    q = 1 / (1 + a)**2
    left, right = phi(b), phi(a)
    if not (a <= left <= right <= b and q < 1):
        raise ValueError("Условия сходимости простой итерации не выполнены")
    print(f"Проверка сходимости простой итерации на [{a:g}; {b:g}]")
    print(f"phi([{a:g}; {b:g}]) = [{left:.10f}; {right:.10f}]")
    print(f"max |phi'(x)| = {q:.10f} < 1")


def print_header(bracket=False):
    interval = f"{'a':>9} {'b':>9} " if bracket else ""
    print(f"{'k':>3}  {interval}{'x тек.':>12} {'x след.':>12} "
          f"{'Оценка':>11} {'f(x след.)':>12}")


def print_step(k, previous, x, error, interval=""):
    current = "-" if previous is None else f"{previous:.9f}"
    estimate = "-" if error is None else f"{error:.4e}"
    print(f"{k:3d}  {interval}{current:>12} {x:12.9f} "
          f"{estimate:>11} {f(x):12.4e}")


def bisection(a, b, eps, show=True):
    previous = None
    if show:
        print_header(bracket=True)
    for k in range(100):
        x = (a + b) / 2
        error = (b - a) / 2
        if show:
            print_step(k, previous, x, error, f"{a:9.6f} {b:9.6f} ")
        if f(x) == 0 or error < eps:
            return x, k + 1
        if f(a) * f(x) < 0:
            b = x
        else:
            a = x
        previous = x
    raise RuntimeError("Бисекция не сошлась за 100 шагов")


def chords(a, b, eps, show=True):
    previous = None
    if show:
        print_header(bracket=True)
    for k in range(100):
        fa, fb = f(a), f(b)
        x = a - fa * (b - a) / (fb - fa)
        error = None if previous is None else abs(x - previous)
        if show:
            print_step(k, previous, x, error, f"{a:9.6f} {b:9.6f} ")
        if f(x) == 0 or (error is not None and error < eps):
            return x, k + 1
        if fa * f(x) < 0:
            b = x
        else:
            a = x
        previous = x
    raise RuntimeError("Метод хорд не сошёлся за 100 шагов")


def newton_method(x0, eps):
    x = x0
    print_header()
    for k in range(100):
        x_new = x - f(x) / df(x)
        error = abs(x_new - x)
        print_step(k, x, x_new, error)
        if f(x_new) == 0 or error < eps:
            return x_new, k + 1
        x = x_new
    raise RuntimeError("Метод Ньютона не сошёлся за 100 шагов")


def simple_iteration(x0, eps):
    x = x0
    print_header()
    for k in range(100):
        x_new = phi(x)
        error = abs(x_new - x)
        print_step(k, x, x_new, error)
        if f(x_new) == 0 or error < eps:
            return x_new, k + 1
        x = x_new
    raise RuntimeError("Простая итерация не сошлась за 100 шагов")


def scipy_roots(a, b):
    tol = 1e-13
    secant = optimize.root_scalar(f, x0=a, x1=b, method="secant", xtol=tol)
    if not secant.converged:
        raise RuntimeError("Библиотечный метод секущих не сошёлся")

    roots = {
        ("Бисекция", None): optimize.bisect(f, a, b, xtol=tol),
        ("Хорды", None): secant.root,
    }
    for x0 in (0.5, 1.0):
        roots["Ньютон", x0] = optimize.newton(f, x0, fprime=df, tol=tol)
        roots["Простая итерация", x0] = optimize.fixed_point(
            phi, x0, xtol=tol, method="iteration"
        )
    return roots


def print_summary(rows, controls):
    print("\nСравнение с SciPy")
    print(f"{'Метод':<18} {'x0':>3} {'eps':>5} {'Python':>12} {'N':>3} "
          f"{'|f(x*)|':>10} {'SciPy':>12}")
    for name, x0, eps, x, n in rows:
        start = "-" if x0 is None else f"{x0:g}"
        print(f"{name:<18} {start:>3} {eps:5.0e} {x:12.10f} {n:3d} "
              f"{abs(f(x)):10.3e} {controls[name, x0]:12.10f}")


def main():
    print("СРС 2. Вариант 1. f(x) = x^2 + x - 1")
    a, b = tabulate_and_locate(0.5, 1.0, 0.05)
    print()
    check_convergence(0.5, 1.0)
    controls = scipy_roots(a, b)

    tolerances = (1e-3, 1e-5)
    bracket_methods = (("Бисекция", bisection), ("Хорды", chords))
    point_methods = (("Ньютон", newton_method), ("Простая итерация", simple_iteration))
    rows = []
    for name, solve in bracket_methods:
        for eps in tolerances:
            print(f"\n{name}, eps = {eps:.0e}")
            x, n = solve(a, b, eps)
            print(f"x* = {x:.12f}, N = {n}, |f(x*)| = {abs(f(x)):.4e}")
            rows.append((name, None, eps, x, n))

    for name, solve in point_methods:
        for x0 in (0.5, 1.0):
            for eps in tolerances:
                print(f"\n{name}, x0 = {x0:g}, eps = {eps:.0e}")
                x, n = solve(x0, eps)
                print(f"x* = {x:.12f}, N = {n}, |f(x*)| = {abs(f(x)):.4e}")
                rows.append((name, x0, eps, x, n))

    print_summary(rows, controls)

    print("\nПовторный расчёт на отрезке ПЗ-2 [0.5; 1]")
    print(f"{'Метод':<10} {'eps':>5} {'Python':>16} {'N':>3}")
    for name, solve in bracket_methods:
        for eps in tolerances:
            x, n = solve(0.5, 1.0, eps, show=False)
            print(f"{name:<10} {eps:5.0e} {x:16.12f} {n:3d}")


if __name__ == "__main__":
    main()
