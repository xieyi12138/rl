'''
最速下降法
2023.10.18
'''

from sympy import symbols, diff, solve, init_printing
import numpy as np

init_printing()

x1 = symbols("x1")
x2 = symbols("x2")
λ = symbols("λ")
f = 2*x1 ** 2 + x2 ** 2


def gradient_descent(x1_init, x2_init, ε):
    grad_1 = diff(f, x1)
    grad_2 = diff(f, x2)

    x1_curr = x1_init
    x2_curr = x2_init

    count = -1

    while True:
        count = count + 1
        grad_1_value = grad_1.subs({x1: x1_curr, x2: x2_curr})
        grad_2_value = grad_2.subs({x1: x1_curr, x2: x2_curr})

        d1 = -grad_1_value
        d2 = -grad_2_value
        k = np.array([d1, d2], dtype=float)

        norm_result = np.linalg.norm(k, ord=2, axis=0)

        x1_new = x1_curr + λ * d1
        x2_new = x2_curr + λ * d2

        f_new = f.subs({x1: x1_new, x2: x2_new})

        grad_3 = diff(f_new, λ)
        λ_value = solve(grad_3, λ)[0]

        print("第{}次迭代".format(count), "λ的值为{}".format(λ_value))

        x1_curr = x1_new.subs(λ, λ_value)
        x2_curr = x2_new.subs(λ, λ_value)
        print("当前x的值为[%f, %f]" % (float(x1_curr), float(x2_curr)))

        if norm_result < ε:
            print("该精度下的最优解是[%f, %f]" % (float(x1_curr), float(x2_curr)))
            break

    return x1_curr, x2_curr


result = gradient_descent(x1_init=1, x2_init=1, ε=0.1)