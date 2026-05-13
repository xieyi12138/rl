'''
FR共轭方向算法   (二元二次函数)
2023.11.8
'''
from sympy import symbols, diff, solve

x1 = symbols("x1")
x2 = symbols("x2")
λ = symbols("λ")
f = 2 *x1 ** 4 +  x1 ** 2 -4*x1 ** 2*x2 + 2*x2**2 - 2 * x1 +1


def fletcher_reeves(x1_init, x2_init, ε):
    # 一阶求导
    x1_curr = x1_init
    x2_curr = x2_init
    x = [x1_init, x2_init]
    g = [diff(f, x1), diff(f, x2)]
    p1 = [-g[0].subs({x1: x1_curr, x2: x2_curr}), -g[1].subs({x1: x1_curr, x2: x2_curr})]
    count = 0
    while True:

        g_value = [g[0].subs({x1: x[0], x2: x[1]}), g[1].subs({x1: x[0], x2: x[1]})]
        norm_result = (g_value[0] ** 2 + g_value[1] ** 2) ** 0.5

        if norm_result <= ε:
            print("算法停止，该精度下的最优解是[%f,%f]" % (x[0], x[1]))
            return x
        x_next = [x[0] + λ * p1[0], x[1] + λ * p1[1]]
        f_new = f.subs({x1: x_next[0], x2: x_next[1]})
        grad = diff(f_new, λ)
        λ_value = solve(grad, λ)[0]

        x = [x_next[0].subs(λ, λ_value), x_next[1].subs(λ, λ_value)]
        g_value = [g[0].subs({x1: x[0], x2: x[1]}), g[1].subs({x1: x[0], x2: x[1]})]
        α = (g_value[0] ** 2 + g_value[1] ** 2) / (
                    g[0].subs({x1: x1_curr, x2: x2_curr}) ** 2 + g[1].subs({x1: x1_curr, x2: x2_curr}) ** 2)
        p1 = [-g_value[0] + α * p1[0], -g_value[1] + α * p1[1]]
        count = count + 1
        print("第{}次迭代".format(count))
        print(x_next)
        print(x)


result = fletcher_reeves(0, 0, 0.001)