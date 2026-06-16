import numpy as np


# MÉTODOS NUMÉRICOS PARA EDOs


def euler(f, t0, y0, tf, h):
    """Método de Euler para EDOs de 1a ordem."""
    t = np.arange(t0, tf + h, h)
    y = np.zeros(len(t))
    y[0] = y0
    for i in range(len(t) - 1):
        y[i+1] = y[i] + h * f(t[i], y[i])
    return t, y

def taylor2(f, df, t0, y0, tf, h):
    """
    Método de Taylor de 2a ordem. 
    Requer a derivada analítica total df(t, y) = y''.
    """
    t = np.arange(t0, tf + h, h)
    y = np.zeros(len(t))
    y[0] = y0
    for i in range(len(t) - 1):
        y[i+1] = y[i] + h * f(t[i], y[i]) + (h**2 / 2) * df(t[i], y[i])
    return t, y

def rk4(f, t0, y0, tf, h):
    """Método de Runge-Kutta de 4a ordem para EDOs de 1a ordem."""
    t = np.arange(t0, tf + h, h)
    y = np.zeros(len(t))
    y[0] = y0
    for i in range(len(t) - 1):
        k1 = h * f(t[i], y[i])
        k2 = h * f(t[i] + h/2, y[i] + k1/2)
        k3 = h * f(t[i] + h/2, y[i] + k2/2)
        k4 = h * f(t[i] + h, y[i] + k3)
        y[i+1] = y[i] + (k1 + 2*k2 + 2*k3 + k4) / 6
    return t, y

def rk4_sis(f_sis, t0, u0, tf, h):
    """Método de Runge-Kutta de 4a ordem para Sistemas de EDOs."""
    t = np.arange(t0, tf + h, h)
    u = np.zeros((len(t), len(u0)))
    u[0] = u0
    for i in range(len(t) - 1):
        k1 = h * f_sis(t[i], u[i])
        k2 = h * f_sis(t[i] + h/2, u[i] + k1/2)
        k3 = h * f_sis(t[i] + h/2, u[i] + k2/2)
        k4 = h * f_sis(t[i] + h, u[i] + k3)
        u[i+1] = u[i] + (k1 + 2*k2 + 2*k3 + k4) / 6
    return t, u


# DEFINIÇÃO DOS PROBLEMAS (Ex. 1 e 2)


questoes_1 = [
    {'nome': '1a', 'f': lambda t, y: t * np.exp(3*t) - 2*y, 't0': 0, 'tf': 1, 'y0': 0, 'h': 0.5,
     'df': lambda t, y: np.exp(3*t)*(1 + 3*t) - 2*(t * np.exp(3*t) - 2*y)}, # Exemplo p/ Taylor
    {'nome': '1b', 'f': lambda t, y: 1 + (t - y)**2, 't0': 2, 'tf': 3, 'y0': 1, 'h': 0.5},
    {'nome': '1c', 'f': lambda t, y: 1 + y/t, 't0': 1, 'tf': 2, 'y0': 2, 'h': 0.25},
    {'nome': '1d', 'f': lambda t, y: np.cos(2*t) + np.sin(3*t), 't0': 0, 'tf': 1, 'y0': 1, 'h': 0.25}
]

questoes_2 = [
    {'nome': '2a', 'f': lambda t, y: np.exp(t - y), 't0': 0, 'tf': 1, 'y0': 1, 'h': 0.5},
    {'nome': '2b', 'f': lambda t, y: (1 + t)/(1 + y), 't0': 1, 'tf': 2, 'y0': 2, 'h': 0.5},
    {'nome': '2c', 'f': lambda t, y: -y + t * np.sqrt(y), 't0': 2, 'tf': 3, 'y0': 2, 'h': 0.25},
    {'nome': '2d', 'f': lambda t, y: (t**-2) * (np.sin(2*t) - 2*t*y), 't0': 1, 'tf': 2, 'y0': 2, 'h': 0.25}
]

print("--- EXERCÍCIO 1: MÉTODO DE EULER ---")
for q in questoes_1:
    t_res, y_res = euler(q['f'], q['t0'], q['y0'], q['tf'], q['h'])
    print(f"Questão {q['nome']}: t = {t_res}, y = {np.round(y_res, 5)}")

print("\n--- EXERCÍCIO 3: TAYLOR 2a ORDEM (Exemplo 1a) ---")
q1a = questoes_1[0]
t_res, y_res = taylor2(q1a['f'], q1a['df'], q1a['t0'], q1a['y0'], q1a['tf'], q1a['h'])
print(f"Questão 1a (Taylor 2): t = {t_res}, y = {np.round(y_res, 5)}")

print("\n--- EXERCÍCIOS 7 e 8: RUNGE-KUTTA 4a ORDEM ---")
for q in questoes_1 + questoes_2:
    t_res, y_res = rk4(q['f'], q['t0'], q['y0'], q['tf'], q['h'])
    print(f"Questão RK4 - {q['nome']}: t = {t_res}, y = {np.round(y_res, 5)}")




sistemas = [
    {
        'nome': '9a', 
        'f_sis': lambda t, u: np.array([
            3*u[0] + 2*u[1] - (2*t**2 + 1)*np.exp(2*t),
            4*u[0] + u[1] + (t**2 + 2*t - 4)*np.exp(2*t) # Assumindo e^2t devido ao erro de digitação da lista e^i
        ]),
        't0': 0, 'tf': 1, 'u0': np.array([1, 1]), 'h': 0.2
    },
    {
        'nome': '11a (Ordem Superior p/ Sistema)',
        'f_sis': lambda t, u: np.array([
            u[1],
            2*u[1] - u[0] + t*np.exp(t) - t
        ]),
        't0': 0, 'tf': 1, 'u0': np.array([0, 0]), 'h': 0.1
    }
]

print("\n--- EXERCÍCIOS 9 e 11: RK4 PARA SISTEMAS ---")
for sis in sistemas:
    t_res, u_res = rk4_sis(sis['f_sis'], sis['t0'], sis['u0'], sis['tf'], sis['h'])
    print(f"Sistema {sis['nome']}:")
    for i in range(len(t_res)):
        print(f"  t = {t_res[i]:.1f}, u = {np.round(u_res[i], 5)}")