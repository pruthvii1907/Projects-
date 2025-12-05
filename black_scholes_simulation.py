import numpy as np
import matplotlib.pyplot as plt

s0 = 150
K = 140
r = 0.05
vol = 0.25
T = 2.0
n_steps = 504
n_paths = 12500
dt = T/n_steps
time_grid = np.linspace(0, T, n_steps+1)


def monte_carlo_price(n_paths):

    Z = np.random.normal(0, 1, (n_steps, n_paths))
    increments = (r - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * Z
    log_paths = np.zeros((n_steps + 1, n_paths))
    log_paths[0] = np.log(s0)

    for t in range(1, n_steps + 1):
        log_paths[t] = log_paths[t-1] + increments[t-1]
    paths = np.exp(log_paths)
    payoff = np.maximum(paths[-1] - K, 0)
    estimated_price = np.exp(-r * T) * np.mean(payoff)

    return payoff, estimated_price, paths


monte_carlo_price(n_paths)
_, _, paths = monte_carlo_price(n_paths)
for i in range(n_paths):
    plt.plot(time_grid, paths[:, i])
plt.title('Simulated price path')
plt.xlabel('Price')
plt.ylabel('Time')
plt.show()

plt.hist(paths[-1], bins=n_steps)
plt.title('Terminal price distribution')
plt.xlabel('Price at T')
plt.ylabel('Frequency')
plt.show()

payoff, _, _ = monte_carlo_price(n_paths)
plt.hist(payoff, bins=n_steps)
plt.title('Payoff distribution')
plt.xlabel('Payoff')
plt.ylabel('Count')
plt.show()

price = []
for i in range(1000, 50001, 1000):
    _, estimated_price, _ = monte_carlo_price(n_paths)
    price.append(estimated_price)
plt.plot(range(1000, 50001, 1000), price)
plt.title('Convergance of monte carlo prices')
plt.xlabel('Number of paths')
plt.ylabel('Estimated option price')
plt.show()
