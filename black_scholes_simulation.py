import numpy as np
import matplotlib.pyplot as plt

# s0, T, vol, r = map(float, input(
#    'Enter the initial price,time to maturity, volatility, strike price and the risk free interest rate \n').split(','))
# n_paths, n_steps = map(int, input(
#    'Enter the number of simulations and number of steps: \n').split(','))
s0 = 100.0
T = 1.0
vol = 0.2
r = 0.05
n_paths = 10000
n_steps = 252
K = 113


dt = T/n_steps
time_grid = np.linspace(0, T, n_steps + 1)

Z = np.random.normal(0, 1, (n_steps, n_paths))
increments = (r - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * Z
log_paths = np.zeros((n_steps + 1, n_paths))
log_paths[0] = np.log(s0)

for t in range(1, n_steps + 1):
    log_paths[t] = log_paths[t-1] + increments[t-1]

paths = np.exp(log_paths)


def monte_carlo_price(n_paths):

    payoffs = np.maximum(paths[-1] - K, 0)
    estimated_price = np.exp(-r * T) * np.mean(payoffs)

    return estimated_price


for i in range(n_paths):
    plt.plot(time_grid, paths[:, i])

plt.title('Simulated price path')
plt.xlabel('Time')
plt.ylabel('Price')
plt.show()

plt.figure()
plt.hist(paths[-1], bins=n_steps)
plt.title('Terminal price distribution')
plt.xlabel('Price at T')
plt.ylabel('Frequency')
plt.show()


payoff = np.maximum(paths[-1] - K, 0)
plt.figure()
plt.hist(payoff, bins=n_steps)
plt.title('Payoff distribution')
plt.xlabel('Payoff')
plt.ylabel('Count')
plt.show()

prices = []
for n in range(1000, 50001, 1000):
    price = monte_carlo_price(n)
    prices.append(price)

plt.plot(range(1000, 50001, 1000), prices)
plt.title("Convergence of Monte Carlo Price")
plt.xlabel("Number of Paths")
plt.ylabel("Estimated Option Price")
plt.show()
