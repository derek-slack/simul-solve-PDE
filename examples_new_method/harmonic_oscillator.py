import jax
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


jax.config.update("jax_enable_x64", True)

from src_old.generateData import Underdamped_Oscillator
from simul_solve.PhysicalNetwork import *

# Initialize data

mu = 4
k = 400
m = 1

Osc = Underdamped_Oscillator(m,mu,k)
# Create test train split, important that training points lie on physics loss points
x_training, x_physics, y_training, v_training = Osc.generate_data(35,[0,1],100,0)

params_data = np.hstack([m, mu, k, y_training, v_training])
model = Network({'dt': 1/100})

model.p_weight = 1
model.d_weight = 10000

model.create_states(['X','V'], [['t'],['t']],[[{'Physics Min Max':[0,1],'Data Min Max':[0,np.max(x_training)]}],
    [{'Physics Min Max':[0,1],'Data Min Max':[0,np.max(x_training)]}]],
    [{'Num PLP': len(x_physics),  # Physics Loss Points in time
      'Num DLP': len(x_training)},
     {'Num PLP': len(x_physics),  # Physics Loss Points in time
       'Num DLP': 0}
     ],  # Data Loss Points in time
    [[{'Num PLP': len(x_physics), 'Num DLP': len(x_training)}],
     [{'Num PLP': len(x_physics), 'Num DLP': 0}]]  # Spatial dimension grid
)

model.discretize()

# Set up spatial grid
mesh = Mesh({'spacing':'Regular'})
mesh.build_from_network(model)

model.mesh = mesh
# model.mesh._create_interpolator_scipy(u_data)
model._create_derivative_operators()

model.create_parameters(['mu'])
model.create_parameters(['k'])

def v_equation():

    X = model.states['X']
    V = model.states['V']
    mu = model.parameters['mu']
    k = model.parameters['k']

    m = 1.0

    return -(mu / m) * V - (k / m) * X


def x_equation():
    V = model.states['V']
    return 1*V

model.set_physics_equation('X',x_equation)
model.set_physics_equation('V',v_equation)


solver = Solver(model,'l-bfgs',{'maxiter':25000})

# Initial guesses for parameters
params_i = np.array([3.5, 390])

X0_CN = Osc.validate_CN([1,3.5,390],Osc.x_physics) # Get initial state guesses by forward solve of system

x0 = jnp.concatenate([params_i, X0_CN.flatten()])
data = {'X':y_training,'V':[]}

res = model.obj_func(x0, data)

model.p_weight = 1
model.d_weight = 1000

final_params = solver.fit(x0,data)
X =model._flat_to_vec(final_params)
print(X[1]['k'])


x_validate = np.linspace(0,1,500)
x_val = Osc.validate_CN([1,X[1]['mu'],X[1]['k']],x_validate) # Forward solve with estimated parameters

y_exact = Osc.exact_solution(x_validate) # Forward solve with real parameters

plt.figure(1)
plt.plot(x_validate, y_exact, label="Exact solution")
plt.scatter(Osc.x_training, y_training, color="tab:orange", label="Training data")
plt.scatter(Osc.x_physics, X[0]['X'], color="tab:green", label="Physics points")
plt.plot(x_validate, x_val[0, :], color="tab:red", label='CN-final-params-optax')
plt.xlabel('time')
plt.ylabel('x')
plt.legend()
plt.show()







