from src_old.generateData import Underdamped_Oscillator
import numpy as np

Osc = Underdamped_Oscillator(1,4,400)
x_training, x_physics, y_training, v_training = Osc.generate_data(11,[0,1/3],31,1e-3)
np.save('data_training', [x_training, y_training])
training_data = np.load('data_training.npy')
h=1