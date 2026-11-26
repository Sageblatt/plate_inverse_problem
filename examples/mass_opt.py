"""Mass optimization example"""
import jax_plate as jp
import numpy as np
import scipy.optimize as opt


acc = jp.Accelerometer.Accelerometer('AP1030')
mat = jp.Material.get_material(7920.0, 'isotropic', E = 200*1e9, G = 75*1e9 , beta = .003)

h0 = 3e-3

L = 80e-3
b = 20e-3
geom_params = jp.Geometry.GeometryParams(L, b, h0, 10e-3, None)
geom = jp.Geometry.Geometry('symm', acc, geom_params)

p = jp.Problem.Problem(geom, mat, acc)

N_pts = 200

freq = np.linspace(40, 600, N_pts)
fr0 = p.solveForward(freq)

afc0 = np.abs(fr0)
idx = np.argmax(afc0)
# print(h0, freq[idx])

target_freq = 200 # in Hz

def mass_loss(h_new):
    geom_params_new = geom_params
    geom_params_new.height = h_new
    geom_params_new.accel_y = None
    geom_new = jp.Geometry.Geometry('symm', acc, geom_params_new)
    p_new = jp.Problem.Problem(geom_new, mat, acc)
    
    fr_new = p_new.solveForward(freq)
    idx_peak = np.argmax(np.abs(fr_new))
    peak_freq = freq[idx_peak]
    loss = peak_freq - target_freq
    # print(h_new, peak_freq, loss)
    return loss

res = opt.root_scalar(mass_loss, bracket=(1e-5, h0), maxiter=10)
# print(res)

print(f'Reduced weight by {((h0 - res.root)/h0) * 100:.1f}%!')
print(f'Old thickness: {h0*1e3:.1f} mm.')
print(f'New thickness: {res.root*1e3:.1f} mm.')


# Visualization
# import matplotlib.pyplot as plt

# geom_params_new = geom_params
# geom_params_new.height = res.root
# geom_params_new.accel_y = None
# geom_new = jp.Geometry.Geometry('symm', acc, geom_params_new)
# p_new = jp.Problem.Problem(geom_new, mat, acc, cpu=n_cpu)

# fr_new = p_new.solveForward(freq)

# plt.plot(freq, afc0, label='before mass optimization')
# plt.plot(freq, np.abs(fr_new), label='after mass optimization')

# plt.legend()
# plt.show()
