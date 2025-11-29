import numpy as np
import gymnasium as gym
from gymnasium import spaces

class satenv(gym.Env):
    def __init__(self):
        super().__init__()
        #Initialise body  orientation
        rand_vect1 = np.random.randn(3)
        mag1 = np.linalg.norm(rand_vect1)
        self.body_vector = rand_vect1 / mag1 #random rotation vector defined
        self.body_angle = 1.5*np.random.random() #random rotation angle defined
        e_tilde_body = np.array([
            [0, -self.body_vector[2], self.body_vector[1]],
            [self.body_vector[2], 0, -self.body_vector[0]],
            [-self.body_vector[1], self.body_vector[0], 0]])
        #DCM of body frame wrt inertial frame
        self.dcm_body = np.cos(self.body_angle) * np.eye(3) + (1 - np.cos(self.body_angle)) * np.outer(self.body_vector, self.body_vector) + np.sin(self.body_angle) * e_tilde_body
        #Initialise target orientation
        rand_vect2 = np.random.randn(3)
        mag2 = np.linalg.norm(rand_vect2)
        self.target_vector = rand_vect2 / mag2 #random rotation vector defined
        self.target_angle = 1.5*np.random.random() #random rotation angle defined
        e_tilde_target = np.array([
            [0, -self.target_vector[2], self.target_vector[1]],
            [self.target_vector[2], 0, -self.target_vector[0]],
            [-self.target_vector[1], self.target_vector[0], 0]])
        #DCM of body frame wrt inertial frame
        self.dcm_target = np.cos(self.target_angle) * np.eye(3) + (1 - np.cos(self.target_angle)) * np.outer(self.target_vector, self.target_vector) + np.sin(self.target_angle) * e_tilde_target
        #Define observation space
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(3, 4), dtype=np.float32)
        #Define action space
        self.action_space = spaces.Box(low=-0.02, high=0.02, shape=(3,), dtype=np.float32)
        #Example values based on a 3U cubesat
        self.Ix = 0.0417
        self.Iy = 0.0417
        self.Iz = 0.0067
        self.dt = 0.01
        #Body angular velocity in body frame
        self.w_body = 0.1*np.random.rand(3)
        #Target angular velocity in target frame
        self.w_target = 0.1*np.random.rand(3)
        self.current_step = 0

    def skew(self, w):
        return np.array([
            [0, -w[2], w[1]],
            [w[2], 0, -w[0]],
            [-w[1], w[0], 0]
        ])
    
    def euler_torque_rk4(self, w, T):
        def w_dot(w):
            wx_dot = (T[0] - (self.Iz - self.Iy) * w[1] * w[2]) / self.Ix
            wy_dot = (T[1] - (self.Ix - self.Iz) * w[0] * w[2]) / self.Iy
            wz_dot = (T[2] - (self.Iy - self.Ix) * w[0] * w[1]) / self.Iz
            return np.array([wx_dot, wy_dot, wz_dot])
        k1 = w_dot(w)
        k2 = w_dot(w + 0.5 * self.dt * k1)
        k3 = w_dot(w + 0.5 * self.dt * k2)
        k4 = w_dot(w + self.dt * k3)
        w_new = w + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        w_new = np.clip(w_new, -10.0, 10.0)
        return w_new

    def euler_dcm_rk4(self, C, w):
        def C_dot(C, w):
            w_l = np.dot(C, w)
            return C @ self.skew(w_l)
        k1 = C_dot(C, w)
        k2 = C_dot(C + 0.5 * self.dt * k1, w)
        k3 = C_dot(C + 0.5 * self.dt * k2, w)
        k4 = C_dot(C + self.dt * k3, w)
        C_new = C + (self.dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        u, _, v = np.linalg.svd(C_new)
        C_new = u @ v
        return C_new

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        #Initialise body  orientation
        rand_vect1 = np.random.randn(3)
        mag1 = np.linalg.norm(rand_vect1)
        self.body_vector = rand_vect1 / mag1 #random rotation vector defined
        self.body_angle = 1.5*np.random.random() #random rotation angle defined
        e_tilde_body = np.array([
            [0, -self.body_vector[2], self.body_vector[1]],
            [self.body_vector[2], 0, -self.body_vector[0]],
            [-self.body_vector[1], self.body_vector[0], 0]])
        #DCM of body frame wrt inertial frame
        self.dcm_body = np.cos(self.body_angle) * np.eye(3) + (1 - np.cos(self.body_angle)) * np.outer(self.body_vector, self.body_vector) + np.sin(self.body_angle) * e_tilde_body
        #Initialise target orientation
        rand_vect2 = np.random.randn(3)
        mag2 = np.linalg.norm(rand_vect2)
        self.target_vector = rand_vect2 / mag2 #random rotation vector defined
        self.target_angle = 1.5*np.random.random() #random rotation angle defined
        e_tilde_target = np.array([
            [0, -self.target_vector[2], self.target_vector[1]],
            [self.target_vector[2], 0, -self.target_vector[0]],
            [-self.target_vector[1], self.target_vector[0], 0]])
        #DCM of body frame wrt inertial frame
        self.dcm_target = np.cos(self.target_angle) * np.eye(3) + (1 - np.cos(self.target_angle)) * np.outer(self.target_vector, self.target_vector) + np.sin(self.target_angle) * e_tilde_target
        #Initialise the angular velocities
        self.w_body = 0.1*np.random.rand(3)
        self.w_target = 0.1*np.random.rand(3)
        obs = np.hstack([self.dcm_body, self.w_body.reshape(3, 1)]).astype(np.float32)
        self.current_step = 0
        info = {"C11_b": self.dcm_body[0][0], "C12_b": self.dcm_body[0][1], "C13_b": self.dcm_body[0][2],
            "C21_b": self.dcm_body[1][0], "C22_b": self.dcm_body[1][1], "C23_b": self.dcm_body[1][2],
            "C31_b": self.dcm_body[2][0], "C32_b": self.dcm_body[2][1], "C33_b": self.dcm_body[2][2],
            "C11_t": self.dcm_target[0][0], "C12_t": self.dcm_target[0][1], "C13_t": self.dcm_target[0][2],
            "C21_t": self.dcm_target[1][0], "C22_t": self.dcm_target[1][1], "C23_t": self.dcm_target[1][2],
            "C31_t": self.w_target[0], "C32_t": self.w_target[1], "C33_t": self.w_target[2],
            "omega_x_b": self.w_body[0], "omega_y_b": self.w_body[1], "omega_z_b": self.w_body[2],
            "omega_x_t": self.w_target[0], "omega_y_t": self.w_target[1], "omega_z_t": self.w_target[2],
            "torque_x": 0, "torque_y": 0, "torque_z": 0}
        return obs, info

    def step(self, action):
        #limit torque values
        T = np.clip(action, -0.02, 0.02)
        #propagate angular velocity
        self.w_body = self.euler_torque_rk4(self.w_body, T)
        #propagate DCM
        self.dcm_body = self.euler_dcm_rk4(self.dcm_body, self.w_body)
        self.dcm_target = self.euler_dcm_rk4(self.dcm_target, self.w_target)
        #compute reward
        reward = -np.sqrt(np.sum((self.dcm_body - self.dcm_target) ** 2)+ np.sum((self.w_body - self.w_target) ** 2))
        #remaining 3 parameters
        terminated = np.allclose(self.dcm_body, self.dcm_target, atol=1e-3) and np.allclose(self.w_body, self.w_target, atol=1e-3)
        truncated = False
        self.current_step += 1
        if self.current_step >= 1000:
            truncated = True
        info = {"C11_b": self.dcm_body[0][0], "C12_b": self.dcm_body[0][1], "C13_b": self.dcm_body[0][2],
            "C21_b": self.dcm_body[1][0], "C22_b": self.dcm_body[1][1], "C23_b": self.dcm_body[1][2],
            "C31_b": self.dcm_body[2][0], "C32_b": self.dcm_body[2][1], "C33_b": self.dcm_body[2][2],
            "C11_t": self.dcm_target[0][0], "C12_t": self.dcm_target[0][1], "C13_t": self.dcm_target[0][2],
            "C21_t": self.dcm_target[1][0], "C22_t": self.dcm_target[1][1], "C23_t": self.dcm_target[1][2],
            "C31_t": self.w_target[0], "C32_t": self.w_target[1], "C33_t": self.w_target[2],
            "omega_x_b": self.w_body[0], "omega_y_b": self.w_body[1], "omega_z_b": self.w_body[2],
            "omega_x_t": self.w_target[0], "omega_y_t": self.w_target[1], "omega_z_t": self.w_target[2],
            "torque_x": T[0], "torque_y": T[1], "torque_z": T[2]}
        # observation (DCM + ω)
        obs = np.hstack([self.dcm_body, self.w_body.reshape(3, 1)])
        obs = np.nan_to_num(obs, nan=0.0, posinf=1e3, neginf=-1e3).astype(np.float32)
        return obs, reward, terminated, truncated, info