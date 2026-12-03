
import numpy as np

from arm_control.forward_kinematics import forward_kinematics


# Extract the end-effector position
def end_effector_position(q):
    T, _ = forward_kinematics(q)
    return T[:3, 3]


# Calculate the position Jacobian
def calculate_jacobian(q, epsilon=1e-6):

    q = np.asarray(q, dtype=float)

    # Three position coordinates and five joints
    J = np.zeros((3, len(q)))

    for i in range(len(q)):

        q_plus = q.copy()
        q_minus = q.copy()

        # Perturb the current joint
        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        # Calculate perturbed positions
        p_plus = end_effector_position(q_plus)
        p_minus = end_effector_position(q_minus)

        # Central difference approximation
        J[:, i] = (p_plus - p_minus) / (2 * epsilon)

    return J


# Calculate end-effector linear velocity
def end_effector_velocity(q, q_dot):

    J = calculate_jacobian(q)

    return J @ np.asarray(q_dot, dtype=float)


# Test the Jacobian
if __name__ == "__main__":

    np.set_printoptions(precision=6, suppress=True)

    # Home configuration
    q_home = np.zeros(5)

    J_home = calculate_jacobian(q_home)

    print("Home joint configuration:")
    print(q_home)

    print("\nEnd-effector position:")
    print(end_effector_position(q_home))

    print("\nJacobian matrix at home:")
    print(J_home)

    print("\nJacobian dimensions:")
    print(J_home.shape)

    print("\nJacobian rank:")
    print(np.linalg.matrix_rank(J_home, tol=1e-6))

    # Nonzero joint configuration
    q_test = np.deg2rad([30, 20, -30, 15, 0])

    J_test = calculate_jacobian(q_test)

    print("\nTest joint configuration:")
    print(q_test)

    print("\nJacobian at test configuration:")
    print(J_test)

    # Example joint velocities in rad/s
    q_dot = np.array([0.1, 0.2, 0.1, 0.1, 0.0])

    print("\nEnd-effector velocity (m/s):")
    print(end_effector_velocity(q_test, q_dot))
