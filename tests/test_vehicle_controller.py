
from riskguided_av.execution.vehicle_controller import (
    PIDSpeedController,
)


controller = PIDSpeedController()

target_speed = 20.0

test_speeds = [0.0, 5.0, 10.0, 15.0, 18.0, 20.0, 22.0]

print("PID SPEED CONTROLLER TEST")
print("-" * 60)

for current_speed in test_speeds:

    result = controller.update(
        target_speed=target_speed,
        current_speed=current_speed,
        dt=1.0,
    )

    print(
        f"Current speed: {current_speed:5.1f} km/h | "
        f"Throttle: {result['throttle']:.3f} | "
        f"Brake: {result['brake']:.3f} | "
        f"Error: {result['speed_error']:.2f}"
    )

print("-" * 60)
print("PID controller test completed.")
