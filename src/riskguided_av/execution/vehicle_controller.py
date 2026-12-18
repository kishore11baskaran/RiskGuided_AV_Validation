
class PIDSpeedController:
    """Control vehicle speed using PID feedback."""

    def __init__(
        self,
        kp=0.08,
        ki=0.005,
        kd=0.01,
        max_throttle=0.75,
        max_brake=0.6,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.max_throttle = max_throttle
        self.max_brake = max_brake

        self.integral = 0.0
        self.previous_error = 0.0

    def update(self, target_speed, current_speed, dt):
        """Calculate throttle and brake commands."""

        if dt <= 0:
            raise ValueError("Time interval must be positive.")

        error = target_speed - current_speed

        self.integral += error * dt

        derivative = (
            error - self.previous_error
        ) / dt

        output = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        self.previous_error = error

        if output >= 0:
            throttle = min(output, self.max_throttle)
            brake = 0.0
        else:
            throttle = 0.0
            brake = min(-output, self.max_brake)

        return {
            "throttle": round(throttle, 3),
            "brake": round(brake, 3),
            "speed_error": round(error, 2),
        }

    def reset(self):
        """Reset controller memory."""

        self.integral = 0.0
        self.previous_error = 0.0
